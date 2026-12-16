//! Issue #430, `gfxstage --permlane`: `v_permlane16_b32` and
//! `v_permlanex16_b32` in graphics stages (`Stage::Vertex` and
//! `Stage::Fragment`).
//!
//! Runs compile-time refusal checks (`"permlane unlaunched lane"`,
//! `"permlane helper lane"`, `"undefined input register"`, `"valu modifier"`),
//! then gates the GPU readback on `context.features.subgroup_size >= 32` and
//! `GpuError::Unsupported("subgroup operations")` (printing a named `SKIPPED:`
//! line and exiting 0 when unsupported, e.g., on Lavapipe with `subgroupSize < 32`).
//!
//! On supported hardware, a fully covered 64x64 viewport-aligned triangle runs
//! a wave64 Fragment shader that computes each pixel's subgroup lane via
//! `v_mbcnt_lo_u32_b32` + `v_mbcnt_hi_u32_b32` and exports
//! `(lane, permlane16_rev, permlanex16_swap, masked_result)` across two draws
//! covering both `bound_ctrl = 0` (preserving `old_dst`) and `bound_ctrl = 1`
//! (selecting `0`) under a narrowed `EXEC`, verifying every pixel against its
//! own exported `lane` and confirming all `0..subgroup_size` lanes were
//! observed.

use anyhow::{anyhow, ensure, Result};
use gantry_host::context::{validation_errors, Context};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferRange, BufferTextureCopy, ColorAttachment, CommandListKind,
    DispatchArgs, DrawArgs, Extent3, Offset3, RenderPassDesc, RootConstants, ScissorRect,
    SubmitDesc, TextureSubresource, VertexBufferView, Viewport,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, DepthState, GraphicsPipelineDesc, GraphicsPipelineDescEx,
    PrimitiveTopology, RasterState, RenderTargetState, RootParameter, RootSignatureDesc,
    ShaderCode, ShaderDesc, ShaderStage, VertexElement, VertexFormat,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::{GpuError, HostGpu};
use gfx10_spv::io::{Barycentric, Input, Io};
use gfx10_spv::ir::{build, Program, Reg};
use gfx10_spv::spirv::{
    emit_compute, emit_fragment_root, emit_fragment_root_with, emit_vertex_root,
    emit_vertex_root_with, ParamWidths, RootBlock, SpirvModule, VertexOptions,
};
use gfx10_spv::ShaderError;

use crate::f16io::{exp_inst, vintrp, vop1, DEADLINE_NS, S_ENDPGM};

const SIZE: u32 = 64;
const PIXEL_BYTES: u32 = 16;
const CLEAR: f32 = -5.0;
const OLD_BC0: u32 = 999;
const OLD_BC1: u32 = 777;

const S_MOV_B64_S14_EXEC: u32 = 0xBE8E_047E;
const S_MOV_B64_EXEC_S14: u32 = 0xBEFE_040E;
const S_MOV_B32_S14_EXEC: u32 = 0xBE8E_037E;
const S_MOV_B32_EXEC_S14: u32 = 0xBEFE_030E;
const S_NOT_B32_EXEC_EXEC: u32 = 0xBEFE_077E;
const S_OR_SAVEEXEC_B32_S14_M1: u32 = 0xBE8E_3DC1;
const S_OR_SAVEEXEC_B64_S14_M1: u32 = 0xBE8E_25C1;
const S_WQM_B64_EXEC_EXEC: u32 = 0xBEFE_0A7E;
const S_AND_B64_EXEC_EXEC_S14: u32 = 0x87FE_0E7E;
const S_NOT_B64_EXEC_EXEC: u32 = 0xBEFE_087E;
const S_AND_SAVEEXEC_B64_S14_VCC: u32 = 0xBE8E_246A;
const V_CMPX_EQ_U32_0_V0: u32 = 0x7DA4_0080;
const V_MBCNT_LO_V0: [u32; 2] = [0xD765_0000, (128 << 9) | 193];
const V_MBCNT_HI_V0: [u32; 2] = [0xD766_0000, (256 << 9) | 193];

const fn dpp16_ext(
    ctrl: u16,
    row_mask: u8,
    bank_mask: u8,
    bound_ctrl: bool,
    fi: bool,
    src: u8,
) -> u32 {
    ((row_mask as u32) << 28)
        | ((bank_mask as u32) << 24)
        | ((bound_ctrl as u32) << 19)
        | ((fi as u32) << 18)
        | ((ctrl as u32) << 8)
        | (src as u32)
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

const fn smov_lit(sdst: u32, lit: u32) -> [u32; 2] {
    [0xBE80_03FF | (sdst << 16), lit]
}

const fn permlane(ex: bool, vdst: u32, src0: u32, src1: u32, src2: u32, opsel: u32) -> [u32; 2] {
    let op = if ex { 0x378 } else { 0x377 };
    [
        0xD400_0000 | (op << 16) | ((opsel & 0xF) << 11) | (vdst & 0xFF),
        ((src2 & 0x1FF) << 18) | ((src1 & 0x1FF) << 9) | (src0 & 0x1FF),
    ]
}

fn code(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn build_prog(words: &[u32], wave64: bool) -> Program {
    build(&code(words), wave64, 1).expect("hand-encoded program")
}

fn compile_vertex() -> Result<SpirvModule> {
    let mut words = vec![
        vop1(0x01, 2, 128), // v_mov_b32 v2, 0.0
        vop1(0x01, 3, 242), // v_mov_b32 v3, 1.0
    ];
    words.extend(exp_inst(12, 0xF, [0, 1, 2, 3], false, true));
    words.push(S_ENDPGM);
    let program = build_prog(&words, false);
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
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[], false)?;
    Ok(emit_vertex_root_with(
        &program,
        &io,
        &root,
        &[],
        VertexOptions::default(),
        &ParamWidths::default(),
    )?)
}

fn fragment_permlane_words(bound_ctrl: bool, old_dst: u32, wqm_bracket: bool) -> Vec<u32> {
    let mut w = Vec::from(V_MBCNT_LO_V0);
    w.extend(V_MBCNT_HI_V0);
    if wqm_bracket {
        w.push(S_MOV_B64_S14_EXEC);
        w.push(S_WQM_B64_EXEC_EXEC);
        w.push(vop1(0x01, 7, 242)); // v_mov_b32 v7, 1.0 (inside WQM)
        w.push(S_AND_B64_EXEC_EXEC_S14);
    }
    // s[10:11] = row-reverse nibble selectors (15 - in_row)
    w.extend(smov_lit(10, 0x89AB_CDEF));
    w.extend(smov_lit(11, 0x0123_4567));
    // s[12:13] = identity nibble selectors (in_row)
    w.extend(smov_lit(12, 0x7654_3210));
    w.extend(smov_lit(13, 0xFEDC_BA98));

    // v1 = v_permlane16_b32(v0, rev): lane ^ 15
    w.extend(permlane(false, 1, 256, 10, 11, 2));
    // v2 = v_permlanex16_b32(v0, id): lane ^ 16
    w.extend(permlane(true, 2, 256, 12, 13, 2));
    // v3 = old_dst
    w.extend([vop1(0x01, 3, 255), old_dst]);
    // Narrow EXEC to (lane & 15) < 12, then run masked v_permlanex16_b32(v0, rev)
    w.push(vop2(0x1B, 4, 128 + 15, 0)); // v_and_b32 v4, 15, v0
    w.push(vopc(0xC4, 128 + 12, 4)); // v_cmp_gt_u32 vcc, 12, v4
    w.push(S_AND_SAVEEXEC_B64_S14_VCC);
    w.extend(permlane(
        true,
        3,
        256,
        10,
        11,
        if bound_ctrl { 2 } else { 0 },
    ));
    w.push(S_MOV_B64_EXEC_S14);

    // Convert v0..v3 to f32 for R32G32B32A32Float export
    for r in 0..4u32 {
        w.push(vop1(0x06, r, 256 + r));
    }
    let [exp0, exp1] = exp_inst(0, 0xF, [0, 1, 2, 3], false, true);
    w.extend([exp0 | (1 << 12), exp1]);
    w.push(S_ENDPGM);
    w
}

fn compile_fragment(bound_ctrl: bool, old_dst: u32, wqm_bracket: bool) -> Result<SpirvModule> {
    let words = fragment_permlane_words(bound_ctrl, old_dst, wqm_bracket);
    let program = build_prog(&words, true);
    let root = RootBlock::layout(&[], false)?;
    Ok(emit_fragment_root_with(
        &program,
        &Io::default(),
        &root,
        &[],
        &ParamWidths::default(),
    )?)
}

fn check_refusals() -> Result<usize> {
    let root = RootBlock::layout(&[], false)?;
    let default_widths = ParamWidths::default();
    let assert_refused = |res: Result<SpirvModule, ShaderError>,
                          expected: &'static str,
                          label: &str|
     -> Result<()> {
        match res {
            Err(ShaderError::Unsupported { what, .. }) => {
                ensure!(
                    what == expected,
                    "{label}: expected {expected:?}, got {what:?}"
                );
                Ok(())
            }
            other => Err(anyhow!(
                "{label}: expected Unsupported({expected:?}), got {other:?}"
            )),
        }
    };
    let emit_gfx = |is_vertex: bool, words: &[u32], widths: &ParamWidths| {
        let p = build_prog(words, false);
        if is_vertex {
            emit_vertex_root_with(
                &p,
                &Io::default(),
                &root,
                &[],
                VertexOptions::default(),
                widths,
            )
        } else {
            emit_fragment_root_with(&p, &Io::default(), &root, &[], widths)
        }
    };
    let epilogue = |is_vertex: bool| -> [u32; 3] {
        if is_vertex {
            [0xF800_08CF, 0x0202_0202, S_ENDPGM]
        } else {
            [0xF800_180F, 0x0202_0202, S_ENDPGM]
        }
    };

    let mut count = 0usize;
    for is_vertex in [false, true] {
        let stage = if is_vertex { "vertex" } else { "fragment" };

        let mut fi1_not_exec = Vec::from(V_MBCNT_LO_V0);
        fi1_not_exec.push(S_NOT_B64_EXEC_EXEC);
        fi1_not_exec.extend(permlane(false, 2, 256, 128, 128, 1));
        fi1_not_exec.extend(epilogue(is_vertex));
        assert_refused(
            emit_gfx(is_vertex, &fi1_not_exec, &default_widths),
            "permlane unlaunched lane",
            &format!("{stage} fi=1 s_not_b64 exec"),
        )?;
        count += 1;

        let mut not_exec = Vec::from(V_MBCNT_LO_V0);
        not_exec.push(S_NOT_B64_EXEC_EXEC);
        not_exec.extend(permlane(false, 2, 256, 128, 128, 2));
        not_exec.extend(epilogue(is_vertex));
        assert_refused(
            emit_gfx(is_vertex, &not_exec, &default_widths),
            "permlane unlaunched lane",
            &format!("{stage} fi=0 s_not_b64 exec"),
        )?;
        count += 1;

        let mut mov_exec = Vec::from(V_MBCNT_LO_V0);
        mov_exec.push(0xBEFE_03C1); // s_mov_b32 exec_lo, -1
        mov_exec.extend(permlane(false, 2, 256, 128, 128, 2));
        mov_exec.extend(epilogue(is_vertex));
        assert_refused(
            emit_gfx(is_vertex, &mov_exec, &default_widths),
            "permlane unlaunched lane",
            &format!("{stage} fi=0 s_mov_b32 exec_lo, -1"),
        )?;
        count += 1;

        let mut undef = Vec::from(V_MBCNT_LO_V0);
        undef.extend(permlane(false, 5, 256, 128, 128, 0));
        undef.extend(epilogue(is_vertex));
        let len = undef.len();
        undef[len - 2] = 0x0505_0505;
        let hw6 = ParamWidths::default().with_hardware_vgprs(6);
        assert_refused(
            emit_gfx(is_vertex, &undef, &hw6),
            "undefined input register",
            &format!("{stage} undeclared v5 fi=0 bc=0"),
        )?;
        count += 1;
    }

    let mut fs_fi1_cross = Vec::from(V_MBCNT_LO_V0);
    fs_fi1_cross.extend(permlane(false, 2, 256, 128, 128, 1));
    fs_fi1_cross.extend(epilogue(false));
    assert_refused(
        emit_gfx(false, &fs_fi1_cross, &default_widths),
        "permlane helper lane",
        "fragment fi=1 cross-quad entry",
    )?;
    count += 1;

    let mut fs_fi1_quad_nonfaithful = Vec::from(V_MBCNT_LO_V0);
    fs_fi1_quad_nonfaithful.extend(smov_lit(12, 0x7654_1032));
    fs_fi1_quad_nonfaithful.extend(smov_lit(13, 0xFEDC_98BA));
    fs_fi1_quad_nonfaithful.extend(permlane(false, 2, 256, 12, 13, 1));
    fs_fi1_quad_nonfaithful.extend(epilogue(false));
    assert_refused(
        emit_gfx(false, &fs_fi1_quad_nonfaithful, &default_widths),
        "permlane helper lane",
        "fragment fi=1 quad-local non-faithful src0",
    )?;
    count += 1;

    let mut fs_wqm = Vec::from(V_MBCNT_LO_V0);
    fs_wqm.push(S_MOV_B64_S14_EXEC);
    fs_wqm.push(S_WQM_B64_EXEC_EXEC);
    fs_wqm.extend(permlane(false, 2, 256, 128, 128, 2));
    fs_wqm.push(S_MOV_B64_EXEC_S14);
    fs_wqm.extend(epilogue(false));
    assert_refused(
        emit_gfx(false, &fs_wqm, &default_widths),
        "permlane helper lane",
        "fragment fi=0 inside s_wqm",
    )?;
    count += 1;

    let mut fs_wqm_cmpx = Vec::from(V_MBCNT_LO_V0);
    fs_wqm_cmpx.push(S_MOV_B64_S14_EXEC);
    fs_wqm_cmpx.push(S_WQM_B64_EXEC_EXEC);
    fs_wqm_cmpx.push(V_CMPX_EQ_U32_0_V0);
    fs_wqm_cmpx.extend(permlane(false, 2, 256, 128, 128, 2));
    fs_wqm_cmpx.push(S_MOV_B64_EXEC_S14);
    fs_wqm_cmpx.extend(epilogue(false));
    assert_refused(
        emit_gfx(false, &fs_wqm_cmpx, &default_widths),
        "permlane helper lane",
        "fragment fi=0 v_cmpx inside s_wqm",
    )?;
    count += 1;

    let [w0, w1] = permlane(false, 2, 256, 128, 128, 2);
    let mut fs_wqm_abs = Vec::from(V_MBCNT_LO_V0);
    fs_wqm_abs.push(S_MOV_B64_S14_EXEC);
    fs_wqm_abs.push(S_WQM_B64_EXEC_EXEC);
    fs_wqm_abs.extend([w0 | (1 << 8), w1]);
    fs_wqm_abs.push(S_MOV_B64_EXEC_S14);
    fs_wqm_abs.extend(epilogue(false));
    assert_refused(
        emit_gfx(false, &fs_wqm_abs, &default_widths),
        "valu modifier",
        "fragment abs=1 inside s_wqm",
    )?;
    count += 1;

    // #534: unused `op_sel[3:2]` bits on 32-bit VOP3 `v_permlane{,x}16_b32`
    // are ignored and emit word-identical SPIR-V (`op_sel = 0b1001` == `0b0001`,
    // `op_sel = 0b1010` == `0b0010`), while `neg`/`clamp`/`omod` stay refused.
    for (ex, base_opsel, hi_opsel, tag) in [
        (true, 0b0001, 0b1001, "permlanex16 fi:1 opsel[3]=1"),
        (false, 0b0010, 0b1010, "permlane16 bc:1 opsel[3]=1"),
    ] {
        let make_opsel_words = |opsel: u32| -> Vec<u32> {
            let mut w = Vec::from(V_MBCNT_LO_V0);
            w.extend(smov_lit(12, 0x7654_3210));
            w.extend(smov_lit(13, 0xFEDC_BA98));
            if (opsel & 1) != 0 {
                w.push(S_OR_SAVEEXEC_B64_S14_M1);
                w.push(vop1(0x01, 2, 128));
                w.push(S_MOV_B64_EXEC_S14);
                w.extend(permlane(ex, 3, 256 + 2, 12, 13, opsel));
            } else {
                w.extend(permlane(ex, 3, 256, 12, 13, opsel));
            }
            w.extend(epilogue(true));
            let n = w.len();
            w[n - 2] = 0x0303_0303;
            w
        };
        let m_base = emit_gfx(true, &make_opsel_words(base_opsel), &default_widths)?;
        let m_hi = emit_gfx(true, &make_opsel_words(hi_opsel), &default_widths)?;
        ensure!(
            m_base.words == m_hi.words,
            "{tag}: unused op_sel[3:2] changed emitted SPIR-V"
        );
    }
    let [nw0, nw1] = permlane(true, 2, 256, 128, 128, 0b1001);
    let mut fs_neg = Vec::from(V_MBCNT_LO_V0);
    fs_neg.extend([nw0, nw1 | (1 << 29)]); // neg[0] = 1
    fs_neg.extend(epilogue(false));
    assert_refused(
        emit_gfx(false, &fs_neg, &default_widths),
        "valu modifier",
        "permlanex16 neg=1 with opsel[3]=1",
    )?;
    count += 1;

    // Slice 6 (`set.inactive`) mandatory refusals:
    // 1. Full-WWM `s_or_saveexec -1` wrapping non-mov arithmetic before `fi = 1` permlane/dpp
    for is_vertex in [false, true] {
        let mut full_wwm_perm = vec![
            S_OR_SAVEEXEC_B64_S14_M1,
            vop1(0x01, 2, 128),
            vop2(0x03, 2, 256 + 2, 2),
            S_MOV_B64_EXEC_S14,
        ];
        full_wwm_perm.extend(permlane(false, 3, 256 + 2, 128, 128, 1));
        full_wwm_perm.extend(epilogue(is_vertex));
        assert_refused(
            emit_gfx(is_vertex, &full_wwm_perm, &default_widths),
            "permlane unlaunched lane",
            if is_vertex {
                "vertex full-wwm s_or_saveexec"
            } else {
                "fragment full-wwm s_or_saveexec"
            },
        )?;
        count += 1;

        // 2. Non-uniform `v_mov` inside `s_or_saveexec -1`
        let mut non_unif_fill = vec![
            vop1(0x01, 2, 128),
            S_OR_SAVEEXEC_B64_S14_M1,
            vop1(0x01, 2, 256),
            S_MOV_B64_EXEC_S14,
            vop2(0x0F, 3, 250, 2),
            dpp16_ext(0x101, 0xF, 0xF, false, true, 2),
        ];
        non_unif_fill.extend(epilogue(is_vertex));
        assert_refused(
            emit_gfx(is_vertex, &non_unif_fill, &default_widths),
            "dpp unlaunched lane",
            if is_vertex {
                "vertex non-uniform v_mov in set.inactive"
            } else {
                "fragment non-uniform v_mov in set.inactive"
            },
        )?;
        count += 1;
    }

    // 3. `s_not exec, exec` over `WqmWide`
    let mut not_over_wqm = vec![
        S_MOV_B64_S14_EXEC,
        S_WQM_B64_EXEC_EXEC,
        S_NOT_B64_EXEC_EXEC,
        vop1(0x01, 2, 128),
        S_MOV_B64_EXEC_S14,
    ];
    not_over_wqm.extend(permlane(false, 3, 256 + 2, 128, 128, 1));
    not_over_wqm.extend(epilogue(false));
    assert_refused(
        emit_gfx(false, &not_over_wqm, &default_widths),
        "permlane unlaunched lane",
        "fragment s_not over WqmWide",
    )?;
    count += 1;

    // 4. Non-uniform WQM overwrite after `set.inactive`
    let mut wqm_overwrite = Vec::from(V_MBCNT_LO_V0);
    wqm_overwrite.extend([
        S_OR_SAVEEXEC_B64_S14_M1,
        vop1(0x01, 2, 128),
        S_MOV_B64_EXEC_S14,
        S_WQM_B64_EXEC_EXEC,
        vop2(0x03, 2, 256 + 2, 0),
        S_MOV_B64_EXEC_S14,
    ]);
    wqm_overwrite.extend(permlane(false, 3, 256 + 2, 128, 128, 1));
    wqm_overwrite.extend(epilogue(false));
    assert_refused(
        emit_gfx(false, &wqm_overwrite, &default_widths),
        "permlane helper lane",
        "fragment non-uniform wqm overwrite after set.inactive",
    )?;
    count += 1;

    Ok(count)
}

fn compile_compute_partial5() -> Result<SpirvModule> {
    let mut w = vec![0x3408_0084u32, 0x4A02_00FF, 100]; // v4 = lane * 16; v1 = 100 + lane
    w.extend(smov_lit(12, 0x3210_0123));
    w.extend(smov_lit(13, 0x3210_3210));
    w.extend(permlane(false, 2, 256 + 1, 12, 13, 1));
    w.extend(smov_lit(14, 0x7654_3210));
    w.extend(smov_lit(15, 0xFEDC_BA98));
    w.extend(permlane(true, 3, 256 + 1, 14, 15, 1));
    w.extend(smov_lit(10, 0x3210_5555));
    w.extend(permlane(false, 5, 256 + 1, 10, 13, 1));
    w.extend([
        0xDC70_8000,
        0x0000_0204,
        0xDC70_8004,
        0x0000_0304,
        0xDC70_8008,
        0x0000_0504,
        S_ENDPGM,
    ]);
    let program = build_prog(&w, false);
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, value)| *value)
        .ok_or_else(|| anyhow!("missing compute v0"))?;
    let io = Io {
        inputs: vec![(thread, Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    Ok(emit_compute(&program, &io, 2, [5, 1, 1])?)
}

fn compile_vertex_p1() -> Result<SpirvModule> {
    let mut w = vec![
        vop1(0x01, 6, 128), // v6 = 0.0
        vop1(0x01, 7, 242), // v7 = 1.0
    ];
    w.extend(smov_lit(12, 0x0000_0111));
    w.extend(smov_lit(13, 0x0000_0333));
    w.extend(permlane(false, 4, 256 + 2, 12, 128, 1)); // v4 = px[1]
    w.extend(permlane(false, 5, 256 + 2, 13, 128, 1)); // v5 = px[3] -> 0.0
    w.extend(exp_inst(12, 0xF, [0, 1, 6, 7], false, false));
    w.extend(exp_inst(32, 0xF, [2, 3, 6, 6], false, false));
    w.extend(exp_inst(33, 0xF, [4, 5, 6, 6], false, true));
    w.push(S_ENDPGM);
    let program = build_prog(&w, false);
    let mut inputs = Vec::new();
    for (r, row, channel) in [(0u8, 0u8, 0u8), (1, 0, 1), (2, 1, 0), (3, 1, 1)] {
        if let Some((_, val)) = program.inputs.iter().find(|(reg, _)| *reg == Reg::V(r)) {
            inputs.push((*val, Input::Attribute { row, channel }));
        }
    }
    let io = Io {
        inputs,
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

fn bary_io(program: &Program) -> Io {
    let mut inputs = Vec::new();
    for (reg, index) in [(0, 0), (1, 1)] {
        if let Some((_, val)) = program.inputs.iter().find(|(r, _)| *r == Reg::V(reg)) {
            inputs.push((
                *val,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index,
                },
            ));
        }
    }
    Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

fn compile_fragment_quad_p2() -> Result<SpirvModule> {
    let mut w = vec![
        S_MOV_B64_S14_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vintrp(0, 2, 0, 0, 0), // v2 = px
        vintrp(1, 2, 0, 0, 1),
        vintrp(0, 3, 0, 1, 0), // v3 = py
        vintrp(1, 3, 0, 1, 1),
        vintrp(2, 4, 1, 0, 2), // v4 = VS P1 px[1]
        vintrp(2, 5, 1, 1, 2), // v5 = VS P1 unlaunched -> 0.0
    ];
    w.extend(smov_lit(12, 0x5555_1111));
    w.extend(smov_lit(13, 0xDDDD_9999));
    w.extend(permlane(false, 6, 256 + 2, 12, 13, 1)); // v6 = px[1] = 13.5
    w.extend(smov_lit(12, 0x6666_2222));
    w.extend(smov_lit(13, 0xEEEE_AAAA));
    w.extend(permlane(false, 7, 256 + 3, 12, 13, 2)); // v7 = py[2] = 9.5 (fi=0 in WQM)
    w.push(S_MOV_B64_EXEC_S14);
    let [exp0, exp1] = exp_inst(0, 0xF, [6, 7, 4, 5], false, true);
    w.extend([exp0 | (1 << 12), exp1, S_ENDPGM]);
    let program = build_prog(&w, false);
    let root = RootBlock::layout(&[], false)?;
    Ok(emit_fragment_root(
        &program,
        &bary_io(&program),
        &root,
        &[],
    )?)
}

fn compile_fragment_p3_and_distinct() -> Result<SpirvModule> {
    let mut w = vec![
        S_MOV_B64_S14_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vintrp(0, 2, 0, 0, 0), // v2 = px
        vintrp(1, 2, 0, 0, 1),
        vop1(0x01, 5, 255),
        42.0f32.to_bits(), // v5 = 42.0 under WqmWide
    ];
    w.extend(smov_lit(12, 0x7654_2301));
    w.extend(smov_lit(13, 0xFEDC_98BA));
    w.extend(permlane(false, 6, 256 + 2, 12, 13, 1)); // quad-distinct P2 -> 13.5
    w.push(S_MOV_B64_EXEC_S14);
    w.extend([vop1(0x01, 5, 255), 100.0f32.to_bits()]); // HelperOff: covered lane 0 = 100.0
    w.extend(smov_lit(14, 0x7654_3210));
    w.extend(smov_lit(15, 0xFEDC_BA98));
    w.extend(permlane(true, 7, 256 + 5, 14, 15, 1)); // P3 unlaunched -> 42.0
    w.extend(smov_lit(10, 0x1111_1111));
    w.extend(permlane(false, 8, 256 + 5, 10, 10, 1)); // P3 helper lane 1 -> 42.0
    w.extend(permlane(false, 9, 256 + 5, 128, 128, 1)); // P3 covered lane 0 -> 100.0
    let [exp0, exp1] = exp_inst(0, 0xF, [6, 7, 8, 9], false, true);
    w.extend([exp0 | (1 << 12), exp1, S_ENDPGM]);
    let program = build_prog(&w, false);
    let root = RootBlock::layout(&[], false)?;
    Ok(emit_fragment_root(
        &program,
        &bary_io(&program),
        &root,
        &[],
    )?)
}

fn fragment_set_inactive_words() -> Vec<u32> {
    let mut w = vec![
        vintrp(0, 2, 0, 0, 0), // v2 = px (entry HelperOff)
        vintrp(1, 2, 0, 0, 1),
        vintrp(0, 9, 0, 1, 0), // v9 = py (entry HelperOff)
        vintrp(1, 9, 0, 1, 1),
        S_OR_SAVEEXEC_B32_S14_M1,
        vop1(0x01, 3, 128), // v3 = 0.0 on all active, helper, and unlaunched lanes
        S_MOV_B32_EXEC_S14, // restore HelperOff
        vop2(0x03, 3, 256 + 2, 3), // HelperOff: v3 = px on covered lanes, 0.0 on helpers/unlaunched
        vop1(0x01, 5, 128), // v5 = 0.0 wave sum accumulator
    ];
    for lane in 0..16u32 {
        let sel = lane * 0x1111_1111;
        w.extend(smov_lit(12, sel));
        w.extend(permlane(false, 4, 256 + 3, 12, 12, 1));
        w.push(vop2(0x03, 5, 256 + 4, 5));
        w.extend(permlane(true, 4, 256 + 3, 12, 12, 1));
        w.push(vop2(0x03, 5, 256 + 4, 5));
    }
    w.extend([
        vop1(0x01, 7, 256 + 2),
        vop1(0x01, 8, 255),
        5.0f32.to_bits(),
        S_MOV_B32_S14_EXEC,
        S_NOT_B32_EXEC_EXEC,
        vop1(0x01, 7, 255),
        f32::INFINITY.to_bits(),
        S_MOV_B32_EXEC_S14,
        vop2(0x0F, 8, 250, 2),
        dpp16_ext(0x101, 0xF, 0xF, false, true, 7),
        // Export a unique per-subgroup tag (`py * 64 + px` of the first active covered lane)
        // in mrt0.w so host verification groups covered pixels by subgroup.
        vop2(0x08, 10, 255, 9),
        64.0f32.to_bits(),
        vop2(0x03, 10, 256 + 2, 10),
        vop1(0x02, 13, 256 + 10), // v_readfirstlane_b32 s13, v10
        vop1(0x01, 11, 13),       // v_mov_b32 v11, s13
    ]);
    let [exp0, exp1] = exp_inst(0, 0xF, [5, 8, 3, 11], false, true);
    w.extend([exp0 | (1 << 12), exp1, S_ENDPGM]);
    w
}

fn compile_fragment_set_inactive() -> Result<SpirvModule> {
    let w = fragment_set_inactive_words();
    let program = build_prog(&w, false);
    let root = RootBlock::layout(&[], false)?;
    Ok(emit_fragment_root(
        &program,
        &bary_io(&program),
        &root,
        &[],
    )?)
}

fn run_compute_partial5(gpu: &dyn HostGpu, cs: &SpirvModule) -> Result<Result<Vec<u32>, GpuError>> {
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 2,
    }]))?;
    let mut desc = ComputePipelineDesc::new(
        sig,
        ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&cs.words), "main"),
    );
    if let Some(w) = cs.required_subgroup_size {
        desc = desc.with_subgroup_size(w);
    }
    let pipe = match gpu.create_compute_pipeline(&desc) {
        Ok(p) => p,
        Err(e) => {
            gpu.destroy_root_signature(sig);
            return Ok(Err(e));
        }
    };
    let bytes = 5u64 * 16;
    let out = gpu.create_buffer(
        &BufferDesc::new(
            bytes,
            BufferUsage {
                unordered_access: true,
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Device),
    )?;
    let readback = gpu.create_buffer(
        &BufferDesc::new(bytes, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let addr = gpu.buffer_address(out)?;
    let push = [addr as u32, (addr >> 32) as u32];
    let fence = gpu.create_fence(0)?;
    let list = gpu.create_command_list(CommandListKind::Compute)?;
    gpu.begin_command_list(list)?;
    gpu.bind_compute_pipeline(list, pipe)?;
    gpu.set_root_constants(list, RootConstants::new(0, &push))?;
    gpu.dispatch(list, DispatchArgs { x: 1, y: 1, z: 1 })?;
    gpu.barriers(
        list,
        &[
            Barrier::buffer(
                out,
                ResourceState::UnorderedAccess,
                ResourceState::CopySource,
            ),
            Barrier::buffer(readback, ResourceState::Common, ResourceState::CopyDest),
        ],
    )?;
    gpu.copy_buffer(
        list,
        &BufferCopy::new(
            BufferRange {
                buffer: out,
                offset: 0,
                size: bytes,
            },
            readback,
            0,
        ),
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
    gpu.destroy_buffer(out);
    gpu.destroy_compute_pipeline(pipe);
    gpu.destroy_root_signature(sig);
    Ok(Ok(raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()))
}

fn draw_ex(
    gpu: &dyn HostGpu,
    vs: &SpirvModule,
    fs: &SpirvModule,
    triangle: [(f32, f32); 3],
    has_pixel_coords: bool,
    fs_subgroup_size: Option<u32>,
) -> Result<Result<Vec<[f32; 4]>, GpuError>> {
    let format = Format::R32G32B32A32Float;
    let colour = SubresourceRange::single(TextureAspect::Color);
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[]))?;
    let elements_xy = [VertexElement::new(0, 0, 0, VertexFormat::Float32x2)];
    let elements_xy_px = [
        VertexElement::new(0, 0, 0, VertexFormat::Float32x2),
        VertexElement::new(1, 0, 8, VertexFormat::Float32x2),
    ];
    let elements = if has_pixel_coords {
        &elements_xy_px[..]
    } else {
        &elements_xy[..]
    };
    let targets = [RenderTargetState::new(format)];
    let base = GraphicsPipelineDesc {
        root_signature: sig,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs.words), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&fs.words), "main"),
        vertices: elements,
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
        for f in vertex_ndc(px, py) {
            vbytes.extend(f.to_le_bytes());
        }
        if has_pixel_coords {
            vbytes.extend(px.to_le_bytes());
            vbytes.extend(py.to_le_bytes());
        }
    }
    let stride = if has_pixel_coords { 16 } else { 8 };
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
    gpu.set_vertex_buffers(
        list,
        0,
        &[VertexBufferView {
            buffer: vbuf,
            offset: 0,
            stride,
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
    Ok(Ok(raw
        .chunks_exact(16)
        .map(|p| {
            let f = |i: usize| f32::from_le_bytes([p[i], p[i + 1], p[i + 2], p[i + 3]]);
            [f(0), f(4), f(8), f(12)]
        })
        .collect()))
}

fn verify_lone_pixel(
    label: &str,
    pixels: &[[f32; 4]],
    expected: [f32; 4],
    tol: [f32; 4],
) -> Result<()> {
    for y in 0..SIZE {
        for x in 0..SIZE {
            let p = pixels[(y * SIZE + x) as usize];
            if (x, y) != (12, 8) {
                ensure!(
                    p == [CLEAR; 4],
                    "{label}: pixel ({x},{y}) was written: {p:?}"
                );
            } else {
                for c in 0..4 {
                    ensure!(
                        (p[c] - expected[c]).abs() <= tol[c],
                        "{label}: pixel (12,8)[{c}] got {}, expected {} +/- {}",
                        p[c],
                        expected[c],
                        tol[c]
                    );
                }
            }
        }
    }
    Ok(())
}

fn vertex_ndc(px: f32, py: f32) -> [f32; 2] {
    let half = SIZE as f32 / 2.0;
    [px / half - 1.0, py / half - 1.0]
}

fn draw(
    gpu: &dyn HostGpu,
    vs: &SpirvModule,
    fs: &SpirvModule,
) -> Result<Result<Vec<[f32; 4]>, GpuError>> {
    let format = Format::R32G32B32A32Float;
    let colour = SubresourceRange::single(TextureAspect::Color);
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[]))?;
    let elements = [VertexElement::new(0, 0, 0, VertexFormat::Float32x2)];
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
            return Ok(Err(e));
        }
    };

    let triangle = [(0.0, 0.0), (128.0, 0.0), (0.0, 128.0)];
    let mut vbytes = Vec::new();
    for (px, py) in triangle {
        for f in vertex_ndc(px, py) {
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
    Ok(Ok(pixels))
}

fn verify_readback(
    label: &str,
    pixels: &[[f32; 4]],
    subgroup_size: u32,
    bound_ctrl: bool,
    old_dst: u32,
) -> Result<()> {
    ensure!(
        pixels.len() == (SIZE * SIZE) as usize,
        "{label}: pixel count"
    );
    let mut seen = vec![false; subgroup_size as usize];
    for (idx, p) in pixels.iter().enumerate() {
        let x = idx as u32 % SIZE;
        let y = idx as u32 / SIZE;
        let lane_f = p[0];
        ensure!(
            lane_f.is_finite() && lane_f >= 0.0 && lane_f.fract() == 0.0,
            "{label} pixel ({x},{y}): invalid exported lane {lane_f}"
        );
        let lane = lane_f as u32;
        ensure!(
            lane < subgroup_size,
            "{label} pixel ({x},{y}): exported lane {lane} >= subgroup_size {subgroup_size}"
        );
        seen[lane as usize] = true;

        let want_p16 = (lane ^ 15) as f32;
        let want_px16 = (lane ^ 16) as f32;
        let in_row = lane & 15;
        let want_masked = if in_row < 4 {
            if bound_ctrl {
                0.0
            } else {
                old_dst as f32
            }
        } else if in_row < 12 {
            ((lane ^ 16) ^ 15) as f32
        } else {
            old_dst as f32
        };

        ensure!(
            p[1] == want_p16,
            "{label} pixel ({x},{y}) lane {lane}: permlane16 got {}, expected {want_p16}",
            p[1]
        );
        ensure!(
            p[2] == want_px16,
            "{label} pixel ({x},{y}) lane {lane}: permlanex16 got {}, expected {want_px16}",
            p[2]
        );
        ensure!(
            p[3] == want_masked,
            "{label} pixel ({x},{y}) lane {lane}: masked bound_ctrl={} got {}, expected {want_masked}",
            u8::from(bound_ctrl),
            p[3]
        );
    }
    let missing: Vec<usize> = seen
        .iter()
        .enumerate()
        .filter_map(|(i, &ok)| (!ok).then_some(i))
        .collect();
    ensure!(
        missing.is_empty(),
        "{label}: did not observe all 0..{subgroup_size} lanes; missing {missing:?}"
    );
    Ok(())
}

pub fn run(device: Option<usize>, validation: bool) -> Result<()> {
    let refusals = check_refusals()?;
    let context = Context::new(validation, device, None)?;
    let device_name = context.name.clone();
    let subgroup_size = context.features.subgroup_size;
    if subgroup_size < 32 {
        drop(context);
        let errors = validation_errors();
        ensure!(errors == 0, "{errors} Vulkan validation error(s)");
        println!(
            "SKIPPED: permlane: device '{device_name}' has subgroupSize={subgroup_size} (< 32) ({refusals} refusals by name)"
        );
        return Ok(());
    }

    let host = VkHost::new(context)?;
    let vs = compile_vertex()?;
    let fs_bc0 = compile_fragment(false, OLD_BC0, true)?;
    let fs_bc1 = compile_fragment(true, OLD_BC1, false)?;
    let cs_p1 = compile_compute_partial5()?;
    let vs_p1 = compile_vertex_p1()?;
    let fs_p2 = compile_fragment_quad_p2()?;
    let fs_p3 = compile_fragment_p3_and_distinct()?;
    ensure!(
        fs_bc0.uses_subgroup_shuffle && fs_bc0.uses_subgroup_ballot,
        "fs_bc0 must report shuffle + ballot"
    );
    ensure!(
        fs_bc1.uses_subgroup_shuffle && fs_bc1.uses_subgroup_ballot,
        "fs_bc1 must report shuffle + ballot"
    );
    ensure!(
        cs_p1.uses_subgroup_shuffle
            && cs_p1.uses_subgroup_ballot
            && cs_p1.required_subgroup_size == Some(32),
        "cs_p1 must report shuffle + ballot + width 32"
    );
    ensure!(
        vs_p1.uses_subgroup_shuffle && vs_p1.uses_subgroup_ballot,
        "vs_p1 must report shuffle + ballot"
    );
    ensure!(
        fs_p2.required_subgroup_size.is_none()
            && !fs_p2.uses_subgroup_shuffle
            && !fs_p2.uses_subgroup_ballot,
        "fs_p2 quad-uniform must report None/false/false"
    );
    ensure!(
        fs_p3.required_subgroup_size == Some(32)
            && fs_p3.uses_subgroup_shuffle
            && fs_p3.uses_subgroup_ballot,
        "fs_p3 must report shuffle + ballot + width 32"
    );
    let gpu: &dyn HostGpu = &host;

    let draw0 = match draw(gpu, &vs, &fs_bc0)? {
        Ok(pixels) => pixels,
        Err(GpuError::Unsupported(what @ "subgroup operations")) => {
            gpu.wait_idle()?;
            drop(host);
            let errors = validation_errors();
            ensure!(errors == 0, "{errors} Vulkan validation error(s)");
            println!(
                "SKIPPED: permlane: device '{device_name}' lacks {what} ({refusals} refusals by name)"
            );
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };
    let draw1 = match draw(gpu, &vs, &fs_bc1)? {
        Ok(pixels) => pixels,
        Err(GpuError::Unsupported(what @ "subgroup operations")) => {
            gpu.wait_idle()?;
            drop(host);
            let errors = validation_errors();
            ensure!(errors == 0, "{errors} Vulkan validation error(s)");
            println!(
                "SKIPPED: permlane: device '{device_name}' lacks {what} ({refusals} refusals by name)"
            );
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };

    verify_readback(
        "draw 1 (bound_ctrl=0, wqm-restore)",
        &draw0,
        subgroup_size,
        false,
        OLD_BC0,
    )?;
    verify_readback(
        "draw 2 (bound_ctrl=1)",
        &draw1,
        subgroup_size,
        true,
        OLD_BC1,
    )?;

    let cs_got = match run_compute_partial5(gpu, &cs_p1)? {
        Ok(words) => words,
        Err(GpuError::Unsupported(what @ ("subgroup size" | "subgroup operations"))) => {
            gpu.wait_idle()?;
            drop(host);
            let errors = validation_errors();
            ensure!(errors == 0, "{errors} Vulkan validation error(s)");
            println!(
                "SKIPPED: permlane cs_p1: device '{device_name}' lacks {what} ({refusals} refusals by name)"
            );
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };
    for lane in 0..5u32 {
        let base = (lane * 4) as usize;
        let want_v2 = if lane < 4 { 100 + (3 - lane) } else { 100 };
        let want_v5 = if lane < 4 { 0 } else { 100 };
        ensure!(
            cs_got[base] == want_v2 && cs_got[base + 1] == 0 && cs_got[base + 2] == want_v5,
            "cs_p1 lane {lane}: got {:?}, expected [{want_v2}, 0, {want_v5}]",
            &cs_got[base..base + 3]
        );
    }

    let one_pixel_tri = [(12.1, 8.1), (12.95, 8.1), (12.1, 8.95)];
    let draw2_p2 = match draw_ex(gpu, &vs_p1, &fs_p2, one_pixel_tri, true, None)? {
        Ok(pixels) => pixels,
        Err(GpuError::Unsupported(what @ "subgroup operations")) => {
            gpu.wait_idle()?;
            drop(host);
            let errors = validation_errors();
            ensure!(errors == 0, "{errors} Vulkan validation error(s)");
            println!(
                "SKIPPED: permlane draw 3 (P2): device '{device_name}' lacks {what} ({refusals} refusals by name)"
            );
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };
    verify_lone_pixel(
        "draw 3 (VS P1 + FS P2 quad-uniform)",
        &draw2_p2,
        [13.5, 9.5, 12.95, 0.0],
        [0.05, 0.05, 0.01, 0.0],
    )?;

    let draw3_p3 = match draw_ex(gpu, &vs_p1, &fs_p3, one_pixel_tri, true, Some(32))? {
        Ok(pixels) => pixels,
        Err(GpuError::Unsupported(what @ ("subgroup size" | "subgroup operations"))) => {
            gpu.wait_idle()?;
            drop(host);
            let errors = validation_errors();
            ensure!(errors == 0, "{errors} Vulkan validation error(s)");
            println!(
                "SKIPPED: permlane draw 4 (P3): device '{device_name}' lacks {what} ({refusals} refusals by name)"
            );
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };
    verify_lone_pixel(
        "draw 4 (FS P2 quad-distinct + P3 helper_uniform)",
        &draw3_p3,
        [13.5, 42.0, 42.0, 100.0],
        [0.05, 0.0, 0.0, 0.0],
    )?;

    let fs_set_inactive = compile_fragment_set_inactive()?;
    let draw4_1px = match draw_ex(gpu, &vs_p1, &fs_set_inactive, one_pixel_tri, true, Some(32))? {
        Ok(pixels) => pixels,
        Err(GpuError::Unsupported(what @ ("subgroup size" | "subgroup operations"))) => {
            gpu.wait_idle()?;
            drop(host);
            let errors = validation_errors();
            ensure!(errors == 0, "{errors} Vulkan validation error(s)");
            println!(
                "SKIPPED: permlane draw 5 (set.inactive 1px): device '{device_name}' lacks {what} ({refusals} refusals by name)"
            );
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };
    verify_lone_pixel(
        "draw 5 (FS set.inactive 1px wave sum + +Inf dpp min)",
        &draw4_1px,
        [12.5, 12.5, 12.5, 8.5 * 64.0 + 12.5],
        [0.05, 0.05, 0.05, 1.0],
    )?;

    let multi_quad_tri = [(8.1, 8.1), (11.9, 8.1), (8.1, 9.9)];
    let draw5_mq = match draw_ex(
        gpu,
        &vs_p1,
        &fs_set_inactive,
        multi_quad_tri,
        true,
        Some(32),
    )? {
        Ok(pixels) => pixels,
        Err(GpuError::Unsupported(what @ ("subgroup size" | "subgroup operations"))) => {
            gpu.wait_idle()?;
            drop(host);
            let errors = validation_errors();
            ensure!(errors == 0, "{errors} Vulkan validation error(s)");
            println!(
                "SKIPPED: permlane draw 6 (set.inactive multi-quad): device '{device_name}' lacks {what} ({refusals} refusals by name)"
            );
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };
    let mut covered_count = 0usize;
    let mut covered_quads = std::collections::BTreeSet::new();
    let mut by_subgroup: std::collections::BTreeMap<u32, Vec<(u32, u32, [f32; 4])>> =
        std::collections::BTreeMap::new();
    for y in 0..SIZE {
        for x in 0..SIZE {
            let p = draw5_mq[(y * SIZE + x) as usize];
            if p != [CLEAR; 4] {
                let want_px = x as f32 + 0.5;
                ensure!(
                    (p[2] - want_px).abs() <= 0.05,
                    "draw 6 (FS set.inactive multi-quad): pixel ({x},{y}) px channel got {}, expected {want_px}",
                    p[2]
                );
                covered_count += 1;
                covered_quads.insert((x / 2, y / 2));
                by_subgroup
                    .entry(p[3].to_bits())
                    .or_default()
                    .push((x, y, p));
            }
        }
    }
    ensure!(
        covered_count >= 2 && covered_quads.len() >= 2,
        "draw 6 (FS set.inactive multi-quad): expected >= 2 covered quads, got quads={covered_quads:?}"
    );
    let mut total_covered_sum = 0.0f32;
    for (tag_bits, group_pixels) in &by_subgroup {
        let subgroup_sum: f32 = group_pixels.iter().map(|&(x, _, _)| x as f32 + 0.5).sum();
        let subgroup_min: f32 = group_pixels
            .iter()
            .map(|&(x, _, _)| x as f32 + 0.5)
            .fold(f32::INFINITY, f32::min);
        total_covered_sum += subgroup_sum;
        for &(x, y, p) in group_pixels {
            let want_px = x as f32 + 0.5;
            ensure!(
                (p[0] - subgroup_sum).abs() <= 0.25,
                "draw 6 (FS set.inactive multi-quad, subgroup 0x{tag_bits:08x}): pixel ({x},{y}) wave sum got {}, expected {subgroup_sum}",
                p[0]
            );
            ensure!(
                p[1] >= subgroup_min - 0.05 && p[1] <= want_px + 0.05,
                "draw 6 (FS set.inactive multi-quad, subgroup 0x{tag_bits:08x}): pixel ({x},{y}) v_min_f32_dpp got {}, expected in [{}, {}] (old_dst=5.0 must not win)",
                p[1],
                subgroup_min - 0.05,
                want_px + 0.05
            );
        }
    }

    gpu.wait_idle()?;
    drop(host);
    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    println!(
        "device: {device_name} | gfxstage --permlane (subgroupSize={subgroup_size}, all 0..{subgroup_size} lanes, CS[5,1,1]+VS P1, 1px FS P2/P3/set.inactive, multi-quad set.inactive {covered_count}px sum={total_covered_sum} subgroups={}) PASS | {} pixels x 2 + 1px x 3 + mq {covered_count}px + CS[5,1,1], {refusals} refusals by name",
        by_subgroup.len(),
        SIZE * SIZE
    );
    Ok(())
}
