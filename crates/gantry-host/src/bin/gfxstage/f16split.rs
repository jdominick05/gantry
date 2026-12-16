//! #363, `gfxstage --f16io` and `gfxstage --mesh`: a plain 4-dword export
//! to a 16-bit row split into two half rows.
//!
//! The vertex program exports eight halves in four packed dwords with one
//! plain export to `param0`; the caller declares rows 0 and 1 half rows and
//! row 0 split (`ParamWidths::with_half_rows([0, 1]).with_split_half_rows([0])`,
//! the same declaration on the pixel side), so dwords 0 and 1 land in
//! `Location 0` and dwords 2 and 3 in `Location 1`. The pixel program reads
//! `attr0` channels 0 to 3 with `v_interp_p1ll_f16`/`v_interp_p2_f16` pairs
//! (channels 2 and 3 read `Location 1`) and writes each row's four halves
//! with a compressed export to two `R16G16B16A16Float` targets. The halves
//! are constant across the triangle, so every pixel must read back exactly:
//!
//! ```text
//!   row 0  0x0001, 0x7BFF, 0xFBFF, 0x03FF   (subnormal, largest finite, ...)
//!   row 1  0x3C00, 0xC000, 0x3555, 0x4000   (1.0, -2.0, 0x3555, 2.0)
//! ```
//!
//! The mesh half is the same shape through `emit_mesh_root_with`: lane *n*
//! exports vertex *n* of two disjoint triangles (the `meshhalf.rs`
//! positions), `param1` split into rows 1 and 2, the first row's dwords
//! selected per triangle and the second row's constant. Three draws vary
//! the root constant (`V6 P2`, `V3 P1`, `V0 P2`); pixels within 1e-3 of an
//! edge are not compared, every other pixel must equal its triangle's
//! halves bit for bit.
//!
//! The refusals are device-free and each asserts its `what`.
//!
//! `spirv/tests/half_split.rs` (vertex) and `spirv/tests/mesh.rs` (mesh) in
//! `gfx10-spv` run both pairs word for word on an interpreter; change both.

use anyhow::{anyhow, ensure, Result};
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, ColorAttachment, CommandListKind, DispatchArgs, DrawArgs, Extent3,
    Offset3, RenderPassDesc, RootConstants, ScissorRect, SubmitDesc, TextureSubresource,
    VertexBufferView, Viewport,
};
use gantry_host_api::pipeline::{
    DepthState, GraphicsPipelineDesc, MeshPipelineDesc, PrimitiveTopology, RasterState,
    RenderTargetState, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
    VertexElement, VertexFormat,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::HostGpu;
use gfx10_spv::io::{Barycentric, Input, Io};
use gfx10_spv::ir::{build, Program, Reg};
use gfx10_spv::spirv::{
    check_param_link, emit_fragment_root_with, emit_mesh_root_with, emit_vertex_root_with,
    MeshOptions, MeshShape, MeshTopology, ParamWidths, RootBlock, RootShape, SgprBinding,
    SpirvModule, VertexOptions,
};
use gfx10_spv::ShaderError;

use crate::f16interp::{p1ll, p2};
use crate::f16io::{exp_inst, vop1, DEADLINE_NS, S_ENDPGM};
use crate::mesh::{sop1, vop2, vopc};

/// The eight halves of the vertex pair, row 0's four then row 1's.
const HALVES: [u32; 8] = [
    0x0001, 0x7BFF, 0xFBFF, 0x03FF, 0x3C00, 0xC000, 0x3555, 0x4000,
];
/// The mesh pair's per-triangle dwords and its constant second row.
const TRIANGLES: [[u32; 2]; 2] = [[0x7BFF_0001, 0x03FF_FBFF], [0xBC00_3C00, 0x4000_3555]];
const SECOND: [u32; 2] = [0x0001_3C00, 0x4000_FBFF];

const F32_NEIGHBOR: [f32; 4] = [0.25, -1.5, 3.5, 42.0];

const fn vintrp(op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32) -> u32 {
    0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
}

fn code(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn pack(i: usize) -> u32 {
    HALVES[2 * i] | HALVES[2 * i + 1] << 16
}

fn vertex_widths() -> ParamWidths {
    ParamWidths::with_half_rows([0, 1]).with_split_half_rows([0])
}

fn mesh_widths() -> ParamWidths {
    ParamWidths::with_half_rows([1, 2]).with_split_half_rows([1])
}

/// The vertex program's words (`spirv/tests/half_split.rs` has the same list).
fn split_vertex_words() -> Vec<u32> {
    let mut w = vec![
        vop1(0x01, 2, 128),
        vop1(0x01, 3, 242),
        vop1(0x01, 4, 255),
        pack(0),
        vop1(0x01, 5, 255),
        pack(1),
        vop1(0x01, 6, 255),
        pack(2),
        vop1(0x01, 7, 255),
        pack(3),
    ];
    w.extend(exp_inst(32, 0xF, [4, 5, 6, 7], false, false));
    w.extend(exp_inst(12, 0xF, [0, 1, 2, 3], false, true));
    w.push(S_ENDPGM);
    w
}

fn channel_pairs(w: &mut Vec<u32>, attr: u32, chan: u32, d: u32, t: u32) {
    w.extend(p1ll(d, attr, chan, 0, 0));
    w.extend(p2(d, attr, chan, 0, 1, d, false));
    w.extend(p1ll(t, attr, chan, 1, 0));
    w.extend(p2(d, attr, chan, 1, 1, t, true));
}

/// The pixel program's words for `attr<attr>` channels 0 to 3 into two
/// compressed MRT exports (`spirv/tests/half_split.rs` and
/// `spirv/tests/mesh.rs` have the same lists).
fn split_pixel_words(attr: u32) -> Vec<u32> {
    let mut w = Vec::new();
    for (chan, (d, t)) in [(3, 4), (5, 6), (7, 8), (9, 10)].into_iter().enumerate() {
        channel_pairs(&mut w, attr, chan as u32, d, t);
    }
    w.extend(exp_inst(0, 0xF, [3, 5, 0, 0], true, false));
    w.extend(exp_inst(1, 0xF, [7, 9, 0, 0], true, true));
    w.push(S_ENDPGM);
    w
}

fn bary_io(program: &Program) -> Result<Io> {
    let mut inputs = Vec::new();
    for (reg, index) in [(0u8, 0u8), (1, 1)] {
        if let Some((_, value)) = program.inputs.iter().find(|(r, _)| *r == Reg::V(reg)) {
            inputs.push((
                *value,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index,
                },
            ));
        }
    }
    Ok(Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    })
}

fn compile_split_vertex() -> Result<SpirvModule> {
    let program = build(&code(&split_vertex_words()), false, 1)?;
    let mut inputs = Vec::new();
    for c in 0..2u8 {
        let value = program
            .inputs
            .iter()
            .find(|(r, _)| *r == Reg::V(c))
            .map(|(_, v)| *v)
            .ok_or_else(|| anyhow!("missing program input v{c}"))?;
        inputs.push((value, Input::Attribute { row: 0, channel: c }));
    }
    let io = Io {
        inputs,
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
        &vertex_widths(),
    )?)
}

fn compile_split_pixel(attr: u32, widths: &ParamWidths) -> Result<SpirvModule, ShaderError> {
    let program = build(&code(&split_pixel_words(attr)), false, 1)
        .map_err(|_| ShaderError::Malformed("decode"))?;
    let io = bary_io(&program).map_err(|_| ShaderError::Malformed("io"))?;
    let root = RootBlock::layout(&[], false).map_err(|_| ShaderError::Malformed("root"))?;
    emit_fragment_root_with(&program, &io, &root, &[], widths)
}

/// The mesh program's words (`spirv/tests/mesh.rs` has the same list).
fn split_mesh_words() -> Vec<u32> {
    let [[a0, a1], [b0, b1]] = TRIANGLES;
    let [c0, c1] = SECOND;
    let mut w = vec![
        sop1(3, 124, 0), // s_mov_b32 m0, s0
        0xBF90_0009,     // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
        0xD765_0001,     // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x0001_00C1,
        vop2(37, 9, 129, 1),  // v_add_nc_u32 v9, 1, v1
        vop2(22, 9, 130, 9),  // v_lshrrev_b32 v9, 2, v9: the triangle t
        vop2(38, 10, 128, 9), // v_sub_nc_u32 v10, 0, v9: -t
        // x = 0.4 n - 0.2 t - 0.9
        vop1(6, 11, 257),     // v_cvt_f32_u32 v11, v1
        vop2(8, 11, 255, 11), // v_mul_f32 v11, 0.4, v11
        0.4f32.to_bits(),
        vop1(6, 12, 256 + 9), // v_cvt_f32_u32 v12, v9
        vop2(8, 12, 255, 12), // v_mul_f32 v12, 0.2, v12
        0.2f32.to_bits(),
        vop2(4, 11, 256 + 11, 12), // v_sub_f32 v11, v11, v12
        vop2(3, 2, 255, 11),       // v_add_f32 v2, -0.9, v11
        (-0.9f32).to_bits(),
        // y = 1.5 (n & 1) - 0.75
        vop2(27, 13, 129, 1),  // v_and_b32 v13, 1, v1
        vop1(6, 13, 256 + 13), // v_cvt_f32_u32 v13, v13
        vop2(8, 13, 255, 13),  // v_mul_f32 v13, 1.5, v13
        1.5f32.to_bits(),
        vop2(3, 3, 255, 13), // v_add_f32 v3, -0.75, v13
        (-0.75f32).to_bits(),
        vop1(1, 4, 128), // v_mov_b32 v4, 0
        vop1(1, 8, 242), // v_mov_b32 v8, 1.0
        // The triangle's two dwords: A ^ ((A ^ B) & -t).
        vop2(27, 14, 255, 10), // v_and_b32 v14, A0 ^ B0, v10
        a0 ^ b0,
        vop2(29, 14, 255, 14), // v_xor_b32 v14, A0, v14
        a0,
        vop2(27, 17, 255, 10), // v_and_b32 v17, A1 ^ B1, v10
        a1 ^ b1,
        vop2(29, 17, 255, 17), // v_xor_b32 v17, A1, v17
        a1,
        vop1(1, 18, 255), // v_mov_b32 v18, C0
        c0,
        vop1(1, 19, 255), // v_mov_b32 v19, C1
        c1,
        // The primitive word of lane n < 2: (3n, 3n + 1, 3n + 2).
        vop2(11, 15, 255, 1), // v_mul_u32_u24 v15, 0x300C03, v1
        0x0030_0C03,
        vop2(37, 15, 255, 15), // v_add_nc_u32 v15, 0x200400, v15
        0x0020_0400,
    ];
    w.extend(exp_inst(12, 0xF, [2, 3, 4, 8], false, false));
    w.extend(exp_inst(33, 0xF, [14, 17, 18, 19], false, false));
    w.push(vopc(0xD4, 130, 1)); // v_cmpx_gt_u32 2, v1: lanes 0 and 1
    w.extend(exp_inst(20, 0x1, [15, 0, 0, 0], false, true));
    w.push(S_ENDPGM);
    w
}

fn mesh_shape() -> MeshShape {
    MeshShape {
        group_size: 32,
        max_vertices: 6,
        max_primitives: 2,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    }
}

fn compile_split_mesh_words(
    words: &[u32],
    widths: &ParamWidths,
) -> Result<SpirvModule, ShaderError> {
    let program = build(&code(words), false, 1).map_err(|_| ShaderError::Malformed("decode"))?;
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(1)], false)
        .map_err(|_| ShaderError::Malformed("root"))?;
    emit_mesh_root_with(
        &program,
        &io,
        &root,
        &[(0, SgprBinding::Constant { field: 0, dword: 0 })],
        mesh_shape(),
        MeshOptions { flip_y: true },
        widths,
    )
}

fn compile_split_vertex_words(
    words: &[u32],
    widths: &ParamWidths,
) -> Result<SpirvModule, ShaderError> {
    let program = build(&code(words), false, 1).map_err(|_| ShaderError::Malformed("decode"))?;
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[], false).map_err(|_| ShaderError::Malformed("root"))?;
    emit_vertex_root_with(&program, &io, &root, &[], VertexOptions::default(), widths)
}

/// Each split refusal of #363 that needs no device, by name.
fn check_refusals() -> Result<usize> {
    fn what(r: Result<SpirvModule, ShaderError>) -> Result<&'static str> {
        match r {
            Err(ShaderError::Unsupported { what, .. }) => Ok(what),
            Err(e) => Err(anyhow!("expected a refusal, got {e}")),
            Ok(_) => Err(anyhow!("expected a refusal, got a module")),
        }
    }
    let mut n = 0;
    let mut case = |got: Result<&'static str>, want: &str| -> Result<()> {
        let got = got?;
        ensure!(got == want, "refusal `{got}`, expected `{want}`");
        n += 1;
        Ok(())
    };
    // Vertex: no split declaration, a pair that is not two half rows, and
    // the next row written as its own element.
    let four = exp_inst(32, 0xF, [4, 5, 6, 7], false, true);
    let prog = |exports: &[[u32; 2]]| {
        let mut words = Vec::new();
        for e in exports {
            words.extend(e);
        }
        words.push(S_ENDPGM);
        words
    };
    case(
        what(compile_split_vertex_words(
            &prog(&[four]),
            &ParamWidths::with_half_rows([0, 1]),
        )),
        "16-bit row dword",
    )?;
    case(
        what(compile_split_vertex_words(
            &prog(&[four]),
            &ParamWidths::with_half_rows([0]).with_split_half_rows([0]),
        )),
        "split half row",
    )?;
    case(
        what(compile_split_vertex_words(
            &prog(&[four, exp_inst(33, 0x3, [4, 5, 0, 0], false, true)]),
            &vertex_widths(),
        )),
        "split half row conflict",
    )?;
    // Pixel: channel 2 without the declaration, a pair that is not two
    // half rows, and the next row read directly.
    let mut chan2 = Vec::new();
    channel_pairs(&mut chan2, 0, 2, 3, 4);
    case(
        what(compile_split_pixel(0, &ParamWidths::with_half_rows([0, 1]))),
        "interp f16 channel",
    )?;
    let pair_words = {
        let mut w = chan2.clone();
        w.extend(exp_inst(0, 0xF, [3, 3, 3, 3], false, true));
        w.push(S_ENDPGM);
        w
    };
    let compile_pair = |widths: &ParamWidths| {
        let program =
            build(&code(&pair_words), false, 1).map_err(|_| ShaderError::Malformed("decode"))?;
        let io = bary_io(&program).map_err(|_| ShaderError::Malformed("io"))?;
        let root = RootBlock::layout(&[], false).map_err(|_| ShaderError::Malformed("root"))?;
        emit_fragment_root_with(&program, &io, &root, &[], widths)
    };
    case(
        what(compile_pair(
            &ParamWidths::with_half_rows([0]).with_split_half_rows([0]),
        )),
        "split half row",
    )?;
    let mut direct = Vec::new();
    channel_pairs(&mut direct, 1, 0, 3, 4);
    direct.extend(exp_inst(0, 0xF, [3, 3, 3, 3], false, true));
    direct.push(S_ENDPGM);
    let program = build(&code(&direct), false, 1)?;
    let io = bary_io(&program)?;
    let root = RootBlock::layout(&[], false)?;
    case(
        what(emit_fragment_root_with(
            &program,
            &io,
            &root,
            &[],
            &vertex_widths(),
        )),
        "split half row conflict",
    )?;
    // Mesh: the same three shapes in the mesh stage.
    let mesh_one = |exports: &[[u32; 2]]| {
        let mut w = vec![sop1(3, 124, 0), 0xBF90_0009, vop1(1, 2, 240)];
        for e in exports {
            w.extend(e);
        }
        w.push(S_ENDPGM);
        w
    };
    let mfour = exp_inst(33, 0xF, [2, 2, 2, 2], false, true);
    case(
        what(compile_split_mesh_words(
            &mesh_one(&[mfour]),
            &ParamWidths::with_half_rows([1, 2]),
        )),
        "16-bit row dword",
    )?;
    case(
        what(compile_split_mesh_words(
            &mesh_one(&[mfour]),
            &ParamWidths::with_half_rows([1]).with_split_half_rows([1]),
        )),
        "split half row",
    )?;
    case(
        what(compile_split_mesh_words(
            &mesh_one(&[mfour, exp_inst(34, 0x3, [2, 2, 0, 0], false, true)]),
            &mesh_widths(),
        )),
        "split half row conflict",
    )?;
    // #437 Slice A device-free refusals by name.
    let err_what = |r: Result<ParamWidths, ShaderError>| -> Result<&'static str> {
        match r {
            Err(ShaderError::Unsupported { what, .. }) => Ok(what),
            Err(e) => Err(anyhow!("expected a refusal, got {e}")),
            Ok(_) => Err(anyhow!("expected a refusal, got ParamWidths")),
        }
    };
    case(
        err_what(ParamWidths::pack_locations([(32, false, false)])),
        "param location",
    )?;
    let too_many = (0..31u8)
        .map(|r| (r, false, false))
        .chain([(31, true, true)]);
    case(
        err_what(ParamWidths::pack_locations(too_many)),
        "param location limit",
    )?;
    case(
        err_what(ParamWidths::pack_locations([(1, false, true)])),
        "split half row",
    )?;
    case(
        what(compile_split_vertex_words(
            &prog(&[
                exp_inst(32, 0x3, [4, 5, 0, 0], false, false),
                exp_inst(33, 0x3, [4, 5, 0, 0], false, true),
            ]),
            &ParamWidths::default().with_param_locations([(0, 4), (1, 4)]),
        )),
        "param location conflict",
    )?;
    case(
        what(compile_split_vertex_words(
            &prog(&[four]),
            &ParamWidths::with_half_rows([0]).with_split_half_row_targets([(0, 0)]),
        )),
        "split half row conflict",
    )?;
    case(
        what(compile_split_vertex_words(
            &prog(&[exp_inst(32, 0x3, [4, 5, 0, 0], false, false)]),
            &ParamWidths::with_half_rows([0]).with_split_half_row_targets([(0, 2)]),
        )),
        "split half row",
    )?;
    // The width contract names a split the stages disagree on.
    let link_what = |r: Result<(), ShaderError>| -> Result<&'static str> {
        match r {
            Err(ShaderError::Unsupported { what, .. }) => Ok(what),
            Err(e) => Err(anyhow!("expected a refusal, got {e}")),
            Ok(()) => Err(anyhow!("expected a refusal, got Ok")),
        }
    };
    case(
        link_what(check_param_link(
            &vertex_widths(),
            &ParamWidths::with_half_rows([0, 1]),
            &[0, 1],
        )),
        "param width mismatch",
    )?;
    check_param_link(&vertex_widths(), &vertex_widths(), &[0, 1])
        .map_err(|e| anyhow!("matched split widths refused: {e}"))?;
    // #471 Slice B mixed-row device-free refusals by name.
    case(
        err_what(ParamWidths::pack_row_masks([(0, 0x10, 0xF)])),
        "half row mask",
    )?;
    case(
        what(compile_split_vertex_words(
            &prog(&[four]),
            &ParamWidths::default().with_half_row_masks([(0, 0x10)]),
        )),
        "half row mask",
    )?;
    case(
        what(compile_split_vertex_words(
            &prog(&[exp_inst(32, 0x8, [4, 5, 6, 7], false, true)]),
            &ParamWidths::default().with_half_row_masks([(0, 0b0001)]),
        )),
        "16-bit row dword",
    )?;
    case(
        what(compile_split_vertex_words(
            &prog(&[exp_inst(32, 0xF, [4, 5, 0, 0], true, true)]),
            &ParamWidths::default().with_half_row_masks([(0, 0b0001)]),
        )),
        "16-bit export on a 32-bit row",
    )?;
    case(
        what(compile_split_mesh_words(
            &mesh_one(&[exp_inst(33, 0xF, [2, 2, 0, 0], true, true)]),
            &ParamWidths::default().with_half_row_masks([(1, 0b0001)]),
        )),
        "mesh compressed export",
    )?;
    case(
        what(compile_split_pixel(
            0,
            &ParamWidths::default()
                .with_half_row_masks([(0, 0b0011)])
                .with_split_half_row_targets([(0, 1)]),
        )),
        "interp f16 on a 32-bit row",
    )?;
    let mixed_f32_bad = {
        let mut w = vec![vintrp(0, 3, 0, 0, 0), vintrp(1, 3, 0, 0, 1)];
        w.extend(exp_inst(0, 0xF, [3, 3, 3, 3], false, true));
        w.push(S_ENDPGM);
        w
    };
    let compile_raw_pixel = |words: &[u32], widths: &ParamWidths| {
        let program =
            build(&code(words), false, 1).map_err(|_| ShaderError::Malformed("decode"))?;
        let io = bary_io(&program).map_err(|_| ShaderError::Malformed("io"))?;
        let root = RootBlock::layout(&[], false).map_err(|_| ShaderError::Malformed("root"))?;
        emit_fragment_root_with(&program, &io, &root, &[], widths)
    };
    case(
        what(compile_raw_pixel(
            &mixed_f32_bad,
            &ParamWidths::default().with_half_row_masks([(0, 0b0011)]),
        )),
        "interp f32 on a 16-bit row",
    )?;
    let mixed_mov_ok = {
        let mut w = vec![vintrp(2, 3, 0, 0, 2)];
        w.extend(exp_inst(0, 0xF, [3, 3, 3, 3], false, true));
        w.push(S_ENDPGM);
        w
    };
    compile_raw_pixel(
        &mixed_mov_ok,
        &ParamWidths::default().with_half_row_masks([(0, 0b0011)]),
    )
    .map_err(|e| anyhow!("F3 mixed mov p0 refused: {e}"))?;
    let mixed_mov_p10 = {
        let mut w = vec![vintrp(2, 3, 0, 0, 0)];
        w.extend(exp_inst(0, 0xF, [3, 3, 3, 3], false, true));
        w.push(S_ENDPGM);
        w
    };
    case(
        what(compile_raw_pixel(
            &mixed_mov_p10,
            &ParamWidths::default().with_half_row_masks([(0, 0b0011)]),
        )),
        "interp mov vertex",
    )?;
    let mixed_slot1_unsplit = {
        let mut w = vec![vintrp(2, 3, 0, 3, 2)];
        w.extend(exp_inst(0, 0xF, [3, 3, 3, 3], false, true));
        w.push(S_ENDPGM);
        w
    };
    case(
        what(compile_raw_pixel(
            &mixed_slot1_unsplit,
            &ParamWidths::default().with_half_row_masks([(0, 0b0001)]),
        )),
        "split half row",
    )?;
    case(
        link_what(check_param_link(
            &ParamWidths::default().with_half_row_masks([(0, 0b0011)]),
            &ParamWidths::default().with_half_row_masks([(0, 0b0001)]),
            &[0],
        )),
        "param width mismatch",
    )?;
    Ok(n)
}

fn one_away_partial_widths() -> Result<ParamWidths> {
    Ok(ParamWidths::pack_locations([
        (0, true, true),
        (1, false, false),
    ])?)
}

/// The one-away + partial multi-export vertex program's words (`spirv/tests/half_split.rs`'s
/// `the_one_away_partial_demo_pair_carries_halves_and_f32` has the same list; change both).
fn one_away_partial_vertex_words() -> Vec<u32> {
    let mut w = vec![vop1(0x01, 2, 128), vop1(0x01, 3, 242)];
    for (i, reg) in (4..8u32).enumerate() {
        w.extend([vop1(0x01, reg, 255), pack(i)]);
    }
    for (i, &val) in F32_NEIGHBOR.iter().enumerate() {
        w.extend([vop1(0x01, 8 + i as u32, 255), val.to_bits()]);
    }
    // S6 partial multi-export across split Loc 0 & Loc 1, plus S1 32-bit neighbor at Loc 2.
    w.extend(exp_inst(32, 0x5, [4, 0, 6, 0], false, false));
    w.extend(exp_inst(32, 0xA, [0, 5, 0, 7], false, false));
    w.extend(exp_inst(33, 0xF, [8, 9, 10, 11], false, false));
    w.extend(exp_inst(12, 0xF, [0, 1, 2, 3], false, true));
    w.push(S_ENDPGM);
    w
}

/// The one-away + partial multi-export pixel program's words (`spirv/tests/half_split.rs`'s
/// `the_one_away_partial_demo_pair_carries_halves_and_f32` has the same list; change both).
fn one_away_partial_pixel_words() -> Vec<u32> {
    let mut w = Vec::new();
    for (chan, (d, t)) in [(3, 4), (5, 6), (7, 8), (9, 10)].into_iter().enumerate() {
        channel_pairs(&mut w, 0, chan as u32, d, t);
    }
    for ch in 0..4u32 {
        w.push(vintrp(2, 11 + ch, 1, ch, 2)); // v_interp_mov_f32 attr1.ch
    }
    w.extend(exp_inst(0, 0xF, [3, 5, 0, 0], true, false));
    w.extend(exp_inst(1, 0xF, [7, 9, 0, 0], true, false));
    w.extend(exp_inst(2, 0xF, [11, 12, 13, 14], false, true));
    w.push(S_ENDPGM);
    w
}

/// #437 Slice A vertex-to-pixel proof: S1 one-away (8 f16 halves + 4 f32 values)
/// combined with S6 partial multi-export (`EN=0x5` then `EN=0xA`).
fn run_vertex_one_away_partial(gpu: &dyn HostGpu) -> Result<String> {
    const SIZE: u32 = 16;
    let widths = one_away_partial_widths()?;
    check_param_link(&widths, &widths, &[0, 1])?;
    let vs = {
        let program = build(&code(&one_away_partial_vertex_words()), false, 1)?;
        let mut inputs = Vec::new();
        for c in 0..2u8 {
            let value = program
                .inputs
                .iter()
                .find(|(r, _)| *r == Reg::V(c))
                .map(|(_, v)| *v)
                .ok_or_else(|| anyhow!("missing program input v{c}"))?;
            inputs.push((value, Input::Attribute { row: 0, channel: c }));
        }
        let io = Io {
            inputs,
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let root = RootBlock::layout(&[], false)?;
        emit_vertex_root_with(&program, &io, &root, &[], VertexOptions::default(), &widths)?
    };
    let fs = {
        let program = build(&code(&one_away_partial_pixel_words()), false, 1)?;
        let io = bary_io(&program)?;
        let root = RootBlock::layout(&[], false)?;
        emit_fragment_root_with(&program, &io, &root, &[], &widths)?
    };
    if let Ok(dir) = std::env::var("GANTRY_SPV_DIR") {
        std::fs::create_dir_all(&dir)?;
        for (name, module) in [
            ("gfxstage_split_s1_s6_vertex", &vs),
            ("gfxstage_split_s1_s6_pixel", &fs),
        ] {
            std::fs::write(
                std::path::Path::new(&dir).join(format!("{name}.spv")),
                code(&module.words),
            )?;
        }
    }
    let formats = [
        Format::R16G16B16A16Float,
        Format::R16G16B16A16Float,
        Format::R32G32B32A32Float,
    ];
    let texel_bytes = [8u32, 8u32, 16u32];
    let colour = SubresourceRange::single(TextureAspect::Color);
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[]))?;
    let elements = [VertexElement::new(0, 0, 0, VertexFormat::Float32x2)];
    let targets: Vec<RenderTargetState> =
        formats.iter().map(|&f| RenderTargetState::new(f)).collect();
    let pipeline = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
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
    })?;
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
    let mut textures = Vec::new();
    let mut views = Vec::new();
    for &format in &formats {
        let t = gpu.create_texture(&TextureDesc::texture_2d(
            SIZE,
            SIZE,
            format,
            TextureUsage {
                render_target: true,
                copy_source: true,
                ..TextureUsage::NONE
            },
        ))?;
        views.push(gpu.create_texture_view(&TextureViewDesc::level_zero(t, format))?);
        textures.push(t);
    }
    let offsets = [
        0u64,
        u64::from(SIZE * SIZE * 8),
        u64::from(SIZE * SIZE * 16),
    ];
    let total = offsets[2] + u64::from(SIZE * SIZE * 16);
    let readback = gpu.create_buffer(
        &BufferDesc::new(total, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let fence = gpu.create_fence(0)?;
    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    gpu.begin_command_list(list)?;
    let to_target: Vec<Barrier> = textures
        .iter()
        .map(|&t| {
            Barrier::texture(
                t,
                colour,
                ResourceState::Common,
                ResourceState::RenderTarget,
            )
        })
        .collect();
    gpu.barriers(list, &to_target)?;
    let attach: Vec<ColorAttachment> = views
        .iter()
        .map(|&v| ColorAttachment::clear(v, [0.0; 4]))
        .collect();
    gpu.begin_render_pass(list, &RenderPassDesc::color(&attach))?;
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
    let mut to_copy: Vec<Barrier> = textures
        .iter()
        .map(|&t| {
            Barrier::texture(
                t,
                colour,
                ResourceState::RenderTarget,
                ResourceState::CopySource,
            )
        })
        .collect();
    to_copy.push(Barrier::buffer(
        readback,
        ResourceState::Common,
        ResourceState::CopyDest,
    ));
    gpu.barriers(list, &to_copy)?;
    for (target, &t) in textures.iter().enumerate() {
        gpu.copy_texture_to_buffer(
            list,
            &BufferTextureCopy {
                buffer: readback,
                buffer_offset: offsets[target],
                row_pitch: texel_bytes[target] * SIZE,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: t,
                    subresource: colour,
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(SIZE, SIZE),
            },
        )?;
    }
    gpu.end_command_list(list)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;
    let mut bytes = vec![0u8; total as usize];
    {
        let mut win = gpu.map_buffer(readback, 0, total)?;
        win.read(0, &mut bytes)?;
        gpu.unmap_buffer(win);
    }
    for target in 0..2usize {
        for pixel in 0..(SIZE * SIZE) as usize {
            let base = offsets[target] as usize + pixel * 8;
            for c in 0..4 {
                let want = HALVES[target * 4 + c] as u16;
                let got = u16::from_le_bytes([bytes[base + 2 * c], bytes[base + 2 * c + 1]]);
                ensure!(
                    got == want,
                    "one-away partial target {target} pixel {pixel} half {c}: {got:#06x}, expected {want:#06x}"
                );
            }
        }
    }
    for pixel in 0..(SIZE * SIZE) as usize {
        let base = offsets[2] as usize + pixel * 16;
        for c in 0..4 {
            let want = F32_NEIGHBOR[c].to_bits();
            let got = u32::from_le_bytes([
                bytes[base + 4 * c],
                bytes[base + 4 * c + 1],
                bytes[base + 4 * c + 2],
                bytes[base + 4 * c + 3],
            ]);
            ensure!(
                got == want,
                "one-away partial f32 target pixel {pixel} comp {c}: {got:#010x}, expected {want:#010x}"
            );
        }
    }
    gpu.wait_idle()?;
    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_buffer(readback);
    for (&v, &t) in views.iter().zip(&textures) {
        gpu.destroy_texture_view(v);
        gpu.destroy_texture(t);
    }
    gpu.destroy_buffer(vbuf);
    gpu.destroy_graphics_pipeline(pipeline);
    gpu.destroy_root_signature(sig);
    Ok(format!(
        "one-away + partial multi-export (vertex EN=0x5+0xA, Loc 0..2): 8 halves + 4 f32 exact at {} pixels",
        SIZE * SIZE
    ))
}

/// The vertex-to-pixel draw: one full-screen-whatever triangle, eight
/// halves through rows 0 and 1, every pixel exact.
pub(super) fn run_vertex(gpu: &dyn HostGpu) -> Result<String> {
    let refusals = check_refusals()?;
    let vs = compile_split_vertex()?;
    const SIZE: u32 = 16;
    const TEXEL: u32 = 8;
    let fs = compile_split_pixel(0, &vertex_widths())?;
    let format = Format::R16G16B16A16Float;
    let colour = SubresourceRange::single(TextureAspect::Color);
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[]))?;
    let elements = [VertexElement::new(0, 0, 0, VertexFormat::Float32x2)];
    let targets = [RenderTargetState::new(format); 2];
    let pipeline = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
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
    })?;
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
    let mut textures = Vec::new();
    let mut views = Vec::new();
    for _ in 0..2 {
        let t = gpu.create_texture(&TextureDesc::texture_2d(
            SIZE,
            SIZE,
            format,
            TextureUsage {
                render_target: true,
                copy_source: true,
                ..TextureUsage::NONE
            },
        ))?;
        views.push(gpu.create_texture_view(&TextureViewDesc::level_zero(t, format))?);
        textures.push(t);
    }
    let target_bytes = u64::from(SIZE * SIZE * TEXEL);
    let readback = gpu.create_buffer(
        &BufferDesc::new(target_bytes * 2, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let fence = gpu.create_fence(0)?;
    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    gpu.begin_command_list(list)?;
    let to_target: Vec<Barrier> = textures
        .iter()
        .map(|&t| {
            Barrier::texture(
                t,
                colour,
                ResourceState::Common,
                ResourceState::RenderTarget,
            )
        })
        .collect();
    gpu.barriers(list, &to_target)?;
    let attach: Vec<ColorAttachment> = views
        .iter()
        .map(|&v| ColorAttachment::clear(v, [0.0; 4]))
        .collect();
    gpu.begin_render_pass(list, &RenderPassDesc::color(&attach))?;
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
    let mut to_copy: Vec<Barrier> = textures
        .iter()
        .map(|&t| {
            Barrier::texture(
                t,
                colour,
                ResourceState::RenderTarget,
                ResourceState::CopySource,
            )
        })
        .collect();
    to_copy.push(Barrier::buffer(
        readback,
        ResourceState::Common,
        ResourceState::CopyDest,
    ));
    gpu.barriers(list, &to_copy)?;
    for (target, &t) in textures.iter().enumerate() {
        gpu.copy_texture_to_buffer(
            list,
            &BufferTextureCopy {
                buffer: readback,
                buffer_offset: target as u64 * target_bytes,
                row_pitch: TEXEL * SIZE,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: t,
                    subresource: colour,
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(SIZE, SIZE),
            },
        )?;
    }
    gpu.end_command_list(list)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;
    let mut bytes = vec![0u8; (target_bytes * 2) as usize];
    {
        let mut win = gpu.map_buffer(readback, 0, bytes.len() as u64)?;
        win.read(0, &mut bytes)?;
        gpu.unmap_buffer(win);
    }
    let mut checked = 0usize;
    for target in 0..2usize {
        for pixel in 0..(SIZE * SIZE) as usize {
            let base = target * target_bytes as usize + pixel * TEXEL as usize;
            for c in 0..4 {
                let want = HALVES[target * 4 + c] as u16;
                let got = u16::from_le_bytes([bytes[base + 2 * c], bytes[base + 2 * c + 1]]);
                ensure!(
                    got == want,
                    "target {target} pixel {pixel} half {c}: {got:#06x}, expected {want:#06x}"
                );
                checked += 1;
            }
        }
    }
    gpu.wait_idle()?;
    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_buffer(readback);
    for (&v, &t) in views.iter().zip(&textures) {
        gpu.destroy_texture_view(v);
        gpu.destroy_texture(t);
    }
    gpu.destroy_buffer(vbuf);
    gpu.destroy_graphics_pipeline(pipeline);
    gpu.destroy_root_signature(sig);
    if let Ok(dir) = std::env::var("GANTRY_SPV_DIR") {
        std::fs::create_dir_all(&dir)?;
        for (name, module) in [
            ("gfxstage_split_vertex", &vs),
            ("gfxstage_split_pixel", &fs),
        ] {
            std::fs::write(
                std::path::Path::new(&dir).join(format!("{name}.spv")),
                code(&module.words),
            )?;
        }
    }
    let extra = run_vertex_one_away_partial(gpu)?;
    let mixed = run_vertex_mixed(gpu)?;
    Ok(format!(
        "split half row (vertex): 8 halves through rows 0 and 1 exact at {} pixels ({} halves), {refusals} refusals by name | {extra} | {mixed}",
        SIZE * SIZE,
        checked
    ))
}

/// Console-space vertex `n` of the two triangles (the program's `x`, `y`),
/// as in `meshhalf.rs`.
fn vertex(n: u32) -> (f64, f64) {
    let t = (n + 1) >> 2;
    let x = f64::from(0.4f32 * n as f32 - 0.2f32 * t as f32 - 0.9f32);
    (x, if n % 2 == 1 { 0.75 } else { -0.75 })
}

/// Which triangle covers pixel `(px, py)`, as in `meshhalf.rs`.
fn coverage(px: u32, py: u32, width: u32, height: u32) -> Option<Option<u32>> {
    let x = (f64::from(px) + 0.5) / f64::from(width) * 2.0 - 1.0;
    let y = 1.0 - (f64::from(py) + 0.5) / f64::from(height) * 2.0;
    let mut hit = None;
    for t in 0..2u32 {
        let [a, b, c] = [vertex(3 * t), vertex(3 * t + 1), vertex(3 * t + 2)];
        let edge = |p: (f64, f64), q: (f64, f64)| {
            let (dx, dy) = (q.0 - p.0, q.1 - p.1);
            ((x - p.0) * dy - (y - p.1) * dx) / dx.hypot(dy)
        };
        let d = [edge(a, b), edge(b, c), edge(c, a)];
        if d.iter().any(|v| v.abs() < 1e-3) {
            return None;
        }
        if d.iter().all(|&v| v > 0.0) || d.iter().all(|&v| v < 0.0) {
            hit = Some(t);
        }
    }
    Some(hit)
}

fn halves_of(dwords: [u32; 2]) -> [u16; 4] {
    [
        dwords[0] as u16,
        (dwords[0] >> 16) as u16,
        dwords[1] as u16,
        (dwords[1] >> 16) as u16,
    ]
}

/// The mesh-to-pixel draws: three root constants, both targets compared
/// bit for bit outside the edge band.
pub(super) fn run_mesh(gpu: &dyn HostGpu) -> Result<String> {
    const WIDTH: u32 = 32;
    const HEIGHT: u32 = 16;
    let mesh = compile_split_mesh_words(&split_mesh_words(), &mesh_widths())?;
    let pixel = compile_split_pixel(1, &mesh_widths())?;
    if let Ok(dir) = std::env::var("GANTRY_SPV_DIR") {
        std::fs::create_dir_all(&dir)?;
        for (name, module) in [
            ("gfxstage_split_mesh", &mesh),
            ("gfxstage_split_mesh_pixel", &pixel),
        ] {
            std::fs::write(
                std::path::Path::new(&dir).join(format!("{name}.spv")),
                code(&module.words),
            )?;
        }
    }
    let format = Format::R16G16B16A16Float;
    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 1,
    }];
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&params))?;
    let targets = [RenderTargetState::new(format); 2];
    let pipeline = gpu.create_mesh_pipeline(&MeshPipelineDesc {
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
    })?;
    let colour = SubresourceRange::single(TextureAspect::Color);
    let texel = 8u32;
    let target_bytes = texel * WIDTH * HEIGHT;
    let total = target_bytes as u64 * 2;
    let mut compared = 0usize;
    let mut summary = Vec::new();
    for (name, m0, drawn) in [
        ("V6 P2", 6 | 2 << 12, [true, true]),
        ("V3 P1", 3 | 1 << 12, [true, false]),
        ("V0 P2", 2 << 12, [false, false]),
    ] {
        let mut textures = Vec::new();
        let mut views = Vec::new();
        for _ in 0..2 {
            let t = gpu.create_texture(&TextureDesc::texture_2d(
                WIDTH,
                HEIGHT,
                format,
                TextureUsage {
                    render_target: true,
                    copy_source: true,
                    ..TextureUsage::NONE
                },
            ))?;
            views.push(gpu.create_texture_view(&TextureViewDesc::level_zero(t, format))?);
            textures.push(t);
        }
        let readback = gpu.create_buffer(
            &BufferDesc::new(total, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
        )?;
        let list = gpu.create_command_list(CommandListKind::Graphics)?;
        gpu.begin_command_list(list)?;
        let to_target: Vec<Barrier> = textures
            .iter()
            .map(|&t| {
                Barrier::texture(
                    t,
                    colour,
                    ResourceState::Common,
                    ResourceState::RenderTarget,
                )
            })
            .collect();
        gpu.barriers(list, &to_target)?;
        let attach: Vec<ColorAttachment> = views
            .iter()
            .map(|&v| ColorAttachment::clear(v, [0.0; 4]))
            .collect();
        gpu.begin_render_pass(list, &RenderPassDesc::color(&attach))?;
        gpu.set_viewports(
            list,
            &[Viewport::new(0.0, 0.0, WIDTH as f32, HEIGHT as f32)],
        )?;
        gpu.set_scissors(list, &[ScissorRect::new(0, 0, WIDTH, HEIGHT)])?;
        gpu.bind_graphics_pipeline(list, pipeline)?;
        gpu.set_root_constants(list, RootConstants::new(0, &[m0]))?;
        gpu.draw_mesh_tasks(list, DispatchArgs::new(1, 1, 1))?;
        gpu.end_render_pass(list)?;
        let mut to_copy: Vec<Barrier> = textures
            .iter()
            .map(|&t| {
                Barrier::texture(
                    t,
                    colour,
                    ResourceState::RenderTarget,
                    ResourceState::CopySource,
                )
            })
            .collect();
        to_copy.push(Barrier::buffer(
            readback,
            ResourceState::Common,
            ResourceState::CopyDest,
        ));
        gpu.barriers(list, &to_copy)?;
        for (target, &t) in textures.iter().enumerate() {
            gpu.copy_texture_to_buffer(
                list,
                &BufferTextureCopy {
                    buffer: readback,
                    buffer_offset: target as u64 * target_bytes as u64,
                    row_pitch: texel * WIDTH,
                    slice_pitch: 0,
                    texture: TextureSubresource {
                        texture: t,
                        subresource: colour,
                        offset: Offset3::new(0, 0, 0),
                    },
                    extent: Extent3::texture_2d(WIDTH, HEIGHT),
                },
            )?;
        }
        gpu.end_command_list(list)?;
        let fence = gpu.create_fence(0)?;
        gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
        gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;
        let mut pixels = vec![0u8; total as usize];
        {
            let mut win = gpu.map_buffer(readback, 0, total)?;
            win.read(0, &mut pixels)?;
            gpu.unmap_buffer(win);
        }
        gpu.wait_idle()?;
        gpu.destroy_fence(fence);
        gpu.destroy_command_list(list);
        gpu.destroy_buffer(readback);
        for (&v, &t) in views.iter().zip(&textures) {
            gpu.destroy_texture_view(v);
            gpu.destroy_texture(t);
        }
        let mut drawn_pixels = 0usize;
        for py in 0..HEIGHT {
            for px in 0..WIDTH {
                let Some(hit) = coverage(px, py, WIDTH, HEIGHT) else {
                    continue;
                };
                let hit = hit.filter(|&t| drawn[t as usize]);
                let wants = [
                    match hit {
                        Some(t) => halves_of(TRIANGLES[t as usize]),
                        None => [0; 4],
                    },
                    match hit {
                        Some(_) => halves_of(SECOND),
                        None => [0; 4],
                    },
                ];
                for (target, want) in wants.iter().enumerate() {
                    let base = target * target_bytes as usize
                        + (py * WIDTH + px) as usize * texel as usize;
                    for c in 0..4 {
                        let got =
                            u16::from_le_bytes([pixels[base + 2 * c], pixels[base + 2 * c + 1]]);
                        ensure!(
                            got == want[c],
                            "{name}: target {target} pixel ({px},{py}) half {c}: {got:#06x}, expected {:#06x}",
                            want[c]
                        );
                    }
                }
                compared += 1;
                if hit.is_some() {
                    drawn_pixels += 1;
                }
            }
        }
        ensure!(
            drawn_pixels > 0 || drawn == [false, false],
            "{name}: no covered pixel was compared"
        );
        summary.push(format!("{name} {drawn_pixels}"));
    }
    gpu.wait_idle()?;
    gpu.destroy_graphics_pipeline(pipeline);
    gpu.destroy_root_signature(sig);
    let consecutive = run_mesh_consecutive_splits(gpu)?;
    let mixed = run_mesh_mixed(gpu)?;
    Ok(format!(
        "split half row (mesh): 8 halves through rows 1 and 2 exact, 3 draws, {compared} pixels equal bit for bit (covered pixels per draw: {}) | {consecutive} | {mixed}",
        summary.join(", ")
    ))
}

/// The consecutive-split mesh program's words (`spirv/tests/mesh.rs`'s
/// `the_consecutive_split_demo_pair_carries_sixteen_halves` has the same list; change both).
fn consecutive_split_mesh_words() -> Vec<u32> {
    let mut w = split_mesh_words();
    // Replace the trailing `v_cmpx` + `exp prim` + `s_endpgm` so we emit both
    // param0 (Loc 0, 1) and param1 (Loc 2, 3) before `exp prim`.
    let tail_start = w.len() - 4;
    let tail = w.split_off(tail_start);
    w.extend(exp_inst(32, 0xF, [14, 17, 18, 19], false, false));
    // Note: split_mesh_words already exported param1 (target 33) above; add param0 (target 32)
    // right before the tail so both param0 and param1 are consecutive split rows.
    w.extend(tail);
    w
}

/// The consecutive-split pixel program's words (`spirv/tests/mesh.rs`'s
/// `the_consecutive_split_demo_pair_carries_sixteen_halves` has the same list; change both).
fn consecutive_split_pixel_words() -> Vec<u32> {
    let mut w = Vec::new();
    for (row, regs) in [
        (0u32, [(3, 4), (5, 6), (7, 8), (9, 10)]),
        (1u32, [(11, 12), (13, 14), (15, 16), (17, 18)]),
    ] {
        for (chan, (d, t)) in regs.into_iter().enumerate() {
            channel_pairs(&mut w, row, chan as u32, d, t);
        }
    }
    w.extend(exp_inst(0, 0xF, [3, 5, 0, 0], true, false));
    w.extend(exp_inst(1, 0xF, [7, 9, 0, 0], true, false));
    w.extend(exp_inst(2, 0xF, [11, 13, 0, 0], true, false));
    w.extend(exp_inst(3, 0xF, [15, 17, 0, 0], true, true));
    w.push(S_ENDPGM);
    w
}

/// #437 Slice A mesh-to-pixel proof: S2 consecutive split rows (`param0` -> Loc 0,1;
/// `param1` -> Loc 2,3; 16 halves total) across 3 draws (`V6 P2`, `V3 P1`, `V0 P2`).
fn run_mesh_consecutive_splits(gpu: &dyn HostGpu) -> Result<String> {
    const WIDTH: u32 = 32;
    const HEIGHT: u32 = 16;
    let widths = ParamWidths::pack_locations([(0, true, true), (1, true, true)])?;
    check_param_link(&widths, &widths, &[0, 1])?;
    let mesh = compile_split_mesh_words(&consecutive_split_mesh_words(), &widths)?;
    let pixel = {
        let program = build(&code(&consecutive_split_pixel_words()), false, 1)?;
        let io = bary_io(&program)?;
        let root = RootBlock::layout(&[], false)?;
        emit_fragment_root_with(&program, &io, &root, &[], &widths)?
    };
    if let Ok(dir) = std::env::var("GANTRY_SPV_DIR") {
        std::fs::create_dir_all(&dir)?;
        for (name, module) in [
            ("gfxstage_split_s2_mesh", &mesh),
            ("gfxstage_split_s2_mesh_pixel", &pixel),
        ] {
            std::fs::write(
                std::path::Path::new(&dir).join(format!("{name}.spv")),
                code(&module.words),
            )?;
        }
    }
    let format = Format::R16G16B16A16Float;
    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 1,
    }];
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&params))?;
    let targets = [RenderTargetState::new(format); 4];
    let pipeline = gpu.create_mesh_pipeline(&MeshPipelineDesc {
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
    })?;
    let colour = SubresourceRange::single(TextureAspect::Color);
    let texel = 8u32;
    let target_bytes = texel * WIDTH * HEIGHT;
    let total = target_bytes as u64 * 4;
    let mut compared = 0usize;
    let mut summary = Vec::new();
    for (name, m0, drawn) in [
        ("V6 P2", 6 | 2 << 12, [true, true]),
        ("V3 P1", 3 | 1 << 12, [true, false]),
        ("V0 P2", 2 << 12, [false, false]),
    ] {
        let mut textures = Vec::new();
        let mut views = Vec::new();
        for _ in 0..4 {
            let t = gpu.create_texture(&TextureDesc::texture_2d(
                WIDTH,
                HEIGHT,
                format,
                TextureUsage {
                    render_target: true,
                    copy_source: true,
                    ..TextureUsage::NONE
                },
            ))?;
            views.push(gpu.create_texture_view(&TextureViewDesc::level_zero(t, format))?);
            textures.push(t);
        }
        let readback = gpu.create_buffer(
            &BufferDesc::new(total, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
        )?;
        let list = gpu.create_command_list(CommandListKind::Graphics)?;
        gpu.begin_command_list(list)?;
        let to_target: Vec<Barrier> = textures
            .iter()
            .map(|&t| {
                Barrier::texture(
                    t,
                    colour,
                    ResourceState::Common,
                    ResourceState::RenderTarget,
                )
            })
            .collect();
        gpu.barriers(list, &to_target)?;
        let attach: Vec<ColorAttachment> = views
            .iter()
            .map(|&v| ColorAttachment::clear(v, [0.0; 4]))
            .collect();
        gpu.begin_render_pass(list, &RenderPassDesc::color(&attach))?;
        gpu.set_viewports(
            list,
            &[Viewport::new(0.0, 0.0, WIDTH as f32, HEIGHT as f32)],
        )?;
        gpu.set_scissors(list, &[ScissorRect::new(0, 0, WIDTH, HEIGHT)])?;
        gpu.bind_graphics_pipeline(list, pipeline)?;
        gpu.set_root_constants(list, RootConstants::new(0, &[m0]))?;
        gpu.draw_mesh_tasks(list, DispatchArgs::new(1, 1, 1))?;
        gpu.end_render_pass(list)?;
        let mut to_copy: Vec<Barrier> = textures
            .iter()
            .map(|&t| {
                Barrier::texture(
                    t,
                    colour,
                    ResourceState::RenderTarget,
                    ResourceState::CopySource,
                )
            })
            .collect();
        to_copy.push(Barrier::buffer(
            readback,
            ResourceState::Common,
            ResourceState::CopyDest,
        ));
        gpu.barriers(list, &to_copy)?;
        for (target, &t) in textures.iter().enumerate() {
            gpu.copy_texture_to_buffer(
                list,
                &BufferTextureCopy {
                    buffer: readback,
                    buffer_offset: target as u64 * target_bytes as u64,
                    row_pitch: texel * WIDTH,
                    slice_pitch: 0,
                    texture: TextureSubresource {
                        texture: t,
                        subresource: colour,
                        offset: Offset3::new(0, 0, 0),
                    },
                    extent: Extent3::texture_2d(WIDTH, HEIGHT),
                },
            )?;
        }
        gpu.end_command_list(list)?;
        let fence = gpu.create_fence(0)?;
        gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
        gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;
        let mut pixels = vec![0u8; total as usize];
        {
            let mut win = gpu.map_buffer(readback, 0, total)?;
            win.read(0, &mut pixels)?;
            gpu.unmap_buffer(win);
        }
        gpu.wait_idle()?;
        gpu.destroy_fence(fence);
        gpu.destroy_command_list(list);
        gpu.destroy_buffer(readback);
        for (&v, &t) in views.iter().zip(&textures) {
            gpu.destroy_texture_view(v);
            gpu.destroy_texture(t);
        }
        let mut drawn_pixels = 0usize;
        for py in 0..HEIGHT {
            for px in 0..WIDTH {
                let Some(hit) = coverage(px, py, WIDTH, HEIGHT) else {
                    continue;
                };
                let hit = hit.filter(|&t| drawn[t as usize]);
                let wants = [
                    match hit {
                        Some(t) => halves_of(TRIANGLES[t as usize]),
                        None => [0; 4],
                    },
                    match hit {
                        Some(_) => halves_of(SECOND),
                        None => [0; 4],
                    },
                    match hit {
                        Some(t) => halves_of(TRIANGLES[t as usize]),
                        None => [0; 4],
                    },
                    match hit {
                        Some(_) => halves_of(SECOND),
                        None => [0; 4],
                    },
                ];
                for (target, want) in wants.iter().enumerate() {
                    let base = target * target_bytes as usize
                        + (py * WIDTH + px) as usize * texel as usize;
                    for c in 0..4 {
                        let got =
                            u16::from_le_bytes([pixels[base + 2 * c], pixels[base + 2 * c + 1]]);
                        ensure!(
                            got == want[c],
                            "consecutive {name}: target {target} pixel ({px},{py}) half {c}: {got:#06x}, expected {:#06x}",
                            want[c]
                        );
                    }
                }
                compared += 1;
                if hit.is_some() {
                    drawn_pixels += 1;
                }
            }
        }
        ensure!(
            drawn_pixels > 0 || drawn == [false, false],
            "{name}: no covered pixel was compared"
        );
        summary.push(format!("{name} {drawn_pixels}"));
    }
    gpu.wait_idle()?;
    gpu.destroy_graphics_pipeline(pipeline);
    gpu.destroy_root_signature(sig);
    Ok(format!(
        "consecutive split rows (mesh Loc 0..3): 16 halves exact, 3 draws, {compared} pixels equal ({})",
        summary.join(", ")
    ))
}

const MIXED_ROW0_HALVES: [u32; 4] = [0x3C00, 0xC000, 0xFBFF, 0x03FF];
const MIXED_ROW0_F32: [f32; 2] = [0.25, -1.5];
const MIXED_ROW1_HALVES: [u32; 2] = [0x0001, 0x7BFF];
const MIXED_ROW1_F32: [f32; 2] = [3.5, 42.0];
const MIXED_MESH_ROW0: [[u32; 2]; 2] = [[0xC000_3C00, 0x03FF_FBFF], [0x3555_4000, 0x7BFF_0001]];

fn mixed_widths() -> Result<ParamWidths> {
    Ok(ParamWidths::pack_row_masks([
        (0, 0b0011, 0xF),
        (1, 0b0001, 0x7),
    ])?)
}

/// The mixed-width vertex program's words (`spirv/tests/half_mixed.rs` has
/// the same list; change both).
fn mixed_vertex_words() -> Vec<u32> {
    let mut w = vec![
        vop1(0x01, 2, 128),
        vop1(0x01, 3, 242),
        vop1(0x01, 4, 255),
        MIXED_ROW0_HALVES[0] | (MIXED_ROW0_HALVES[1] << 16),
        vop1(0x01, 5, 255),
        MIXED_ROW0_HALVES[2] | (MIXED_ROW0_HALVES[3] << 16),
        vop1(0x01, 6, 255),
        MIXED_ROW0_F32[0].to_bits(),
        vop1(0x01, 7, 255),
        MIXED_ROW0_F32[1].to_bits(),
        vop1(0x01, 8, 255),
        MIXED_ROW1_HALVES[0] | (MIXED_ROW1_HALVES[1] << 16),
        vop1(0x01, 9, 255),
        MIXED_ROW1_F32[0].to_bits(),
        vop1(0x01, 10, 255),
        MIXED_ROW1_F32[1].to_bits(),
    ];
    w.extend(exp_inst(32, 0xF, [4, 5, 6, 7], false, false));
    w.extend(exp_inst(33, 0x7, [8, 9, 10, 0], false, false));
    w.extend(exp_inst(12, 0xF, [0, 1, 2, 3], false, true));
    w.push(S_ENDPGM);
    w
}

/// The mixed-width pixel program's words (`spirv/tests/half_mixed.rs` has the
/// same list; change both). Shared by both Vertex and Mesh mixed-row demos.
fn mixed_pixel_words() -> Vec<u32> {
    let mut w = Vec::new();
    channel_pairs(&mut w, 0, 0, 3, 4);
    channel_pairs(&mut w, 0, 1, 5, 6);
    w.push(vintrp(2, 7, 0, 2, 2)); // v_interp_mov_f32 v7, p0, attr0.z
    w.push(vintrp(2, 8, 0, 3, 2)); // v_interp_mov_f32 v8, p0, attr0.w
    channel_pairs(&mut w, 1, 0, 9, 10);
    w.push(vintrp(0, 11, 1, 1, 0)); // v_interp_p1_f32 v11, v0, attr1.y
    w.push(vintrp(1, 11, 1, 1, 1)); // v_interp_p2_f32 v11, v1, attr1.y
    w.push(vintrp(0, 12, 1, 2, 0)); // v_interp_p1_f32 v12, v0, attr1.z
    w.push(vintrp(1, 12, 1, 2, 1)); // v_interp_p2_f32 v12, v1, attr1.z
    w.extend(exp_inst(0, 0xF, [3, 5, 0, 0], true, false));
    w.extend(exp_inst(1, 0xF, [7, 8, 11, 12], false, false));
    w.extend(exp_inst(2, 0x3, [9, 9, 0, 0], true, true));
    w.push(S_ENDPGM);
    w
}

/// The mixed-width mesh program's words (`spirv/tests/half_mixed.rs` has the
/// same list; change both).
fn mixed_mesh_words() -> Vec<u32> {
    let [[a0, a1], [b0, b1]] = MIXED_MESH_ROW0;
    let mut w = vec![
        sop1(3, 124, 0), // s_mov_b32 m0, s0
        0xBF90_0009,     // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
        0xD765_0001,     // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x0001_00C1,
        vop2(37, 9, 129, 1),  // v_add_nc_u32 v9, 1, v1
        vop2(22, 9, 130, 9),  // v_lshrrev_b32 v9, 2, v9: triangle t
        vop2(38, 10, 128, 9), // v_sub_nc_u32 v10, 0, v9: -t
        vop1(6, 11, 257),
        vop2(8, 11, 255, 11),
        0.4f32.to_bits(),
        vop1(6, 12, 256 + 9),
        vop2(8, 12, 255, 12),
        0.2f32.to_bits(),
        vop2(4, 11, 256 + 11, 12),
        vop2(3, 2, 255, 11),
        (-0.9f32).to_bits(),
        vop2(27, 13, 129, 1),
        vop1(6, 13, 256 + 13),
        vop2(8, 13, 255, 13),
        1.5f32.to_bits(),
        vop2(3, 3, 255, 13),
        (-0.75f32).to_bits(),
        vop1(1, 4, 128),
        vop1(1, 8, 242),
        vop2(27, 14, 255, 10),
        a0 ^ b0,
        vop2(29, 14, 255, 14),
        a0,
        vop2(27, 17, 255, 10),
        a1 ^ b1,
        vop2(29, 17, 255, 17),
        a1,
        vop1(1, 18, 255),
        MIXED_ROW0_F32[0].to_bits(),
        vop1(1, 19, 255),
        MIXED_ROW0_F32[1].to_bits(),
        vop1(1, 20, 255),
        MIXED_ROW1_HALVES[0] | (MIXED_ROW1_HALVES[1] << 16),
        vop1(1, 21, 255),
        MIXED_ROW1_F32[0].to_bits(),
        vop1(1, 22, 255),
        MIXED_ROW1_F32[1].to_bits(),
        vop2(11, 15, 255, 1),
        0x0030_0C03,
        vop2(37, 15, 255, 15),
        0x0020_0400,
    ];
    w.extend(exp_inst(12, 0xF, [2, 3, 4, 8], false, false));
    w.extend(exp_inst(32, 0xF, [14, 17, 18, 19], false, false));
    w.extend(exp_inst(33, 0x7, [20, 21, 22, 0], false, false));
    w.push(vopc(0xD4, 130, 1));
    w.extend(exp_inst(20, 0x1, [15, 0, 0, 0], false, true));
    w.push(S_ENDPGM);
    w
}

/// #471 Slice B vertex-to-pixel proof: mixed `half_mask = 0b0011` (`Loc 0`
/// interpolated 4x f16 + `Loc 1` flat 2x f32) alongside 1-Location mixed
/// `half_mask = 0b0001` (`EN = 0x7`, `Loc 2`: 2x f16 + 2x f32).
fn run_vertex_mixed(gpu: &dyn HostGpu) -> Result<String> {
    const SIZE: u32 = 16;
    let widths = mixed_widths()?;
    check_param_link(&widths, &widths, &[0, 1])?;
    let vs = {
        let program = build(&code(&mixed_vertex_words()), false, 1)?;
        let mut inputs = Vec::new();
        for c in 0..2u8 {
            let value = program
                .inputs
                .iter()
                .find(|(r, _)| *r == Reg::V(c))
                .map(|(_, v)| *v)
                .ok_or_else(|| anyhow!("missing program input v{c}"))?;
            inputs.push((value, Input::Attribute { row: 0, channel: c }));
        }
        let io = Io {
            inputs,
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let root = RootBlock::layout(&[], false)?;
        emit_vertex_root_with(&program, &io, &root, &[], VertexOptions::default(), &widths)?
    };
    let fs = {
        let program = build(&code(&mixed_pixel_words()), false, 1)?;
        let io = bary_io(&program)?;
        let root = RootBlock::layout(&[], false)?;
        emit_fragment_root_with(&program, &io, &root, &[], &widths)?
    };
    if let Ok(dir) = std::env::var("GANTRY_SPV_DIR") {
        std::fs::create_dir_all(&dir)?;
        for (name, module) in [
            ("gfxstage_mixed_vertex", &vs),
            ("gfxstage_mixed_pixel", &fs),
        ] {
            std::fs::write(
                std::path::Path::new(&dir).join(format!("{name}.spv")),
                code(&module.words),
            )?;
        }
    }
    let formats = [
        Format::R16G16B16A16Float,
        Format::R32G32B32A32Float,
        Format::R16G16B16A16Float,
    ];
    let texel_bytes = [8u32, 16u32, 8u32];
    let colour = SubresourceRange::single(TextureAspect::Color);
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[]))?;
    let elements = [VertexElement::new(0, 0, 0, VertexFormat::Float32x2)];
    let targets: Vec<RenderTargetState> =
        formats.iter().map(|&f| RenderTargetState::new(f)).collect();
    let pipeline = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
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
    })?;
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
    let mut textures = Vec::new();
    let mut views = Vec::new();
    for &format in &formats {
        let t = gpu.create_texture(&TextureDesc::texture_2d(
            SIZE,
            SIZE,
            format,
            TextureUsage {
                render_target: true,
                copy_source: true,
                ..TextureUsage::NONE
            },
        ))?;
        views.push(gpu.create_texture_view(&TextureViewDesc::level_zero(t, format))?);
        textures.push(t);
    }
    let offsets = [
        0u64,
        u64::from(SIZE * SIZE * 8),
        u64::from(SIZE * SIZE * 24),
    ];
    let total = offsets[2] + u64::from(SIZE * SIZE * 8);
    let readback = gpu.create_buffer(
        &BufferDesc::new(total, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let fence = gpu.create_fence(0)?;
    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    gpu.begin_command_list(list)?;
    let to_target: Vec<Barrier> = textures
        .iter()
        .map(|&t| {
            Barrier::texture(
                t,
                colour,
                ResourceState::Common,
                ResourceState::RenderTarget,
            )
        })
        .collect();
    gpu.barriers(list, &to_target)?;
    let attach: Vec<ColorAttachment> = views
        .iter()
        .map(|&v| ColorAttachment::clear(v, [0.0; 4]))
        .collect();
    gpu.begin_render_pass(list, &RenderPassDesc::color(&attach))?;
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
    let mut to_copy: Vec<Barrier> = textures
        .iter()
        .map(|&t| {
            Barrier::texture(
                t,
                colour,
                ResourceState::RenderTarget,
                ResourceState::CopySource,
            )
        })
        .collect();
    to_copy.push(Barrier::buffer(
        readback,
        ResourceState::Common,
        ResourceState::CopyDest,
    ));
    gpu.barriers(list, &to_copy)?;
    for (target, &t) in textures.iter().enumerate() {
        gpu.copy_texture_to_buffer(
            list,
            &BufferTextureCopy {
                buffer: readback,
                buffer_offset: offsets[target],
                row_pitch: texel_bytes[target] * SIZE,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: t,
                    subresource: colour,
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(SIZE, SIZE),
            },
        )?;
    }
    gpu.end_command_list(list)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;
    let mut bytes = vec![0u8; total as usize];
    {
        let mut win = gpu.map_buffer(readback, 0, total)?;
        win.read(0, &mut bytes)?;
        gpu.unmap_buffer(win);
    }
    let want_f32 = [
        MIXED_ROW0_F32[0].to_bits(),
        MIXED_ROW0_F32[1].to_bits(),
        MIXED_ROW1_F32[0].to_bits(),
        MIXED_ROW1_F32[1].to_bits(),
    ];
    let want_h1 = [
        MIXED_ROW1_HALVES[0] as u16,
        MIXED_ROW1_HALVES[1] as u16,
        0,
        0,
    ];
    for pixel in 0..(SIZE * SIZE) as usize {
        let base0 = offsets[0] as usize + pixel * 8;
        let base1 = offsets[1] as usize + pixel * 16;
        let base2 = offsets[2] as usize + pixel * 8;
        for c in 0..4 {
            let got0 = u16::from_le_bytes([bytes[base0 + 2 * c], bytes[base0 + 2 * c + 1]]);
            ensure!(
                got0 == MIXED_ROW0_HALVES[c] as u16,
                "mixed vertex target 0 pixel {pixel} half {c}: {got0:#06x}, expected {:#06x}",
                MIXED_ROW0_HALVES[c]
            );
            let got1 = u32::from_le_bytes([
                bytes[base1 + 4 * c],
                bytes[base1 + 4 * c + 1],
                bytes[base1 + 4 * c + 2],
                bytes[base1 + 4 * c + 3],
            ]);
            ensure!(
                got1 == want_f32[c],
                "mixed vertex target 1 pixel {pixel} f32 {c}: {got1:#010x}, expected {:#010x}",
                want_f32[c]
            );
            let got2 = u16::from_le_bytes([bytes[base2 + 2 * c], bytes[base2 + 2 * c + 1]]);
            ensure!(
                got2 == want_h1[c],
                "mixed vertex target 2 pixel {pixel} half {c}: {got2:#06x}, expected {:#06x}",
                want_h1[c]
            );
        }
    }
    gpu.wait_idle()?;
    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_buffer(readback);
    for (&v, &t) in views.iter().zip(&textures) {
        gpu.destroy_texture_view(v);
        gpu.destroy_texture(t);
    }
    gpu.destroy_buffer(vbuf);
    gpu.destroy_graphics_pipeline(pipeline);
    gpu.destroy_root_signature(sig);
    Ok(format!(
        "mixed-width rows (vertex 0b0011+0b0001, Loc 0..2): 6 f16 + 4 f32 exact at {} pixels",
        SIZE * SIZE
    ))
}

/// #471 Slice B mesh-to-pixel proof: mixed `half_mask = 0b0011` + 1-Location
/// `half_mask = 0b0001` across 3 draws (`V6 P2`, `V3 P1`, `V0 P2`).
fn run_mesh_mixed(gpu: &dyn HostGpu) -> Result<String> {
    const WIDTH: u32 = 32;
    const HEIGHT: u32 = 16;
    let widths = mixed_widths()?;
    check_param_link(&widths, &widths, &[0, 1])?;
    let mesh = compile_split_mesh_words(&mixed_mesh_words(), &widths)?;
    let pixel = {
        let program = build(&code(&mixed_pixel_words()), false, 1)?;
        let io = bary_io(&program)?;
        let root = RootBlock::layout(&[], false)?;
        emit_fragment_root_with(&program, &io, &root, &[], &widths)?
    };
    if let Ok(dir) = std::env::var("GANTRY_SPV_DIR") {
        std::fs::create_dir_all(&dir)?;
        for (name, module) in [("gfxstage_mixed_mesh", &mesh)] {
            std::fs::write(
                std::path::Path::new(&dir).join(format!("{name}.spv")),
                code(&module.words),
            )?;
        }
    }
    let formats = [
        Format::R16G16B16A16Float,
        Format::R32G32B32A32Float,
        Format::R16G16B16A16Float,
    ];
    let texel_bytes = [8u32, 16u32, 8u32];
    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 1,
    }];
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&params))?;
    let targets: Vec<RenderTargetState> =
        formats.iter().map(|&f| RenderTargetState::new(f)).collect();
    let pipeline = gpu.create_mesh_pipeline(&MeshPipelineDesc {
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
    })?;
    let colour = SubresourceRange::single(TextureAspect::Color);
    let offsets = [
        0u64,
        u64::from(WIDTH * HEIGHT * 8),
        u64::from(WIDTH * HEIGHT * 24),
    ];
    let total = offsets[2] + u64::from(WIDTH * HEIGHT * 8);
    let mut compared = 0usize;
    let mut summary = Vec::new();
    for (name, m0, drawn) in [
        ("V6 P2", 6 | 2 << 12, [true, true]),
        ("V3 P1", 3 | 1 << 12, [true, false]),
        ("V0 P2", 2 << 12, [false, false]),
    ] {
        let mut textures = Vec::new();
        let mut views = Vec::new();
        for &format in &formats {
            let t = gpu.create_texture(&TextureDesc::texture_2d(
                WIDTH,
                HEIGHT,
                format,
                TextureUsage {
                    render_target: true,
                    copy_source: true,
                    ..TextureUsage::NONE
                },
            ))?;
            views.push(gpu.create_texture_view(&TextureViewDesc::level_zero(t, format))?);
            textures.push(t);
        }
        let readback = gpu.create_buffer(
            &BufferDesc::new(total, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
        )?;
        let list = gpu.create_command_list(CommandListKind::Graphics)?;
        gpu.begin_command_list(list)?;
        let to_target: Vec<Barrier> = textures
            .iter()
            .map(|&t| {
                Barrier::texture(
                    t,
                    colour,
                    ResourceState::Common,
                    ResourceState::RenderTarget,
                )
            })
            .collect();
        gpu.barriers(list, &to_target)?;
        let attach: Vec<ColorAttachment> = views
            .iter()
            .map(|&v| ColorAttachment::clear(v, [0.0; 4]))
            .collect();
        gpu.begin_render_pass(list, &RenderPassDesc::color(&attach))?;
        gpu.set_viewports(
            list,
            &[Viewport::new(0.0, 0.0, WIDTH as f32, HEIGHT as f32)],
        )?;
        gpu.set_scissors(list, &[ScissorRect::new(0, 0, WIDTH, HEIGHT)])?;
        gpu.bind_graphics_pipeline(list, pipeline)?;
        gpu.set_root_constants(list, RootConstants::new(0, &[m0]))?;
        gpu.draw_mesh_tasks(list, DispatchArgs::new(1, 1, 1))?;
        gpu.end_render_pass(list)?;
        let mut to_copy: Vec<Barrier> = textures
            .iter()
            .map(|&t| {
                Barrier::texture(
                    t,
                    colour,
                    ResourceState::RenderTarget,
                    ResourceState::CopySource,
                )
            })
            .collect();
        to_copy.push(Barrier::buffer(
            readback,
            ResourceState::Common,
            ResourceState::CopyDest,
        ));
        gpu.barriers(list, &to_copy)?;
        for (target, &t) in textures.iter().enumerate() {
            gpu.copy_texture_to_buffer(
                list,
                &BufferTextureCopy {
                    buffer: readback,
                    buffer_offset: offsets[target],
                    row_pitch: texel_bytes[target] * WIDTH,
                    slice_pitch: 0,
                    texture: TextureSubresource {
                        texture: t,
                        subresource: colour,
                        offset: Offset3::new(0, 0, 0),
                    },
                    extent: Extent3::texture_2d(WIDTH, HEIGHT),
                },
            )?;
        }
        gpu.end_command_list(list)?;
        let fence = gpu.create_fence(0)?;
        gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
        gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;
        let mut pixels = vec![0u8; total as usize];
        {
            let mut win = gpu.map_buffer(readback, 0, total)?;
            win.read(0, &mut pixels)?;
            gpu.unmap_buffer(win);
        }
        gpu.wait_idle()?;
        gpu.destroy_fence(fence);
        gpu.destroy_command_list(list);
        gpu.destroy_buffer(readback);
        for (&v, &t) in views.iter().zip(&textures) {
            gpu.destroy_texture_view(v);
            gpu.destroy_texture(t);
        }
        let mut drawn_pixels = 0usize;
        let want_f32_hit = [
            MIXED_ROW0_F32[0].to_bits(),
            MIXED_ROW0_F32[1].to_bits(),
            MIXED_ROW1_F32[0].to_bits(),
            MIXED_ROW1_F32[1].to_bits(),
        ];
        for py in 0..HEIGHT {
            for px in 0..WIDTH {
                let Some(hit) = coverage(px, py, WIDTH, HEIGHT) else {
                    continue;
                };
                let hit = hit.filter(|&t| drawn[t as usize]);
                let want0 = match hit {
                    Some(t) => halves_of(MIXED_MESH_ROW0[t as usize]),
                    None => [0; 4],
                };
                let want1 = match hit {
                    Some(_) => want_f32_hit,
                    None => [0; 4],
                };
                let want2 = match hit {
                    Some(_) => [
                        MIXED_ROW1_HALVES[0] as u16,
                        MIXED_ROW1_HALVES[1] as u16,
                        0,
                        0,
                    ],
                    None => [0; 4],
                };
                let idx = (py * WIDTH + px) as usize;
                let base0 = offsets[0] as usize + idx * 8;
                let base1 = offsets[1] as usize + idx * 16;
                let base2 = offsets[2] as usize + idx * 8;
                for c in 0..4 {
                    let got0 =
                        u16::from_le_bytes([pixels[base0 + 2 * c], pixels[base0 + 2 * c + 1]]);
                    ensure!(
                        got0 == want0[c],
                        "mixed mesh {name}: target 0 ({px},{py}) half {c}: {got0:#06x}, expected {:#06x}",
                        want0[c]
                    );
                    let got1 = u32::from_le_bytes([
                        pixels[base1 + 4 * c],
                        pixels[base1 + 4 * c + 1],
                        pixels[base1 + 4 * c + 2],
                        pixels[base1 + 4 * c + 3],
                    ]);
                    ensure!(
                        got1 == want1[c],
                        "mixed mesh {name}: target 1 ({px},{py}) f32 {c}: {got1:#010x}, expected {:#010x}",
                        want1[c]
                    );
                    let got2 =
                        u16::from_le_bytes([pixels[base2 + 2 * c], pixels[base2 + 2 * c + 1]]);
                    ensure!(
                        got2 == want2[c],
                        "mixed mesh {name}: target 2 ({px},{py}) half {c}: {got2:#06x}, expected {:#06x}",
                        want2[c]
                    );
                }
                compared += 1;
                if hit.is_some() {
                    drawn_pixels += 1;
                }
            }
        }
        ensure!(
            drawn_pixels > 0 || drawn == [false, false],
            "mixed mesh {name}: no covered pixel was compared"
        );
        summary.push(format!("{name} {drawn_pixels}"));
    }
    gpu.wait_idle()?;
    gpu.destroy_graphics_pipeline(pipeline);
    gpu.destroy_root_signature(sig);
    Ok(format!(
        "mixed-width rows (mesh 0b0011+0b0001, Loc 0..2): 6 f16 + 4 f32 exact, 3 draws, {compared} pixels equal ({})",
        summary.join(", ")
    ))
}
