//! RFC 0014 section 5.5 and RFC 0015 section 10.2, `gfxstage --mesh`: a mesh
//! program whose parameter exports are 16-bit, drawn through
//! `create_mesh_pipeline` and read by the f16 interpolation pair.
//!
//! One wave32 of 32 threads exports six vertices, two disjoint triangles
//! (vertices 0 to 2, the left half of the target, and 3 to 5, the right half).
//! Every vertex of a triangle carries the same values, so the interpolant is a
//! primitive constant and the widening and the rounding stay exact:
//!
//! ```text
//!   param0  32-bit row   (t, 0.5, 2.0, 1.0)            t = the triangle's index
//!   param1  half row     compressed export of X0, X1  (two VGPR pairs)
//!   param2  half row     one plain export of X1, X0   (two packed dwords)
//!   X0, X1  A: 0x7BFF0001, 0x03FFFBFF   (subnormal, largest finite, negative
//!           largest finite, largest subnormal)
//!           B: 0xBC003C00, 0x40003555   (1.0, -1.0, 0x3555, 2.0)
//! ```
//!
//! `t = (n + 1) >> 2` and the dwords are `A ^ ((A ^ B) & -t)`, so no vertex is
//! special-cased. The pixel program reads rows 1 and 2 with the RFC's
//! `v_interp_p1ll_f16` / `v_interp_p2_f16` pairs, through `ParamWidths` built
//! from the same row list as the mesh stage's, and row 0 with a flat
//! `v_interp_mov_f32`. It writes row 1 and row 2's four halves with compressed
//! exports to two `R16G16B16A16Float` targets and row 0 to an
//! `R32G32B32A32Float` one, and the readback is compared bit for bit with the
//! halves (an f16 target carries them unchanged) outside a 1e-3 band at the
//! triangle edges. Three draws vary the root constant: both triangles, one
//! triangle (`V = 3, P = 1`) and nothing (`V = 0`).
//!
//! `spirv/tests/mesh.rs` in `gfx10-spv` runs this pair word for word on an
//! interpreter (`the_half_row_demo_pair_...`); change both.

use anyhow::{anyhow, ensure, Result};
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, ColorAttachment, CommandListKind, DispatchArgs, Extent3, Offset3,
    RenderPassDesc, RootConstants, ScissorRect, SubmitDesc, TextureSubresource, Viewport,
};
use gantry_host_api::pipeline::{
    DepthState, MeshPipelineDesc, RasterState, RenderTargetState, RootParameter, RootSignatureDesc,
    ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::HostGpu;
use gfx10_spv::io::{Barycentric, Input, Io};
use gfx10_spv::ir::{build, Program, Reg};
use gfx10_spv::spirv::{
    check_param_link, emit_fragment_root_with, emit_mesh_root_with, MeshOptions, MeshShape,
    MeshTopology, ParamWidths, RootBlock, RootShape, SgprBinding, SpirvModule,
};
use gfx10_spv::ShaderError;

use crate::f16interp::{p1ll, p2};
use crate::f16io::{exp_inst, vintrp, vop1, DEADLINE_NS, S_ENDPGM};
use crate::mesh::{sop1, vop2, vopc};

const WIDTH: u32 = 32;
const HEIGHT: u32 = 16;
const M0: u32 = 124;
/// The two packed dwords `(X0, X1)` of each triangle's half row.
const TRIANGLES: [[u32; 2]; 2] = [[0x7BFF_0001, 0x03FF_FBFF], [0xBC00_3C00, 0x4000_3555]];
/// The 32-bit row's value in triangle `t` is `(t, 0.5, 2.0, 1.0)`.
const ROW0: [f32; 3] = [0.5, 2.0, 1.0];
/// Rows 1 and 2, the half rows, from one list for both stages.
const HALF_ROWS: [u8; 2] = [1, 2];
/// Texel bytes of the three targets (rows 1, 2 and 0).
const TEXEL: [u32; 3] = [8, 8, 16];

fn shape() -> MeshShape {
    MeshShape {
        group_size: 32,
        max_vertices: 6,
        max_primitives: 2,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    }
}

pub(super) fn widths() -> ParamWidths {
    ParamWidths::with_half_rows(HALF_ROWS)
}

/// The mesh program's words (`spirv/tests/mesh.rs` has the same list).
pub(super) fn mesh_words() -> Vec<u32> {
    let [[a0, a1], [b0, b1]] = TRIANGLES;
    let mut w = vec![
        sop1(3, M0, 0), // s_mov_b32 m0, s0
        0xBF90_0009,    // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
        0xD765_0001,    // v_mbcnt_lo_u32_b32 v1, -1, 0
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
        vop1(1, 4, 128),      // v_mov_b32 v4, 0
        vop1(1, 8, 242),      // v_mov_b32 v8, 1.0
        vop1(1, 6, 240),      // v_mov_b32 v6, 0.5
        vop1(1, 7, 244),      // v_mov_b32 v7, 2.0
        vop1(6, 16, 256 + 9), // v_cvt_f32_u32 v16, v9
        // The triangle's two dwords: A ^ ((A ^ B) & -t).
        vop2(27, 14, 255, 10), // v_and_b32 v14, A0 ^ B0, v10
        a0 ^ b0,
        vop2(29, 14, 255, 14), // v_xor_b32 v14, A0, v14
        a0,
        vop2(27, 17, 255, 10), // v_and_b32 v17, A1 ^ B1, v10
        a1 ^ b1,
        vop2(29, 17, 255, 17), // v_xor_b32 v17, A1, v17
        a1,
        // The primitive word of lane n < 2: (3n, 3n + 1, 3n + 2).
        vop2(11, 15, 255, 1), // v_mul_u32_u24 v15, 0x300C03, v1
        0x0030_0C03,
        vop2(37, 15, 255, 15), // v_add_nc_u32 v15, 0x200400, v15
        0x0020_0400,
    ];
    w.extend(exp_inst(12, 0xF, [2, 3, 4, 8], false, false));
    w.extend(exp_inst(32, 0xF, [16, 6, 7, 8], false, false));
    w.extend(exp_inst(33, 0xF, [14, 17, 0, 0], true, false));
    w.extend(exp_inst(34, 0x3, [17, 14, 0, 0], false, false));
    w.push(vopc(0xD4, 130, 1)); // v_cmpx_gt_u32 2, v1: lanes 0 and 1
    w.extend(exp_inst(20, 0x1, [15, 0, 0, 0], false, true));
    w.push(S_ENDPGM);
    w
}

/// The pixel program's words: rows 1 and 2 through four `p1ll`/`p2` pairs each
/// into `v3`, `v5` and `v7`, `v9`, row 0 flat into `v12` to `v15`.
pub(super) fn pixel_words() -> Vec<u32> {
    let mut w = Vec::new();
    for (row, regs) in [(1, [(3, 4), (5, 6)]), (2, [(7, 8), (9, 10)])] {
        for (chan, (d, p1)) in regs.into_iter().enumerate() {
            let chan = chan as u32;
            w.extend(p1ll(d, row, chan, 0, 0));
            w.extend(p2(d, row, chan, 0, 1, d, false));
            w.extend(p1ll(p1, row, chan, 1, 0));
            w.extend(p2(d, row, chan, 1, 1, p1, true));
        }
    }
    w.extend(exp_inst(0, 0xF, [3, 5, 0, 0], true, false));
    w.extend(exp_inst(1, 0xF, [7, 9, 0, 0], true, false));
    w.extend((0..4).map(|c| vintrp(2, 12 + c, 0, c, 2)));
    w.extend(exp_inst(2, 0xF, [12, 13, 14, 15], false, true));
    w.push(S_ENDPGM);
    w
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn root() -> Result<RootBlock> {
    Ok(RootBlock::layout(&[RootShape::Constants(1)], false)?)
}

fn compile_mesh_words(words: &[u32], widths: &ParamWidths) -> Result<SpirvModule, ShaderError> {
    let program = build(&bytes(words), false, 1)?;
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = root().map_err(|_| ShaderError::Malformed("root"))?;
    emit_mesh_root_with(
        &program,
        &io,
        &root,
        &[(0, SgprBinding::Constant { field: 0, dword: 0 })],
        shape(),
        MeshOptions { flip_y: true },
        widths,
    )
}

/// `v0` and `v1` are the perspective-centre I and J.
fn pixel_io(program: &Program) -> Io {
    let inputs = [(0, 0), (1, 1)]
        .into_iter()
        .filter_map(|(reg, index)| {
            let (_, value) = program.inputs.iter().find(|(r, _)| *r == Reg::V(reg))?;
            let kind = Barycentric::PerspectiveCenter;
            Some((*value, Input::Barycentric { kind, index }))
        })
        .collect();
    Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

fn compile_pixel_words(words: &[u32], widths: &ParamWidths) -> Result<SpirvModule, ShaderError> {
    let program = build(&bytes(words), false, 1)?;
    let root = root().map_err(|_| ShaderError::Malformed("root"))?;
    emit_fragment_root_with(&program, &pixel_io(&program), &root, &[], widths)
}

/// Each refusal and the width contract that needs no device, by name.
fn check_refusals() -> Result<usize> {
    fn what<T>(r: Result<T, ShaderError>) -> Result<&'static str> {
        match r {
            Err(ShaderError::Unsupported { what, .. }) => Ok(what),
            Err(e) => Err(anyhow!("expected a refusal, got {e}")),
            Ok(_) => Err(anyhow!("expected a refusal, got a module")),
        }
    }
    // One program per case: the prologue, one export, the end.
    let with_export = |export: [u32; 2]| {
        let mut w = vec![
            sop1(3, M0, 0),
            0xBF90_0009,
            0xD765_0001,
            0x0001_00C1,
            vop1(1, 2, 240),
        ];
        w.extend(export);
        w.push(S_ENDPGM);
        w
    };
    let half = widths();
    let mut cases = vec![
        // A compressed export of a row the caller did not declare 16-bit, of
        // `pos0`, and under the default widths.
        (
            with_export(exp_inst(32, 0xF, [2, 2, 0, 0], true, true)),
            half.clone(),
            "mesh compressed export",
        ),
        (
            with_export(exp_inst(12, 0xF, [2, 2, 0, 0], true, true)),
            half.clone(),
            "mesh compressed export",
        ),
        (
            with_export(exp_inst(33, 0xF, [2, 2, 0, 0], true, true)),
            ParamWidths::default(),
            "mesh compressed export",
        ),
        // A plain export of a half row's dword 2, and a compressed export
        // that enables one half of a VGPR pair.
        (
            with_export(exp_inst(33, 0xF, [2, 2, 2, 2], false, true)),
            half.clone(),
            "16-bit row dword",
        ),
        (
            with_export(exp_inst(33, 0x1, [2, 2, 0, 0], true, true)),
            half.clone(),
            "compressed export enable",
        ),
    ]
    .into_iter()
    .map(|(words, w, want)| what(compile_mesh_words(&words, &w)).map(|got| (got, want)))
    .collect::<Result<Vec<_>>>()?;
    // The pixel stage built from the default widths refuses the half row, and
    // the contract between the stages names the row that disagrees.
    cases.push((
        what(compile_pixel_words(&pixel_words(), &ParamWidths::default()))?,
        "interp f16 on a 32-bit row",
    ));
    cases.push((
        what(check_param_link(
            &ParamWidths::default(),
            &widths(),
            &[0, 1, 2],
        ))?,
        "param width mismatch",
    ));
    for (got, want) in &cases {
        ensure!(got == want, "refusal `{got}`, expected `{want}`");
    }
    check_param_link(&widths(), &widths(), &[0, 1, 2])
        .map_err(|e| anyhow!("matched widths refused: {e}"))?;
    Ok(cases.len())
}

/// Console-space vertex `n` of the two triangles (the program's `x`, `y`).
fn vertex(n: u32) -> (f64, f64) {
    let t = (n + 1) >> 2;
    let x = f64::from(0.4f32 * n as f32 - 0.2f32 * t as f32 - 0.9f32);
    (x, if n % 2 == 1 { 0.75 } else { -0.75 })
}

/// Which triangle covers pixel `(px, py)`: `Some(Some(t))`, none
/// (`Some(None)`) or a pixel whose centre is within 1e-3 of an edge (`None`).
fn coverage(px: u32, py: u32) -> Option<Option<u32>> {
    let x = (f64::from(px) + 0.5) / f64::from(WIDTH) * 2.0 - 1.0;
    let y = 1.0 - (f64::from(py) + 0.5) / f64::from(HEIGHT) * 2.0;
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

/// The four halves of row `row` (1 or 2) in triangle `t`, as the pixel program
/// reads them: dword `c` of the row is half `2c` (low) and `2c + 1` (high).
fn halves(row: usize, t: usize) -> [u16; 4] {
    let [x0, x1] = TRIANGLES[t];
    let dwords = if row == 1 { [x0, x1] } else { [x1, x0] };
    [
        dwords[0] as u16,
        (dwords[0] >> 16) as u16,
        dwords[1] as u16,
        (dwords[1] >> 16) as u16,
    ]
}

struct Draw {
    name: &'static str,
    m0: u32,
    /// Whether triangle 0 and triangle 1 are drawn.
    drawn: [bool; 2],
}

const DRAWS: [Draw; 3] = [
    Draw {
        name: "V6 P2",
        m0: 6 | 2 << 12,
        drawn: [true, true],
    },
    Draw {
        name: "V3 P1",
        m0: 3 | 1 << 12,
        drawn: [true, false],
    },
    Draw {
        name: "V0 P2",
        m0: 2 << 12,
        drawn: [false, false],
    },
];

/// Draw the triangles through `gpu` and compare the three targets.
pub fn run(gpu: &dyn HostGpu) -> Result<String> {
    let refusals = check_refusals()?;
    check_param_link(&widths(), &widths(), &[0, 1, 2])
        .map_err(|e| anyhow!("the stages' widths disagree: {e}"))?;
    let mesh = compile_mesh_words(&mesh_words(), &widths())?;
    let pixel = compile_pixel_words(&pixel_words(), &widths())?;
    if let Ok(dir) = std::env::var("GANTRY_SPV_DIR") {
        std::fs::create_dir_all(&dir)?;
        for (name, module) in [
            ("gfxstage_mesh_half", &mesh),
            ("gfxstage_mesh_half_pixel", &pixel),
        ] {
            std::fs::write(
                std::path::Path::new(&dir).join(format!("{name}.spv")),
                bytes(&module.words),
            )?;
        }
    }
    let formats = [
        Format::R16G16B16A16Float,
        Format::R16G16B16A16Float,
        Format::R32G32B32A32Float,
    ];
    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 1,
    }];
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&params))?;
    let targets = formats.map(RenderTargetState::new);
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
    let target_bytes = TEXEL.map(|t| u64::from(WIDTH * HEIGHT * t));
    let total: u64 = target_bytes.iter().sum();
    let (mut compared, mut covered, mut summary) = (0usize, [0usize; 2], Vec::new());
    for draw in &DRAWS {
        let textures = formats.map(|format| {
            gpu.create_texture(&TextureDesc::texture_2d(
                WIDTH,
                HEIGHT,
                format,
                TextureUsage {
                    render_target: true,
                    copy_source: true,
                    ..TextureUsage::NONE
                },
            ))
        });
        let textures = textures.into_iter().collect::<Result<Vec<_>, _>>()?;
        let mut views = Vec::new();
        for (&t, format) in textures.iter().zip(formats) {
            views.push(gpu.create_texture_view(&TextureViewDesc::level_zero(t, format))?);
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
        gpu.set_root_constants(list, RootConstants::new(0, &[draw.m0]))?;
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
        let mut offset = 0;
        for (i, &t) in textures.iter().enumerate() {
            gpu.copy_texture_to_buffer(
                list,
                &BufferTextureCopy {
                    buffer: readback,
                    buffer_offset: offset,
                    row_pitch: TEXEL[i] * WIDTH,
                    slice_pitch: 0,
                    texture: TextureSubresource {
                        texture: t,
                        subresource: colour,
                        offset: Offset3::new(0, 0, 0),
                    },
                    extent: Extent3::texture_2d(WIDTH, HEIGHT),
                },
            )?;
            offset += target_bytes[i];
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

        let texel = |target: usize, px: u32, py: u32| -> &[u8] {
            let base: u64 = target_bytes[..target].iter().sum();
            let at = base as usize + ((py * WIDTH + px) * TEXEL[target]) as usize;
            &pixels[at..at + TEXEL[target] as usize]
        };
        let mut drawn_pixels = 0;
        for py in 0..HEIGHT {
            for px in 0..WIDTH {
                let Some(hit) = coverage(px, py) else {
                    continue;
                };
                let hit = hit.filter(|&t| draw.drawn[t as usize]);
                // The expected bytes of each target: the half row's four
                // halves, then row 0's four floats, or the clear.
                let mut want: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
                for (target, row) in [(0, 1), (1, 2)] {
                    want[target] = match hit {
                        Some(t) => halves(row, t as usize)
                            .iter()
                            .flat_map(|h| h.to_le_bytes())
                            .collect(),
                        None => vec![0; 8],
                    };
                }
                want[2] = match hit {
                    Some(t) => [t as f32, ROW0[0], ROW0[1], ROW0[2]]
                        .iter()
                        .flat_map(|f| f.to_le_bytes())
                        .collect(),
                    None => vec![0; 16],
                };
                for (target, expected) in want.iter().enumerate() {
                    ensure!(
                        texel(target, px, py) == expected.as_slice(),
                        "{}: target {target} pixel ({px}, {py}) is {:02x?}, expected {expected:02x?}",
                        draw.name,
                        texel(target, px, py)
                    );
                }
                compared += 1;
                if let Some(t) = hit {
                    drawn_pixels += 1;
                    covered[t as usize] += 1;
                }
            }
        }
        ensure!(
            drawn_pixels > 0 || draw.drawn == [false, false],
            "{}: no covered pixel was compared",
            draw.name
        );
        summary.push(format!("{} {drawn_pixels}", draw.name));
    }
    ensure!(
        covered[0] > 0 && covered[1] > 0,
        "a triangle was never compared"
    );
    gpu.wait_idle()?;
    gpu.destroy_graphics_pipeline(pipeline);
    gpu.destroy_root_signature(sig);
    Ok(format!(
        "16-bit mesh parameters (RFC 0014/0015): two half rows (a compressed export and a plain export of two packed dwords of the subnormal, largest-finite, negative, 1.0 and 2.0 halves) and a 32-bit row alongside, read through p1ll/p2 pairs into R16G16B16A16Float and a flat read into R32G32B32A32Float: {} draws, {compared} pixels equal bit for bit (covered pixels per draw: {}), {refusals} refusals and width checks by name",
        DRAWS.len(),
        summary.join(", ")
    ))
}
