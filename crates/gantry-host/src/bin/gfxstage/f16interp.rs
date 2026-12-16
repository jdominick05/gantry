//! RFC 0015 F2, `gfxstage --f16io`: f16 interpolation.
//!
//! The vertex program of one right triangle with legs of 8 pixels (RFC 0015
//! section 12.2, in a 32x32 target so that a row of `R16G16B16A16Float` is a
//! 256-byte pitch) writes one half row of four halves with F1's compressed
//! export. Per half the vertex values are `(P0, P1 = P2)`:
//!
//! ```text
//!   half 0  0x3C00, 0x3C08    the tie: one rounding 0x3C03, per-step 0x3C04
//!   half 1  0x3555, 0x3555    a primitive constant
//!   half 2  0x3C00, 0x3C02    a non-tie, 0.25 ulp from the midpoint
//!   half 3  0xC000, 0xC008    negative, the tie of half 0 mirrored
//! ```
//!
//! The pixel program (half row 0 through `emit_fragment_root_with`) reads the
//! row with the RFC's four `v_interp_p1ll_f16` / `v_interp_p2_f16` pairs and
//! exports the two result dwords with the compressed MRT export to
//! `R16G16B16A16Float`, which delivers the f16 bits unchanged. A second target
//! holds the half a p2 keeps: a destination that is not the p1 register starts
//! as `0x4400_0000` (or `0x0000_4400`), a p2 writes the low (or, with
//! `op_sel[3]`, the high) half, and the other half must read back `0x4400`.
//!
//! Pixel `(x, y)` has `i = (x + 0.5) / 8` and `j = (y + 0.5) / 8`. The exact
//! tier (hard failure) is pixel `(1, 1)` of the four halves against the CPU
//! oracle's single rounding, the constant half at all 28 pixels with
//! `x + y <= 6`, and the kept halves at those pixels; the tolerance tier is
//! every half of those pixels within one f16 ulp of the oracle (the exact count
//! is printed). The oracle is written from the ISA's arithmetic (RFC 0015
//! section 5.2): `v0 + i (v1 - v0) + j (v2 - v0)` as an exact value, rounded
//! once to nearest even, independent of `gfx10-spv`.
//!
//! The refusals are device-free and each asserts its `what`.
//!
//! `spirv/tests/half_interp.rs` in `gfx10-spv` runs this pair word for word on
//! an interpreter (`the_demo_pair_...`); change both.

use anyhow::{anyhow, ensure, Result};
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, ColorAttachment, CommandListKind, DrawArgs, Extent3, Offset3,
    RenderPassDesc, ScissorRect, SubmitDesc, TextureSubresource, VertexBufferView, Viewport,
};
use gantry_host_api::pipeline::{
    DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState, RenderTargetState,
    RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage, VertexElement, VertexFormat,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::HostGpu;
use gfx10_spv::io::{Barycentric, Input, Io};
use gfx10_spv::ir::{build, Program, Reg};
use gfx10_spv::spirv::{
    emit_fragment_root_with, emit_vertex_root_with, ParamWidths, RootBlock, SpirvModule,
    VertexOptions,
};
use gfx10_spv::ShaderError;

use crate::f16io::{exp_inst, vintrp, vop1, DEADLINE_NS, S_ENDPGM};

const EXEC_LO: u32 = 126;

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

fn half_to_f32(table: &[f64], bits: u32) -> f32 {
    let m = table[(bits & 0x7FFF) as usize] as f32;
    if bits & 0x8000 != 0 {
        -m
    } else {
        m
    }
}

fn fresh_vgpr_half_live_words() -> Vec<u32> {
    let mut w = Vec::new();
    w.extend(p1ll(4, 0, 0, 0, 0)); // v4 = p1(attr0.x.lo)
    w.extend(p1ll(6, 0, 0, 1, 0)); // v6 = p1(attr0.x.hi)
    w.extend(p2(5, 0, 0, 0, 1, 4, false)); // v5.lo = p2(attr0.x.lo) (fresh v5!)
    w.extend(p2(5, 0, 0, 1, 1, 6, true)); // v5.hi = p2(attr0.x.hi) (0x3555)

    // v_add_f16 v8, v5, v5 opsel:[0,1,0,0] (fresh v8.lo = v5.lo + v5.hi; v8.hi never written)
    w.extend([0xD532_1008, ((256 + 5) << 9) | (256 + 5)]);
    // v_fma_mixlo_f16 v7, 1.0f32, v8.lo, 0.5f32 (fresh v7.lo; reads only v8.lo)
    w.extend([
        0xCC21_0007,
        (0b010 << 27) | (240 << 18) | ((256 + 8) << 9) | 242,
    ]);
    // v_fma_mixhi_f16 v7, 1.0f32, v5.hi, 0.5f32 (v7.hi; keeps v7.lo)
    w.extend([
        0xCC22_1007,
        (0b010 << 27) | (240 << 18) | ((256 + 5) << 9) | 242,
    ]);
    w.extend(exp_inst(0, 0xF, [5, 7, 0, 0], true, true));
    w.push(S_ENDPGM);
    w
}

fn compile_fresh_vgpr_half_live_fragment() -> Result<SpirvModule> {
    let words = fresh_vgpr_half_live_words();
    let program = build(&code(&words), false, 1)?;
    let root = RootBlock::layout(&[], false)?;
    Ok(emit_fragment_root_with(
        &program,
        &io_for(&program)?,
        &root,
        &[],
        &widths().with_hardware_vgprs(4),
    )?)
}

/// The target is 32x32 so a 64-bit texel row is a 256-byte pitch.
pub(crate) const SIZE: u32 = 32;
const TEXEL_BYTES: u32 = 8;
const TARGETS: usize = 2;
/// The triangle's legs, in pixels.
pub(crate) const LEG: u32 = 8;
/// The kept half of the second target (an f16 `4.0`).
const KEPT: u32 = 0x4400;

/// `(P0, P1 = P2)` of each of the four halves.
pub(crate) const VERTEX_HALVES: [(u32, u32); 4] = [
    (0x3C00, 0x3C08),
    (0x3555, 0x3555),
    (0x3C00, 0x3C02),
    (0xC000, 0xC008),
];

/// `v_interp_p1ll_f16 v<vdst>, v<vi>, attr<attr>.<chan>[.high]` (VOP3, opcode
/// 0x342): SRC0 is `{attr_word, attr_chan, attr}`, SRC1 the I VGPR.
pub(super) fn p1ll(vdst: u32, attr: u32, chan: u32, word: u32, vi: u32) -> [u32; 2] {
    [
        0xD742_0000 | vdst,
        (attr | chan << 6 | word << 8) | (256 + vi) << 9,
    ]
}

/// `v_interp_p2_f16 v<vdst>, v<vj>, attr<attr>.<chan>[.high], v<vp1>
/// [op_sel:[0,0,0,1]]` (VOP3, opcode 0x35a).
pub(super) fn p2(
    vdst: u32,
    attr: u32,
    chan: u32,
    word: u32,
    vj: u32,
    vp1: u32,
    high: bool,
) -> [u32; 2] {
    [
        0xD75A_0000 | (u32::from(high) << 14) | vdst,
        (attr | chan << 6 | word << 8) | (256 + vj) << 9 | (256 + vp1) << 18,
    ]
}

/// `v_interp_p1lv_f16 v<vdst>, v<vi>, attr<attr>.x, v<vp0>` (opcode 0x343).
fn p1lv(vdst: u32, attr: u32, vi: u32, vp0: u32) -> [u32; 2] {
    [
        0xD743_0000 | vdst,
        attr | (256 + vi) << 9 | (256 + vp0) << 18,
    ]
}

fn widths() -> ParamWidths {
    ParamWidths::with_half_rows([0])
}

fn code(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The vertex program: `v0`, `v1` the position (row 0), `v2`, `v3` the two
/// packed dwords of the half row's vertex values (row 1, bit patterns carried
/// as `Float32x2`).
fn compile_vertex() -> Result<SpirvModule> {
    let mut words = vec![
        vop1(0x01, 4, 128), // v_mov_b32 v4, 0.0
        vop1(0x01, 5, 242), // v_mov_b32 v5, 1.0
    ];
    words.extend(exp_inst(32, 0xF, [2, 3, 0, 0], true, false));
    words.extend(exp_inst(12, 0xF, [0, 1, 4, 5], false, true));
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
    let root = RootBlock::layout(&[], false)?;
    Ok(emit_vertex_root_with(
        &program,
        &io,
        &root,
        &[],
        VertexOptions::default(),
        &widths(),
    )?)
}

/// The pixel program's words: the RFC section 4 shape, once per channel, then
/// the kept-half pairs.
fn fragment_words() -> Vec<u32> {
    let mut w = Vec::new();
    // v3 = halves 0 and 1, v5 = halves 2 and 3.
    for (chan, d, p1) in [(0, 3, 4), (1, 5, 6)] {
        w.extend(p1ll(d, 0, chan, 0, 0));
        w.extend(p2(d, 0, chan, 0, 1, d, false));
        w.extend(p1ll(p1, 0, chan, 1, 0));
        w.extend(p2(d, 0, chan, 1, 1, p1, true));
    }
    w.extend(exp_inst(0, 0xF, [3, 5, 0, 0], true, false));
    // v10 = 0x4400_0000, v11 = 0x0000_4400: a p2 into a register that is not
    // its source 2 keeps the half it does not write.
    w.extend([vop1(0x01, 10, 255), KEPT << 16, vop1(0x01, 11, 255), KEPT]);
    w.extend(p1ll(7, 0, 0, 0, 0));
    w.extend(p2(10, 0, 0, 0, 1, 7, false));
    w.extend(p1ll(8, 0, 0, 1, 0));
    w.extend(p2(11, 0, 0, 1, 1, 8, true));
    w.extend(exp_inst(1, 0xF, [10, 11, 0, 0], true, true));
    w
}

/// `v0` and `v1` are the perspective-centre I and J, and `v6` is `FragCoord.x`,
/// for whichever of them the program reads.
fn io_for(program: &Program) -> Result<Io> {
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
        (6, Input::Position(0)),
    ] {
        if let Some((_, value)) = program.inputs.iter().find(|(r, _)| *r == Reg::V(reg)) {
            inputs.push((*value, input));
        }
    }
    Ok(Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    })
}

fn compile_fragment() -> Result<SpirvModule> {
    let mut words = fragment_words();
    words.push(S_ENDPGM);
    let program = build(&code(&words), false, 1)?;
    let root = RootBlock::layout(&[], false)?;
    Ok(emit_fragment_root_with(
        &program,
        &io_for(&program)?,
        &root,
        &[],
        &widths(),
    )?)
}

/// Every finite non-negative f16 magnitude as an exact f64, by bit pattern.
pub(crate) fn magnitudes() -> Vec<f64> {
    (0..0x7C00u32)
        .map(|h| {
            let (e, m) = (h >> 10, f64::from(h & 0x3FF));
            if e == 0 {
                m * 2f64.powi(-24)
            } else {
                (1.0 + m / 1024.0) * 2f64.powi(e as i32 - 15)
            }
        })
        .collect()
}

pub(crate) fn value_of(table: &[f64], half: u32) -> f64 {
    let m = table[(half & 0x7FFF) as usize];
    if half & 0x8000 != 0 {
        -m
    } else {
        m
    }
}

/// IEEE round to nearest even of a finite `x` below the overflow threshold to
/// binary16, from the definition: the nearest value of the table, a tie going
/// to the even pattern.
pub(crate) fn rne16(table: &[f64], x: f64) -> u32 {
    let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
    let m = x.abs();
    let below = table.partition_point(|&v| v <= m) - 1;
    let (d_lo, d_hi) = (m - table[below], table[below + 1] - m);
    let h = if d_lo < d_hi || (d_lo == d_hi && below % 2 == 0) {
        below
    } else {
        below + 1
    };
    sign | h as u32
}

/// IEEE round toward zero of a finite `x` to binary16 from the magnitude table,
/// clamping overflow above 65504 to `±0x7BFF`.
fn rtz16(table: &[f64], x: f64) -> u32 {
    let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
    let m = x.abs();
    let below = table.partition_point(|&v| v <= m) - 1;
    sign | below as u32
}

fn compile_rtz_fragment() -> Result<SpirvModule> {
    let mut w = Vec::new();
    w.extend([vop1(0x01, 10, 255), KEPT << 16]);
    w.extend([0xBA80_0881, 3]); // s_setreg_imm32_b32 hwreg(MODE, 2, 2), 3 (RTZ)
    w.extend(p1ll(4, 0, 1, 0, 0));
    w.extend(p2(10, 0, 1, 0, 1, 4, false)); // half 2 RTZ into v10.lo (vdst != src2)
    w.extend([vop1(0x01, 4, 255), 0x3C00_0000 | KEPT]); // dead overwrite of p1.dst v4
    w.extend([0xBA80_0881, 0]); // s_setreg_imm32_b32 hwreg(MODE, 2, 2), 0 (RNE)
    w.extend(p1ll(7, 0, 1, 0, 0));
    w.extend(p2(4, 0, 1, 0, 1, 7, true)); // half 2 RNE into v4.hi, keeping v4.lo = KEPT
    w.extend(exp_inst(0, 0xF, [10, 4, 0, 0], true, true));
    w.push(S_ENDPGM);
    let program = build(&code(&w), false, 1)?;
    let root = RootBlock::layout(&[], false)?;
    Ok(emit_fragment_root_with(
        &program,
        &io_for(&program)?,
        &root,
        &[],
        &widths(),
    )?)
}

/// Slice 1A (#447) f16 `p1` copy + narrowed-EXEC `v_interp_p2_f16` (`dst != src2`).
/// Mirrored word-for-word in `crates/gfx10-spv/src/spirv/tests/half_interp.rs`.
fn compile_p1_copy_fragment() -> Result<SpirvModule> {
    let mut w = Vec::new();
    w.extend(p1ll(4, 0, 0, 0, 0));
    w.push(vop1(0x01, 5, 256 + 4)); // v_mov_b32 v5, v4
    w.extend(p1ll(8, 0, 1, 0, 0));
    w.push(vop1(0x01, 7, 256 + 8)); // v_mov_b32 v7, v8
    w.extend([vop1(0x01, 10, 255), KEPT << 16 | KEPT]); // v10 = [KEPT, KEPT]
    w.extend(p2(10, 0, 0, 0, 1, 5, false)); // v10.lo = half 0 (all_active, dst != src2)
    w.push(sop1(0x04, 12, EXEC_LO)); // s_mov_b64 s[12:13], exec
    w.push(vopc(0x11, 246, 6)); // v_cmpx_lt_f32 4.0, v6 (FragCoord.x > 4.0 -> x >= 4)
    w.extend(p2(10, 0, 1, 0, 1, 7, true)); // v10.hi = half 2 on x >= 4 (narrowed, dst != src2)
    w.push(sop1(0x04, EXEC_LO, 12)); // s_mov_b64 exec, s[12:13]
    w.extend(exp_inst(0, 0xF, [10, 10, 0, 0], true, true));
    w.push(S_ENDPGM);
    let program = build(&code(&w), false, 1)?;
    let root = RootBlock::layout(&[], false)?;
    Ok(emit_fragment_root_with(
        &program,
        &io_for(&program)?,
        &root,
        &[],
        &widths(),
    )?)
}

/// The oracle of RFC 0015 section 12.1 for one half at pixel `(x, y)`: the
/// exact value `v0 + i (v1 - v0) + j (v2 - v0)` rounded once (`single`) and the
/// per-step alternative the ISA does not describe (`stepped`).
pub(crate) fn oracle(table: &[f64], half: usize, x: u32, y: u32) -> (u32, u32) {
    let (p0, p1) = VERTEX_HALVES[half];
    let (v0, v1) = (value_of(table, p0), value_of(table, p1));
    let i = (f64::from(x) + 0.5) / f64::from(LEG);
    let j = (f64::from(y) + 0.5) / f64::from(LEG);
    // The delta of two vertex values is exact in f64 (and, for these vectors,
    // in f16); the weights are multiples of 1/16.
    let single = rne16(table, v0 + i * (v1 - v0) + j * (v1 - v0));
    let after_p1 = rne16(table, v0 + i * (v1 - v0));
    let stepped = rne16(table, value_of(table, after_p1) + j * (v1 - v0));
    (single, stepped)
}

/// Each refusal of RFC 0015 sections 9 and 11 that needs no device.
fn check_refusals() -> Result<usize> {
    fn what(r: Result<SpirvModule, ShaderError>) -> Result<&'static str> {
        match r {
            Err(ShaderError::Unsupported { what, .. }) => Ok(what),
            Err(e) => Err(anyhow!("expected a refusal, got {e}")),
            Ok(_) => Err(anyhow!("expected a refusal, got a module")),
        }
    }
    let root = RootBlock::layout(&[], false)?;
    let emit_raw = |words: &[u32], w: &ParamWidths| -> Result<Result<SpirvModule, ShaderError>> {
        let mut words = words.to_vec();
        words.extend(exp_inst(0, 0xF, [4, 4, 4, 4], false, true));
        words.push(S_ENDPGM);
        let program = build(&code(&words), false, 1)?;
        Ok(emit_fragment_root_with(
            &program,
            &io_for(&program)?,
            &root,
            &[],
            w,
        ))
    };
    let emit =
        |words: &[u32], w: &ParamWidths| -> Result<&'static str> { what(emit_raw(words, w)?) };
    let pair = |edit: &dyn Fn(&mut [u32; 2], &mut [u32; 2])| {
        let (mut a, mut b) = (p1ll(4, 0, 0, 0, 0), p2(4, 0, 0, 0, 1, 4, false));
        edit(&mut a, &mut b);
        let mut w = a.to_vec();
        w.extend(b);
        w
    };
    let mode = |m: u32| {
        let mut w = pair(&|_, _| {});
        w.push(m);
        w
    };
    let mut lv = p1lv(4, 0, 0, 5).to_vec();
    lv.extend(p2(4, 0, 0, 0, 1, 4, false));
    let f32_pair = vec![vintrp(0, 4, 0, 0, 0), vintrp(1, 4, 0, 0, 1)];
    let flat_p0 = vec![vintrp(2, 4, 0, 0, 2)];
    let flat_p10 = vec![vintrp(2, 4, 0, 0, 0)];
    let mut orphan = vec![vop1(0x01, 5, 240)];
    orphan.extend(p2(4, 0, 0, 0, 1, 5, false));
    let half = widths();
    emit_raw(&flat_p0, &half)?.map_err(|e| anyhow!("F3 flat half mov refused: {e}"))?;
    let mut n = 0;
    for (words, w, want) in [
        (
            pair(&|_, _| {}),
            ParamWidths::default(),
            "interp f16 on a 32-bit row",
        ),
        (f32_pair, half.clone(), "interp f32 on a 16-bit row"),
        (flat_p10, half.clone(), "interp mov vertex"),
        (
            pair(&|a, b| {
                *a = p1ll(4, 0, 2, 0, 0);
                *b = p2(4, 0, 2, 0, 1, 4, false);
            }),
            half.clone(),
            "interp f16 channel",
        ),
        (lv, half.clone(), "interp p1lv"),
        (
            pair(&|_, b| b[1] |= 1 << 29),
            half.clone(),
            "interp f16 modifier",
        ),
        (
            pair(&|_, b| b[0] |= 1 << 15),
            half.clone(),
            "interp f16 modifier",
        ),
        (mode(0xBFA4_0004), half.clone(), "interp f16 round mode"),
        (mode(0xBFA5_0000), half.clone(), "interp f16 round mode"),
        (orphan, half.clone(), "unpaired interp p2"),
        (
            pair(&|_, b| b[1] |= 1 << 8),
            half.clone(),
            "interp attribute mismatch",
        ),
    ] {
        let got = emit(&words, &w)?;
        ensure!(got == want, "refusal `{got}`, expected `{want}`");
        n += 1;
    }
    Ok(n)
}

fn half_at(bytes: &[u8], target: usize, x: u32, y: u32, channel: usize) -> u32 {
    let base = target * (SIZE * SIZE * TEXEL_BYTES) as usize
        + (y * SIZE * TEXEL_BYTES + x * TEXEL_BYTES) as usize
        + 2 * channel;
    u32::from(u16::from_le_bytes([bytes[base], bytes[base + 1]]))
}

/// Draw the triangle through `gpu`, read both targets back and check the exact
/// and tolerance tiers. Returns the summary printed after the F1 summary.
pub fn run(gpu: &dyn HostGpu) -> Result<String> {
    let refusals = check_refusals()?;
    let table = magnitudes();
    // Self-check of the oracle against the RFC's section 12.2 table.
    let want_single = [0x3C03, 0x3555, 0x3C01, 0xC003];
    let want_stepped = [0x3C04, 0x3555, 0x3C00, 0xC004];
    for half in 0..4 {
        ensure!(
            oracle(&table, half, 1, 1) == (want_single[half], want_stepped[half]),
            "the oracle disagrees with RFC 0015 section 12.2 for half {half}"
        );
    }
    let vs = compile_vertex()?;
    let fs = compile_fragment()?;
    let format = Format::R16G16B16A16Float;
    let colour = SubresourceRange::single(TextureAspect::Color);

    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[]))?;
    let elements = [
        VertexElement::new(0, 0, 0, VertexFormat::Float32x2),
        VertexElement::new(1, 0, 8, VertexFormat::Float32x2),
    ];
    let targets = [RenderTargetState::new(format); TARGETS];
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

    // Position (NDC; y = -1 is the top row) then the two dwords of packed
    // vertex halves, as float bit patterns.
    let pack = |sel: fn(&(u32, u32)) -> u32| {
        let h = VERTEX_HALVES.map(|v| sel(&v));
        [h[0] | h[1] << 16, h[2] | h[3] << 16]
    };
    let (p0, p1) = (pack(|v| v.0), pack(|v| v.1));
    let leg = -1.0 + 2.0 * LEG as f32 / SIZE as f32;
    let vertices: [([f32; 2], [u32; 2]); 3] =
        [([-1.0, -1.0], p0), ([leg, -1.0], p1), ([-1.0, leg], p1)];
    let mut vbytes = Vec::new();
    for (pos, halves) in &vertices {
        for f in pos {
            vbytes.extend(f.to_le_bytes());
        }
        for d in halves {
            vbytes.extend(d.to_le_bytes());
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

    let mut textures = Vec::new();
    let mut views = Vec::new();
    for _ in 0..TARGETS {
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
    let target_bytes = u64::from(SIZE * SIZE * TEXEL_BYTES);
    let readback = gpu.create_buffer(
        &BufferDesc::new(target_bytes * TARGETS as u64, BufferUsage::STAGING)
            .in_memory(MemoryClass::Readback),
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
            stride: 16,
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
                row_pitch: TEXEL_BYTES * SIZE,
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

    let mut bytes = vec![0u8; (target_bytes * TARGETS as u64) as usize];
    {
        let mut win = gpu.map_buffer(readback, 0, bytes.len() as u64)?;
        win.read(0, &mut bytes)?;
        gpu.unmap_buffer(win);
    }

    // The exact tier: pixel (1, 1) of every half is the oracle's single
    // rounding, and not the per-step one where the two differ.
    let mut at_1_1 = [0u32; 4];
    for (half, slot) in at_1_1.iter_mut().enumerate() {
        let (single, stepped) = oracle(&table, half, 1, 1);
        let got = half_at(&bytes, 0, 1, 1, half);
        ensure!(
            got == single,
            "half {half} at pixel (1,1): {got:#06x}, expected {single:#06x} (one rounding){}",
            if got == stepped && stepped != single {
                " - the per-step rounding"
            } else {
                ""
            }
        );
        *slot = got;
    }
    // Every pixel inside the triangle (28 of them): the constant half and the
    // kept halves are exact, the rest within one f16 ulp of the oracle.
    let (mut pixels, mut exact, mut within_one) = (0, 0, 0);
    let mut worst = 0u32;
    for y in 0..LEG {
        for x in 0..LEG - 1 - y {
            pixels += 1;
            ensure!(
                half_at(&bytes, 0, x, y, 1) == 0x3555,
                "constant half at pixel ({x},{y}): {:#06x}",
                half_at(&bytes, 0, x, y, 1)
            );
            ensure!(
                half_at(&bytes, 1, x, y, 1) == KEPT && half_at(&bytes, 1, x, y, 2) == KEPT,
                "kept half at pixel ({x},{y}): {:#06x} {:#06x}",
                half_at(&bytes, 1, x, y, 1),
                half_at(&bytes, 1, x, y, 2)
            );
            ensure!(
                half_at(&bytes, 1, x, y, 0) == half_at(&bytes, 0, x, y, 0)
                    && half_at(&bytes, 1, x, y, 3) == half_at(&bytes, 0, x, y, 1),
                "the kept-half pairs disagree with the four-pair row at pixel ({x},{y})"
            );
            for half in 0..4 {
                let (single, _) = oracle(&table, half, x, y);
                let got = half_at(&bytes, 0, x, y, half);
                let off = got.abs_diff(single);
                ensure!(
                    off <= 1,
                    "half {half} at pixel ({x},{y}): {got:#06x}, oracle {single:#06x} (more than one ulp)"
                );
                worst = worst.max(off);
                exact += usize::from(off == 0);
                within_one += 1;
            }
        }
    }
    ensure!(pixels == 28, "{pixels} pixels checked, expected 28");

    let rtz_fs = compile_rtz_fragment()?;
    let rtz_targets = [RenderTargetState::new(format)];
    let rtz_pipeline = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: sig,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs.words), "main"),
        fragment: ShaderDesc::new(
            ShaderStage::Fragment,
            ShaderCode::Spirv(&rtz_fs.words),
            "main",
        ),
        vertices: &elements,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &rtz_targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    })?;
    let rtz_list = gpu.create_command_list(CommandListKind::Graphics)?;
    gpu.begin_command_list(rtz_list)?;
    gpu.barriers(
        rtz_list,
        &[Barrier::texture(
            textures[0],
            colour,
            ResourceState::CopySource,
            ResourceState::RenderTarget,
        )],
    )?;
    gpu.begin_render_pass(
        rtz_list,
        &RenderPassDesc::color(&[ColorAttachment::clear(views[0], [0.0; 4])]),
    )?;
    gpu.set_viewports(rtz_list, &[Viewport::new(0.0, 0.0, side, side)])?;
    gpu.set_scissors(rtz_list, &[ScissorRect::new(0, 0, SIZE, SIZE)])?;
    gpu.bind_graphics_pipeline(rtz_list, rtz_pipeline)?;
    gpu.set_vertex_buffers(
        rtz_list,
        0,
        &[VertexBufferView {
            buffer: vbuf,
            offset: 0,
            stride: 16,
            size: vbytes.len() as u64,
        }],
    )?;
    gpu.draw(rtz_list, DrawArgs::new(3))?;
    gpu.end_render_pass(rtz_list)?;
    gpu.barriers(
        rtz_list,
        &[Barrier::texture(
            textures[0],
            colour,
            ResourceState::RenderTarget,
            ResourceState::CopySource,
        )],
    )?;
    gpu.copy_texture_to_buffer(
        rtz_list,
        &BufferTextureCopy {
            buffer: readback,
            buffer_offset: 0,
            row_pitch: TEXEL_BYTES * SIZE,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: textures[0],
                subresource: colour,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(SIZE, SIZE),
        },
    )?;
    gpu.end_command_list(rtz_list)?;
    gpu.submit(&SubmitDesc::new(&[rtz_list]).signalling(fence, 2))?;
    gpu.wait_fence(fence, 2, Some(DEADLINE_NS))?;
    let mut rtz_bytes = vec![0u8; target_bytes as usize];
    {
        let mut win = gpu.map_buffer(readback, 0, target_bytes)?;
        win.read(0, &mut rtz_bytes)?;
        gpu.unmap_buffer(win);
    }
    let (v0, v1) = (
        value_of(&table, VERTEX_HALVES[2].0),
        value_of(&table, VERTEX_HALVES[2].1),
    );
    let mut rtz_exact_pixels = 0;
    let mut rtz_at_1_1 = [0u32; 4];
    for y in 0..LEG {
        for x in 0..LEG - 1 - y {
            let i = (f64::from(x) + 0.5) / f64::from(LEG);
            let j = (f64::from(y) + 0.5) / f64::from(LEG);
            let exact_val = v0 + (i + j) * (v1 - v0);
            let want_rtz = rtz16(&table, exact_val);
            let want_rne = rne16(&table, exact_val);
            let r = half_at(&rtz_bytes, 0, x, y, 0);
            let g = half_at(&rtz_bytes, 0, x, y, 1);
            let b = half_at(&rtz_bytes, 0, x, y, 2);
            let a = half_at(&rtz_bytes, 0, x, y, 3);
            ensure!(
                g == KEPT && b == KEPT,
                "RTZ kept/dead-p1-overwrite at ({x},{y}): {g:#06x} {b:#06x}"
            );
            ensure!(
                r.abs_diff(want_rtz) <= 1 && a.abs_diff(want_rne) <= 1,
                "RTZ/RNE mismatch at ({x},{y}): rtz={r:#06x} (want {want_rtz:#06x}), rne={a:#06x} (want {want_rne:#06x})"
            );
            if (x, y) == (1, 1) || (x, y) == (5, 1) {
                ensure!(
                    r == want_rtz && a == want_rne && r != a,
                    "RTZ vs RNE tie/fraction at ({x},{y}): rtz={r:#06x} (want {want_rtz:#06x}), rne={a:#06x} (want {want_rne:#06x})"
                );
            }
            if (x, y) == (1, 1) {
                rtz_at_1_1 = [r, g, b, a];
            }
            rtz_exact_pixels += 1;
        }
    }
    ensure!(
        rtz_exact_pixels == 28,
        "{rtz_exact_pixels} RTZ pixels checked"
    );

    gpu.wait_idle()?;
    gpu.destroy_command_list(rtz_list);
    gpu.destroy_graphics_pipeline(rtz_pipeline);

    let copy_fs = compile_p1_copy_fragment()?;
    let copy_pipeline = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: sig,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs.words), "main"),
        fragment: ShaderDesc::new(
            ShaderStage::Fragment,
            ShaderCode::Spirv(&copy_fs.words),
            "main",
        ),
        vertices: &elements,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &rtz_targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    })?;
    let copy_list = gpu.create_command_list(CommandListKind::Graphics)?;
    gpu.begin_command_list(copy_list)?;
    gpu.barriers(
        copy_list,
        &[Barrier::texture(
            textures[0],
            colour,
            ResourceState::CopySource,
            ResourceState::RenderTarget,
        )],
    )?;
    gpu.begin_render_pass(
        copy_list,
        &RenderPassDesc::color(&[ColorAttachment::clear(views[0], [0.0; 4])]),
    )?;
    gpu.set_viewports(copy_list, &[Viewport::new(0.0, 0.0, side, side)])?;
    gpu.set_scissors(copy_list, &[ScissorRect::new(0, 0, SIZE, SIZE)])?;
    gpu.bind_graphics_pipeline(copy_list, copy_pipeline)?;
    gpu.set_vertex_buffers(
        copy_list,
        0,
        &[VertexBufferView {
            buffer: vbuf,
            offset: 0,
            stride: 16,
            size: vbytes.len() as u64,
        }],
    )?;
    gpu.draw(copy_list, DrawArgs::new(3))?;
    gpu.end_render_pass(copy_list)?;
    gpu.barriers(
        copy_list,
        &[Barrier::texture(
            textures[0],
            colour,
            ResourceState::RenderTarget,
            ResourceState::CopySource,
        )],
    )?;
    gpu.copy_texture_to_buffer(
        copy_list,
        &BufferTextureCopy {
            buffer: readback,
            buffer_offset: 0,
            row_pitch: TEXEL_BYTES * SIZE,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: textures[0],
                subresource: colour,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(SIZE, SIZE),
        },
    )?;
    gpu.end_command_list(copy_list)?;
    gpu.submit(&SubmitDesc::new(&[copy_list]).signalling(fence, 3))?;
    gpu.wait_fence(fence, 3, Some(DEADLINE_NS))?;
    let mut copy_bytes = vec![0u8; target_bytes as usize];
    {
        let mut win = gpu.map_buffer(readback, 0, target_bytes)?;
        win.read(0, &mut copy_bytes)?;
        gpu.unmap_buffer(win);
    }
    let mut copy_pixels = 0usize;
    let mut copy_at_1_1 = [0u32; 2];
    let mut copy_at_5_1 = [0u32; 2];
    for y in 0..LEG {
        for x in 0..LEG - 1 - y {
            let r = half_at(&copy_bytes, 0, x, y, 0);
            let g = half_at(&copy_bytes, 0, x, y, 1);
            let (want_0, _) = oracle(&table, 0, x, y);
            ensure!(
                r.abs_diff(want_0) <= 1,
                "p1-copy half 0 at ({x},{y}): {r:#06x} vs {want_0:#06x}"
            );
            if x < 4 {
                ensure!(
                    g == KEPT,
                    "p1-copy kept hi on x < 4 at ({x},{y}): {g:#06x} != {KEPT:#06x}"
                );
            } else {
                let (want_2, _) = oracle(&table, 2, x, y);
                ensure!(
                    g.abs_diff(want_2) <= 1,
                    "p1-copy half 2 at ({x},{y}): {g:#06x} vs {want_2:#06x}"
                );
            }
            if (x, y) == (1, 1) {
                copy_at_1_1 = [r, g];
                ensure!(
                    r == want_0 && g == KEPT,
                    "p1-copy (1,1) {copy_at_1_1:#x?} != [{want_0:#06x}, {KEPT:#06x}]"
                );
            }
            if (x, y) == (5, 1) {
                copy_at_5_1 = [r, g];
            }
            copy_pixels += 1;
        }
    }
    ensure!(copy_pixels == 28, "{copy_pixels} p1-copy pixels checked");

    gpu.wait_idle()?;
    gpu.destroy_command_list(copy_list);
    gpu.destroy_graphics_pipeline(copy_pipeline);

    // Draw 4 (#484 SW-B1): fresh scratch VGPRs (>= hardware_vgprs(4)) packed via
    // p1ll -> p2 (.lo + .hi), single-half v_add_f16 -> v_fma_mixlo_f16, and v_fma_mixhi_f16.
    let fresh_fs = compile_fresh_vgpr_half_live_fragment()?;
    let fresh_pipeline = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: sig,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs.words), "main"),
        fragment: ShaderDesc::new(
            ShaderStage::Fragment,
            ShaderCode::Spirv(&fresh_fs.words),
            "main",
        ),
        vertices: &elements,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets[..1],
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    })?;
    let fresh_list = gpu.create_command_list(CommandListKind::Graphics)?;
    gpu.begin_command_list(fresh_list)?;
    gpu.barriers(
        fresh_list,
        &[Barrier::texture(
            textures[0],
            colour,
            ResourceState::CopySource,
            ResourceState::RenderTarget,
        )],
    )?;
    gpu.begin_render_pass(
        fresh_list,
        &RenderPassDesc::color(&[ColorAttachment::clear(views[0], [0.0; 4])]),
    )?;
    gpu.set_viewports(fresh_list, &[Viewport::new(0.0, 0.0, side, side)])?;
    gpu.set_scissors(fresh_list, &[ScissorRect::new(0, 0, SIZE, SIZE)])?;
    gpu.bind_graphics_pipeline(fresh_list, fresh_pipeline)?;
    gpu.set_vertex_buffers(
        fresh_list,
        0,
        &[VertexBufferView {
            buffer: vbuf,
            offset: 0,
            stride: 16,
            size: vbytes.len() as u64,
        }],
    )?;
    gpu.draw(fresh_list, DrawArgs::new(3))?;
    gpu.end_render_pass(fresh_list)?;
    gpu.barriers(
        fresh_list,
        &[Barrier::texture(
            textures[0],
            colour,
            ResourceState::RenderTarget,
            ResourceState::CopySource,
        )],
    )?;
    gpu.copy_texture_to_buffer(
        fresh_list,
        &BufferTextureCopy {
            buffer: readback,
            buffer_offset: 0,
            row_pitch: TEXEL_BYTES * SIZE,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: textures[0],
                subresource: colour,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(SIZE, SIZE),
        },
    )?;
    gpu.end_command_list(fresh_list)?;
    gpu.submit(&SubmitDesc::new(&[fresh_list]).signalling(fence, 4))?;
    gpu.wait_fence(fence, 4, Some(DEADLINE_NS))?;
    let mut fresh_bytes = vec![0u8; target_bytes as usize];
    {
        let mut win = gpu.map_buffer(readback, 0, target_bytes)?;
        win.read(0, &mut fresh_bytes)?;
        gpu.unmap_buffer(win);
    }
    let mut fresh_pixels = 0usize;
    let exp_hi = rne16(&table, half_to_f32(&table, 0x3555) as f64 + 0.5);
    for y in 0..SIZE {
        for x in 0..SIZE {
            if x + y > 6 {
                continue;
            }
            fresh_pixels += 1;
            let ch0 = half_at(&fresh_bytes, 0, x, y, 0);
            let ch1 = half_at(&fresh_bytes, 0, x, y, 1);
            let ch2 = half_at(&fresh_bytes, 0, x, y, 2);
            let ch3 = half_at(&fresh_bytes, 0, x, y, 3);
            let want0 = oracle(&table, 0, x, y).0;
            if x == 1 && y == 1 && ch0 != want0 {
                return Err(anyhow!(
                    "f16interp fresh-vgpr pixel (1,1) ch0 = 0x{ch0:04x}, expected 0x{want0:04x}"
                ));
            }
            if ch0.abs_diff(want0) > 1 {
                return Err(anyhow!(
                    "f16interp fresh-vgpr pixel ({x},{y}) ch0 = 0x{ch0:04x} outside 1 ulp of 0x{want0:04x}"
                ));
            }
            if ch1 != 0x3555 {
                return Err(anyhow!(
                    "f16interp fresh-vgpr pixel ({x},{y}) ch1 = 0x{ch1:04x}, expected 0x3555"
                ));
            }
            let sum_lo = rne16(
                &table,
                (half_to_f32(&table, ch0) + half_to_f32(&table, ch1)) as f64,
            );
            let exp_lo = rne16(&table, half_to_f32(&table, sum_lo) as f64 + 0.5);
            if ch2 != exp_lo {
                return Err(anyhow!(
                    "f16interp fresh-vgpr pixel ({x},{y}) ch2 = 0x{ch2:04x}, expected 0x{exp_lo:04x}"
                ));
            }
            if ch3 != exp_hi {
                return Err(anyhow!(
                    "f16interp fresh-vgpr pixel ({x},{y}) ch3 = 0x{ch3:04x}, expected 0x{exp_hi:04x}"
                ));
            }
        }
    }
    gpu.wait_idle()?;
    gpu.destroy_command_list(fresh_list);
    gpu.destroy_graphics_pipeline(fresh_pipeline);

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
    let hex = |v: &[u32]| {
        v.iter()
            .map(|x| format!("{x:#06x}"))
            .collect::<Vec<_>>()
            .join(",")
    };
    Ok(format!(
        "F2 f16 interpolation: pixel (1,1) halves [{}] exact (per-step rounding would give [{}]), constant half and kept halves exact at {pixels} pixels, tolerance tier {within_one} halves within 1 ulp ({exact} exact, worst {worst} ulp), RTZ+dead-p1-overwrite (1,1) [{}] exact across {rtz_exact_pixels} pixels, p1-copy+narrowed-p2 (1,1) [{}] (5,1) [{}] across {copy_pixels} pixels, fresh-vgpr half-live exact across {fresh_pixels} pixels, {refusals} refusals by name",
        hex(&at_1_1),
        hex(&want_stepped),
        hex(&rtz_at_1_1),
        hex(&copy_at_1_1),
        hex(&copy_at_5_1),
    ))
}
