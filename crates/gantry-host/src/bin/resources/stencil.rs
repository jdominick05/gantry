//! Stencil tests, `resources --vkhost` (D3D12's `DEPTH_STENCIL_DESC` and
//! `OMSetStencilRef`): `DepthState::stencil` on a graphics pipeline and
//! `HostGpu::set_stencil_reference`, on a real device and read back exactly.
//!
//! An 8x4 `R8G8B8A8Unorm` target cleared to a known colour and a
//! depth/stencil attachment cleared to stencil 0 take a script of scissored
//! full-screen draws through eleven pipelines. Marking draws write the
//! stencil plane only (their colour write mask is empty); testing draws colour
//! the pixels whose stencil equals the reference. A CPU model of the stencil
//! test applies the same script to a 32-byte stencil plane, and the readback
//! of the colour target equals the model's colours byte for byte, so a
//! pixel's colour says which stencil value it held:
//!
//! - `Replace` with references 1, 2 and 3 over overlapping regions, one
//!   pipeline, the reference changed between draws (some set before the
//!   pipeline is bound, some after); the first `Replace` of the list reads
//!   the list's initial reference, 0 (the `Invert` before it does not read
//!   the reference);
//! - a write mask of `0xf0` (`Replace` of `0xab` stores `0xa0`);
//! - `Invert`, `IncrementClamp`, `DecrementWrap` and `IncrementWrap`;
//! - a failing stencil test applies the fail op (`Never` with `Replace`), and
//!   a passing stencil test with a failing depth test applies the depth-fail
//!   op (`Always` with `Replace` under a `Never` depth compare), neither the
//!   pass op;
//! - testing draws with `Equal` at seven references through one pipeline, and
//!   two with read masks (`0xf0` against `0xa5`, `0x03` against `0x03`);
//!   pixels no testing draw matches keep the clear colour;
//! - named refusals: a stencil state on a pipeline with no depth attachment
//!   and on one with a depth-only format, and a reference on a compute list
//!   and on a list that is not recording.
//!
//! A named `SKIPPED:` line stands in where the device offers no
//! depth/stencil format.

use anyhow::{ensure, Result};
use gantry_host_api::command::{
    Barrier, ColorAttachment, CommandListKind, DepthAttachment, DrawArgs, Extent3, LoadOp,
    RenderPassDesc, RootConstants, ScissorRect, StoreOp, SubmitDesc, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::CompareOp;
use gantry_host_api::pipeline::{
    ColorWriteMask, DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState,
    RenderTargetState, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
    StencilFaceState, StencilOp, StencilState, VertexElement, VertexFormat,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::{CommandListId, GpuError, GpuResult, HostGpu};

use super::vkhost::{at, fill, read, rows, spirv, DEADLINE_NS};

const WIDTH: u32 = 8;
const HEIGHT: u32 = 4;
/// The target's clear colour: a pixel no testing draw colours keeps it.
const CLEAR: [u8; 4] = [51, 102, 204, 85];

/// The device's depth/stencil format for these demos: the first of
/// `D32FloatS8Uint` and `D24UnormS8Uint` a texture can be created in as a
/// depth/stencil attachment, or `None`.
pub fn stencil_format(host: &dyn HostGpu) -> Option<Format> {
    [Format::D32FloatS8Uint, Format::D24UnormS8Uint]
        .into_iter()
        .find(|&format| {
            let usage = TextureUsage {
                depth_stencil: true,
                ..TextureUsage::NONE
            };
            match host.create_texture(&TextureDesc::texture_2d(4, 4, format, usage)) {
                Ok(texture) => {
                    host.destroy_texture(texture);
                    true
                }
                Err(_) => false,
            }
        })
}

/// One pipeline's stencil and depth state, as the model reads it.
#[derive(Clone, Copy)]
struct Kind {
    compare: CompareOp,
    fail: StencilOp,
    pass: StencilOp,
    depth_fail: StencilOp,
    read_mask: u8,
    write_mask: u8,
    /// A depth test that no fragment passes (`CompareOp::Never`).
    depth_never: bool,
    /// Whether the pipeline writes colour (a testing draw) or only stencil.
    colour: bool,
}

impl Kind {
    /// An always-passing draw whose pass op is `op`, writing no colour.
    const fn marks(op: StencilOp) -> Self {
        Self {
            compare: CompareOp::Always,
            fail: StencilOp::Keep,
            pass: op,
            depth_fail: StencilOp::Keep,
            read_mask: 0xff,
            write_mask: 0xff,
            depth_never: false,
            colour: false,
        }
    }

    /// A colouring draw that keeps the stencil plane and passes where
    /// `(reference & read_mask) == (stored & read_mask)`.
    const fn equals(read_mask: u8) -> Self {
        Self {
            compare: CompareOp::Equal,
            read_mask,
            colour: true,
            ..Self::marks(StencilOp::Keep)
        }
    }

    fn state(&self) -> StencilState {
        StencilState::new(
            StencilFaceState::keep()
                .with_compare(self.compare)
                .with_fail(self.fail)
                .with_pass(self.pass)
                .with_depth_fail(self.depth_fail),
        )
        .with_masks(self.read_mask, self.write_mask)
    }

    fn depth(&self) -> DepthState {
        let depth = if self.depth_never {
            DepthState {
                test: true,
                write: false,
                compare: CompareOp::Never,
                stencil: None,
                depth_bounds_test: false,
            }
        } else {
            DepthState::disabled()
        };
        depth.with_stencil(self.state())
    }
}

const REPLACE: usize = 0;
const REPLACE_HIGH: usize = 1;
const INVERT: usize = 2;
const INCREMENT_CLAMP: usize = 3;
const DECREMENT_WRAP: usize = 4;
const INCREMENT_WRAP: usize = 5;
const FAILS: usize = 6;
const DEPTH_FAILS: usize = 7;
const EQUAL: usize = 8;
const EQUAL_HIGH: usize = 9;
const EQUAL_LOW: usize = 10;

fn kinds() -> [Kind; 11] {
    [
        Kind::marks(StencilOp::Replace),
        Kind {
            write_mask: 0xf0,
            ..Kind::marks(StencilOp::Replace)
        },
        Kind::marks(StencilOp::Invert),
        Kind::marks(StencilOp::IncrementClamp),
        Kind::marks(StencilOp::DecrementWrap),
        Kind::marks(StencilOp::IncrementWrap),
        // The stencil test never passes: only the fail op acts.
        Kind {
            compare: CompareOp::Never,
            fail: StencilOp::Replace,
            pass: StencilOp::Invert,
            depth_fail: StencilOp::Zero,
            ..Kind::marks(StencilOp::Keep)
        },
        // The stencil test passes and the depth test never does: only the
        // depth-fail op acts.
        Kind {
            pass: StencilOp::Invert,
            depth_fail: StencilOp::Replace,
            depth_never: true,
            ..Kind::marks(StencilOp::Keep)
        },
        Kind::equals(0xff),
        Kind::equals(0xf0),
        Kind::equals(0x03),
    ]
}

/// One scissored full-screen draw.
struct Step {
    kind: usize,
    /// `Some(r)` calls `set_stencil_reference(r)` first (before the pipeline
    /// bind when `before_bind`, after it otherwise); `None` leaves the
    /// list's current reference.
    reference: Option<u32>,
    before_bind: bool,
    rect: (i32, i32, u32, u32),
    /// The colour a testing draw writes.
    colour: [u8; 4],
}

fn step(kind: usize, reference: Option<u32>, rect: (i32, i32, u32, u32)) -> Step {
    Step {
        kind,
        reference,
        before_bind: reference.is_some_and(|reference| reference % 2 == 1),
        rect,
        colour: [0; 4],
    }
}

/// The script; the model and the device both run it.
fn script() -> Vec<Step> {
    let mut steps = vec![
        // The list's reference starts at 0: pixel (7, 0) goes to 0xff and
        // back to 0 with no reference ever set (no later draw touches it).
        step(INVERT, None, (7, 0, 1, 1)),
        step(REPLACE, None, (7, 0, 1, 1)),
        // One pipeline, three references, overlapping regions.
        step(REPLACE, Some(1), (0, 0, 4, 2)),
        step(REPLACE, Some(2), (4, 1, 4, 3)),
        step(REPLACE, Some(3), (3, 1, 2, 1)),
        // A write mask: 0xab & 0xf0 stored over 0.
        step(REPLACE_HIGH, Some(0xab), (0, 2, 2, 1)),
        // The other ops, on pixels no region above touched.
        step(INVERT, Some(0), (4, 0, 2, 1)),
        step(INCREMENT_CLAMP, Some(0), (4, 0, 2, 1)),
        step(DECREMENT_WRAP, Some(0), (5, 0, 1, 1)),
        step(INCREMENT_WRAP, Some(0), (6, 0, 1, 1)),
        // The fail op and the depth-fail op, each with a distinct reference.
        step(FAILS, Some(9), (0, 3, 1, 1)),
        step(DEPTH_FAILS, Some(7), (1, 3, 1, 1)),
    ];
    // Testing draws: one pipeline, a reference each, a colour each.
    let tests: [(u32, [u8; 4]); 7] = [
        (1, [250, 0, 0, 255]),
        (2, [0, 250, 0, 255]),
        (3, [0, 0, 250, 255]),
        (7, [250, 250, 0, 255]),
        (9, [0, 250, 250, 255]),
        (0xfe, [250, 0, 250, 255]),
        (0xff, [250, 250, 250, 255]),
    ];
    for (reference, colour) in tests {
        steps.push(Step {
            colour,
            ..step(EQUAL, Some(reference), (0, 0, WIDTH, HEIGHT))
        });
    }
    // Read masks: only the high nibble of 0xa5 against the stored high
    // nibble, and only two bits of 3.
    steps.push(Step {
        colour: [120, 60, 0, 255],
        ..step(EQUAL_HIGH, Some(0xa5), (0, 0, WIDTH, HEIGHT))
    });
    steps.push(Step {
        colour: [0, 60, 120, 255],
        ..step(EQUAL_LOW, Some(3), (0, 0, WIDTH, HEIGHT))
    });
    steps
}

fn apply(op: StencilOp, stored: u8, reference: u8) -> u8 {
    match op {
        StencilOp::Keep => stored,
        StencilOp::Zero => 0,
        StencilOp::Replace => reference,
        StencilOp::IncrementClamp => stored.saturating_add(1),
        StencilOp::DecrementClamp => stored.saturating_sub(1),
        StencilOp::Invert => !stored,
        StencilOp::IncrementWrap => stored.wrapping_add(1),
        StencilOp::DecrementWrap => stored.wrapping_sub(1),
    }
}

fn passes(compare: CompareOp, reference: u8, stored: u8) -> bool {
    match compare {
        CompareOp::Never => false,
        CompareOp::Less => reference < stored,
        CompareOp::Equal => reference == stored,
        CompareOp::LessEqual => reference <= stored,
        CompareOp::Greater => reference > stored,
        CompareOp::NotEqual => reference != stored,
        CompareOp::GreaterEqual => reference >= stored,
        CompareOp::Always => true,
    }
}

/// The stencil plane and colour target after `steps`, by D3D12's rules: the
/// comparison is `(reference & read_mask) op (stored & read_mask)`, the
/// outcome's op is applied under the write mask, and a colour is written only
/// where both tests pass.
fn model(steps: &[Step]) -> (Vec<u8>, Vec<[u8; 4]>) {
    let kinds = kinds();
    let mut stencil = vec![0u8; (WIDTH * HEIGHT) as usize];
    let mut colour = vec![CLEAR; (WIDTH * HEIGHT) as usize];
    let mut current = 0u32;
    for step in steps {
        if let Some(reference) = step.reference {
            current = reference;
        }
        let kind = kinds[step.kind];
        let reference = current as u8;
        let (x0, y0, w, h) = step.rect;
        for y in y0 as u32..y0 as u32 + h {
            for x in x0 as u32..x0 as u32 + w {
                let at = (y * WIDTH + x) as usize;
                let stored = stencil[at];
                let stencil_pass = passes(
                    kind.compare,
                    reference & kind.read_mask,
                    stored & kind.read_mask,
                );
                let op = if !stencil_pass {
                    kind.fail
                } else if kind.depth_never {
                    kind.depth_fail
                } else {
                    kind.pass
                };
                let new = apply(op, stored, reference);
                stencil[at] = (stored & !kind.write_mask) | (new & kind.write_mask);
                if stencil_pass && !kind.depth_never && kind.colour {
                    colour[at] = step.colour;
                }
            }
        }
    }
    (stencil, colour)
}

fn target_desc(format: Format, usage: TextureUsage) -> TextureDesc {
    TextureDesc::texture_2d(WIDTH, HEIGHT, format, usage)
}

pub fn run(host: &dyn HostGpu) -> Result<String> {
    use ResourceState::{Common, CopyDest, CopySource, DepthStencilWrite, RenderTarget};

    ensure!(
        host.features().stencil_reference,
        "Features::stencil_reference is false although VkHost implements it"
    );
    let Some(depth_format) = stencil_format(host) else {
        return Ok(
            "stencil: SKIPPED: the device has no depth/stencil attachment format".to_string(),
        );
    };

    let steps = script();
    let (stencil, expected) = model(&steps);
    // The model must exercise what the demo claims: every testing reference
    // matches a pixel, and some pixels no test matches.
    let coloured = expected.iter().filter(|&&pixel| pixel != CLEAR).count();
    ensure!(
        coloured > 0 && coloured < expected.len(),
        "the model colours {coloured} of {} pixels",
        expected.len()
    );
    for reference in [1u8, 2, 3, 7, 9, 0xfe, 0xff] {
        ensure!(
            stencil.contains(&reference),
            "the model never stores {reference:#x}: {stencil:?}"
        );
    }
    // The pixels each special draw leaves: the fail op's 9, the depth-fail
    // op's 7 (not the pass op's inverted value), the masked store's high
    // nibble, and the opening Invert/Replace round trip back to 0 at the
    // initial reference (the Replace is the first draw that reads it).
    let pixel = |x: u32, y: u32| stencil[(y * WIDTH + x) as usize];
    ensure!(
        (pixel(0, 3), pixel(1, 3), pixel(0, 2), pixel(7, 0)) == (9, 7, 0xa0, 0),
        "the model's special pixels are {stencil:?}"
    );

    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 4,
    }];
    let signature = host.create_root_signature(&RootSignatureDesc::new(&params))?;
    let members: [spirv::Member; 4] = [(0, 1), (4, 1), (8, 1), (12, 1)];
    let vertex_words = spirv::position(&members);
    let fragment_words = spirv::constant_colour(&members);
    let vertices = [VertexElement::new(0, 0, 0, VertexFormat::Float32x3)];
    let pipeline_for = |depth_format: Option<Format>, depth: DepthState, colour: bool| {
        let write_mask = if colour {
            ColorWriteMask::ALL
        } else {
            ColorWriteMask::NONE
        };
        let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm).with_write_mask(write_mask)];
        host.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: signature,
            vertex: ShaderDesc::new(
                ShaderStage::Vertex,
                ShaderCode::Spirv(&vertex_words),
                "main",
            ),
            fragment: ShaderDesc::new(
                ShaderStage::Fragment,
                ShaderCode::Spirv(&fragment_words),
                "main",
            ),
            vertices: &vertices,
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format,
            depth,
            raster: RasterState::default(),
            sample_count: 1,
        })
    };

    // A stencil state needs a stencil plane: refused by name with none, and
    // with a depth-only format, before anything is built.
    let stenciled = Kind::equals(0xff).depth();
    for format in [None, Some(Format::D32Float)] {
        let refused = pipeline_for(format, stenciled, true);
        ensure!(
            refused
                == Err(GpuError::InvalidArgument(
                    "stencil state without a stencil format"
                )),
            "a stencil state on {format:?}: {refused:?}"
        );
    }
    // The same pipeline without the stencil state is accepted on both.
    for format in [None, Some(Format::D32Float)] {
        host.destroy_graphics_pipeline(pipeline_for(format, DepthState::disabled(), true)?);
    }

    let pipelines = kinds()
        .iter()
        .map(|kind| pipeline_for(Some(depth_format), kind.depth(), kind.colour))
        .collect::<GpuResult<Vec<_>>>()?;

    let target = host.create_texture(
        &target_desc(
            Format::R8G8B8A8Unorm,
            TextureUsage {
                render_target: true,
                copy_source: true,
                ..TextureUsage::NONE
            },
        )
        .starting_in(RenderTarget),
    )?;
    let target_view =
        host.create_texture_view(&TextureViewDesc::level_zero(target, Format::R8G8B8A8Unorm))?;
    let depth = host.create_texture(
        &target_desc(
            depth_format,
            TextureUsage {
                depth_stencil: true,
                ..TextureUsage::NONE
            },
        )
        .starting_in(DepthStencilWrite),
    )?;
    let depth_view = host.create_texture_view(&TextureViewDesc::level_zero(depth, depth_format))?;

    let positions: [[f32; 3]; 3] = [[-1.0, -1.0, 0.0], [3.0, -1.0, 0.0], [-1.0, 3.0, 0.0]];
    let vertex_bytes: Vec<u8> = positions
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let vertex_size = vertex_bytes.len() as u64;
    let vertex_buffer = host.create_buffer(
        &BufferDesc::new(vertex_size, BufferUsage::VERTEX).in_memory(MemoryClass::Upload),
    )?;
    fill(host, vertex_buffer, &vertex_bytes)?;
    let row_bytes = u64::from(WIDTH) * 4;
    let readback_bytes = row_bytes * u64::from(HEIGHT);
    let readback = host.create_buffer(
        &BufferDesc::new(readback_bytes, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    fill(host, readback, &vec![0xee; readback_bytes as usize])?;

    let unorm = |rgba: [u8; 4]| rgba.map(|c| f32::from(c) / 255.0);
    let list = host.create_command_list(CommandListKind::Graphics)?;
    host.begin_command_list(list)?;
    let clear = [ColorAttachment::clear(target_view, unorm(CLEAR))];
    let attachment = DepthAttachment {
        view: depth_view,
        depth_load: LoadOp::Clear,
        depth_store: StoreOp::Discard,
        stencil_load: LoadOp::Clear,
        stencil_store: StoreOp::Discard,
        clear_depth: 1.0,
        clear_stencil: 0,
        read_only: false,
        stencil_read_only: None,
    };
    host.begin_render_pass(list, &RenderPassDesc::color(&clear).with_depth(attachment))?;
    host.set_viewports(
        list,
        &[Viewport::new(0.0, 0.0, WIDTH as f32, HEIGHT as f32)],
    )?;
    host.set_vertex_buffers(
        list,
        0,
        &[VertexBufferView {
            buffer: vertex_buffer,
            offset: 0,
            stride: 12,
            size: vertex_size,
        }],
    )?;
    for step in &steps {
        let pipeline = pipelines[step.kind];
        let set = |list: CommandListId| -> GpuResult<()> {
            match step.reference {
                Some(reference) => host.set_stencil_reference(list, reference),
                None => Ok(()),
            }
        };
        if step.before_bind {
            set(list)?;
        }
        host.bind_graphics_pipeline(list, pipeline)?;
        if !step.before_bind {
            set(list)?;
        }
        host.set_root_constants(
            list,
            RootConstants::new(0, &unorm(step.colour).map(f32::to_bits)),
        )?;
        let (x, y, w, h) = step.rect;
        host.set_scissors(list, &[ScissorRect::new(x, y, w, h)])?;
        host.draw(list, DrawArgs::new(3))?;
    }
    host.end_render_pass(list)?;
    host.barriers(
        list,
        &[
            Barrier::texture(
                target,
                SubresourceRange::single(TextureAspect::Color),
                RenderTarget,
                CopySource,
            ),
            Barrier::buffer(readback, Common, CopyDest),
        ],
    )?;
    host.copy_texture_to_buffer(
        list,
        &rows(
            readback,
            0,
            row_bytes as u32,
            at(target, TextureAspect::Color, 0, 0, 0, 0),
            Extent3::texture_2d(WIDTH, HEIGHT),
        ),
    )?;
    host.end_command_list(list)?;
    let fence = host.create_fence(0)?;
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    host.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let got = read(host, readback, readback_bytes)?;
    for (index, want) in expected.iter().enumerate() {
        let pixel = &got[index * 4..index * 4 + 4];
        ensure!(
            pixel == want,
            "stencil pixel ({}, {}): got {pixel:?}, expected {want:?} (stencil {:#04x})\nmodel stencil {stencil:?}",
            index as u32 % WIDTH,
            index as u32 / WIDTH,
            stencil[index],
        );
    }

    // The reference is graphics list state: refused by name elsewhere.
    host.destroy_fence(fence);
    host.destroy_command_list(list);
    let wrong_kind = GpuError::InvalidArgument("command list kind does not allow this");
    let compute = host.create_command_list(CommandListKind::Compute)?;
    host.begin_command_list(compute)?;
    let refused = host.set_stencil_reference(compute, 1);
    ensure!(
        refused == Err(wrong_kind),
        "a reference on a compute list: {refused:?}"
    );
    host.end_command_list(compute)?;
    let idle = host.create_command_list(CommandListKind::Graphics)?;
    let refused = host.set_stencil_reference(idle, 1);
    ensure!(
        refused == Err(GpuError::InvalidArgument("command list is not recording")),
        "a reference on a list that is not recording: {refused:?}"
    );
    host.destroy_command_list(idle);
    host.destroy_command_list(compute);

    host.destroy_buffer(readback);
    host.destroy_buffer(vertex_buffer);
    host.destroy_texture_view(depth_view);
    host.destroy_texture(depth);
    host.destroy_texture_view(target_view);
    host.destroy_texture(target);
    for pipeline in pipelines {
        host.destroy_graphics_pipeline(pipeline);
    }
    host.destroy_root_signature(signature);

    Ok(format!(
        "stencil: {} draws through {} pipelines on {depth_format:?} exact: {coloured} of {} pixels coloured by seven reference tests and two read-masked tests, {} unmarked pixels kept the clear colour, the first Replace read the initial reference 0, and a stencil state without a stencil plane is refused",
        steps.len(),
        kinds().len(),
        expected.len(),
        expected.len() - coloured,
    ))
}
