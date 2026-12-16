//! `gfxstage --nest-exit`: a pixel selection whose merge is the virtual
//! exit (#369), drawn whole-screen under four root-constant pairs.
//!
//! The fragment program is the pixel form of
//! `spirv/tests/cfg.rs`'s virtual-exit program (the words are
//! duplicated in `spirv/tests/graphics.rs`'s
//! `a_pixel_selection_whose_merge_is_the_virtual_exit_keeps_discard_and_export_exact`,
//! which runs the same words on the stage interpreter):
//!
//! ```text
//!   v0 = 1.0 ; s4 = 0 ; if (s0 == 0) goto B5 ;
//!   if (s1 == 0) goto Own ;
//!   do { s4 += 1; } while (s4 != 3) -> Shared ;
//!   Shared: exp mrt0 v0 done ;
//!   Own: v_cmpx_gt_f32 0.5, v0 ; exp null done ;
//!   B5: v0 = 0.0 -> Shared
//! ```
//!
//! The shared end (reached from the synthetic loop in one arm and
//! from the jump arm) exports; the own end (in block 1's arm)
//! discards every lane and keeps its own return. Only the shared
//! end branches to the returning synthetic merge. Draws: `(0, *)`
//! exports 0.0 (black, alpha 0) from the shared end, `(1, 1)` loops
//! to it and exports 1.0 (white), `(1, 0)` discards and the blue
//! clear survives. A full-screen triangle covers every pixel, so a
//! mismatch anywhere is a failure. Where the device lacks
//! `shaderDemoteToHelperInvocation` the section is skipped by name.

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
const SIZE: u32 = 8;
const DEADLINE_NS: u64 = 10_000_000_000;
/// The clear colour every draw starts from: blue, distinct from both
/// exports (0.0 and 1.0 in every channel).
const CLEAR: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

const fn exp_inst(
    target: u32,
    en: u32,
    v0: u32,
    v1: u32,
    v2: u32,
    v3: u32,
    compr: bool,
    done: bool,
    vm: bool,
) -> [u32; 2] {
    let w0 = 0xF800_0000
        | ((vm as u32) << 12)
        | ((done as u32) << 11)
        | ((compr as u32) << 10)
        | (target << 4)
        | en;
    let w1 = (v3 << 24) | (v2 << 16) | (v1 << 8) | v0;
    [w0, w1]
}

/// The fragment words, word for word as in
/// `spirv/tests/graphics.rs`'s `virtual_exit_pixel_words`.
fn fragment_words() -> Vec<u32> {
    let mut words = vec![
        vop1(0x01, 0, 242), // 0: v_mov_b32 v0, 1.0
        0xBE84_0380,        // 1: s_mov_b32 s4, 0
        0xBF06_8000,        // 2: B0: s_cmp_eq_u32 s0, 0
        0xBF85_0006,        // 3: s_cbranch_scc1 -> B5 (10)
        0xBF06_8001,        // 4: P: s_cmp_eq_u32 s1, 0
        0xBF85_0009,        // 5: s_cbranch_scc1 -> Own (15)
        0x8004_8104,        // 6: LH: s_add_u32 s4, s4, 1
        0xBF06_8304,        // 7: s_cmp_eq_u32 s4, 3
        0xBF85_0003,        // 8: s_cbranch_scc1 -> Shared (12)
        0xBF82_FFFC,        // 9: latch: s_branch -> LH (6)
        vop1(0x01, 0, 128), // 10: B5: v_mov_b32 v0, 0.0
        0xBF82_0000,        // 11: s_branch -> Shared (12)
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 0, 0, 0, 0, false, true, false)); // 12: Shared
    words.push(S_ENDPGM); // 14
    words.push(vopc(0x14, 240, 0)); // 15: Own: v_cmpx_gt_f32 0.5, v0 (false: EXEC empties)
    words.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, false, true, false)); // 16: exp null done
    words.push(S_ENDPGM); // 18
    words
}

fn compile_vertex() -> Result<SpirvModule> {
    let mut words = vec![
        vop1(0x01, 2, 128), // v_mov_b32 v2, 0.0
        vop1(0x01, 3, 242), // v_mov_b32 v3, 1.0
    ];
    words.extend_from_slice(&exp_inst(12, 0xF, 0, 1, 2, 3, false, true, false));
    words.push(S_ENDPGM);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&code, false, 1)?;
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
    // The same two-dword constants block as the fragment stage: one
    // root signature covers both stages, and the host requires each
    // module's push block to match it.
    let root = RootBlock::layout(&[RootShape::Constants(2)], false)?;
    Ok(emit_vertex_root(
        &program,
        &io,
        &root,
        &[],
        VertexOptions::default(),
    )?)
}

fn compile_fragment() -> Result<SpirvModule> {
    let code: Vec<u8> = fragment_words()
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let program = build(&code, false, 1)?;
    let io = Io {
        inputs: Vec::new(),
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
            "SKIPPED: gfxstage --nest-exit: device {device_name} lacks shaderDemoteToHelperInvocation"
        );
        drop(host);
        let errors = validation_errors();
        ensure!(errors == 0, "{errors} Vulkan validation error(s)");
        return Ok(());
    }
    let vs = compile_vertex()?;
    let fs = compile_fragment()?;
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

    // One triangle that covers the whole target.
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

    let target_bytes = u64::from(SIZE * SIZE * 4);
    let mut summary = Vec::new();
    let mut pixels_checked = 0u32;
    for (s0, s1, expected) in [
        (0u32, 0u32, [0u8, 0, 0, 0]),
        (0, 1, [0, 0, 0, 0]),
        (1, 0, [0, 0, 255, 255]),
        (1, 1, [255, 255, 255, 255]),
    ] {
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
        let readback = gpu.create_buffer(
            &BufferDesc::new(target_bytes, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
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
            &RenderPassDesc::color(&[ColorAttachment::clear(view, CLEAR)]),
        )?;
        let side = SIZE as f32;
        gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, side, side)])?;
        gpu.set_scissors(list, &[ScissorRect::new(0, 0, SIZE, SIZE)])?;
        gpu.bind_graphics_pipeline(list, pipeline)?;
        gpu.set_root_constants(list, RootConstants::new(0, &[s0, s1]))?;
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
        gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
        gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

        let mut bytes = vec![0u8; target_bytes as usize];
        {
            let mut win = gpu.map_buffer(readback, 0, target_bytes)?;
            win.read(0, &mut bytes)?;
            gpu.unmap_buffer(win);
        }
        for (pixel, px) in bytes.chunks_exact(4).enumerate() {
            ensure!(
                px == expected,
                "draw (s0={s0}, s1={s1}) pixel {pixel}: {px:?}, expected {expected:?}"
            );
            pixels_checked += 1;
        }
        summary.push(format!("({s0},{s1})->{expected:?}"));

        gpu.wait_idle()?;
        gpu.destroy_fence(fence);
        gpu.destroy_command_list(list);
        gpu.destroy_buffer(readback);
        gpu.destroy_texture_view(view);
        gpu.destroy_texture(texture);
    }

    gpu.destroy_buffer(vbuf);
    gpu.destroy_graphics_pipeline(pipeline);
    gpu.destroy_root_signature(sig);
    drop(host);
    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    println!(
        "device: {device_name} | gfxstage --nest-exit (virtual-exit selection merge, #369) PASS | {pixels_checked} pixels exact: {} (exports from the shared end, discard keeps the clear)",
        summary.join(" ")
    );
    Ok(())
}
