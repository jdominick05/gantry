//! Clean-room GFX10 Vertex + Fragment stage GPU proof via `VkHost`:
//!
//! - `emit_vertex_root` (`VertexOptions { flip_y: true }`, `VertexId`,
//!   interpolated `Attribute` rows, `RootShape::Constants`, `exp pos0`/`param*`)
//! - `emit_fragment_root` (`v_interp_p1_f32`/`v_interp_p2_f32`, discard-before-WQM
//!   lowering via `OpDemoteToHelperInvocation` + `QuadSwap`, WQM-bracketed
//!   `image_sample` -> `OpImageSampleImplicitLod`, divergent `v_cmpx_lt_f32` +
//!   `v_log_f32`/`v_exp_f32` linear-to-sRGB curve, `exp mrt0 done`)
//!
//! `--f16io` runs RFC 0015 F1's 16-bit vertex exports and F2's f16 interpolation instead
//! (`gfxstage/f16io.rs`, `gfxstage/f16interp.rs`); `--f16io --native` adds F4's measurement
//! of a native `Float16` + `StorageInputOutput16` interface (`gfxstage/f16native.rs`).
//!
//! `--mesh` runs RFC 0014 S8a's one-wave mesh program through `create_mesh_pipeline`
//! (`gfxstage/mesh.rs`); `--mesh --wave-state` adds S8c's wave-state program, created
//! with its exact subgroup size through `create_mesh_pipeline_ex` (`gfxstage/meshwave.rs`);
//! `--mesh --lds` adds S8d's LDS and `s_barrier` programs, a vertex colour read from the
//! next lane's slot after a group barrier (`gfxstage/meshlds.rs`).
//!
//! `--dpp-pixel` runs RFC 0007 section 6.5's pixel-stage `fi = 1` DPP (`gfxstage/dppinactive.rs`);
//! `--masked-sample` runs section 6.6's implicit-LOD sample under a narrowed EXEC
//! (`gfxstage/maskedsample.rs`).
//!
//! `--nest-exit` runs a pixel selection whose merge is the virtual exit
//! (#369, `gfxstage/nestexit.rs`): the shared end exports `mrt0` done and
//! branches to a returning synthetic merge, the own end discards and keeps
//! its own return.
//!
//! `--wqm-side` runs exports and memory side effects under whole-quad mode
//! (#391, `gfxstage/wqmside.rs`): an `exp`, a `global_store_dword` and a
//! `global_atomic_add` under `s_wqm` execute on the exact EXEC only.
//!
//! `--permlane` runs `v_permlane16_b32` and `v_permlanex16_b32` in graphics
//! stages (#430, `gfxstage/permlane.rs`).
//!
//! `--pos-outputs` runs opt-in `PositionOutputs` and Vertex `exp pos1..pos3`
//! (`ClipDistance`, `CullDistance`, `PointSize`, `Layer`, `ViewportIndex` via
//! RDNA 2 side-bus) (#455, `gfxstage/posoutputs.rs`).
//!
//! `--int-mask` runs wave32/wave64 graphics integer masks with fragment
//! `!HelperInvocation` ballot exclusion and subgroup-size pinning (#446,
//! `gfxstage/intmask.rs`).
//!
//! `cargo run --release --bin gfxstage -- [--barycentric | --f16io [--native] | --mesh [--wave-state | --lds] | --dpp-pixel | --nest-exit | --wqm-side | --masked-sample | --permlane | --pos-outputs | --int-mask] [--device N] [--validation] [--dump-png PATH]`

use std::path::PathBuf;

use anyhow::{ensure, Result};
use gantry_host::context::{validation_errors, Context};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, ColorAttachment, CommandListKind, DrawArgs, Extent3, Offset3,
    RenderPassDesc, RootConstants, ScissorRect, SubmitDesc, TextureSubresource, VertexBufferView,
    Viewport,
};
use gantry_host_api::descriptor::{AddressMode, Filter, SamplerDesc};
use gantry_host_api::pipeline::{
    DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState, RenderTargetState,
    RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage, StaticSampler,
    VertexElement, VertexFormat,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc, TextureViewDimension,
};
use gantry_host_api::HostGpu;
use gfx10_spv::io::{Barycentric, Input, Io};
use gfx10_spv::ir::{build, Reg, Value};
use gfx10_spv::spirv::{
    emit_fragment_root, emit_vertex_root, RootBlock, RootShape, SgprBinding, SpirvModule,
    TextureReflection, VertexOptions,
};

const TARGET_SIZE: u32 = 256;
const TEX_SIZE: u32 = 64;
const CLEAR_RGBA: [u8; 4] = [20, 28, 42, 255];
const DEADLINE_NS: u64 = 10_000_000_000;
const S_ENDPGM: u32 = 0xBF81_0000;
const VCC_LO: u32 = 106;
const EXEC_LO: u32 = 126;
const LIT: u32 = 255;

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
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

const fn vop3(op: u32, vdst: u32, sdst: u32, src: [u32; 3]) -> [u32; 2] {
    [
        0xD400_0000 | (op << 16) | (sdst << 8) | vdst,
        (src[2] << 18) | (src[1] << 9) | src[0],
    ]
}

const fn vintrp(op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32) -> u32 {
    0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
}

const fn exp_inst(
    target: u32,
    en: u32,
    v0: u32,
    v1: u32,
    v2: u32,
    v3: u32,
    done: bool,
    vm: bool,
) -> [u32; 2] {
    let w0 = 0xF800_0000 | ((vm as u32) << 12) | ((done as u32) << 11) | (target << 4) | en;
    let w1 = (v3 << 24) | (v2 << 16) | (v1 << 8) | v0;
    [w0, w1]
}

fn input_of(program: &gfx10_spv::ir::Program, reg: Reg) -> Result<Value> {
    program
        .inputs
        .iter()
        .find(|(r, _)| *r == reg)
        .map(|(_, v)| *v)
        .ok_or_else(|| anyhow::anyhow!("missing program input {reg:?}"))
}

fn compile_vertex_shader() -> Result<SpirvModule> {
    // v0 = VertexId
    // v1, v2 = attr0 (pos.x, pos.y), v3, v4 = attr1 (u, v), v5, v6, v7 = attr2 (tint r, g, b)
    // s12 = pos_scale_x (1.0), s13 = pos_scale_y (1.0)
    // VertexOptions { flip_y: true } negates pos0.y to flip D3D clip-space Y -> Vulkan clip-space Y.
    let mut words = vec![
        vop1(0x06, 8, 256),        // v_cvt_f32_u32 v8, v0 (exercises VertexIndex)
        vop2(0x08, 8, 128, 8),     // v_mul_f32 v8, 0, v8
        vop2(0x03, 1, 256 + 8, 1), // v_add_f32 v1, v8, v1
        vop2(0x08, 1, 12, 1),      // v_mul_f32 v1, s12, v1
        vop2(0x08, 2, 13, 2),      // v_mul_f32 v2, s13, v2
        vop1(0x01, 9, 128),        // v_mov_b32 v9, 0.0
        vop1(0x01, 10, 242),       // v_mov_b32 v10, 1.0
    ];
    words.extend_from_slice(&exp_inst(12, 0xF, 1, 2, 9, 10, true, false)); // exp pos0
    words.extend_from_slice(&exp_inst(32, 0x3, 3, 4, 0, 0, false, false)); // exp param0 (uv)
    words.extend_from_slice(&exp_inst(33, 0xF, 5, 6, 7, 10, false, false)); // exp param1 (tint)
    words.push(S_ENDPGM);

    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&code, false, 1)?;
    let io = Io {
        inputs: vec![
            (input_of(&program, Reg::V(0))?, Input::VertexId),
            (
                input_of(&program, Reg::V(1))?,
                Input::Attribute { row: 0, channel: 0 },
            ),
            (
                input_of(&program, Reg::V(2))?,
                Input::Attribute { row: 0, channel: 1 },
            ),
            (
                input_of(&program, Reg::V(3))?,
                Input::Attribute { row: 1, channel: 0 },
            ),
            (
                input_of(&program, Reg::V(4))?,
                Input::Attribute { row: 1, channel: 1 },
            ),
            (
                input_of(&program, Reg::V(5))?,
                Input::Attribute { row: 2, channel: 0 },
            ),
            (
                input_of(&program, Reg::V(6))?,
                Input::Attribute { row: 2, channel: 1 },
            ),
            (
                input_of(&program, Reg::V(7))?,
                Input::Attribute { row: 2, channel: 2 },
            ),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(16)], true)?;
    let bindings = [
        (
            12,
            SgprBinding::Constant {
                field: 0,
                dword: 12,
            },
        ),
        (
            13,
            SgprBinding::Constant {
                field: 0,
                dword: 13,
            },
        ),
    ];
    Ok(emit_vertex_root(
        &program,
        &io,
        &root,
        &bindings,
        VertexOptions { flip_y: true },
    )?)
}

fn emit_srgb_channel(words: &mut Vec<u32>, reg: u32) {
    // Divergent v_cmpx_lt_f32 + v_log_f32 / v_exp_f32 linear-to-sRGB curve inside WQM:
    // if c > 0.02: 1.055 * 2^(log2(c) * (1/2.4)) - 0.055, else 12.92 * c
    words.push(sop1(0x04, 14, EXEC_LO)); // s_mov_b64 s[14:15], exec
    words.push(vopc(0x11, 255, reg)); // v_cmpx_lt_f32 0.02, v_reg
    words.push(0.02f32.to_bits());
    words.push(vop1(0x27, reg, 256 + reg)); // v_log_f32 v_reg, v_reg
    words.push(vop2(0x08, reg, 255, reg)); // v_mul_f32 v_reg, 1/2.4, v_reg
    words.push((1.0f32 / 2.4f32).to_bits());
    words.push(vop1(0x25, reg, 256 + reg)); // v_exp_f32 v_reg, v_reg
    words.push(vop2(0x08, reg, 255, reg)); // v_mul_f32 v_reg, 1.055, v_reg
    words.push(1.055f32.to_bits());
    words.push(vop2(0x05, reg, 255, reg)); // v_subrev_f32 v_reg, 0.055, v_reg (v_reg - 0.055)
    words.push(0.055f32.to_bits());
    words.push(sop2(0x15, EXEC_LO, 14, EXEC_LO)); // s_andn2_b64 exec, s[14:15], exec
    words.push(vop2(0x08, reg, 255, reg)); // v_mul_f32 v_reg, 12.92, v_reg
    words.push(12.92f32.to_bits());
    words.push(sop1(0x04, EXEC_LO, 14)); // s_mov_b64 exec, s[14:15]
}

fn compile_fragment_shader() -> Result<SpirvModule> {
    let mut words = vec![
        vintrp(0, 2, 0, 0, 0), // v2 = u (attr0.x)
        vintrp(1, 2, 0, 0, 1),
        vintrp(0, 3, 0, 1, 0), // v3 = v (attr0.y)
        vintrp(1, 3, 0, 1, 1),
        vintrp(0, 4, 1, 0, 0), // v4 = tint.r (attr1.x)
        vintrp(1, 4, 1, 0, 1),
        vintrp(0, 5, 1, 1, 0), // v5 = tint.g (attr1.y)
        vintrp(1, 5, 1, 1, 1),
        vintrp(0, 6, 1, 2, 0), // v6 = tint.b (attr1.z)
        vintrp(1, 6, 1, 2, 1),
        // Reuse barycentric v0 as scratch (0.5) for disk center and exported alpha (#252).
        vop1(0x01, 0, 240), // v_mov_b32 v0, 0.5
        // Discard-before-WQM: keep inner disk (u - 0.5)^2 + (v - 0.5)^2 < 0.20 active.
        vop2(0x05, 7, 256 + 0, 2), // v_subrev_f32 v7, v0, v2
        vop2(0x05, 8, 256 + 0, 3), // v_subrev_f32 v8, v0, v3
        vop2(0x08, 7, 256 + 7, 7), // v_mul_f32 v7, v7, v7
        vop2(0x08, 8, 256 + 8, 8), // v_mul_f32 v8, v8, v8
        vop2(0x03, 7, 256 + 7, 8), // v_add_f32 v7, v7, v8
        vopc(0x14, 255, 7),        // v_cmpx_gt_f32 0.20, v7 (0.20 > r^2)
        0.20f32.to_bits(),
        // WQM bracket for implicit-LOD image_sample + divergent linear-to-sRGB inside WQM.
        sop1(0x04, 12, EXEC_LO),      // s_mov_b64 s[12:13], exec
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        0xF080_0F08, // image_sample v[8:11], v[2:3], s[0:7], s[8:11] dmask:0xf dim:2D
        0x0040_0802,
        vop2(0x08, 8, 256 + 4, 8),   // v_mul_f32 v8, v4, v8
        vop2(0x08, 9, 256 + 5, 9),   // v_mul_f32 v9, v5, v9
        vop2(0x08, 10, 256 + 6, 10), // v_mul_f32 v10, v6, v10
    ];
    emit_srgb_channel(&mut words, 8);
    emit_srgb_channel(&mut words, 9);
    emit_srgb_channel(&mut words, 10);
    words.push(sop2(0x0F, EXEC_LO, EXEC_LO, 12)); // s_and_b64 exec, exec, s[12:13]
    words.push(vop2(0x03, 0, 256 + 0, 0)); // v_add_f32 v0, v0, v0 (0.5 + 0.5 = 1.0)
    words.extend_from_slice(&exp_inst(0, 0xF, 8, 9, 10, 0, true, true));
    words.push(S_ENDPGM);

    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&code, false, 1)?;
    let io = Io {
        inputs: vec![
            (
                input_of(&program, Reg::V(0))?,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                input_of(&program, Reg::V(1))?,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 1,
                },
            ),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(16)], true)?;
    let bindings: Vec<(u8, SgprBinding)> = (0..12)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    let module = emit_fragment_root(&program, &io, &root, &bindings)?;
    ensure!(
        module.texture == Some(TextureReflection::image_and_sampler()),
        "unexpected PS texture reflection"
    );
    Ok(module)
}

fn verify_fragment_get_lod_and_sample_b(
    host: &VkHost,
    vs: &SpirvModule,
    vertex_elements: &[VertexElement],
    vbuf: gantry_host_api::BufferId,
    vbytes_len: u64,
    rt: gantry_host_api::TextureId,
    rt_view: gantry_host_api::TextureViewId,
    readback: gantry_host_api::BufferId,
    sampler_desc: SamplerDesc,
) -> Result<String> {
    let gpu: &dyn HostGpu = host;
    let format = Format::R8G8B8A8Unorm;

    // Fragment shader: inside WQM, sample a 2-mip texture with Bias=2.0 (hits mip 1 green)
    // and query OpImageQueryLod (v12=clamped ~0.0, v13=unclamped ~-1.77).
    let words = vec![
        vintrp(0, 2, 0, 0, 0), // v2 = u
        vintrp(1, 2, 0, 0, 1),
        vintrp(0, 3, 0, 1, 0), // v3 = v
        vintrp(1, 3, 0, 1, 1),
        vop1(0x01, 0, 255), // v0 = 1.0 (alpha)
        1.0f32.to_bits(),
        vop1(0x01, 1, 255), // v1 = 3.0 (lod bias: -1.77 + 3.0 = +1.23 -> mip 1)
        3.0f32.to_bits(),
        sop1(0x04, 12, EXEC_LO),      // s_mov_b64 s[12:13], exec
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        0xF094_0F08, // image_sample_b v[8:11], v[1:3], s[0:7], s[8:11] dmask:0xf dim:2D
        0x0040_0801,
        0xF180_0308, // image_get_lod v[12:13], v[2:3], s[0:7], s[8:11] dmask:0x3 dim:2D
        0x0040_0C02,
        vop2(0x08, 14, 255, 13), // v_mul_f32 v14, -0.25, v13
        (-0.25f32).to_bits(),
        vop2(0x03, 14, 256 + 12, 14),     // v_add_f32 v14, v12, v14
        sop2(0x0F, EXEC_LO, EXEC_LO, 12), // s_and_b64 exec, exec, s[12:13]
        exp_inst(0, 0xF, 8, 9, 14, 0, true, true)[0],
        exp_inst(0, 0xF, 8, 9, 14, 0, true, true)[1],
        S_ENDPGM,
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&code, false, 1)?;
    let io = Io {
        inputs: vec![
            (
                input_of(&program, Reg::V(0))?,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                input_of(&program, Reg::V(1))?,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 1,
                },
            ),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(16)], true)?;
    let bindings: Vec<(u8, SgprBinding)> = (0..12)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    let fs = emit_fragment_root(&program, &io, &root, &bindings)?;
    ensure!(
        fs.texture == Some(TextureReflection::image_and_sampler()),
        "unexpected lod/bias PS texture reflection"
    );

    let mip_tex = gpu.create_texture(
        &TextureDesc::texture_2d(
            TEX_SIZE,
            TEX_SIZE,
            format,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        )
        .with_mips(2),
    )?;
    let mip_view = gpu.create_texture_view(&TextureViewDesc {
        texture: mip_tex,
        dimension: TextureViewDimension::D2,
        format,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 2,
        base_layer: 0,
        layer_count: 1,
    })?;
    let mip0_bytes: Vec<u8> = vec![255, 0, 0, 255]
        .into_iter()
        .cycle()
        .take((TEX_SIZE * TEX_SIZE * 4) as usize)
        .collect();
    let mip1_bytes: Vec<u8> = vec![0, 255, 0, 255]
        .into_iter()
        .cycle()
        .take(((TEX_SIZE / 2) * (TEX_SIZE / 2) * 4) as usize)
        .collect();
    let make_up = |bytes: &[u8]| -> Result<gantry_host_api::BufferId> {
        let buf = gpu.create_buffer(
            &BufferDesc::new(
                bytes.len() as u64,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )?;
        let mut w = gpu.map_buffer(buf, 0, bytes.len() as u64)?;
        w.write(0, bytes)?;
        gpu.unmap_buffer(w);
        Ok(buf)
    };
    let up0 = make_up(&mip0_bytes)?;
    let up1 = make_up(&mip1_bytes)?;

    let image_slot = host.image_slot(mip_view)?;
    let sampler_slot = host.acquire_sampler_slot(&sampler_desc)?;
    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 16,
    }];
    let statics = [StaticSampler {
        shader_register: 0,
        register_space: 0,
        desc: sampler_desc,
    }];
    let sig =
        gpu.create_root_signature(&RootSignatureDesc::new(&params).with_static_samplers(&statics))?;
    let targets = [RenderTargetState::new(format)];
    let pipe = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: sig,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs.words), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&fs.words), "main"),
        vertices: vertex_elements,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    })?;

    let all_mips = SubresourceRange::whole(TextureAspect::Color, 2, 1);
    let rt_color = SubresourceRange::single(TextureAspect::Color);
    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    let fence = gpu.create_fence(0)?;
    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(
                mip_tex,
                all_mips,
                ResourceState::Common,
                ResourceState::CopyDest,
            ),
            Barrier::texture(
                rt,
                rt_color,
                ResourceState::CopySource,
                ResourceState::RenderTarget,
            ),
        ],
    )?;
    for (mip, buf, side) in [(0u32, up0, TEX_SIZE), (1u32, up1, TEX_SIZE / 2)] {
        gpu.copy_buffer_to_texture(
            list,
            &BufferTextureCopy {
                buffer: buf,
                buffer_offset: 0,
                row_pitch: side * 4,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: mip_tex,
                    subresource: SubresourceRange {
                        aspect: TextureAspect::Color,
                        base_mip: mip,
                        mip_count: 1,
                        base_layer: 0,
                        layer_count: 1,
                    },
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(side, side),
            },
        )?;
    }
    gpu.barriers(
        list,
        &[Barrier::texture(
            mip_tex,
            all_mips,
            ResourceState::CopyDest,
            ResourceState::ShaderResource,
        )],
    )?;
    let clear = CLEAR_RGBA.map(|c| f32::from(c) / 255.0);
    let attach = [ColorAttachment::clear(rt_view, clear)];
    gpu.begin_render_pass(list, &RenderPassDesc::color(&attach))?;
    let side = TARGET_SIZE as f32;
    gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, side, side)])?;
    gpu.set_scissors(list, &[ScissorRect::new(0, 0, TARGET_SIZE, TARGET_SIZE)])?;
    gpu.bind_graphics_pipeline(list, pipe)?;
    let mut push = [0u32; 16];
    push[0] = image_slot;
    push[3] = 0x9000_0FAC;
    push[8] = sampler_slot;
    push[12] = 1.0f32.to_bits();
    push[13] = 1.0f32.to_bits();
    gpu.set_root_constants(list, RootConstants::new(0, &push))?;
    gpu.set_vertex_buffers(
        list,
        0,
        &[VertexBufferView {
            buffer: vbuf,
            offset: 0,
            stride: 28,
            size: vbytes_len,
        }],
    )?;
    gpu.draw(list, DrawArgs::new(6))?;
    gpu.end_render_pass(list)?;
    gpu.barriers(
        list,
        &[Barrier::texture(
            rt,
            rt_color,
            ResourceState::RenderTarget,
            ResourceState::CopySource,
        )],
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: readback,
            buffer_offset: 0,
            row_pitch: 4 * TARGET_SIZE,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: rt,
                subresource: rt_color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(TARGET_SIZE, TARGET_SIZE),
        },
    )?;
    gpu.end_command_list(list)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let rt_bytes = (TARGET_SIZE * TARGET_SIZE * 4) as usize;
    let mut pixels = vec![0u8; rt_bytes];
    {
        let mut win = gpu.map_buffer(readback, 0, rt_bytes as u64)?;
        win.read(0, &mut pixels)?;
        gpu.unmap_buffer(win);
    }
    let idx = ((128 * TARGET_SIZE + 128) * 4) as usize;
    let center = &pixels[idx..idx + 4];
    ensure!(
        center[0] == 0 && center[1] == 255 && (80..=180).contains(&center[2]) && center[3] == 255,
        "fragment image_sample_b + image_get_lod mismatch at center: {center:?}"
    );

    gpu.wait_idle()?;
    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_graphics_pipeline(pipe);
    gpu.destroy_root_signature(sig);
    gpu.destroy_buffer(up1);
    gpu.destroy_buffer(up0);
    gpu.destroy_texture_view(mip_view);
    gpu.destroy_texture(mip_tex);

    Ok(format!(
        "gfxstage PS image_sample_b (Bias=3.0 -> mip1) + image_get_lod PASS | center={center:?}"
    ))
}

fn verify_fragment_cselect_bool(
    host: &VkHost,
    sig: gantry_host_api::RootSignatureId,
    vs: &SpirvModule,
    vertex_elements: &[VertexElement],
    vbuf: gantry_host_api::BufferId,
    vbytes_len: u64,
    rt: gantry_host_api::TextureId,
    rt_view: gantry_host_api::TextureViewId,
    readback: gantry_host_api::BufferId,
) -> Result<String> {
    let gpu: &dyn HostGpu = host;
    let format = Format::R8G8B8A8Unorm;

    // Fragment shader (#405): `s_cselect_b64 s[12:13], exec, 0` into an ordinary
    // SGPR pair feeding `v_cndmask_b32`, with `required_subgroup_size == None`.
    let mut words = vec![
        0xBF07_8002,                  // s_cmp_lg_u32 s2, 0
        sop2(0x0B, 12, EXEC_LO, 128), // s_cselect_b64 s[12:13], exec, 0
        vop1(0x01, 1, 128),           // v_mov_b32 v1, 0.0
        vop1(0x01, 2, 242),           // v_mov_b32 v2, 1.0
    ];
    words.extend_from_slice(&vop3(0x101, 1, 0, [257, 258, 12])); // v_cndmask_b32 v1, v1, v2, s[12:13]
    words.push(vop1(0x01, 0, 242)); // v_mov_b32 v0, 1.0
    words.push(vop1(0x01, 3, 128)); // v_mov_b32 v3, 0.0
    words.extend_from_slice(&exp_inst(0, 0xF, 1, 3, 3, 0, true, true));
    words.push(S_ENDPGM);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&code, false, 1)?;
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(16)], true)?;
    let bindings = [(2u8, SgprBinding::Constant { field: 0, dword: 2 })];
    let fs = emit_fragment_root(&program, &io, &root, &bindings)?;
    ensure!(
        fs.required_subgroup_size.is_none(),
        "cselect bool PS must not pin required_subgroup_size: {:?}",
        fs.required_subgroup_size
    );
    ensure!(
        fs.texture.is_none(),
        "unexpected cselect bool PS texture reflection"
    );

    let targets = [RenderTargetState::new(format)];
    let pipe = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: sig,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs.words), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&fs.words), "main"),
        vertices: vertex_elements,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    })?;

    let rt_color = SubresourceRange::single(TextureAspect::Color);
    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    let fence = gpu.create_fence(0)?;
    let rt_bytes = (TARGET_SIZE * TARGET_SIZE * 4) as usize;
    let clear = CLEAR_RGBA.map(|c| f32::from(c) / 255.0);
    let side = TARGET_SIZE as f32;
    let mut results = [[0u8; 4]; 2];

    for (idx, flag) in [0u32, 1].into_iter().enumerate() {
        gpu.begin_command_list(list)?;
        gpu.barriers(
            list,
            &[Barrier::texture(
                rt,
                rt_color,
                ResourceState::CopySource,
                ResourceState::RenderTarget,
            )],
        )?;
        let attach = [ColorAttachment::clear(rt_view, clear)];
        gpu.begin_render_pass(list, &RenderPassDesc::color(&attach))?;
        gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, side, side)])?;
        gpu.set_scissors(list, &[ScissorRect::new(0, 0, TARGET_SIZE, TARGET_SIZE)])?;
        gpu.bind_graphics_pipeline(list, pipe)?;
        let mut push = [0u32; 16];
        push[2] = flag;
        push[12] = 1.0f32.to_bits();
        push[13] = 1.0f32.to_bits();
        gpu.set_root_constants(list, RootConstants::new(0, &push))?;
        gpu.set_vertex_buffers(
            list,
            0,
            &[VertexBufferView {
                buffer: vbuf,
                offset: 0,
                stride: 28,
                size: vbytes_len,
            }],
        )?;
        gpu.draw(list, DrawArgs::new(6))?;
        gpu.end_render_pass(list)?;
        gpu.barriers(
            list,
            &[Barrier::texture(
                rt,
                rt_color,
                ResourceState::RenderTarget,
                ResourceState::CopySource,
            )],
        )?;
        gpu.copy_texture_to_buffer(
            list,
            &BufferTextureCopy {
                buffer: readback,
                buffer_offset: 0,
                row_pitch: 4 * TARGET_SIZE,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: rt,
                    subresource: rt_color,
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(TARGET_SIZE, TARGET_SIZE),
            },
        )?;
        gpu.end_command_list(list)?;
        let fence_val = (idx + 1) as u64;
        gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, fence_val))?;
        gpu.wait_fence(fence, fence_val, Some(DEADLINE_NS))?;

        let mut pixels = vec![0u8; rt_bytes];
        {
            let mut win = gpu.map_buffer(readback, 0, rt_bytes as u64)?;
            win.read(0, &mut pixels)?;
            gpu.unmap_buffer(win);
        }
        let pixel = |x: u32, y: u32| -> [u8; 4] {
            let off = ((y * TARGET_SIZE + x) * 4) as usize;
            [
                pixels[off],
                pixels[off + 1],
                pixels[off + 2],
                pixels[off + 3],
            ]
        };
        let center = pixel(128, 128);
        let outside = pixel(4, 4);
        let want = if flag != 0 {
            [255, 0, 0, 255]
        } else {
            [0, 0, 0, 255]
        };
        ensure!(
            outside == CLEAR_RGBA,
            "cselect bool flag={flag} outside mismatch: {outside:?}"
        );
        ensure!(
            center == want,
            "cselect bool flag={flag} center {center:?} != {want:?}"
        );
        results[idx] = center;
    }

    gpu.wait_idle()?;
    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_graphics_pipeline(pipe);

    Ok(format!(
        "gfxstage PS s_cselect_b64 exec, 0 PASS | scc0={:?} scc1={:?}",
        results[0], results[1]
    ))
}

fn verify_fragment_b32_mask_bool(
    host: &VkHost,
    sig: gantry_host_api::RootSignatureId,
    vs: &SpirvModule,
    vertex_elements: &[VertexElement],
    vbuf: gantry_host_api::BufferId,
    vbytes_len: u64,
    rt: gantry_host_api::TextureId,
    rt_view: gantry_host_api::TextureViewId,
    readback: gantry_host_api::BufferId,
) -> Result<String> {
    let gpu: &dyn HostGpu = host;
    let format = Format::R8G8B8A8Unorm;

    // Fragment shader (#427): wave32 `s_cselect_b32 s4, vcc_lo, 0` + `s_andn2_b32 s5, s4, s6`
    // (dead SCC) feeding `v_cndmask_b32` and `EXEC` masking, with `required_subgroup_size == None`.
    // s6 = (FragCoord.y < 128.0), vcc_lo = (FragCoord.x < 128.0), s2 = flag (0 or 1).
    let mut words = vec![
        vopc(0x04, LIT, 1), // v_cmp_gt_f32 vcc_lo, 128.0, v1
        128.0f32.to_bits(),
        sop1(0x03, 6, VCC_LO), // s_mov_b32 s6, vcc_lo
        vopc(0x04, LIT, 0),    // v_cmp_gt_f32 vcc_lo, 128.0, v0
        128.0f32.to_bits(),
        0xBF07_8002,                // s_cmp_lg_u32 s2, 0
        sop2(0x0A, 4, VCC_LO, 128), // s_cselect_b32 s4, vcc_lo, 0
        sop2(0x14, 5, 4, 6),        // s_andn2_b32 s5, s4, s6 (dead SCC)
        vop1(0x01, 2, 128),         // v_mov_b32 v2, 0.0 (R)
        vop1(0x01, 3, 128),         // v_mov_b32 v3, 0.0 (G)
        vop1(0x01, 4, 128),         // v_mov_b32 v4, 0.0 (B)
        vop1(0x01, 5, 242),         // v_mov_b32 v5, 1.0 (A)
    ];
    words.extend_from_slice(&vop3(0x101, 2, 0, [258, 242, 4])); // v_cndmask_b32 v2, v2, 1.0, s4
    words.push(sop1(0x03, 7, EXEC_LO)); // s_mov_b32 s7, exec_lo
    words.push(sop2(0x0E, EXEC_LO, EXEC_LO, 5)); // s_and_b32 exec_lo, exec_lo, s5
    words.push(vop1(0x01, 3, 242)); // v_mov_b32 v3, 1.0 (G)
    words.push(sop1(0x03, EXEC_LO, 7)); // s_mov_b32 exec_lo, s7
    words.extend_from_slice(&exp_inst(0, 0xF, 2, 3, 4, 5, true, true));
    words.push(S_ENDPGM);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&code, false, 1)?;
    let io = Io {
        inputs: vec![
            (input_of(&program, Reg::V(0))?, Input::Position(0)),
            (input_of(&program, Reg::V(1))?, Input::Position(1)),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(16)], true)?;
    let bindings = [(2u8, SgprBinding::Constant { field: 0, dword: 2 })];
    let fs = emit_fragment_root(&program, &io, &root, &bindings)?;
    ensure!(
        fs.required_subgroup_size.is_none(),
        "b32 mask bool PS must not pin required_subgroup_size: {:?}",
        fs.required_subgroup_size
    );
    ensure!(
        !fs.uses_subgroup_ballot,
        "b32 mask bool PS must not use subgroup ballot"
    );
    ensure!(
        fs.texture.is_none(),
        "unexpected b32 mask bool PS texture reflection"
    );

    let targets = [RenderTargetState::new(format)];
    let pipe = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: sig,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs.words), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&fs.words), "main"),
        vertices: vertex_elements,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    })?;

    let rt_color = SubresourceRange::single(TextureAspect::Color);
    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    let fence = gpu.create_fence(0)?;
    let rt_bytes = (TARGET_SIZE * TARGET_SIZE * 4) as usize;
    let clear = CLEAR_RGBA.map(|c| f32::from(c) / 255.0);
    let side = TARGET_SIZE as f32;
    let mut scc0 = [0u8; 4];
    let mut scc1_tl = [0u8; 4];
    let mut scc1_bl = [0u8; 4];
    let mut scc1_tr = [0u8; 4];

    for (idx, flag) in [0u32, 1].into_iter().enumerate() {
        gpu.begin_command_list(list)?;
        gpu.barriers(
            list,
            &[Barrier::texture(
                rt,
                rt_color,
                ResourceState::CopySource,
                ResourceState::RenderTarget,
            )],
        )?;
        let attach = [ColorAttachment::clear(rt_view, clear)];
        gpu.begin_render_pass(list, &RenderPassDesc::color(&attach))?;
        gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, side, side)])?;
        gpu.set_scissors(list, &[ScissorRect::new(0, 0, TARGET_SIZE, TARGET_SIZE)])?;
        gpu.bind_graphics_pipeline(list, pipe)?;
        let mut push = [0u32; 16];
        push[2] = flag;
        push[12] = 1.0f32.to_bits();
        push[13] = 1.0f32.to_bits();
        gpu.set_root_constants(list, RootConstants::new(0, &push))?;
        gpu.set_vertex_buffers(
            list,
            0,
            &[VertexBufferView {
                buffer: vbuf,
                offset: 0,
                stride: 28,
                size: vbytes_len,
            }],
        )?;
        gpu.draw(list, DrawArgs::new(6))?;
        gpu.end_render_pass(list)?;
        gpu.barriers(
            list,
            &[Barrier::texture(
                rt,
                rt_color,
                ResourceState::RenderTarget,
                ResourceState::CopySource,
            )],
        )?;
        gpu.copy_texture_to_buffer(
            list,
            &BufferTextureCopy {
                buffer: readback,
                buffer_offset: 0,
                row_pitch: 4 * TARGET_SIZE,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: rt,
                    subresource: rt_color,
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(TARGET_SIZE, TARGET_SIZE),
            },
        )?;
        gpu.end_command_list(list)?;
        let fence_val = (idx + 1) as u64;
        gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, fence_val))?;
        gpu.wait_fence(fence, fence_val, Some(DEADLINE_NS))?;

        let mut pixels = vec![0u8; rt_bytes];
        {
            let mut win = gpu.map_buffer(readback, 0, rt_bytes as u64)?;
            win.read(0, &mut pixels)?;
            gpu.unmap_buffer(win);
        }
        let pixel = |x: u32, y: u32| -> [u8; 4] {
            let off = ((y * TARGET_SIZE + x) * 4) as usize;
            [
                pixels[off],
                pixels[off + 1],
                pixels[off + 2],
                pixels[off + 3],
            ]
        };
        let outside = pixel(4, 4);
        ensure!(
            outside == CLEAR_RGBA,
            "b32 mask bool flag={flag} outside mismatch: {outside:?}"
        );
        let tl = pixel(80, 80);
        let bl = pixel(80, 180);
        let tr = pixel(180, 80);
        let br = pixel(180, 180);
        if flag == 0 {
            for (name, got) in [("tl", tl), ("bl", bl), ("tr", tr), ("br", br)] {
                ensure!(
                    got == [0, 0, 0, 255],
                    "b32 mask bool flag=0 {name} {got:?} != [0, 0, 0, 255]"
                );
            }
            scc0 = bl;
        } else {
            ensure!(
                tl == [255, 0, 0, 255],
                "b32 mask bool flag=1 tl {tl:?} != [255, 0, 0, 255]"
            );
            ensure!(
                bl == [255, 255, 0, 255],
                "b32 mask bool flag=1 bl {bl:?} != [255, 255, 0, 255]"
            );
            ensure!(
                tr == [0, 0, 0, 255],
                "b32 mask bool flag=1 tr {tr:?} != [0, 0, 0, 255]"
            );
            ensure!(
                br == [0, 0, 0, 255],
                "b32 mask bool flag=1 br {br:?} != [0, 0, 0, 255]"
            );
            scc1_tl = tl;
            scc1_bl = bl;
            scc1_tr = tr;
        }
    }

    gpu.wait_idle()?;
    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_graphics_pipeline(pipe);

    Ok(format!(
        "gfxstage PS wave32 s_cselect_b32 + s_andn2_b32 PASS | scc0={scc0:?} scc1_tl={scc1_tl:?} scc1_bl={scc1_bl:?} scc1_tr={scc1_tr:?}"
    ))
}

/// Slice 1A (#447) GPU proof: dead f32 `p1` overwrite, dead mixed `Phi(p1_f32, 0.5)`,
/// hoisted `p1` across an EXEC save/restore bracket, `v_mov_b32` copies, and
/// homogeneous `v_cndmask_b32` feeding `v_interp_p2_f32`.
/// Mirrored word-for-word in `crates/gfx10-spv/src/spirv/tests/graphics.rs`
/// (`the_gfxstage_unpaired_interp_p1_shader_matches_the_model`).
#[allow(clippy::too_many_arguments)]
fn verify_fragment_unpaired_interp_p1(
    host: &VkHost,
    sig: gantry_host_api::RootSignatureId,
    vs: &SpirvModule,
    vertex_elements: &[VertexElement],
    vbuf: gantry_host_api::BufferId,
    vbytes_len: u64,
    rt: gantry_host_api::TextureId,
    rt_view: gantry_host_api::TextureViewId,
    readback: gantry_host_api::BufferId,
) -> Result<String> {
    let gpu: &dyn HostGpu = host;
    let format = Format::R8G8B8A8Unorm;

    let mut words = vec![
        vintrp(0, 4, 0, 0, 0),    // 0: v_interp_p1_f32 v4, v0, attr0.x (dead)
        vop1(0x01, 4, 242),       // 1: v_mov_b32 v4, 1.0
        0xBF06_8002,              // 2: s_cmp_eq_u32 s2, 0
        0xBF84_0002,              // 3: s_cbranch_scc0 +2 -> word 6
        vintrp(0, 8, 0, 1, 0),    // 4: v_interp_p1_f32 v8, v0, attr0.y
        0xBF82_0001,              // 5: s_branch +1 -> word 7
        vop1(0x01, 8, 240),       // 6: v_mov_b32 v8, 0.5
        vop1(0x01, 8, 128),       // 7: v_mov_b32 v8, 0.0 (dead mixed Phi)
        vintrp(0, 6, 1, 0, 0),    // 8: v_interp_p1_f32 v6, v0, attr1.x (tint.r)
        sop1(0x04, 12, EXEC_LO),  // 9: s_mov_b64 s[12:13], exec
        vopc(0x11, 240, 4),       // 10: v_cmpx_lt_f32 0.5, v4
        vop1(0x01, 8, 128),       // 11: v_mov_b32 v8, 0.0
        sop1(0x04, EXEC_LO, 12),  // 12: s_mov_b64 exec, s[12:13]
        vop1(0x01, 7, 256 + 6),   // 13: v_mov_b32 v7, v6
        vop1(0x01, 9, 256 + 6),   // 14: v_mov_b32 v9, v6
        vopc(0x01, 240, 4),       // 15: v_cmp_lt_f32 vcc, 0.5, v4
        0x0214_1307,              // 16: v_cndmask_b32 v10, v7, v9, vcc
        vintrp(1, 10, 1, 0, 1),   // 17: v_interp_p2_f32 v10, v1, attr1.x
        vintrp(0, 11, 1, 1, 0),   // 18: v_interp_p1_f32 v11, v0, attr1.y (tint.g)
        vop1(0x01, 12, 256 + 11), // 19: v_mov_b32 v12, v11
        vintrp(1, 12, 1, 1, 1),   // 20: v_interp_p2_f32 v12, v1, attr1.y
        vintrp(0, 13, 1, 2, 0),   // 21: v_interp_p1_f32 v13, v0, attr1.z (tint.b)
        vintrp(1, 13, 1, 2, 1),   // 22: v_interp_p2_f32 v13, v1, attr1.z
        vop1(0x01, 14, 242),      // 23: v_mov_b32 v14, 1.0
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 10, 12, 13, 14, true, true));
    words.push(S_ENDPGM);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&code, false, 1)?;
    let io = Io {
        inputs: vec![
            (
                input_of(&program, Reg::V(0))?,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                input_of(&program, Reg::V(1))?,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 1,
                },
            ),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(16)], true)?;
    let bindings = [(2u8, SgprBinding::Constant { field: 0, dword: 2 })];
    let fs = emit_fragment_root(&program, &io, &root, &bindings)?;

    let targets = [RenderTargetState::new(format)];
    let pipe = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: sig,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs.words), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&fs.words), "main"),
        vertices: vertex_elements,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    })?;

    let rt_color = SubresourceRange::single(TextureAspect::Color);
    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    let fence = gpu.create_fence(0)?;
    let rt_bytes = (TARGET_SIZE * TARGET_SIZE * 4) as usize;
    let clear = CLEAR_RGBA.map(|c| f32::from(c) / 255.0);
    let side = TARGET_SIZE as f32;
    let mut interior_checked = 0usize;
    let mut center_sample = [0u8; 4];

    for (idx, flag) in [0u32, 1].into_iter().enumerate() {
        gpu.begin_command_list(list)?;
        gpu.barriers(
            list,
            &[Barrier::texture(
                rt,
                rt_color,
                ResourceState::CopySource,
                ResourceState::RenderTarget,
            )],
        )?;
        let attach = [ColorAttachment::clear(rt_view, clear)];
        gpu.begin_render_pass(list, &RenderPassDesc::color(&attach))?;
        gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, side, side)])?;
        gpu.set_scissors(list, &[ScissorRect::new(0, 0, TARGET_SIZE, TARGET_SIZE)])?;
        gpu.bind_graphics_pipeline(list, pipe)?;
        let mut push = [0u32; 16];
        push[2] = flag;
        push[12] = 1.0f32.to_bits();
        push[13] = 1.0f32.to_bits();
        gpu.set_root_constants(list, RootConstants::new(0, &push))?;
        gpu.set_vertex_buffers(
            list,
            0,
            &[VertexBufferView {
                buffer: vbuf,
                offset: 0,
                stride: 28,
                size: vbytes_len,
            }],
        )?;
        gpu.draw(list, DrawArgs::new(6))?;
        gpu.end_render_pass(list)?;
        gpu.barriers(
            list,
            &[Barrier::texture(
                rt,
                rt_color,
                ResourceState::RenderTarget,
                ResourceState::CopySource,
            )],
        )?;
        gpu.copy_texture_to_buffer(
            list,
            &BufferTextureCopy {
                buffer: readback,
                buffer_offset: 0,
                row_pitch: 4 * TARGET_SIZE,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: rt,
                    subresource: rt_color,
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(TARGET_SIZE, TARGET_SIZE),
            },
        )?;
        gpu.end_command_list(list)?;
        let fence_val = (idx + 1) as u64;
        gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, fence_val))?;
        gpu.wait_fence(fence, fence_val, Some(DEADLINE_NS))?;

        let mut pixels = vec![0u8; rt_bytes];
        {
            let mut win = gpu.map_buffer(readback, 0, rt_bytes as u64)?;
            win.read(0, &mut pixels)?;
            gpu.unmap_buffer(win);
        }
        for y in 0..TARGET_SIZE {
            for x in 0..TARGET_SIZE {
                let off = ((y * TARGET_SIZE + x) * 4) as usize;
                let got = [
                    pixels[off],
                    pixels[off + 1],
                    pixels[off + 2],
                    pixels[off + 3],
                ];
                let ndc_x = (f32::from(x as u16) + 0.5) / 128.0 - 1.0;
                let ndc_y = (f32::from(y as u16) + 0.5) / 128.0 - 1.0;
                if ndc_x.abs() >= 0.90 || ndc_y.abs() >= 0.90 {
                    ensure!(
                        got == CLEAR_RGBA,
                        "unpaired_p1 flag={flag} outside ({x},{y}) {got:?} != {CLEAR_RGBA:?}"
                    );
                } else if ndc_x.abs() <= 0.80 && ndc_y.abs() <= 0.80 {
                    let v = (ndc_y + 0.85) / 1.70;
                    let want = [
                        ((1.0 + v * (0.45 - 1.0)) * 255.0).round() as u8,
                        ((0.90 + v * (0.85 - 0.90)) * 255.0).round() as u8,
                        ((0.55 + v * (1.00 - 0.55)) * 255.0).round() as u8,
                        255u8,
                    ];
                    for c in 0..4 {
                        ensure!(
                            got[c].abs_diff(want[c]) <= 2,
                            "unpaired_p1 flag={flag} ({x},{y}) {got:?} != {want:?}"
                        );
                    }
                    if idx == 0 {
                        interior_checked += 1;
                        if x == 128 && y == 128 {
                            center_sample = got;
                        }
                    }
                }
            }
        }
    }

    gpu.wait_idle()?;
    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_graphics_pipeline(pipe);

    Ok(format!(
        "gfxstage PS unpaired_p1 parity PASS | {interior_checked} interior pixels x2 exact, center={center_sample:?}"
    ))
}

fn build_checker_texture() -> Vec<u8> {
    let mut out = Vec::with_capacity((TEX_SIZE * TEX_SIZE * 4) as usize);
    for y in 0..TEX_SIZE {
        for x in 0..TEX_SIZE {
            let dark = ((x / 8) + (y / 8)) % 2 == 1;
            let ring = (x as i32 - 32).pow(2) + (y as i32 - 32).pow(2) < 9 * 9;
            let rgba = if ring {
                [230, 190, 90, 255]
            } else if dark {
                // Linear 2/255 = 0.00784 <= 0.02 -> linear 12.92 * c arm.
                [2, 2, 2, 255]
            } else {
                // Linear 0.55..0.85 > 0.02 -> gamma v_log_f32 / v_exp_f32 arm.
                [140, 175, 220, 255]
            };
            out.extend_from_slice(&rgba);
        }
    }
    out
}

fn srgb_encode(c: f32) -> u8 {
    let s = if c > 0.02 {
        1.055 * (c.log2() / 2.4).exp2() - 0.055
    } else {
        12.92 * c
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency zlib fixed-Huffman PNG encoder

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let (mut s1, mut s2) = (1_u32, 0_u32);
    for &b in data {
        s1 = (s1 + u32::from(b)) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    (s2 << 16) | s1
}

struct BitWriter {
    bytes: Vec<u8>,
    buf: u32,
    bits: u8,
}

impl BitWriter {
    fn push_lsb(&mut self, val: u32, n: u8) {
        self.buf |= val << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.bytes.push(self.buf as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
    }

    fn push_msb(&mut self, code: u32, n: u8) {
        let rev = code.reverse_bits() >> (32 - u32::from(n));
        self.push_lsb(rev, n);
    }

    fn push_fixed_lit(&mut self, sym: u16) {
        match sym {
            0..=143 => self.push_msb(0x30 + u32::from(sym), 8),
            144..=255 => self.push_msb(0x190 + u32::from(sym - 144), 9),
            256..=279 => self.push_msb(u32::from(sym - 256), 7),
            _ => self.push_msb(0xC0 + u32::from(sym - 280), 8),
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.bytes.push(self.buf as u8);
        }
        self.bytes
    }
}

fn encode_compressed_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>> {
    let row_bytes = (width as usize) * 4;
    ensure!(
        rgba.len() == row_bytes * (height as usize),
        "PNG buffer size mismatch"
    );
    let mut raw = Vec::with_capacity((row_bytes + 1) * (height as usize));
    for row in rgba.chunks_exact(row_bytes) {
        raw.push(0); // Filter None
        raw.extend_from_slice(row);
    }

    // RFC 1950 header + RFC 1951 single final fixed-Huffman DEFLATE block (BTYPE=01)
    // using zero-extra-bit RLE back-references (dist=4 for RGBA pixels, dist=1 for runs).
    let mut bw = BitWriter {
        bytes: vec![0x78, 0x9C],
        buf: 0,
        bits: 0,
    };
    bw.push_lsb(1, 1); // BFINAL = 1
    bw.push_lsb(1, 2); // BTYPE = 01 (fixed Huffman)
    let mut i = 0usize;
    while i < raw.len() {
        let mut best_len = 0usize;
        let mut best_dcode = 0u32;
        for (dist, dcode) in [(1usize, 0u32), (4usize, 3u32)] {
            if i >= dist {
                let mut l = 0usize;
                while l < 10 && i + l < raw.len() && raw[i + l] == raw[i + l - dist] {
                    l += 1;
                }
                if l >= 3 && l > best_len {
                    best_len = l;
                    best_dcode = dcode;
                }
            }
        }
        if best_len >= 3 {
            bw.push_fixed_lit((254 + best_len) as u16); // len 3..=10 -> 257..=264 (0 extra bits)
            bw.push_msb(best_dcode, 5); // dist 1 or 4 -> 0 extra bits
            i += best_len;
        } else {
            bw.push_fixed_lit(u16::from(raw[i]));
            i += 1;
        }
    }
    bw.push_fixed_lit(256); // EOB
    let mut zlib = bw.finish();
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut push_chunk = |tag: &[u8; 4], payload: &[u8]| {
        png.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        let start = png.len();
        png.extend_from_slice(tag);
        png.extend_from_slice(payload);
        png.extend_from_slice(&crc32(&png[start..]).to_be_bytes());
    };
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    push_chunk(b"IHDR", &ihdr);
    push_chunk(b"IDAT", &zlib);
    push_chunk(b"IEND", &[]);
    Ok(png)
}

#[path = "gfxstage/barycentric.rs"]
mod barycentric;
#[path = "gfxstage/dppinactive.rs"]
mod dppinactive;
#[path = "gfxstage/f16interp.rs"]
mod f16interp;
#[path = "gfxstage/f16io.rs"]
mod f16io;
#[path = "gfxstage/f16native.rs"]
mod f16native;
#[path = "gfxstage/f16split.rs"]
mod f16split;
#[path = "gfxstage/intmask.rs"]
mod intmask;
#[path = "gfxstage/maskedsample.rs"]
mod maskedsample;
#[path = "gfxstage/mesh.rs"]
mod mesh;
#[path = "gfxstage/meshhalf.rs"]
mod meshhalf;
#[path = "gfxstage/meshlds.rs"]
mod meshlds;
#[path = "gfxstage/meshwave.rs"]
mod meshwave;
#[path = "gfxstage/nestexit.rs"]
mod nestexit;
#[path = "gfxstage/permlane.rs"]
mod permlane;
#[path = "gfxstage/posoutputs.rs"]
mod posoutputs;
#[path = "gfxstage/rectlist.rs"]
mod rectlist;
#[path = "gfxstage/subgroupsize.rs"]
mod subgroupsize;
#[path = "gfxstage/wqmside.rs"]
mod wqmside;
#[path = "gfxstage/wqmstore.rs"]
mod wqmstore;

fn run(device: Option<usize>, validation: bool, dump_png: Option<&PathBuf>) -> Result<()> {
    let context = Context::new(validation, device, None)?;
    let device_name = context.name.clone();
    let host = VkHost::new(context)?;
    ensure!(
        host.context().features.shader_demote_to_helper_invocation,
        "device {device_name} lacks shaderDemoteToHelperInvocation"
    );

    let vs = compile_vertex_shader()?;
    let fs = compile_fragment_shader()?;
    let gpu: &dyn HostGpu = &host;
    let format = Format::R8G8B8A8Unorm;
    let colour = SubresourceRange::single(TextureAspect::Color);

    let tex = gpu.create_texture(&TextureDesc::texture_2d(
        TEX_SIZE,
        TEX_SIZE,
        format,
        TextureUsage {
            sampled: true,
            copy_dest: true,
            ..TextureUsage::NONE
        },
    ))?;
    let tex_view = gpu.create_texture_view(&TextureViewDesc::level_zero(tex, format))?;
    let tex_bytes = build_checker_texture();
    let tex_up = gpu.create_buffer(
        &BufferDesc::new(
            tex_bytes.len() as u64,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    {
        let mut w = gpu.map_buffer(tex_up, 0, tex_bytes.len() as u64)?;
        w.write(0, &tex_bytes)?;
        gpu.unmap_buffer(w);
    }

    let image_slot = host.image_slot(tex_view)?;
    let sampler_desc = SamplerDesc {
        filter: Filter::Nearest,
        mip_filter: Filter::Nearest,
        address_u: AddressMode::Clamp,
        address_v: AddressMode::Clamp,
        address_w: AddressMode::Clamp,
        ..SamplerDesc::default()
    };
    let sampler_slot = host.acquire_sampler_slot(&sampler_desc)?;

    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 16,
    }];
    let statics = [StaticSampler {
        shader_register: 0,
        register_space: 0,
        desc: sampler_desc,
    }];
    let sig =
        gpu.create_root_signature(&RootSignatureDesc::new(&params).with_static_samplers(&statics))?;

    let vertex_elements = [
        VertexElement::new(0, 0, 0, VertexFormat::Float32x2),
        VertexElement::new(1, 0, 8, VertexFormat::Float32x2),
        VertexElement::new(2, 0, 16, VertexFormat::Float32x3),
    ];
    let targets = [RenderTargetState::new(format)];
    let pipeline = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: sig,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs.words), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&fs.words), "main"),
        vertices: &vertex_elements,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    })?;

    // Quad [-0.85, +0.85]^2 in D3D Y-up convention; flip_y maps +0.85 to top (-0.85 in Vulkan).
    // Vertex tint: top (v=0) = warm gold [1.0, 0.90, 0.55], bottom (v=1) = cool cyan [0.45, 0.85, 1.0].
    #[rustfmt::skip]
    let verts: [f32; 42] = [
        -0.85, -0.85, 0.0, 1.0, 0.45, 0.85, 1.00,
         0.85, -0.85, 1.0, 1.0, 0.45, 0.85, 1.00,
         0.85,  0.85, 1.0, 0.0, 1.00, 0.90, 0.55,
        -0.85, -0.85, 0.0, 1.0, 0.45, 0.85, 1.00,
         0.85,  0.85, 1.0, 0.0, 1.00, 0.90, 0.55,
        -0.85,  0.85, 0.0, 0.0, 1.00, 0.90, 0.55,
    ];
    let vbytes: Vec<u8> = verts.iter().flat_map(|f| f.to_le_bytes()).collect();
    let vbuf = gpu.create_buffer(
        &BufferDesc::new(vbytes.len() as u64, BufferUsage::VERTEX).in_memory(MemoryClass::Upload),
    )?;
    {
        let mut w = gpu.map_buffer(vbuf, 0, vbytes.len() as u64)?;
        w.write(0, &vbytes)?;
        gpu.unmap_buffer(w);
    }

    let rt = gpu.create_texture(&TextureDesc::texture_2d(
        TARGET_SIZE,
        TARGET_SIZE,
        format,
        TextureUsage {
            render_target: true,
            copy_source: true,
            ..TextureUsage::NONE
        },
    ))?;
    let rt_view = gpu.create_texture_view(&TextureViewDesc::level_zero(rt, format))?;
    let rt_bytes = (TARGET_SIZE * TARGET_SIZE * 4) as u64;
    let readback = gpu.create_buffer(
        &BufferDesc::new(rt_bytes, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let fence = gpu.create_fence(0)?;

    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(tex, colour, ResourceState::Common, ResourceState::CopyDest),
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
            buffer: tex_up,
            buffer_offset: 0,
            row_pitch: 4 * TEX_SIZE,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: tex,
                subresource: colour,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(TEX_SIZE, TEX_SIZE),
        },
    )?;
    gpu.barriers(
        list,
        &[Barrier::texture(
            tex,
            colour,
            ResourceState::CopyDest,
            ResourceState::ShaderResource,
        )],
    )?;

    let clear = CLEAR_RGBA.map(|c| f32::from(c) / 255.0);
    let attach = [ColorAttachment::clear(rt_view, clear)];
    gpu.begin_render_pass(list, &RenderPassDesc::color(&attach))?;
    let side = TARGET_SIZE as f32;
    gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, side, side)])?;
    gpu.set_scissors(list, &[ScissorRect::new(0, 0, TARGET_SIZE, TARGET_SIZE)])?;
    gpu.bind_graphics_pipeline(list, pipeline)?;
    let mut push = [0u32; 16];
    push[0] = image_slot;
    push[3] = 0x9000_0FAC;
    push[8] = sampler_slot;
    push[12] = 1.0f32.to_bits();
    push[13] = 1.0f32.to_bits();
    gpu.set_root_constants(list, RootConstants::new(0, &push))?;
    gpu.set_vertex_buffers(
        list,
        0,
        &[VertexBufferView {
            buffer: vbuf,
            offset: 0,
            stride: 28,
            size: vbytes.len() as u64,
        }],
    )?;
    gpu.draw(list, DrawArgs::new(6))?;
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
            Barrier::buffer(readback, ResourceState::Common, ResourceState::CopyDest),
        ],
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: readback,
            buffer_offset: 0,
            row_pitch: 4 * TARGET_SIZE,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: rt,
                subresource: colour,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(TARGET_SIZE, TARGET_SIZE),
        },
    )?;
    gpu.end_command_list(list)?;

    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let mut pixels = vec![0u8; rt_bytes as usize];
    {
        let mut win = gpu.map_buffer(readback, 0, rt_bytes)?;
        win.read(0, &mut pixels)?;
        gpu.unmap_buffer(win);
    }

    let pixel = |x: u32, y: u32| -> [u8; 4] {
        let i = ((y * TARGET_SIZE + x) * 4) as usize;
        [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
    };

    // 1. Outside quad (4, 4) and discarded corner inside quad (32, 32) must both match clear color.
    ensure!(
        pixel(4, 4) == CLEAR_RGBA,
        "outside quad mismatch: {:?}",
        pixel(4, 4)
    );
    ensure!(
        pixel(32, 32) == CLEAR_RGBA,
        "discarded disk corner mismatch: {:?}",
        pixel(32, 32)
    );

    // 2. Center (128, 128) hits the golden ring (u=0.5, v=0.5 -> texel (32,32) = [230,190,90], mid tint [0.725,0.875,0.775]).
    let center = pixel(128, 128);
    let want_center = [
        srgb_encode((230.0 / 255.0) * 0.725),
        srgb_encode((190.0 / 255.0) * 0.875),
        srgb_encode((90.0 / 255.0) * 0.775),
        255,
    ];
    for c in 0..4 {
        ensure!(
            center[c].abs_diff(want_center[c]) <= 2,
            "center pixel {center:?} != expected {want_center:?}"
        );
    }

    // 3. Linear-arm dark tile above center (x=128, y=72 -> u=0.5, v~0.244): tint ~[0.866,0.888,0.660], texel [2,2,2].
    // Also confirms flip_y: top pixel has warm gold tint (R > B).
    let top_dark = pixel(128, 72);
    ensure!(
        top_dark != CLEAR_RGBA && top_dark[0] <= 28 && top_dark[2] <= 24,
        "unexpected top dark tile: {top_dark:?}"
    );

    // 4. Compare symmetric bright tiles near top (96, 80 -> tile (2,2)) and bottom (96, 192 -> tile (2,6)).
    // With flip_y: true, top has warm gold tint (higher R, lower B) and bottom has cool cyan tint (lower R, higher B).
    let upper = pixel(96, 80);
    let lower = pixel(96, 192);
    ensure!(
        upper != CLEAR_RGBA && lower != CLEAR_RGBA,
        "lit pixels missing"
    );
    ensure!(
        upper[0] > lower[0] && upper[2] < lower[2],
        "flip_y order mismatch: upper={upper:?} lower={lower:?}"
    );

    if let Some(path) = dump_png {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let png = encode_compressed_rgba_png(TARGET_SIZE, TARGET_SIZE, &pixels)?;
        ensure!(
            png.len() < 2 * 1024 * 1024,
            "PNG {} bytes exceeds 2 MB limit",
            png.len()
        );
        std::fs::write(path, &png)?;
        println!(
            "wrote lossless compressed PNG ({} bytes) to {}",
            png.len(),
            path.display()
        );
    }

    println!(
        "device: {device_name} | gfxstage 256x256 VS+PS (WQM + OpDemoteToHelperInvocation + flip_y) PASS | center={center:?} clear={:?}",
        pixel(32, 32)
    );

    let lod_summary = verify_fragment_get_lod_and_sample_b(
        &host,
        &vs,
        &vertex_elements,
        vbuf,
        vbytes.len() as u64,
        rt,
        rt_view,
        readback,
        sampler_desc,
    )?;
    println!("device: {device_name} | {lod_summary}");

    let cselect_summary = verify_fragment_cselect_bool(
        &host,
        sig,
        &vs,
        &vertex_elements,
        vbuf,
        vbytes.len() as u64,
        rt,
        rt_view,
        readback,
    )?;
    println!("device: {device_name} | {cselect_summary}");

    let b32_mask_summary = verify_fragment_b32_mask_bool(
        &host,
        sig,
        &vs,
        &vertex_elements,
        vbuf,
        vbytes.len() as u64,
        rt,
        rt_view,
        readback,
    )?;
    println!("device: {device_name} | {b32_mask_summary}");

    let subgroup_pin_summary = subgroupsize::verify(&host)?;
    println!("device: {device_name} | {subgroup_pin_summary}");

    let unpaired_p1_summary = verify_fragment_unpaired_interp_p1(
        &host,
        sig,
        &vs,
        &vertex_elements,
        vbuf,
        vbytes.len() as u64,
        rt,
        rt_view,
        readback,
    )?;
    println!("device: {device_name} | {unpaired_p1_summary}");

    let wqm_store_summary = wqmstore::verify(&host)?;
    println!("device: {device_name} | {wqm_store_summary}");

    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_buffer(readback);
    gpu.destroy_texture_view(rt_view);
    gpu.destroy_texture(rt);
    gpu.destroy_buffer(vbuf);
    gpu.destroy_graphics_pipeline(pipeline);
    gpu.destroy_root_signature(sig);
    gpu.destroy_buffer(tex_up);
    gpu.destroy_texture_view(tex_view);
    gpu.destroy_texture(tex);
    drop(host);
    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let validation = args.iter().any(|a| a == "--validation");
    let device = args
        .windows(2)
        .find(|w| w[0] == "--device")
        .and_then(|w| w[1].parse::<usize>().ok());
    let dump_png = args
        .windows(2)
        .find(|w| w[0] == "--dump-png")
        .map(|w| PathBuf::from(&w[1]));
    let native = args.iter().any(|a| a == "--native");
    if args.iter().any(|a| a == "--barycentric") {
        return barycentric::run(device, validation);
    }
    if args.iter().any(|a| a == "--dpp-pixel") {
        return dppinactive::run(device, validation);
    }
    if args.iter().any(|a| a == "--masked-sample") {
        return maskedsample::run(device, validation);
    }
    if args.iter().any(|a| a == "--nest-exit") {
        return nestexit::run(device, validation);
    }
    if args.iter().any(|a| a == "--wqm-side") {
        return wqmside::run(device, validation);
    }
    if args.iter().any(|a| a == "--permlane") {
        return permlane::run(device, validation);
    }
    if args.iter().any(|a| a == "--pos-outputs") {
        return posoutputs::run(device, validation);
    }
    if args.iter().any(|a| a == "--int-mask") {
        return intmask::run(device, validation);
    }
    if args.iter().any(|a| a == "--rect-list") {
        return rectlist::run(device, validation);
    }
    if args.iter().any(|a| a == "--f16io") {
        return f16io::run(device, validation, native);
    }
    ensure!(!native, "--native is a mode of --f16io (RFC 0015 F4)");
    let lds = args.iter().any(|a| a == "--lds");
    let wave_state = args.iter().any(|a| a == "--wave-state");
    ensure!(
        !lds || args.iter().any(|a| a == "--mesh"),
        "--lds is a mode of --mesh (RFC 0014 S8d)"
    );
    ensure!(
        !(lds && wave_state),
        "--lds and --wave-state are different --mesh modes (RFC 0014 S8d, S8c)"
    );
    if args.iter().any(|a| a == "--mesh") {
        if lds {
            return meshlds::run(device, validation);
        }
        if wave_state {
            return meshwave::run(device, validation);
        }
        return mesh::run(device, validation);
    }
    run(device, validation, dump_png.as_ref())
}
