//! Regression check for #324: fragment shader combining implicit-LOD
//! `image_sample` under WQM with narrowed `EXEC` (`v_cmpx_gt_f32`) and
//! predicated uniform `image_store` + `image_atomic_umax`.
//!
//! Run automatically by `gfxstage --validation` (including Linux Lavapipe CI).
//! Verifies that every storage write/atomic helper call keeps its slot
//! argument wave-uniform (not wrapped in per-lane `OpSelect`), active lanes
//! (`x < 3`, cutting across the `x = 2..3` quad boundary) write/update the
//! expected `R32Uint` texels, inactive lanes (`x >= 3`) leave their initial
//! values untouched, and zero Vulkan validation errors occur.

use anyhow::{ensure, Result};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, ColorAttachment, CommandListKind, DrawArgs, Extent3, Offset3,
    RenderPassDesc, RootConstants, ScissorRect, SubmitDesc, TextureSubresource, VertexBufferView,
    Viewport,
};
use gantry_host_api::descriptor::{AddressMode, Filter, SamplerDesc};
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
    emit_fragment_root_with_options, emit_vertex_root, EmitOptions, ParamWidths, ReadOnlyResource,
    RootBlock, RootShape, SgprBinding, SpirvModule, VertexOptions,
};

const S_ENDPGM: u32 = 0xBF81_0000;
const EXEC_LO: u32 = 126;
const WIDTH: u32 = 8;
const HEIGHT: u32 = 8;
const UAV_HEIGHT: u32 = 16;
const DEADLINE_NS: u64 = 10_000_000_000;
const FORMAT_R32_UINT: u32 = 0x14;
const STORAGE_IMAGE_FLAG: u32 = 1 << 29;
const T_WORD3_2D: u32 = 0x9000_0FAC;
const INIT_TEXEL: u32 = 10;
const STORE_VAL: u32 = 0x1122_3344;
const UMAX_BASE: u32 = 100;
const CLEAR: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

const OP_ENTRY_POINT: u32 = 15;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_FUNCTION_CALL: u32 = 57;
const OP_IMAGE_TEXEL_POINTER: u32 = 60;
const OP_IMAGE_WRITE: u32 = 99;
const OP_SELECT: u32 = 169;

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

const fn mimg_w0(opcode: u32, dim: u32, dmask: u32, unorm: bool, glc: bool) -> u32 {
    0xF000_0000
        | ((opcode & 0x7F) << 18)
        | (opcode >> 7)
        | ((glc as u32) << 13)
        | ((unorm as u32) << 12)
        | (dmask << 8)
        | (dim << 3)
}

const fn mimg_w1(vdata: u8, vaddr: u8, rsrc: u8, sampler: Option<u8>) -> u32 {
    let smp = match sampler {
        Some(s) => ((s as u32) >> 2) << 21,
        None => 0,
    };
    (vaddr as u32) | ((vdata as u32) << 8) | (((rsrc as u32) >> 2) << 16) | smp
}

const fn exp_inst(target: u32, en: u32, v: [u32; 4], done: bool, vm: bool) -> [u32; 2] {
    let w0 = 0xF800_0000 | ((vm as u32) << 12) | ((done as u32) << 11) | (target << 4) | en;
    [w0, (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0]]
}

fn spirv_insts(words: &[u32]) -> Vec<(u32, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let count = (words[i] >> 16) as usize;
        let op = words[i] & 0xFFFF;
        out.push((op, &words[i + 1..i + count]));
        i += count;
    }
    out
}

fn assert_storage_slots_uniform(words: &[u32]) -> Result<()> {
    let insts = spirv_insts(words);
    let mut storage_helpers = std::collections::HashSet::new();
    let mut current_fn = None;
    for &(op, a) in &insts {
        if op == OP_FUNCTION {
            current_fn = Some(a[1]);
        } else if op == OP_FUNCTION_END {
            current_fn = None;
        } else if matches!(op, OP_IMAGE_WRITE | OP_IMAGE_TEXEL_POINTER) {
            if let Some(id) = current_fn {
                storage_helpers.insert(id);
            }
        }
    }
    let entry_fn = insts
        .iter()
        .find(|(op, _)| *op == OP_ENTRY_POINT)
        .map(|(_, a)| a[1])
        .ok_or_else(|| anyhow::anyhow!("missing OpEntryPoint"))?;
    let mut in_entry = false;
    let mut defs = std::collections::HashMap::new();
    let mut calls = Vec::new();
    for &(op, a) in &insts {
        if op == OP_FUNCTION {
            in_entry = a[1] == entry_fn;
            continue;
        }
        if op == OP_FUNCTION_END {
            in_entry = false;
            continue;
        }
        if !in_entry {
            continue;
        }
        if a.len() >= 2 && !matches!(op, 245..=250 | 253 | 254 | 62) {
            defs.insert(a[1], op);
        }
        if op == OP_FUNCTION_CALL && storage_helpers.contains(&a[2]) {
            calls.push(a);
        }
    }
    ensure!(
        calls.len() >= 2,
        "expected storage store and atomic helper calls, got {}",
        calls.len()
    );
    for call in calls {
        let slot_arg = call[3];
        ensure!(
            defs.get(&slot_arg) != Some(&OP_SELECT),
            "storage store/atomic helper slot arg %{slot_arg} must remain wave-uniform (no OpSelect)"
        );
    }
    Ok(())
}

fn compile_vertex() -> Result<SpirvModule> {
    let mut words = vec![
        vop1(0x01, 2, 128), // v_mov_b32 v2, 0.0
        vop1(0x01, 3, 242), // v_mov_b32 v3, 1.0
    ];
    words.extend_from_slice(&exp_inst(12, 0xF, [0, 1, 2, 3], true, false));
    words.push(S_ENDPGM);
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&bytes, false, 1)?;
    let input = |r: u8| {
        program
            .inputs
            .iter()
            .find(|(x, _)| *x == Reg::V(r))
            .map(|(_, v)| *v)
            .ok_or_else(|| anyhow::anyhow!("missing vertex input v{r}"))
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
    let root = RootBlock::layout(&[RootShape::Constants(20)], false)?;
    Ok(emit_vertex_root(
        &program,
        &io,
        &root,
        &[],
        VertexOptions::default(),
    )?)
}

fn compile_fragment() -> Result<SpirvModule> {
    // s[0:7] = sampled T#, s[8:11] = sampler S#, s[12:19] = R32Uint storage T#.
    let mut words = vec![
        sop1(0x04, 20, EXEC_LO),      // s_mov_b64 s[20:21], exec (save exact)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        vop2(0x08, 4, 255, 0),        // v_mul_f32 v4, 0.125, v0 (u)
        0.125f32.to_bits(),
        vop2(0x08, 5, 255, 1), // v_mul_f32 v5, 0.125, v1 (v)
        0.125f32.to_bits(),
        mimg_w0(0x020, 1, 0xF, false, false), // image_sample v[6:9], v[4:5], s[0:7], s[8:11]
        mimg_w1(6, 4, 0, Some(8)),
        sop2(0x0F, EXEC_LO, EXEC_LO, 20), // s_and_b64 exec, exec, s[20:21]
        vopc(0x14, 255, 0),               // v_cmpx_gt_f32 3.0, v0 (columns 0..2 active)
        3.0f32.to_bits(),
        vop1(0x07, 10, 256), // v_cvt_u32_f32 v10, v0 (x)
        vop1(0x07, 11, 257), // v_cvt_u32_f32 v11, v1 (y)
        vop1(0x01, 12, 255), // v_mov_b32 v12, STORE_VAL
        STORE_VAL,
        mimg_w0(0x008, 1, 0x1, true, false), // image_store v12, v[10:11], s[12:19]
        mimg_w1(12, 10, 12, None),
        vop2(0x25, 11, 128 + 8, 11), // v_add_nc_u32 v11, 8, v11 (y + 8)
        vop2(0x25, 13, 255, 10),     // v_add_nc_u32 v13, UMAX_BASE, v10 (100 + x)
        UMAX_BASE,
        mimg_w0(0x017, 1, 0x1, true, false), // image_atomic_umax v13, v[10:11], s[12:19]
        mimg_w1(13, 10, 12, None),
        sop1(0x04, EXEC_LO, 20), // s_mov_b64 exec, s[20:21]
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, [6, 7, 8, 9], true, true));
    words.push(S_ENDPGM);
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&bytes, false, 1)?;
    let input = |r: u8| {
        program
            .inputs
            .iter()
            .find(|(x, _)| *x == Reg::V(r))
            .map(|(_, v)| *v)
            .ok_or_else(|| anyhow::anyhow!("missing fragment input v{r}"))
    };
    let io = Io {
        inputs: vec![
            (input(0)?, Input::Position(0)),
            (input(1)?, Input::Position(1)),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(20)], false)?;
    let bindings: Vec<(u8, SgprBinding)> = (0..20)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    let opts = EmitOptions::default()
        .with_readonly_resources([ReadOnlyResource::SampledImagesDisjointFromStorageWrites]);
    let module = emit_fragment_root_with_options(
        &program,
        &io,
        &root,
        &bindings,
        &ParamWidths::default(),
        opts,
    )?;
    assert_storage_slots_uniform(&module.words)?;
    Ok(module)
}

pub fn verify(host: &VkHost) -> Result<String> {
    if !host
        .context()
        .features
        .shader_storage_image_write_without_format
    {
        return Ok(
            "SKIPPED: gfxstage PS WQM uniform store/atomic: device lacks shaderStorageImageWriteWithoutFormat"
                .to_string(),
        );
    }
    let vs = compile_vertex()?;
    let fs = compile_fragment()?;
    let gpu: &dyn HostGpu = host;
    let color = SubresourceRange::single(TextureAspect::Color);

    let sampled_tex = gpu.create_texture(&TextureDesc::texture_2d(
        WIDTH,
        HEIGHT,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            sampled: true,
            copy_dest: true,
            ..TextureUsage::NONE
        },
    ))?;
    let sampled_view = gpu.create_texture_view(&TextureViewDesc::level_zero(
        sampled_tex,
        Format::R8G8B8A8Unorm,
    ))?;
    let sampled_slot = host.image_slot(sampled_view)?;
    let sampled_bytes: Vec<u8> = [0u8, 255, 0, 255]
        .into_iter()
        .cycle()
        .take((WIDTH * HEIGHT * 4) as usize)
        .collect();
    let sampled_up = gpu.create_buffer(
        &BufferDesc::new(
            sampled_bytes.len() as u64,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    {
        let mut w = gpu.map_buffer(sampled_up, 0, sampled_bytes.len() as u64)?;
        w.write(0, &sampled_bytes)?;
        gpu.unmap_buffer(w);
    }

    let sampler_desc = SamplerDesc {
        filter: Filter::Nearest,
        mip_filter: Filter::Nearest,
        address_u: AddressMode::Clamp,
        address_v: AddressMode::Clamp,
        address_w: AddressMode::Clamp,
        ..SamplerDesc::default()
    };
    let sampler_slot = host.acquire_sampler_slot(&sampler_desc)?;

    let uav_tex = gpu.create_texture(&TextureDesc::texture_2d(
        WIDTH,
        UAV_HEIGHT,
        Format::R32Uint,
        TextureUsage {
            unordered_access: true,
            copy_dest: true,
            copy_source: true,
            ..TextureUsage::NONE
        },
    ))?;
    let uav_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(uav_tex, Format::R32Uint))?;
    let uav_slot = host.storage_image_slot(uav_view)?;
    let uav_byte_len = u64::from(WIDTH * UAV_HEIGHT * 4);
    let uav_init: Vec<u8> = vec![INIT_TEXEL; (WIDTH * UAV_HEIGHT) as usize]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let uav_up = gpu.create_buffer(
        &BufferDesc::new(
            uav_byte_len,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    {
        let mut w = gpu.map_buffer(uav_up, 0, uav_byte_len)?;
        w.write(0, &uav_init)?;
        gpu.unmap_buffer(w);
    }
    let uav_readback = gpu.create_buffer(
        &BufferDesc::new(uav_byte_len, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;

    let rt = gpu.create_texture(&TextureDesc::texture_2d(
        WIDTH,
        HEIGHT,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            render_target: true,
            copy_source: true,
            ..TextureUsage::NONE
        },
    ))?;
    let rt_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(rt, Format::R8G8B8A8Unorm))?;
    let rt_byte_len = u64::from(WIDTH * HEIGHT * 4);
    let rt_readback = gpu.create_buffer(
        &BufferDesc::new(rt_byte_len, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;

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

    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 20,
    }];
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&params))?;
    let elements = [VertexElement::new(0, 0, 0, VertexFormat::Float32x2)];
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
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

    let fence = gpu.create_fence(0)?;
    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(
                sampled_tex,
                color,
                ResourceState::Common,
                ResourceState::CopyDest,
            ),
            Barrier::texture(
                uav_tex,
                color,
                ResourceState::Common,
                ResourceState::CopyDest,
            ),
            Barrier::texture(
                rt,
                color,
                ResourceState::Common,
                ResourceState::RenderTarget,
            ),
            Barrier::buffer(uav_readback, ResourceState::Common, ResourceState::CopyDest),
            Barrier::buffer(rt_readback, ResourceState::Common, ResourceState::CopyDest),
        ],
    )?;
    gpu.copy_buffer_to_texture(
        list,
        &BufferTextureCopy {
            buffer: sampled_up,
            buffer_offset: 0,
            row_pitch: WIDTH * 4,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: sampled_tex,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(WIDTH, HEIGHT),
        },
    )?;
    gpu.copy_buffer_to_texture(
        list,
        &BufferTextureCopy {
            buffer: uav_up,
            buffer_offset: 0,
            row_pitch: WIDTH * 4,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: uav_tex,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(WIDTH, UAV_HEIGHT),
        },
    )?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(
                sampled_tex,
                color,
                ResourceState::CopyDest,
                ResourceState::ShaderResource,
            ),
            Barrier::texture(
                uav_tex,
                color,
                ResourceState::CopyDest,
                ResourceState::UnorderedAccess,
            ),
        ],
    )?;
    gpu.begin_render_pass(
        list,
        &RenderPassDesc::color(&[ColorAttachment::clear(rt_view, CLEAR)]),
    )?;
    gpu.set_viewports(
        list,
        &[Viewport::new(0.0, 0.0, WIDTH as f32, HEIGHT as f32)],
    )?;
    gpu.set_scissors(list, &[ScissorRect::new(0, 0, WIDTH, HEIGHT)])?;
    gpu.bind_graphics_pipeline(list, pipeline)?;
    let mut push = [0u32; 20];
    push[0] = sampled_slot;
    push[3] = T_WORD3_2D;
    push[8] = sampler_slot;
    push[12] = uav_slot;
    push[13] = STORAGE_IMAGE_FLAG | (FORMAT_R32_UINT << 20);
    push[15] = T_WORD3_2D;
    gpu.set_root_constants(list, RootConstants::new(0, &push))?;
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
                uav_tex,
                color,
                ResourceState::UnorderedAccess,
                ResourceState::CopySource,
            ),
            Barrier::texture(
                rt,
                color,
                ResourceState::RenderTarget,
                ResourceState::CopySource,
            ),
        ],
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: uav_readback,
            buffer_offset: 0,
            row_pitch: WIDTH * 4,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: uav_tex,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(WIDTH, UAV_HEIGHT),
        },
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: rt_readback,
            buffer_offset: 0,
            row_pitch: WIDTH * 4,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: rt,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(WIDTH, HEIGHT),
        },
    )?;
    gpu.end_command_list(list)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let mut uav_raw = vec![0u8; uav_byte_len as usize];
    {
        let mut w = gpu.map_buffer(uav_readback, 0, uav_byte_len)?;
        w.read(0, &mut uav_raw)?;
        gpu.unmap_buffer(w);
    }
    let mut rt_raw = vec![0u8; rt_byte_len as usize];
    {
        let mut w = gpu.map_buffer(rt_readback, 0, rt_byte_len)?;
        w.read(0, &mut rt_raw)?;
        gpu.unmap_buffer(w);
    }

    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let p = ((y * WIDTH + x) * 4) as usize;
            let px = &rt_raw[p..p + 4];
            ensure!(
                px == [0, 255, 0, 255],
                "WQM uniform store/atomic RT ({x},{y}) got {px:?}, expected green"
            );
            let s_idx = ((y * WIDTH + x) * 4) as usize;
            let got_store = u32::from_le_bytes(uav_raw[s_idx..s_idx + 4].try_into().unwrap());
            let want_store = if x < 3 { STORE_VAL } else { INIT_TEXEL };
            ensure!(
                got_store == want_store,
                "WQM uniform image_store ({x},{y}) got {got_store:#010x}, expected {want_store:#010x}"
            );
            let a_idx = (((y + HEIGHT) * WIDTH + x) * 4) as usize;
            let got_umax = u32::from_le_bytes(uav_raw[a_idx..a_idx + 4].try_into().unwrap());
            let want_umax = if x < 3 { UMAX_BASE + x } else { INIT_TEXEL };
            ensure!(
                got_umax == want_umax,
                "WQM uniform image_atomic_umax ({x},{y}) got {got_umax}, expected {want_umax}"
            );
        }
    }

    gpu.wait_idle()?;
    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_buffer(rt_readback);
    gpu.destroy_texture_view(rt_view);
    gpu.destroy_texture(rt);
    gpu.destroy_buffer(uav_readback);
    gpu.destroy_buffer(uav_up);
    gpu.destroy_texture_view(uav_view);
    gpu.destroy_texture(uav_tex);
    gpu.destroy_buffer(sampled_up);
    gpu.destroy_texture_view(sampled_view);
    gpu.destroy_texture(sampled_tex);
    gpu.destroy_buffer(vbuf);
    gpu.destroy_graphics_pipeline(pipeline);
    gpu.destroy_root_signature(sig);
    host.release_sampler_slot(sampler_slot);

    Ok("gfxstage PS WQM + narrowed EXEC + uniform image_store/image_atomic_umax PASS | cols 0..2 updated, cols 3..7 suppressed".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_block_member_types(words: &[u32]) -> Vec<u32> {
        const OP_TYPE_INT: u32 = 21;
        const OP_TYPE_POINTER: u32 = 32;
        const OP_TYPE_STRUCT: u32 = 30;
        const OP_VARIABLE: u32 = 59;
        const STORAGE_PUSH_CONSTANT: u32 = 9;

        let insts = spirv_insts(words);
        let mut int_widths = std::collections::HashMap::new();
        let mut ptr_pointees = std::collections::HashMap::new();
        let mut structs = std::collections::HashMap::new();
        let mut push_vars = Vec::new();

        for &(op, a) in &insts {
            match op {
                OP_TYPE_INT => {
                    int_widths.insert(a[0], a[1]);
                }
                OP_TYPE_POINTER => {
                    ptr_pointees.insert(a[0], (a[1], a[2]));
                }
                OP_TYPE_STRUCT => {
                    structs.insert(a[0], a[1..].to_vec());
                }
                OP_VARIABLE if a.get(2) == Some(&STORAGE_PUSH_CONSTANT) => {
                    push_vars.push(a[0]);
                }
                _ => {}
            }
        }
        assert_eq!(
            push_vars.len(),
            1,
            "expected exactly one PushConstant block"
        );
        let (class, struct_ty) = ptr_pointees[&push_vars[0]];
        assert_eq!(class, STORAGE_PUSH_CONSTANT);
        structs[&struct_ty]
            .iter()
            .map(|&member_ty| {
                *int_widths
                    .get(&member_ty)
                    .expect("push block member must be scalar u32")
            })
            .collect()
    }

    #[test]
    fn wqmstore_shaders_match_root_signature_without_static_samplers() {
        let vs = compile_vertex().expect("compile vertex");
        let fs = compile_fragment().expect("compile fragment");
        let expected = vec![32u32; 20];
        assert_eq!(push_block_member_types(&vs.words), expected);
        assert_eq!(push_block_member_types(&fs.words), expected);
    }
}
