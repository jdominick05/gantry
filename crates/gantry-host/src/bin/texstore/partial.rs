//! Sweep 4B: partial-`dmask` (`1..=0xE`, `d16=0/1`) `image_store` and
//! `image_store_mip` (`mip = 0`) verification on `VkHost`.
use anyhow::{anyhow, ensure, Result};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs, Extent3, Offset3,
    SubmitDesc, TextureSubresource,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
    TableRange,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::HostGpu;
use gfx10_spv::io::{Input, Io};
use gfx10_spv::ir::Reg;
use gfx10_spv::spirv::{emit_compute_root, RootBlock, RootShape, SgprBinding, TextureReflection};

const DEADLINE_NS: u64 = 5_000_000_000;

/// Hand-encoded GFX10 compute shader exercising partial-`dmask` `image_store`
/// and `image_store_mip` (`dmask` in `{0x1, 0x3, 0x5, 0xB}`, `d16` in `{0, 1}`).
///
/// Mirrored word-for-word in `spirv/tests/image.rs`.
pub(super) fn partial_store_program() -> Vec<u32> {
    let mut w = Vec::new();
    let mov_lit = |w: &mut Vec<u32>, vreg: u32, lit: u32| {
        w.extend([(0b0111_111 << 25) | (vreg << 17) | (1 << 9) | 0xFF, lit]);
    };
    let s_load_x8 = |w: &mut Vec<u32>, sdst: u8, sbase: u8, byte_off: u32| {
        w.extend([
            0xF40C_0000 | (u32::from(sdst) << 6) | u32::from(sbase >> 1),
            0xFA00_0000 | (byte_off & 0x1F_FFFF),
        ]);
    };
    let image_store = |w: &mut Vec<u32>,
                       mip: bool,
                       dmask: u8,
                       dim: u32,
                       vdata: u8,
                       vaddr: u8,
                       rsrc: u8,
                       d16: bool| {
        let op_bits = if mip { 0xF024_0000 } else { 0xF020_0000 };
        w.extend([
            op_bits | (dim << 3) | (u32::from(dmask) << 8),
            u32::from(vaddr)
                | (u32::from(vdata) << 8)
                | ((u32::from(rsrc) >> 2) << 16)
                | (u32::from(d16) << 31),
        ]);
    };

    // s0 = TablePtr32(field=0, range=0) -> [2D_R32U, 2D_RGBA16F, 2D_RGBA8, 2D_RGBA16F_MIP]
    w.push(0xBE8A_0300); // s_mov_b32 s10, s0
    w.push(0xBE8B_0380); // s_mov_b32 s11, 0
    s_load_x8(&mut w, 16, 10, 0); // R32Uint
    s_load_x8(&mut w, 24, 10, 32); // R16G16B16A16Float (dmask 0x3 d16)
    s_load_x8(&mut w, 32, 10, 64); // R8G8B8A8Unorm (dmask 0x5)
    s_load_x8(&mut w, 40, 10, 96); // R16G16B16A16Float (mip=0 dmask 0xB d16)

    // 1. R32Uint: dmask=0x1, d16=0 on x == 0 only (x == 1 keeps pre-filled sentinel 0xAAAA_BBBB).
    w.push(0x7E04_0280); // v2 = 0 (mip = 0 for step 4, defined under entry EXEC)
    mov_lit(&mut w, 4, 0x1234_5678);
    w.extend([
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
        0x7DA4_0080, // v_cmpx_eq_u32 0, v0
    ]);
    image_store(&mut w, false, 0x1, 1, 4, 0, 16, false);
    w.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]

    // 2. R16G16B16A16Float: dmask=0x3, d16=1 -> 1 data VGPR: (0.5f16, -1.5f16); B/A zero-filled.
    mov_lit(&mut w, 5, 0xBE00_3800);
    image_store(&mut w, false, 0x3, 1, 5, 0, 24, true);

    // 3. R8G8B8A8Unorm: dmask=0x5 (R, B), d16=0 -> 2 data VGPRs: (0.5f32, 1.0f32); G/A zero-filled.
    mov_lit(&mut w, 6, 0.5f32.to_bits());
    mov_lit(&mut w, 7, 1.0f32.to_bits());
    image_store(&mut w, false, 0x5, 1, 6, 0, 32, false);

    // 4. R16G16B16A16Float: image_store_mip (mip=0), dmask=0xB (R, G, A), d16=1 -> 2 data VGPRs:
    // v[8:9] = [0x4000_3C00 (1.0, 2.0), 0x0000_B800 (-0.5, unused)], v2 = 0 (mip=0).
    mov_lit(&mut w, 8, 0x4000_3C00);
    mov_lit(&mut w, 9, 0x0000_B800);
    image_store(&mut w, true, 0xB, 1, 8, 0, 40, true);

    w.push(0xBF81_0000); // s_endpgm
    w
}

pub(super) fn verify(host: &VkHost) -> Result<String> {
    use ResourceState::{Common, CopyDest, CopySource, UnorderedAccess};
    let gpu: &dyn HostGpu = host;

    let words = partial_store_program();
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 32)?;
    let input = |reg: Reg| {
        program
            .inputs
            .iter()
            .find(|(r, _)| *r == reg)
            .map(|(_, v)| *v)
            .ok_or_else(|| anyhow!("partial_store shader missing {reg:?}"))
    };
    let io = Io {
        inputs: vec![
            (input(Reg::V(0))?, Input::ThreadIdInGroup(0)),
            (input(Reg::V(1))?, Input::ThreadIdInGroup(1)),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Table(1)], false)?;
    let spirv = emit_compute_root(
        &program,
        &io,
        &root,
        &[(0, SgprBinding::TablePtr32 { field: 0, range: 0 })],
        [2, 2, 1],
        0,
    )?;
    ensure!(
        spirv
            .texture
            .is_some_and(|t: TextureReflection| t.uses_storage_images),
        "expected storage image reflection"
    );

    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[RootParameter::Table {
        shader_register: 0,
        register_space: 0,
        ranges: &[TableRange::new(DescriptorKind::UnorderedAccessView, 4)],
    }]))?;
    let pipe = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
        sig,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&spirv.words),
            "main",
        ),
    ))?;

    let usage = TextureUsage {
        unordered_access: true,
        copy_source: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let tex_r32u = gpu.create_texture(&TextureDesc::texture_2d(2, 2, Format::R32Uint, usage))?;
    let tex_f16a = gpu.create_texture(&TextureDesc::texture_2d(
        2,
        2,
        Format::R16G16B16A16Float,
        usage,
    ))?;
    let tex_rgba8 =
        gpu.create_texture(&TextureDesc::texture_2d(2, 2, Format::R8G8B8A8Unorm, usage))?;
    let tex_f16b = gpu.create_texture(&TextureDesc::texture_2d(
        2,
        2,
        Format::R16G16B16A16Float,
        usage,
    ))?;

    let view_r32u =
        gpu.create_texture_view(&TextureViewDesc::level_zero(tex_r32u, Format::R32Uint))?;
    let view_f16a = gpu.create_texture_view(&TextureViewDesc::level_zero(
        tex_f16a,
        Format::R16G16B16A16Float,
    ))?;
    let view_rgba8 = gpu.create_texture_view(&TextureViewDesc::level_zero(
        tex_rgba8,
        Format::R8G8B8A8Unorm,
    ))?;
    let view_f16b = gpu.create_texture_view(&TextureViewDesc::level_zero(
        tex_f16b,
        Format::R16G16B16A16Float,
    ))?;

    let uav_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::UnorderedAccessView,
        4,
    ))?;
    gpu.write_descriptors(
        uav_heap,
        0,
        &[
            Descriptor::Texture(view_r32u),
            Descriptor::Texture(view_f16a),
            Descriptor::Texture(view_rgba8),
            Descriptor::Texture(view_f16b),
        ],
    )?;
    gpu.descriptors_written(DescriptorRange::new(uav_heap, 0, 4));

    let seed = gpu
        .create_buffer(&BufferDesc::new(16, BufferUsage::STAGING).in_memory(MemoryClass::Upload))?;
    let seed_bytes: Vec<u8> = [0xAAAA_BBBBu32; 4]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    {
        let mut w = gpu.map_buffer(seed, 0, 16)?;
        w.write(0, &seed_bytes)?;
        gpu.unmap_buffer(w);
    }

    let mk_rb = |size| {
        gpu.create_buffer(
            &BufferDesc::new(size, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
        )
    };
    let rb_r32u = mk_rb(16)?;
    let rb_f16a = mk_rb(32)?;
    let rb_rgba8 = mk_rb(16)?;
    let rb_f16b = mk_rb(32)?;

    let color = SubresourceRange::single(TextureAspect::Color);
    let list = gpu.create_command_list(CommandListKind::Compute)?;
    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::buffer(seed, Common, ResourceState::CopySource),
            Barrier::buffer(rb_r32u, Common, CopyDest),
            Barrier::buffer(rb_f16a, Common, CopyDest),
            Barrier::buffer(rb_rgba8, Common, CopyDest),
            Barrier::buffer(rb_f16b, Common, CopyDest),
            Barrier::texture(tex_r32u, color, Common, CopyDest),
            Barrier::texture(tex_f16a, color, Common, UnorderedAccess),
            Barrier::texture(tex_rgba8, color, Common, UnorderedAccess),
            Barrier::texture(tex_f16b, color, Common, UnorderedAccess),
        ],
    )?;
    gpu.copy_buffer_to_texture(
        list,
        &BufferTextureCopy {
            buffer: seed,
            buffer_offset: 0,
            row_pitch: 8,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: tex_r32u,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(2, 2),
        },
    )?;
    gpu.barriers(
        list,
        &[Barrier::texture(tex_r32u, color, CopyDest, UnorderedAccess)],
    )?;
    gpu.bind_compute_pipeline(list, pipe)?;
    gpu.set_descriptor_table(
        list,
        DescriptorTable::new(0, &[DescriptorRange::new(uav_heap, 0, 4)]),
    )?;
    gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(tex_r32u, color, UnorderedAccess, CopySource),
            Barrier::texture(tex_f16a, color, UnorderedAccess, CopySource),
            Barrier::texture(tex_rgba8, color, UnorderedAccess, CopySource),
            Barrier::texture(tex_f16b, color, UnorderedAccess, CopySource),
        ],
    )?;
    for (buf, tex, row_pitch) in [
        (rb_r32u, tex_r32u, 8u32),
        (rb_f16a, tex_f16a, 16),
        (rb_rgba8, tex_rgba8, 8),
        (rb_f16b, tex_f16b, 16),
    ] {
        gpu.copy_texture_to_buffer(
            list,
            &BufferTextureCopy {
                buffer: buf,
                buffer_offset: 0,
                row_pitch,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: tex,
                    subresource: color,
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(2, 2),
            },
        )?;
    }
    gpu.end_command_list(list)?;

    let fence = gpu.create_fence(0)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let read = |buf, len: u64| -> Result<Vec<u8>> {
        let mut out = vec![0u8; len as usize];
        let mut window = gpu.map_buffer(buf, 0, len)?;
        window.read(0, &mut out)?;
        gpu.unmap_buffer(window);
        Ok(out)
    };
    let got_r32u: Vec<u32> = read(rb_r32u, 16)?
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    ensure!(
        got_r32u == [0x1234_5678, 0xAAAA_BBBB, 0x1234_5678, 0xAAAA_BBBB],
        "partial dmask=0x1 R32Uint: {got_r32u:?}"
    );

    let got_f16a: Vec<u16> = read(rb_f16a, 32)?
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    for texel in got_f16a.chunks_exact(4) {
        ensure!(
            texel == [0x3800, 0xBE00, 0x0000, 0x0000],
            "partial dmask=0x3 d16 RGBA16F: {texel:?}"
        );
    }

    let got_rgba8 = read(rb_rgba8, 16)?;
    for texel in got_rgba8.chunks_exact(4) {
        ensure!(
            texel == [128, 0, 255, 0],
            "partial dmask=0x5 RGBA8Unorm: {texel:?}"
        );
    }

    let got_f16b: Vec<u16> = read(rb_f16b, 32)?
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    for texel in got_f16b.chunks_exact(4) {
        ensure!(
            texel == [0x3C00, 0x4000, 0x0000, 0xB800],
            "partial dmask=0xB d16 mip=0 RGBA16F: {texel:?}"
        );
    }

    gpu.wait_idle()?;
    gpu.destroy_command_list(list);
    gpu.destroy_fence(fence);
    gpu.destroy_compute_pipeline(pipe);
    gpu.destroy_root_signature(sig);
    gpu.destroy_descriptor_heap(uav_heap);
    for buf in [rb_f16b, rb_rgba8, rb_f16a, rb_r32u, seed] {
        gpu.destroy_buffer(buf);
    }
    for view in [view_f16b, view_rgba8, view_f16a, view_r32u] {
        gpu.destroy_texture_view(view);
    }
    for tex in [tex_f16b, tex_rgba8, tex_f16a, tex_r32u] {
        gpu.destroy_texture(tex);
    }

    Ok(
        "partial-dmask image_store[_mip] (0x1 R32Uint, 0x3 d16 RGBA16F, 0x5 RGBA8, 0xB d16 mip=0)"
            .to_string(),
    )
}
