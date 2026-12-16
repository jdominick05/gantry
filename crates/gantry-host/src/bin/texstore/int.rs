//! (#429) Non-`R32Uint` uint (`R16Uint`, `R8G8B8A8Uint`) and signed int (`R32Sint`)
//! storage image GPU proof (`texstore`).
//!
//! Creates 2x2 `STORAGE | COPY_SRC` textures for `R16Uint`, `R8G8B8A8Uint`, and
//! `R32Sint`, binds them through a UAV descriptor table, dispatches a GFX10
//! machine-code compute shader translated via `emit_compute_root` that writes
//! unsigned, packed RGBA8 uint, and negative/sNaN-bit signed `i32` values via
//! `image_store`, copies the textures back, and asserts bit-exact readback.

use anyhow::{ensure, Result};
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
use gfx10_spv::io::Io;
use gfx10_spv::spirv::{emit_compute_root, RootBlock, RootShape, SgprBinding};

use super::{read, DEADLINE_NS};

const fn mimg_word0(opcode: u32, dim: u32, dmask: u32) -> u32 {
    0xF000_0000 | (opcode << 18) | (dim << 3) | (dmask << 8)
}

const fn mimg_word1(vdata: u8, vaddr: u8, rsrc: u8) -> u32 {
    (vaddr as u32) | ((vdata as u32) << 8) | (((rsrc as u32) >> 2) << 16)
}

fn build_program() -> Vec<u32> {
    let mut w = Vec::new();
    let mov_lit = |w: &mut Vec<u32>, v: u32, imm: u32| {
        w.extend([0x7E00_02FF | (v << 17), imm]);
    };
    let s_load_x8 = |w: &mut Vec<u32>, dst: u8, base: u8, off: u32| {
        w.extend([
            0xF40C_0000 | (u32::from(dst) << 6) | (u32::from(base) >> 1),
            0xFA00_0000 | off,
        ]);
    };
    let emit_store = |w: &mut Vec<u32>, rsrc: u8, x: u32, y: u32, data: [u32; 4]| {
        mov_lit(w, 0, x);
        mov_lit(w, 1, y);
        mov_lit(w, 4, data[0]);
        mov_lit(w, 5, data[1]);
        mov_lit(w, 6, data[2]);
        mov_lit(w, 7, data[3]);
        w.extend([mimg_word0(0x008, 1, 0xF), mimg_word1(4, 0, rsrc)]);
    };

    // s0 = TablePtr32(field=0, range=0)
    w.push(0xBE8A_0300); // s_mov_b32 s10, s0
    w.push(0xBE8B_0380); // s_mov_b32 s11, 0
    s_load_x8(&mut w, 16, 10, 0); // slot 0: R16Uint
    s_load_x8(&mut w, 24, 10, 32); // slot 1: R8G8B8A8Uint
    s_load_x8(&mut w, 32, 10, 64); // slot 2: R32Sint

    // R16Uint (s[16:23])
    emit_store(&mut w, 16, 0, 0, [123, 0, 0, 1]);
    emit_store(&mut w, 16, 1, 0, [456, 0, 0, 1]);
    emit_store(&mut w, 16, 0, 1, [789, 0, 0, 1]);
    emit_store(&mut w, 16, 1, 1, [65535, 0, 0, 1]);

    // R8G8B8A8Uint (s[24:31])
    emit_store(&mut w, 24, 0, 0, [10, 20, 30, 40]);
    emit_store(&mut w, 24, 1, 0, [255, 0, 128, 1]);
    emit_store(&mut w, 24, 0, 1, [1, 2, 3, 4]);
    emit_store(&mut w, 24, 1, 1, [42, 84, 168, 250]);

    // R32Sint (s[32:39]): negative and sNaN bit values
    emit_store(&mut w, 32, 0, 0, [(-1i32) as u32, 0, 0, 1]);
    emit_store(&mut w, 32, 1, 0, [i32::MIN as u32, 0, 0, 1]);
    emit_store(&mut w, 32, 0, 1, [0x7F80_0001, 0, 0, 1]);
    emit_store(&mut w, 32, 1, 1, [(-42i32) as u32, 0, 0, 1]);

    w.push(0xBF81_0000); // s_endpgm
    w
}

pub(super) fn verify(host: &VkHost) -> Result<String> {
    use ResourceState::{Common, CopyDest, CopySource, UnorderedAccess};
    let gpu: &dyn HostGpu = host;

    let words = build_program();
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 32)?;
    let root_block = RootBlock::layout(&[RootShape::Table(1)], false)?;
    let bindings = [(0, SgprBinding::TablePtr32 { field: 0, range: 0 })];
    let module = emit_compute_root(
        &program,
        &Io::default(),
        &root_block,
        &bindings,
        [1, 1, 1],
        0,
    )?;

    let uav_copy = TextureUsage {
        unordered_access: true,
        copy_source: true,
        ..TextureUsage::NONE
    };
    let r16u_tex = gpu.create_texture(&TextureDesc::texture_2d(2, 2, Format::R16Uint, uav_copy))?;
    let rgba8u_tex = gpu.create_texture(&TextureDesc::texture_2d(
        2,
        2,
        Format::R8G8B8A8Uint,
        uav_copy,
    ))?;
    let r32s_tex = gpu.create_texture(&TextureDesc::texture_2d(2, 2, Format::R32Sint, uav_copy))?;

    let r16u_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(r16u_tex, Format::R16Uint))?;
    let rgba8u_view = gpu.create_texture_view(&TextureViewDesc::level_zero(
        rgba8u_tex,
        Format::R8G8B8A8Uint,
    ))?;
    let r32s_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(r32s_tex, Format::R32Sint))?;

    let uav_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::UnorderedAccessView,
        3,
    ))?;
    gpu.write_descriptors(
        uav_heap,
        0,
        &[
            Descriptor::StorageTexture(r16u_view),
            Descriptor::StorageTexture(rgba8u_view),
            Descriptor::StorageTexture(r32s_view),
        ],
    )?;
    gpu.descriptors_written(DescriptorRange::new(uav_heap, 0, 3));

    let rb_r16u = gpu.create_buffer(
        &BufferDesc::new(8, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let rb_rgba8u = gpu.create_buffer(
        &BufferDesc::new(16, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let rb_r32s = gpu.create_buffer(
        &BufferDesc::new(16, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;

    let table_ranges = [TableRange::new(DescriptorKind::UnorderedAccessView, 3)];
    let root_params = [RootParameter::Table {
        shader_register: 0,
        register_space: 0,
        ranges: &table_ranges,
    }];
    let signature = gpu.create_root_signature(&RootSignatureDesc::new(&root_params))?;
    let pipeline = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
        signature,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&module.words),
            "main",
        ),
    ))?;

    let color = SubresourceRange::single(TextureAspect::Color);
    let list = gpu.create_command_list(CommandListKind::Compute)?;
    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(r16u_tex, color, Common, UnorderedAccess),
            Barrier::texture(rgba8u_tex, color, Common, UnorderedAccess),
            Barrier::texture(r32s_tex, color, Common, UnorderedAccess),
            Barrier::buffer(rb_r16u, Common, CopyDest),
            Barrier::buffer(rb_rgba8u, Common, CopyDest),
            Barrier::buffer(rb_r32s, Common, CopyDest),
        ],
    )?;
    gpu.bind_compute_pipeline(list, pipeline)?;
    gpu.set_descriptor_table(
        list,
        DescriptorTable::new(0, &[DescriptorRange::new(uav_heap, 0, 3)]),
    )?;
    gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(r16u_tex, color, UnorderedAccess, CopySource),
            Barrier::texture(rgba8u_tex, color, UnorderedAccess, CopySource),
            Barrier::texture(r32s_tex, color, UnorderedAccess, CopySource),
        ],
    )?;
    let copy_2x2 = |tex, buf, row_pitch| BufferTextureCopy {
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
    };
    gpu.copy_texture_to_buffer(list, &copy_2x2(r16u_tex, rb_r16u, 4))?;
    gpu.copy_texture_to_buffer(list, &copy_2x2(rgba8u_tex, rb_rgba8u, 8))?;
    gpu.copy_texture_to_buffer(list, &copy_2x2(r32s_tex, rb_r32s, 8))?;
    gpu.end_command_list(list)?;

    let fence = gpu.create_fence(0)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let got_r16u: Vec<u16> = read(gpu, rb_r16u, 8)?
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    ensure!(
        got_r16u == [123, 456, 789, 65535],
        "R16Uint storage readback mismatch: {got_r16u:?}"
    );

    let got_rgba8u = read(gpu, rb_rgba8u, 16)?;
    let want_rgba8u = [
        10u8, 20, 30, 40, 255, 0, 128, 1, 1, 2, 3, 4, 42, 84, 168, 250,
    ];
    ensure!(
        got_rgba8u == want_rgba8u,
        "R8G8B8A8Uint storage readback mismatch: {got_rgba8u:?}"
    );

    let got_r32s: Vec<u32> = read(gpu, rb_r32s, 16)?
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let want_r32s = [
        (-1i32) as u32,
        i32::MIN as u32,
        0x7F80_0001,
        (-42i32) as u32,
    ];
    ensure!(
        got_r32s == want_r32s,
        "R32Sint storage readback mismatch: {got_r32s:#010x?} vs {want_r32s:#010x?}"
    );

    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_compute_pipeline(pipeline);
    gpu.destroy_root_signature(signature);
    gpu.destroy_descriptor_heap(uav_heap);
    for buf in [rb_r32s, rb_rgba8u, rb_r16u] {
        gpu.destroy_buffer(buf);
    }
    for view in [r32s_view, rgba8u_view, r16u_view] {
        gpu.destroy_texture_view(view);
    }
    for tex in [r32s_tex, rgba8u_tex, r16u_tex] {
        gpu.destroy_texture(tex);
    }

    Ok("integer storage: R16Uint/R8G8B8A8Uint/R32Sint(-1/MIN/sNaN/-42) exact".to_string())
}
