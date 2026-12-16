//! #372 / #482, `texsample --vkhost --static`: static samplers sampled with
//! no S# materialized in SGPRs.
//!
//! Pass 1 (#372): `[ResourceHeap, Constants { 4 }, Uav]` plus two static
//! samplers — nearest/clamp-to-edge and bilinear/repeat — so `VkHost`
//! writes its S# table (one translated S# per entry, word 0 the sampler
//! slot, word 1 `SAMPLER_FLOAT_ONLY`) and puts the table's address in the
//! push block's last field (RFC 0008 sections 2 and 5). The translated
//! program loads its T# through the resource-heap root as in `--heap`, but
//! contains no entry load for either S#: its two `image_sample`s name
//! `s[32:35]` and `s[36:39]`, bound as `SgprBinding::StaticSampler` entries
//! 0 and 1.
//!
//! Pass 2 (#482): `[ResourceHeap, SamplerHeap, Constants { 4 }, Uav]` plus
//! the same two static samplers, using `EmitOptions::with_static_sampler_sites`
//! (`StaticSamplerSite`) with zero `SgprBinding::StaticSampler` bindings.
//! The shader touches all 106 SGPRs (`s0..s105`) and reuses `s[32:35]`
//! across a dynamic `SamplerHeap` `image_sample_lz` (`Nearest/Wrap`), an ALU
//! op (`s_add_u32`), an SMEM load (`s_load_dwordx8` of an `R32Uint` T#),
//! zeroing in the `0..106` touch loop, and four `StaticSamplerSite`
//! `image_sample_lz` sites: nearest/clamp (`index 0`) and bilinear/repeat
//! (`index 1`) on `RGBA8`, plus nearest/clamp (`SAMPLER_FLOAT_ONLY = 0`) and
//! bilinear/repeat (`SAMPLER_FLOAT_ONLY = 1`) on `R32Uint` (`#429` guard).
//!
//! `spirv/tests/static_sampler.rs` in `gfx10-spv` mirrors both shaders on an
//! interpreter; change both.

use anyhow::{ensure, Result};
use gantry_host::context::{validation_errors, Context};
use gantry_host::texture;
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, CommandListKind, DispatchArgs, Extent3, Offset3, RootConstants,
    RootDescriptor, SubmitDesc, TextureSubresource,
};
use gantry_host_api::descriptor::{
    AddressMode, Descriptor, DescriptorHeapDesc, DescriptorKind, DescriptorRange, Filter,
    SamplerDesc,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
    StaticSampler,
};
use gantry_host_api::resource::{
    BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect, TextureDesc,
    TextureUsage, TextureViewDesc,
};
use gantry_host_api::HostGpu;
use gfx10_spv::io::Io;
use gfx10_spv::spirv::{
    emit_compute_root, emit_compute_root_with, EmitOptions, HeapBinding, HeapKind, RootBlock,
    RootShape, SgprBinding, StaticSamplerSite,
};

use super::heap::{
    buffer, fill, mubuf, read, s_load, s_lshl, s_mov_zero, sampler, to_bytes, unorm, v_mov_sgpr,
    BUFFER_STORE_DWORDX4, IMAGE_SAMPLE,
};

/// An `image_*` word pair, 2D, `dmask:0xf` (heap.rs's private helper).
const fn mimg(op: u32, vdata: u32, vaddr: u32, srsrc: u32, ssamp: u32) -> [u32; 2] {
    [
        0xF000_0000 | (op << 18) | (0xF << 8) | (1 << 3),
        vaddr | (vdata << 8) | ((srsrc >> 2) << 16) | ((ssamp >> 2) << 21),
    ]
}
use super::{SIZE, TEXELS, TEXEL_BYTES};

pub(super) const DEADLINE_NS: u64 = 10_000_000_000;

/// The program, in the registers the header documents: the resource heap
/// at `s8` (high dword `s9` set to 0), constants 0-3 in `s16-s19` (T#
/// index, `u` bits, `v` bits, output slot), the output V# in `s[40:43]`.
///
/// ```text
/// s_mov_b32 s9, 0
/// s_lshl_b32 s7, s16, 5
/// s_load_dwordx8 s[24:31], s[8:9], s7       ; the T#
/// v_mov_b32 v2, s17                         ; u
/// v_mov_b32 v3, s18                         ; v
/// s_lshl_b32 s5, s19, 4                     ; output slot, in bytes
/// v_mov_b32 v1, s5
/// image_sample v[4:7], v[2:3], s[24:31], s[32:35]   ; static sampler 0
/// image_sample v[8:11], v[2:3], s[24:31], s[36:39]  ; static sampler 1
/// buffer_store_dwordx4 v[4:7], v1, s[40:43] offen
/// buffer_store_dwordx4 v[8:11], v1, s[40:43] offen:16
/// ```
pub(super) fn words() -> Vec<u32> {
    let mut w = vec![s_mov_zero(9), s_lshl(7, 16, 5)];
    w.extend(s_load(3, 24, 8, 7));
    w.push(v_mov_sgpr(2, 17));
    w.push(v_mov_sgpr(3, 18));
    w.push(s_lshl(5, 19, 4));
    w.push(v_mov_sgpr(1, 5));
    w.extend(mimg(IMAGE_SAMPLE, 4, 2, 24, 32));
    w.extend(mimg(IMAGE_SAMPLE, 8, 2, 24, 36));
    w.extend(mubuf(BUFFER_STORE_DWORDX4, 4, 1, 40, 0, true));
    w.extend(mubuf(BUFFER_STORE_DWORDX4, 8, 1, 40, 16, true));
    w.push(0xBF81_0000);
    w
}

fn io_none() -> Io {
    Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

/// `[ResourceHeap, Constants { 4 }, Uav]` plus the sampler table field,
/// matching the host signature's layout (RFC 0008 section 2.2).
fn block() -> Result<RootBlock> {
    Ok(RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Constants(4),
            RootShape::Descriptor,
        ],
        true,
    )?)
}

fn static_group(base: u8, index: u32) -> Vec<(u8, SgprBinding)> {
    (0..4)
        .map(|d| {
            (
                base + d as u8,
                SgprBinding::StaticSampler {
                    index,
                    count: 2,
                    dword: d,
                },
            )
        })
        .collect()
}

fn bindings() -> Vec<(u8, SgprBinding)> {
    let mut b = vec![(8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 }))];
    b.extend((0..4).map(|d| (16 + d as u8, SgprBinding::Constant { field: 1, dword: d })));
    b.extend((0..4).map(|d| (40 + d as u8, SgprBinding::Descriptor { field: 2, dword: d })));
    b.extend(static_group(32, 0));
    b.extend(static_group(36, 1));
    b
}

const IMAGE_SAMPLE_LZ: u32 = 0x27;
const R32U_TEXEL: u32 = 0xDEAD_BEEF;

const fn s_add_u32(sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

const fn s_mov_sgpr(sdst: u32, ssrc: u32) -> u32 {
    0xBE80_0300 | (sdst << 16) | ssrc
}

const fn s_load_imm(op: u32, sdata: u32, sbase: u32, offset: u32) -> [u32; 2] {
    [
        0xF400_0000 | (op << 18) | (sdata << 6) | (sbase >> 1),
        (125 << 25) | (offset & 0x001F_FFFF),
    ]
}

/// Pass 2 (#482): `s[32:35]` is reused across a dynamic `SamplerHeap`
/// `image_sample_lz`, ALU (`s_add_u32`), SMEM (`s_load_dwordx8` of `R32Uint`
/// T# at heap slot 1), the `0..106` SGPR touch loop, and four
/// `StaticSamplerSite` `image_sample_lz` sites (`RGBA8` nearest/clamp &
/// bilinear/repeat, plus `R32Uint` nearest/clamp & bilinear/repeat `#429`).
pub(super) fn site_reuse_words() -> Vec<u32> {
    let mut w = vec![s_mov_zero(9), s_mov_zero(11), s_lshl(7, 16, 5)];
    w.extend(s_load(3, 24, 8, 7)); // RGBA8 T# -> s[24:31]
    w.extend(s_load_imm(2, 32, 10, 0)); // dynamic S# -> s[32:35]
    w.push(v_mov_sgpr(2, 17)); // u
    w.push(v_mov_sgpr(3, 18)); // v
    w.push(s_lshl(5, 19, 4)); // output_slot * 16
    w.push(v_mov_sgpr(1, 5));
    // Sample 0 (dynamic Nearest/Wrap in s[32:35]) -> v[4:7].
    w.extend(mimg(IMAGE_SAMPLE_LZ, 4, 2, 24, 32));
    // Reuse s[32:35] for ALU and SMEM load of R32Uint T# at slot 1 -> s[48:55].
    w.push(s_add_u32(4, 32, 33));
    w.push(s_mov_sgpr(32, 8));
    w.push(s_mov_zero(33));
    w.extend(s_load_imm(3, 48, 32, 32));
    // Touch every SGPR s0..s105 (zeroing s[32:35] too) while keeping T#s & V#.
    for sgpr in 0..106u32 {
        let keep = (24..32).contains(&sgpr) || (40..44).contains(&sgpr) || (48..56).contains(&sgpr);
        if !keep {
            w.push(s_mov_zero(sgpr));
        }
    }
    // Samples 1..=4 all name s[32:35] and override via StaticSamplerSite.
    w.extend(mimg(IMAGE_SAMPLE_LZ, 8, 2, 24, 32)); // RGBA8 static 0 (nearest/clamp)
    w.extend(mimg(IMAGE_SAMPLE_LZ, 12, 2, 24, 32)); // RGBA8 static 1 (bilinear/repeat)
    w.extend(mimg(IMAGE_SAMPLE_LZ, 16, 2, 48, 32)); // R32Uint static 0 (allowed)
    w.extend(mimg(IMAGE_SAMPLE_LZ, 20, 2, 48, 32)); // R32Uint static 1 (SAMPLER_FLOAT_ONLY -> 0)
    w.extend(mubuf(BUFFER_STORE_DWORDX4, 4, 1, 40, 0, true));
    w.extend(mubuf(BUFFER_STORE_DWORDX4, 8, 1, 40, 16, true));
    w.extend(mubuf(BUFFER_STORE_DWORDX4, 12, 1, 40, 32, true));
    w.extend(mubuf(BUFFER_STORE_DWORDX4, 16, 1, 40, 48, true));
    w.extend(mubuf(BUFFER_STORE_DWORDX4, 20, 1, 40, 64, true));
    w.push(0xBF81_0000);
    w
}

fn site_reuse_block() -> Result<RootBlock> {
    Ok(RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Heap(HeapKind::Sampler),
            RootShape::Constants(4),
            RootShape::Descriptor,
        ],
        true,
    )?)
}

fn site_reuse_bindings() -> Vec<(u8, SgprBinding)> {
    let mut b = vec![
        (8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (10, SgprBinding::Heap(HeapBinding::Ptr32 { field: 1 })),
    ];
    b.extend((0..4).map(|d| (16 + d as u8, SgprBinding::Constant { field: 2, dword: d })));
    b.extend((0..4).map(|d| (40 + d as u8, SgprBinding::Descriptor { field: 3, dword: d })));
    b
}

fn translate_site_reuse() -> Result<Vec<u32>> {
    let bytes: Vec<u8> = site_reuse_words()
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let program = gfx10_spv::ir::build(&bytes, false, 32)?;
    let sample_insts: Vec<usize> = program.blocks[0]
        .insts
        .iter()
        .enumerate()
        .filter_map(|(ii, inst)| (inst.name() == "image_sample_lz").then_some(ii))
        .collect();
    ensure!(
        sample_insts.len() == 5,
        "expected 5 image_sample_lz sites, got {}",
        sample_insts.len()
    );
    // Site 0 is dynamic (SamplerHeap[0]); sites 1..=4 use StaticSamplerSite.
    let options = EmitOptions::default().with_static_sampler_sites([
        StaticSamplerSite {
            block: 0,
            inst: sample_insts[1],
            index: 0,
            count: 2,
        },
        StaticSamplerSite {
            block: 0,
            inst: sample_insts[2],
            index: 1,
            count: 2,
        },
        StaticSamplerSite {
            block: 0,
            inst: sample_insts[3],
            index: 0,
            count: 2,
        },
        StaticSamplerSite {
            block: 0,
            inst: sample_insts[4],
            index: 1,
            count: 2,
        },
    ]);
    let module = emit_compute_root_with(
        &program,
        &io_none(),
        &site_reuse_block()?,
        &site_reuse_bindings(),
        [1, 1, 1],
        0,
        options,
    )?;
    Ok(module.words)
}

/// The nearest/wrap model: the texel at `floor(u * 4) mod 4`, `floor(v * 4) mod 4`.
fn nearest_wrap(u: f32, v: f32) -> [u8; 4] {
    let x = ((u * 4.0).floor() as i32).rem_euclid(4) as usize;
    let y = ((v * 4.0).floor() as i32).rem_euclid(4) as usize;
    TEXELS[y * 4 + x]
}

fn translate() -> Result<Vec<u32>> {
    let bytes: Vec<u8> = words().iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&bytes, false, 32)?;
    let module = emit_compute_root(&program, &io_none(), &block()?, &bindings(), [1, 1, 1], 0)?;
    Ok(module.words)
}

/// The nearest/clamp model: the texel at `floor(u * 4)`, `floor(v * 4)`,
/// clamped to the edge.
fn nearest(u: f32, v: f32) -> [u8; 4] {
    let x = ((u * 4.0).floor() as i32).clamp(0, 3) as usize;
    let y = ((v * 4.0).floor() as i32).clamp(0, 3) as usize;
    TEXELS[y * 4 + x]
}

/// The bilinear/repeat model at `(u, v)`.
fn bilinear_repeat(u: f32, v: f32) -> [f32; 4] {
    let (tx, ty) = (u * 4.0 - 0.5, v * 4.0 - 0.5);
    let (x0, y0) = (tx.floor(), ty.floor());
    let (fx, fy) = (tx - x0, ty - y0);
    let at = |x: f32, y: f32| {
        let xi = (x as i32).rem_euclid(4) as usize;
        let yi = (y as i32).rem_euclid(4) as usize;
        TEXELS[yi * 4 + xi]
    };
    let mut out = [0.0; 4];
    for (c, o) in out.iter_mut().enumerate() {
        let row = |y: f32| unorm(at(x0, y)[c]) * (1.0 - fx) + unorm(at(x0 + 1.0, y)[c]) * fx;
        *o = row(y0) * (1.0 - fy) + row(y0 + 1.0) * fy;
    }
    out
}

pub fn run(context: Context) -> Result<()> {
    // RFC 0005 section 6: no fallback when a feature is missing.
    texture::check_features(&context)?;
    let name = context.name.clone();
    let host: Box<dyn HostGpu> = Box::new(VkHost::new(context)?);
    let line = check(&*host)?;
    drop(host);
    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    println!("device: {name} | {line}");
    Ok(())
}

fn check(host: &dyn HostGpu) -> Result<String> {
    use ResourceState::{Common, CopyDest, ShaderResource, UnorderedAccess};
    ensure!(
        host.features().descriptor_heap_roots,
        "Features::descriptor_heap_roots is false"
    );

    let module = translate()?;
    let parameters = [
        RootParameter::ResourceHeap,
        RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        },
        RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
    ];
    let statics = [
        StaticSampler {
            shader_register: 0,
            register_space: 0,
            desc: sampler(Filter::Nearest, AddressMode::Clamp),
        },
        StaticSampler {
            shader_register: 1,
            register_space: 0,
            desc: sampler(Filter::Linear, AddressMode::Wrap),
        },
    ];
    let signature = host.create_root_signature(
        &RootSignatureDesc::new(&parameters).with_static_samplers(&statics),
    )?;
    let pipeline = host.create_compute_pipeline(&ComputePipelineDesc::new(
        signature,
        ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&module), "main"),
    ))?;

    // The 4x4 RGBA8 texture of RFC 0005 section 8, uploaded and recorded
    // in the resource heap's one slot.
    let format = Format::R8G8B8A8Unorm;
    let colour = SubresourceRange::single(TextureAspect::Color);
    let tex = host.create_texture(&TextureDesc::texture_2d(
        SIZE,
        SIZE,
        format,
        TextureUsage::SAMPLED,
    ))?;
    let view = host.create_texture_view(&TextureViewDesc::level_zero(tex, format))?;
    let upload = buffer(
        host,
        TEXEL_BYTES,
        BufferUsage {
            copy_source: true,
            ..BufferUsage::NONE
        },
        MemoryClass::Upload,
    )?;
    fill(host, upload, &TEXELS.concat())?;
    let resources = host.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        1,
    ))?;
    host.write_descriptors(resources, 0, &[Descriptor::Texture(view)])?;
    host.descriptors_written(DescriptorRange::new(resources, 0, 1));

    // (u, v) points: a texel centre, one centre past each edge (the repeat
    // sampler wraps to the opposite centre, the clamp sampler takes the
    // edge), and one fractional interior point for the bilinear model.
    let points: [(f32, f32); 4] = [
        (0.375, 0.625),
        (-0.125, 0.375),
        (1.125, 0.875),
        (0.5, 0.3125),
    ];
    let out_bytes = (points.len() * 32) as u64;
    let out = buffer(
        host,
        out_bytes,
        BufferUsage {
            unordered_access: true,
            ..BufferUsage::NONE
        },
        MemoryClass::Upload,
    )?;
    fill(host, out, &vec![0xEE; out_bytes as usize])?;
    let out_address = host.buffer_address(out)?;

    let list = host.create_command_list(CommandListKind::Compute)?;
    host.begin_command_list(list)?;
    host.barriers(list, &[Barrier::texture(tex, colour, Common, CopyDest)])?;
    host.copy_buffer_to_texture(
        list,
        &BufferTextureCopy {
            buffer: upload,
            buffer_offset: 0,
            row_pitch: 4 * SIZE,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: tex,
                subresource: colour,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(SIZE, SIZE),
        },
    )?;
    host.barriers(
        list,
        &[
            Barrier::texture(tex, colour, CopyDest, ShaderResource),
            Barrier::buffer(out, Common, UnorderedAccess),
        ],
    )?;
    host.bind_compute_pipeline(list, pipeline)?;
    host.set_descriptor_heaps(list, &[resources])?;
    host.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 2,
            address: out_address,
            size: out_bytes,
        },
    )?;
    for (i, &(u, v)) in points.iter().enumerate() {
        host.set_root_constants(
            list,
            RootConstants::new(1, &[0, u.to_bits(), v.to_bits(), (2 * i) as u32]),
        )?;
        host.dispatch(list, DispatchArgs::new(1, 1, 1))?;
    }
    host.end_command_list(list)?;
    let fence = host.create_fence(0)?;
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    host.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let got = read(host, out, out_bytes as usize)?;
    let floats: Vec<f32> = got
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    for (i, &(u, v)) in points.iter().enumerate() {
        let near: [f32; 4] = floats[8 * i..8 * i + 4].try_into().unwrap();
        let lin: [f32; 4] = floats[8 * i + 4..8 * i + 8].try_into().unwrap();
        let want_near = nearest(u, v);
        ensure!(
            to_bytes(near) == want_near
                && (0..4).all(|c| (near[c] - unorm(want_near[c])).abs() <= 1e-6),
            "point {i} ({u}, {v}): nearest/clamp static sampler read {near:?}, expected {want_near:?}"
        );
        let want_lin = bilinear_repeat(u, v);
        if i < 3 {
            // At a wrapped texel centre the bilinear weights are 1 and 0,
            // so the read is that texel, exact.
            let want_bytes = to_bytes(want_lin);
            ensure!(
                to_bytes(lin) == want_bytes
                    && (0..4).all(|c| (lin[c] - want_lin[c]).abs() <= 1e-6),
                "point {i} ({u}, {v}): bilinear/repeat static sampler read {lin:?}, expected {want_bytes:?}"
            );
        } else {
            for c in 0..4 {
                ensure!(
                    (lin[c] - want_lin[c]).abs() * 255.0 <= 1.0 + 1e-3,
                    "point {i} ({u}, {v}): bilinear/repeat read {lin:?}, expected {want_lin:?} within one 8-bit step"
                );
            }
        }
    }

    // Pass 2 (#482): StaticSamplerSite under full 106-SGPR reuse across
    // dynamic sampler, ALU, SMEM, two static samplers, and R32Uint #429 guard.
    let site_module = translate_site_reuse()?;
    let site_parameters = [
        RootParameter::ResourceHeap,
        RootParameter::SamplerHeap,
        RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        },
        RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
    ];
    let site_statics = [
        StaticSampler {
            shader_register: 0,
            register_space: 0,
            desc: SamplerDesc {
                mip_filter: Filter::Nearest,
                ..sampler(Filter::Nearest, AddressMode::Clamp)
            },
        },
        statics[1],
    ];
    let site_signature = host.create_root_signature(
        &RootSignatureDesc::new(&site_parameters).with_static_samplers(&site_statics),
    )?;
    let site_pipeline = host.create_compute_pipeline(&ComputePipelineDesc::new(
        site_signature,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&site_module),
            "main",
        ),
    ))?;

    let tex_u32 = host.create_texture(&TextureDesc::texture_2d(
        1,
        1,
        Format::R32Uint,
        TextureUsage::SAMPLED,
    ))?;
    let view_u32 =
        host.create_texture_view(&TextureViewDesc::level_zero(tex_u32, Format::R32Uint))?;
    let upload_u32 = buffer(
        host,
        4,
        BufferUsage {
            copy_source: true,
            ..BufferUsage::NONE
        },
        MemoryClass::Upload,
    )?;
    fill(host, upload_u32, &R32U_TEXEL.to_le_bytes())?;
    let resources2 = host.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        2,
    ))?;
    host.write_descriptors(
        resources2,
        0,
        &[Descriptor::Texture(view), Descriptor::Texture(view_u32)],
    )?;
    host.descriptors_written(DescriptorRange::new(resources2, 0, 2));
    let samplers2 =
        host.create_descriptor_heap(&DescriptorHeapDesc::new(DescriptorKind::Sampler, 1))?;
    host.write_descriptors(
        samplers2,
        0,
        &[Descriptor::Sampler(sampler(
            Filter::Nearest,
            AddressMode::Wrap,
        ))],
    )?;
    host.descriptors_written(DescriptorRange::new(samplers2, 0, 1));

    let out2_bytes = (points.len() * 80) as u64;
    let out2 = buffer(
        host,
        out2_bytes,
        BufferUsage {
            unordered_access: true,
            ..BufferUsage::NONE
        },
        MemoryClass::Upload,
    )?;
    fill(host, out2, &vec![0xEE; out2_bytes as usize])?;
    let out2_address = host.buffer_address(out2)?;

    let list2 = host.create_command_list(CommandListKind::Compute)?;
    host.begin_command_list(list2)?;
    host.barriers(
        list2,
        &[Barrier::texture(tex_u32, colour, Common, CopyDest)],
    )?;
    host.copy_buffer_to_texture(
        list2,
        &BufferTextureCopy {
            buffer: upload_u32,
            buffer_offset: 0,
            row_pitch: 4,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: tex_u32,
                subresource: colour,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(1, 1),
        },
    )?;
    host.barriers(
        list2,
        &[
            Barrier::texture(tex_u32, colour, CopyDest, ShaderResource),
            Barrier::buffer(out2, Common, UnorderedAccess),
        ],
    )?;
    host.bind_compute_pipeline(list2, site_pipeline)?;
    host.set_descriptor_heaps(list2, &[resources2, samplers2])?;
    host.set_root_descriptor(
        list2,
        RootDescriptor {
            parameter: 3,
            address: out2_address,
            size: out2_bytes,
        },
    )?;
    for (i, &(u, v)) in points.iter().enumerate() {
        host.set_root_constants(
            list2,
            RootConstants::new(2, &[0, u.to_bits(), v.to_bits(), (5 * i) as u32]),
        )?;
        host.dispatch(list2, DispatchArgs::new(1, 1, 1))?;
    }
    host.end_command_list(list2)?;
    let fence2 = host.create_fence(0)?;
    host.submit(&SubmitDesc::new(&[list2]).signalling(fence2, 1))?;
    host.wait_fence(fence2, 1, Some(DEADLINE_NS))?;

    let got2 = read(host, out2, out2_bytes as usize)?;
    let words2: Vec<u32> = got2
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    for (i, &(u, v)) in points.iter().enumerate() {
        let base = 20 * i;
        let to_f4 = |s: &[u32]| -> [f32; 4] {
            [
                f32::from_bits(s[0]),
                f32::from_bits(s[1]),
                f32::from_bits(s[2]),
                f32::from_bits(s[3]),
            ]
        };
        let dyn_near = to_f4(&words2[base..base + 4]);
        let stat_near = to_f4(&words2[base + 4..base + 8]);
        let stat_lin = to_f4(&words2[base + 8..base + 12]);
        let u32_near = &words2[base + 12..base + 16];
        let u32_lin = &words2[base + 16..base + 20];

        let want_dyn = nearest_wrap(u, v);
        ensure!(
            to_bytes(dyn_near) == want_dyn
                && (0..4).all(|c| (dyn_near[c] - unorm(want_dyn[c])).abs() <= 1e-6),
            "site-reuse point {i} ({u}, {v}): dynamic nearest/wrap read {dyn_near:?}, expected {want_dyn:?}"
        );
        let want_near = nearest(u, v);
        ensure!(
            to_bytes(stat_near) == want_near
                && (0..4).all(|c| (stat_near[c] - unorm(want_near[c])).abs() <= 1e-6),
            "site-reuse point {i} ({u}, {v}): StaticSamplerSite 0 read {stat_near:?}, expected {want_near:?}"
        );
        let want_lin = bilinear_repeat(u, v);
        if i < 3 {
            let want_bytes = to_bytes(want_lin);
            ensure!(
                to_bytes(stat_lin) == want_bytes
                    && (0..4).all(|c| (stat_lin[c] - want_lin[c]).abs() <= 1e-6),
                "site-reuse point {i} ({u}, {v}): StaticSamplerSite 1 read {stat_lin:?}, expected {want_bytes:?}"
            );
        } else {
            for c in 0..4 {
                ensure!(
                    (stat_lin[c] - want_lin[c]).abs() * 255.0 <= 1.0 + 1e-3,
                    "site-reuse point {i} ({u}, {v}): StaticSamplerSite 1 read {stat_lin:?}, expected {want_lin:?}"
                );
            }
        }
        ensure!(
            u32_near == [R32U_TEXEL, 0, 0, 1],
            "site-reuse point {i}: R32Uint StaticSamplerSite 0 read {u32_near:?}, expected [{R32U_TEXEL:#x}, 0, 0, 1]"
        );
        ensure!(
            u32_lin == [0, 0, 0, 0],
            "site-reuse point {i}: R32Uint StaticSamplerSite 1 (SAMPLER_FLOAT_ONLY) read {u32_lin:?}, expected [0, 0, 0, 0]"
        );
    }

    host.wait_idle()?;
    host.destroy_command_list(list2);
    host.destroy_fence(fence2);
    host.destroy_compute_pipeline(site_pipeline);
    host.destroy_root_signature(site_signature);
    host.destroy_descriptor_heap(samplers2);
    host.destroy_descriptor_heap(resources2);
    host.destroy_buffer(out2);
    host.destroy_buffer(upload_u32);
    host.destroy_texture_view(view_u32);
    host.destroy_texture(tex_u32);
    host.destroy_command_list(list);
    host.destroy_fence(fence);
    host.destroy_compute_pipeline(pipeline);
    host.destroy_root_signature(signature);
    host.destroy_descriptor_heap(resources);
    host.destroy_buffer(out);
    host.destroy_buffer(upload);
    host.destroy_texture_view(view);
    host.destroy_texture(tex);
    Ok(format!(
        "texsample --vkhost --static: static samplers 0 (nearest/clamp) and 1 (bilinear/repeat) sampled with no S# SGPR loads + StaticSamplerSite full 106-SGPR reuse (dynamic+ALU+SMEM+R32Uint #429) | {} points exact at texel centres and wrapped outside coordinates, fractional bilinear within one 8-bit step",
        points.len() - 1
    ))
}
