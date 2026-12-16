//! RFC 0013 G2, `texsample --vkhost --heap`: a T# and an S# read from a
//! descriptor heap by an index the program computes.
//!
//! Three translated programs on the signature `[ResourceHeap, SamplerHeap,
//! Constants { 5 }, Uav]` load their descriptors with `s_load_dword*` through
//! the two heap roots (G1's guarded read) and use them: `image_sample`,
//! `image_load` and `image_store` (whose texel is read with
//! `buffer_load_dwordx4` through a V# from the same heap). The resource heap
//! is one `ShaderResourceView` heap holding every record type a D3D12 heap
//! holds: two buffer views, two sampled textures, a storage texture, an
//! unwritten slot; the sampler heap holds three samplers and an unwritten
//! slot. Indices come from root constants, so one program reads every record.
//!
//! Readbacks, each against a CPU model written apart from the emitter:
//!
//! - point samples of each texture, exact; bilinear samples within one 8-bit
//!   step; a repeat sampler against a sampler index past the sampler heap, an
//!   unwritten record and a far index (all sampler slot 0, the point/clamp
//!   sampler, which clamps where the repeat sampler wraps);
//! - `image_load` of each texture, a coordinate outside a record's extent;
//! - `image_store` through the storage record with the texel of each V#, a
//!   zero V# (size 0, a zero texel), and zero T#s (unwritten, past the heap,
//!   far past it) that write nothing: every other texel keeps its fill;
//! - a zero T# read as a sample and as a load, which is slot 0's sentinel image
//!   (its value is printed, RFC 0013 A-7);
//! - an `image_load` or `image_sample` whose descriptor has a lane mask in
//!   two of its dwords, under a narrowed EXEC, is refused by name (`"masked
//!   image load"` / `"masked image sample"`, G3 + #483's boundary: a
//!   wave-uniform descriptor is accepted: `texload --waterfall` and this
//!   demo's narrowed-EXEC Compute `image_sample` pass);
//! - a narrowed-EXEC Compute `image_sample` (`[4, 1, 1]`, lanes 0..2 active)
//!   samples heap T#/S# records accurately on active lanes while preserving
//!   sentinel VGPRs on inactive lanes 2..4.
//!
//! `spirv/tests/heap_image.rs` in `gfx10-spv` runs the same four programs on
//! an interpreter; change both.

use anyhow::{anyhow, ensure, Result};
use gantry_host::context::{validation_errors, Context};
use gantry_host::texture;
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, CommandListKind, DispatchArgs, Extent3, Offset3, RootConstants,
    RootDescriptor, SubmitDesc, TextureSubresource,
};
use gantry_host_api::descriptor::{
    AddressMode, BufferView, Descriptor, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
    Filter, SamplerDesc,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::{BufferId, GpuError, HostGpu};
use gfx10_spv::io::Io;
use gfx10_spv::spirv::{
    emit_compute_root, HeapBinding, HeapKind, RootBlock, RootShape, SgprBinding,
};
use gfx10_spv::ShaderError;

use super::{SIZE, TEXELS, TEXEL_BYTES};

pub(super) const DEADLINE_NS: u64 = 10_000_000_000;
pub(super) const NULL: u32 = gfx10_spv::gfx10::NULL as u32;
/// An index far past either heap (a byte offset of about 4 GiB, in space and
/// unmapped).
pub(super) const FAR: u32 = 0x07FF_FFFF;
/// What the storage texture holds before the stores.
const FILL: [u8; 4] = [0x11, 0x22, 0x33, 0x44];

/// Resource heap slots: two V#s, two sampled T#s, a storage T#, a slot never
/// written; index `RES_SLOTS` is one past the heap.
const V_A: u32 = 0;
const V_B: u32 = 1;
const T_0: u32 = 2;
const T_1: u32 = 3;
const T_STORE: u32 = 4;
const UNWRITTEN: u32 = 5;
const RES_SLOTS: u32 = 6;
/// Sampler heap slots: nearest/clamp, bilinear/clamp, nearest/repeat, one
/// never written; index `SAMPLER_SLOTS` is one past the heap.
const S_NEAREST: u32 = 0;
const S_BILINEAR: u32 = 1;
const S_REPEAT: u32 = 2;
const S_UNWRITTEN: u32 = 3;
const SAMPLER_SLOTS: u32 = 4;

/// Four floats per texel the two V#s name.
pub(super) const BUFFER_TEXELS: [[f32; 4]; 2] = [[1.0, 0.0, 0.2, 1.0], [0.0, 0.6, 1.0, 0.8]];
const BUFFER_BYTES: [[u8; 4]; 2] = [[255, 0, 51, 255], [0, 153, 255, 204]];

pub(super) const fn s_lshl(sdst: u32, ssrc: u32, shift: u32) -> u32 {
    0x8F00_0000 | (sdst << 16) | ((128 + shift) << 8) | ssrc
}

pub(super) const fn s_mov_zero(sdst: u32) -> u32 {
    0xBE80_0380 | (sdst << 16)
}

pub(super) const fn v_mov_sgpr(vdst: u32, ssrc: u32) -> u32 {
    0x7E00_0200 | (vdst << 17) | ssrc
}

pub(super) const fn s_load(op: u32, sdata: u32, sbase: u32, soffset: u32) -> [u32; 2] {
    [
        0xF400_0000 | (op << 18) | (sdata << 6) | (sbase >> 1),
        soffset << 25,
    ]
}

pub(super) fn mubuf(
    opcode: u32,
    data: u32,
    addr: u32,
    base: u32,
    offset: u32,
    offen: bool,
) -> [u32; 2] {
    let w0 = 0xE000_0000 | (opcode << 18) | offset | if offen { 1 << 12 } else { 0 };
    let w1 = (NULL << 24) | ((base / 4) << 16) | (data << 8) | addr;
    [w0, w1]
}

/// An `image_*` word pair, 2D, `dmask:0xf`.
const fn mimg(op: u32, vdata: u32, vaddr: u32, srsrc: u32, ssamp: u32) -> [u32; 2] {
    [
        0xF000_0000 | (op << 18) | (0xF << 8) | (1 << 3),
        vaddr | (vdata << 8) | ((srsrc >> 2) << 16) | ((ssamp >> 2) << 21),
    ]
}

pub(super) const IMAGE_LOAD: u32 = 0x00;
pub(super) const IMAGE_STORE: u32 = 0x08;
pub(super) const IMAGE_SAMPLE: u32 = 0x20;
pub(super) const BUFFER_LOAD_DWORDX4: u32 = 0x0E;
pub(super) const BUFFER_STORE_DWORDX4: u32 = 0x1E;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Use {
    Sample,
    Load,
    Store,
}

/// The programs, in the registers `spirv/tests/heap_image.rs` documents: the
/// resource heap at `s8` (high dword `s9` set to 0), the sampler heap at `s10`
/// (`s11`), constants 0-4 in `s16-s20`, the output V# in `s[40:43]`. Constant
/// 0 is the T# index; constant 1 the S# index (a sample) or the V# index (a
/// store); 2 and 3 the coordinate; 4 the output slot.
///
/// ```text
/// sample:                          load:                      store:
///   s_mov_b32 s9, 0                  s_mov_b32 s9, 0           s_mov_b32 s9, 0
///   s_mov_b32 s11, 0                 s_mov_b32 s11, 0          s_mov_b32 s11, 0
///   s_lshl_b32 s7, s16, 5            s_lshl_b32 s7, s16, 5     s_lshl_b32 s7, s16, 5
///   s_load_dwordx8 s[24:31], s[8:9], s7                         ; the T#
///   s_lshl_b32 s6, s17, 4                                      s_lshl_b32 s6, s17, 5
///   s_load_dwordx4 s[32:35], s[10:11], s6                      s_load_dwordx4 s[32:35], s[8:9], s6
///   s_lshl_b32 s5, s20, 4            ...                       ...
///   v_mov_b32 v2, s18                                           ; x or u
///   v_mov_b32 v3, s19                                           ; y or v
///   image_sample v[4:7], v[2:3], s[24:31], s[32:35]  image_load v[4:7], v[2:3], s[24:31]
///   v_mov_b32 v1, s5                                           v_mov_b32 v1, 0
///   buffer_store_dwordx4 v[4:7], v1, s[40:43] offen            buffer_load_dwordx4 v[4:7], v1, s[32:35] offen offen
///                                                              image_store v[4:7], v[2:3], s[24:31]
/// ```
pub(super) fn words(use_: Use) -> Vec<u32> {
    let mut w = vec![s_mov_zero(9), s_mov_zero(11), s_lshl(7, 16, 5)];
    w.extend(s_load(3, 24, 8, 7));
    match use_ {
        Use::Sample => {
            w.push(s_lshl(6, 17, 4));
            w.extend(s_load(2, 32, 10, 6));
        }
        Use::Store => {
            w.push(s_lshl(6, 17, 5));
            w.extend(s_load(2, 32, 8, 6));
        }
        Use::Load => {}
    }
    w.push(s_lshl(5, 20, 4));
    w.push(v_mov_sgpr(2, 18));
    w.push(v_mov_sgpr(3, 19));
    match use_ {
        Use::Sample => w.extend(mimg(IMAGE_SAMPLE, 4, 2, 24, 32)),
        Use::Load => w.extend(mimg(IMAGE_LOAD, 4, 2, 24, 0)),
        Use::Store => {
            w.push(v_mov_sgpr(1, 128));
            w.extend(mubuf(BUFFER_LOAD_DWORDX4, 4, 1, 32, 0, true));
            w.extend(mimg(IMAGE_STORE, 4, 2, 24, 0));
        }
    }
    if use_ != Use::Store {
        w.push(v_mov_sgpr(1, 5));
        w.extend(mubuf(BUFFER_STORE_DWORDX4, 4, 1, 40, 0, true));
    }
    w.push(0xBF81_0000);
    w
}

/// Narrowed-EXEC Compute `image_sample` (`[4, 1, 1]`, lanes 0..2 active,
/// lanes 2..4 masked off): active lanes sample heap T#/S# records, inactive
/// lanes keep their pre-filled `0xDEAD_0004..0xDEAD_0007` sentinel VGPRs.
fn masked_sample_words() -> Vec<u32> {
    let mut w = vec![s_mov_zero(9), s_mov_zero(11), s_lshl(7, 16, 5)];
    w.extend(s_load(3, 24, 8, 7));
    w.push(s_lshl(6, 17, 4));
    w.extend(s_load(2, 32, 10, 6));
    w.push(v_mov_sgpr(2, 18));
    w.push(v_mov_sgpr(3, 19));
    for k in 4..8u32 {
        w.extend([0x7E00_02FF | (k << 17), 0xDEAD_0000 | k]);
    }
    w.extend([
        0xBE82_047E, // s_mov_b64 s[2:3], exec
        0x7DA8_0082, // v_cmpx_gt_u32 exec, 2, v0 (lanes 0..2 active)
    ]);
    w.extend(mimg(IMAGE_SAMPLE, 4, 2, 24, 32));
    w.extend([
        0xBEFE_0402, // s_mov_b64 exec, s[2:3]
        0x4A02_0014, // v_add_nc_u32 v1, s20, v0
        0x3402_0284, // v_lshlrev_b32 v1, 4, v1
    ]);
    w.extend(mubuf(BUFFER_STORE_DWORDX4, 4, 1, 40, 0, true));
    w.push(0xBF81_0000);
    w
}

fn translate_masked_sample() -> Result<Vec<u32>> {
    let words = masked_sample_words();
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&bytes, false, 32)?;
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == gfx10_spv::ir::Reg::V(0))
        .map(|(_, value)| *value)
        .ok_or_else(|| anyhow!("masked sample program does not read v0"))?;
    let io = Io {
        inputs: vec![(thread, gfx10_spv::io::Input::ThreadIdInGroup(0))],
        ..io_none()
    };
    let module = emit_compute_root(&program, &io, &block()?, &bindings(), [4, 1, 1], 0)?;
    Ok(module.words)
}

pub(super) fn io_none() -> Io {
    Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

pub(super) fn block() -> Result<RootBlock> {
    Ok(RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Heap(HeapKind::Sampler),
            RootShape::Constants(5),
            RootShape::Descriptor,
        ],
        false,
    )?)
}

pub(super) fn bindings() -> Vec<(u8, SgprBinding)> {
    let mut bindings = vec![
        (8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (10, SgprBinding::Heap(HeapBinding::Ptr32 { field: 1 })),
    ];
    bindings.extend((0..5).map(|d| (16 + d as u8, SgprBinding::Constant { field: 2, dword: d })));
    bindings.extend((0..4).map(|d| (40 + d as u8, SgprBinding::Descriptor { field: 3, dword: d })));
    bindings
}

pub(super) fn translate(use_: Use) -> Result<Vec<u32>> {
    translate_words(&words(use_))
}

/// A program in the registers `words` documents, translated on the heap
/// signature.
pub(super) fn translate_words(words: &[u32]) -> Result<Vec<u32>> {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&bytes, false, 32)?;
    let module = emit_compute_root(&program, &io_none(), &block()?, &bindings(), [1, 1, 1], 0)?;
    Ok(module.words)
}

/// A heap-loaded T# whose dwords are not wave-uniform under a narrowed EXEC
/// is refused by name (RFC 0013 section 11.4): the saved lane mask of
/// `s_and_saveexec_b64 s[26:27]` lands inside the descriptor `s[24:31]`, so
/// those two dwords differ per lane. With a uniform descriptor the same
/// program is accepted (G3), and `texload --waterfall` runs it.
fn masked_refusal() -> Result<&'static str> {
    let mut w = vec![s_mov_zero(9), s_lshl(7, 16, 5)];
    w.extend(s_load(3, 24, 8, 7));
    w.extend([
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE9A_246A, // s_and_saveexec_b64 s[26:27], vcc
    ]);
    w.extend(mimg(IMAGE_LOAD, 4, 2, 24, 0));
    w.push(0xBEFE_041A); // s_mov_b64 exec, s[26:27]
    w.push(0xBF81_0000);
    let bytes: Vec<u8> = w.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&bytes, false, 32)?;
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == gfx10_spv::ir::Reg::V(0))
        .map(|(_, value)| *value)
        .ok_or_else(|| anyhow!("the masked program does not read v0"))?;
    let io = Io {
        inputs: vec![(thread, gfx10_spv::io::Input::ThreadIdInGroup(0))],
        ..io_none()
    };
    let root = RootBlock::layout(
        &[RootShape::Heap(HeapKind::Resource), RootShape::Constants(5)],
        false,
    )?;
    let mut bindings = vec![(8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 }))];
    bindings.extend((0..5).map(|d| (16 + d as u8, SgprBinding::Constant { field: 1, dword: d })));
    let sample_refusal = match emit_compute_root(&program, &io, &root, &bindings, [1, 1, 1], 0) {
        Err(ShaderError::Unsupported {
            what: "masked image load",
            ..
        }) => "masked image load",
        Err(other) => return Err(anyhow!("expected \"masked image load\", got {other:?}")),
        Ok(_) => return Err(anyhow!("the narrowed-EXEC image_load was accepted")),
    };
    let mut ws = vec![s_mov_zero(9), s_mov_zero(11), s_lshl(7, 16, 5)];
    ws.extend(s_load(3, 24, 8, 7));
    ws.extend([
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBEA0_246A, // s_and_saveexec_b64 s[32:33], vcc (lands in S# s[32:35])
    ]);
    ws.extend(mimg(IMAGE_SAMPLE, 4, 2, 24, 32));
    ws.push(0xBEFE_0420); // s_mov_b64 exec, s[32:33]
    ws.push(0xBF81_0000);
    let sbytes: Vec<u8> = ws.iter().flat_map(|w| w.to_le_bytes()).collect();
    let sprogram = gfx10_spv::ir::build(&sbytes, false, 32)?;
    let sthread = sprogram
        .inputs
        .iter()
        .find(|(reg, _)| *reg == gfx10_spv::ir::Reg::V(0))
        .map(|(_, value)| *value)
        .ok_or_else(|| anyhow!("the masked sample program does not read v0"))?;
    let sio = Io {
        inputs: vec![(sthread, gfx10_spv::io::Input::ThreadIdInGroup(0))],
        ..io_none()
    };
    let sroot = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Heap(HeapKind::Sampler),
            RootShape::Constants(5),
        ],
        false,
    )?;
    let mut sbindings = vec![
        (8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (10, SgprBinding::Heap(HeapBinding::Ptr32 { field: 1 })),
    ];
    sbindings.extend((0..5).map(|d| (16 + d as u8, SgprBinding::Constant { field: 2, dword: d })));
    match emit_compute_root(&sprogram, &sio, &sroot, &sbindings, [1, 1, 1], 0) {
        Err(ShaderError::Unsupported {
            what: "masked image sample",
            ..
        }) => Ok(sample_refusal),
        Err(other) => Err(anyhow!("expected \"masked image sample\", got {other:?}")),
        Ok(_) => Err(anyhow!(
            "the narrowed-EXEC lane-varying image_sample was accepted"
        )),
    }
}

pub fn run(context: Context) -> Result<()> {
    // RFC 0005 section 6: no fallback when a feature is missing.
    texture::check_features(&context)?;
    let name = context.name.clone();
    let software = name.contains("llvmpipe") || name.contains("lavapipe");
    let host: Box<dyn HostGpu> = Box::new(VkHost::new(context)?);
    let line = check(&*host, software)?;
    drop(host);
    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    println!("device: {name} | {line}");
    Ok(())
}

pub(super) fn fill(host: &dyn HostGpu, buffer: BufferId, bytes: &[u8]) -> Result<()> {
    let mut window = host.map_buffer(buffer, 0, bytes.len() as u64)?;
    window.write(0, bytes)?;
    host.unmap_buffer(window);
    Ok(())
}

pub(super) fn read(host: &dyn HostGpu, buffer: BufferId, len: usize) -> Result<Vec<u8>> {
    let mut bytes = vec![0u8; len];
    let mut window = host.map_buffer(buffer, 0, len as u64)?;
    window.read(0, &mut bytes)?;
    host.unmap_buffer(window);
    Ok(bytes)
}

pub(super) fn buffer(
    host: &dyn HostGpu,
    size: u64,
    usage: BufferUsage,
    memory: MemoryClass,
) -> Result<BufferId> {
    Ok(host.create_buffer(&BufferDesc::new(size, usage).in_memory(memory))?)
}

pub(super) fn sampler(filter: Filter, mode: AddressMode) -> SamplerDesc {
    SamplerDesc {
        filter,
        address_u: mode,
        address_v: mode,
        address_w: mode,
        ..SamplerDesc::default()
    }
}

/// Texture 0 is RFC 0005 section 8's; texture 1 is another ramp, so every
/// texel of both differs.
pub(super) fn texels_1() -> Vec<[u8; 4]> {
    (0..16u32)
        .map(|i| {
            [
                (i * 16) as u8,
                255 - (i * 16) as u8,
                ((i * 37) % 256) as u8,
                255,
            ]
        })
        .collect()
}

pub(super) fn texels_0() -> Vec<[u8; 4]> {
    TEXELS.to_vec()
}

pub(super) fn unorm(byte: u8) -> f32 {
    f32::from(byte) / 255.0
}

/// A bilinear fetch at `(u4, v4)`, the coordinate in texels, clamp-to-edge,
/// as a float per channel.
fn bilinear(texels: &[[u8; 4]], u4: f32, v4: f32) -> [f32; 4] {
    let (tx, ty) = (u4 - 0.5, v4 - 0.5);
    let (x0, y0) = (tx.floor(), ty.floor());
    let (fx, fy) = (tx - x0, ty - y0);
    let at = |x: f32, y: f32| {
        let (x, y) = (x.clamp(0.0, 3.0) as usize, y.clamp(0.0, 3.0) as usize);
        texels[y * 4 + x]
    };
    let mut out = [0.0; 4];
    for (c, o) in out.iter_mut().enumerate() {
        let row = |y: f32| unorm(at(x0, y)[c]) * (1.0 - fx) + unorm(at(x0 + 1.0, y)[c]) * fx;
        *o = row(y0) * (1.0 - fy) + row(y0 + 1.0) * fy;
    }
    out
}

pub(super) fn to_bytes(texel: [f32; 4]) -> [u8; 4] {
    texel.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8)
}

#[derive(Clone, Copy)]
enum Op {
    /// `[t, s, u bits, v bits, out slot]`
    Sample { t: u32, s: u32, u4: f32, v4: f32 },
    /// `[t, 0, x, y, out slot]`
    Load { t: u32, x: u32, y: u32 },
    /// `[t, v, x, y, 0]`
    Store { t: u32, v: u32, x: u32, y: u32 },
}

/// What one sample or load must read: an exact texel, a bilinear one (within
/// one 8-bit step) or the sentinel's.
#[derive(Clone, Copy)]
enum Want {
    Exact([u8; 4]),
    Near([f32; 4]),
    Zero,
}

/// `software` is true for lavapipe, whose JIT faults on the one row a zero V#
/// feeds an `image_store` (see the store list); the rest runs everywhere.
fn check(host: &dyn HostGpu, software: bool) -> Result<String> {
    use ResourceState::{Common, CopyDest, CopySource, ShaderResource, UnorderedAccess};
    ensure!(
        host.features().descriptor_heap_roots,
        "Features::descriptor_heap_roots is false"
    );
    let refusal = masked_refusal()?;

    let sample_module = translate(Use::Sample)?;
    let masked_sample_module = translate_masked_sample()?;
    let load_module = translate(Use::Load)?;
    let store_module = translate(Use::Store)?;
    let parameters = [
        RootParameter::ResourceHeap,
        RootParameter::SamplerHeap,
        RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 5,
        },
        RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
    ];
    let signature = host.create_root_signature(&RootSignatureDesc::new(&parameters))?;
    let pipeline = |words: &[u32]| {
        host.create_compute_pipeline(&ComputePipelineDesc::new(
            signature,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(words), "main"),
        ))
    };
    let (sample_pipe, masked_sample_pipe, load_pipe, store_pipe) = (
        pipeline(&sample_module)?,
        pipeline(&masked_sample_module)?,
        pipeline(&load_module)?,
        pipeline(&store_module)?,
    );

    // Textures: two sampled, one storage, all 4x4 RGBA8.
    let format = Format::R8G8B8A8Unorm;
    let colour = SubresourceRange::single(TextureAspect::Color);
    let storage_usage = TextureUsage {
        unordered_access: true,
        copy_source: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let tex_0 = host.create_texture(&TextureDesc::texture_2d(
        SIZE,
        SIZE,
        format,
        TextureUsage::SAMPLED,
    ))?;
    let tex_1 = host.create_texture(&TextureDesc::texture_2d(
        SIZE,
        SIZE,
        format,
        TextureUsage::SAMPLED,
    ))?;
    let tex_s = host.create_texture(&TextureDesc::texture_2d(SIZE, SIZE, format, storage_usage))?;
    let view_0 = host.create_texture_view(&TextureViewDesc::level_zero(tex_0, format))?;
    let view_1 = host.create_texture_view(&TextureViewDesc::level_zero(tex_1, format))?;
    let view_s = host.create_texture_view(&TextureViewDesc::level_zero(tex_s, format))?;
    let upload = BufferUsage {
        copy_source: true,
        ..BufferUsage::NONE
    };
    let up: Vec<BufferId> = [texels_0().concat(), texels_1().concat(), FILL.repeat(16)]
        .iter()
        .map(|bytes| {
            let b = buffer(host, TEXEL_BYTES, upload, MemoryClass::Upload)?;
            fill(host, b, bytes)?;
            Ok(b)
        })
        .collect::<Result<_>>()?;

    // The two texels the V#s name.
    let texel_buffer = buffer(
        host,
        32,
        BufferUsage {
            shader_read: true,
            ..BufferUsage::NONE
        },
        MemoryClass::Upload,
    )?;
    let texel_bytes: Vec<u8> = BUFFER_TEXELS
        .iter()
        .flatten()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    fill(host, texel_buffer, &texel_bytes)?;
    let texel_address = host.buffer_address(texel_buffer)?;

    // Heaps.
    let resources = host.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        RES_SLOTS,
    ))?;
    host.write_descriptors(
        resources,
        0,
        &[
            Descriptor::Buffer(BufferView::raw(texel_address, 16)),
            Descriptor::Buffer(BufferView::raw(texel_address + 16, 16)),
            Descriptor::Texture(view_0),
            Descriptor::Texture(view_1),
            Descriptor::StorageTexture(view_s),
        ],
    )?;
    host.descriptors_written(DescriptorRange::new(resources, 0, UNWRITTEN));
    let samplers = host.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::Sampler,
        SAMPLER_SLOTS,
    ))?;
    host.write_descriptors(
        samplers,
        0,
        &[
            Descriptor::Sampler(sampler(Filter::Nearest, AddressMode::Clamp)),
            Descriptor::Sampler(sampler(Filter::Linear, AddressMode::Clamp)),
            Descriptor::Sampler(sampler(Filter::Nearest, AddressMode::Wrap)),
        ],
    )?;
    host.descriptors_written(DescriptorRange::new(samplers, 0, S_UNWRITTEN));

    // The script: samples and loads write one four-dword slot each, stores
    // write the storage texture.
    let past = RES_SLOTS;
    let samples: [(Op, Want); 13] = [
        (sample(T_0, S_NEAREST, 0, 0), Want::Exact(TEXELS[0])),
        (sample(T_0, S_NEAREST, 3, 1), Want::Exact(TEXELS[7])),
        (sample(T_1, S_NEAREST, 2, 2), Want::Exact(texels_1()[10])),
        (sample(T_1, S_NEAREST, 1, 3), Want::Exact(texels_1()[13])),
        (
            Op::Sample {
                t: T_0,
                s: S_BILINEAR,
                u4: 2.0,
                v4: 1.25,
            },
            Want::Near(bilinear(&texels_0(), 2.0, 1.25)),
        ),
        (
            Op::Sample {
                t: T_1,
                s: S_BILINEAR,
                u4: 1.25,
                v4: 2.0,
            },
            Want::Near(bilinear(&texels_1(), 1.25, 2.0)),
        ),
        // u = 1.375, v = 0.625: the repeat sampler wraps to texel (1, 2); sampler
        // slot 0 (a record past the heap, an unwritten one, a far one) clamps
        // to the edge texel (3, 2).
        (
            Op::Sample {
                t: T_0,
                s: S_REPEAT,
                u4: 5.5,
                v4: 2.5,
            },
            Want::Exact(TEXELS[9]),
        ),
        (
            Op::Sample {
                t: T_0,
                s: SAMPLER_SLOTS,
                u4: 5.5,
                v4: 2.5,
            },
            Want::Exact(TEXELS[11]),
        ),
        (
            Op::Sample {
                t: T_0,
                s: S_UNWRITTEN,
                u4: 5.5,
                v4: 2.5,
            },
            Want::Exact(TEXELS[11]),
        ),
        (
            Op::Sample {
                t: T_0,
                s: FAR,
                u4: 5.5,
                v4: 2.5,
            },
            Want::Exact(TEXELS[11]),
        ),
        (sample(UNWRITTEN, S_NEAREST, 0, 0), Want::Zero),
        (sample(past, S_BILINEAR, 1, 1), Want::Zero),
        (
            Op::Sample {
                t: FAR,
                s: FAR,
                u4: 1.5,
                v4: 1.5,
            },
            Want::Zero,
        ),
    ];
    let loads: [(Op, Want); 6] = [
        (Op::Load { t: T_0, x: 1, y: 1 }, Want::Exact(TEXELS[5])),
        (Op::Load { t: T_1, x: 3, y: 2 }, Want::Exact(texels_1()[11])),
        // Outside the record's extent: zero.
        (Op::Load { t: T_0, x: 4, y: 0 }, Want::Zero),
        (
            Op::Load {
                t: UNWRITTEN,
                x: 0,
                y: 0,
            },
            Want::Zero,
        ),
        (
            Op::Load {
                t: past,
                x: 0,
                y: 0,
            },
            Want::Zero,
        ),
        (Op::Load { t: FAR, x: 1, y: 0 }, Want::Zero),
    ];
    let mut stores = vec![
        Op::Store {
            t: T_STORE,
            v: V_A,
            x: 1,
            y: 2,
        },
        Op::Store {
            t: T_STORE,
            v: V_B,
            x: 3,
            y: 0,
        },
        // Zero T#s: slot 0 of the storage array is never written.
        Op::Store {
            t: UNWRITTEN,
            v: V_A,
            x: 0,
            y: 3,
        },
        Op::Store {
            t: past,
            v: V_B,
            x: 0,
            y: 0,
        },
        Op::Store {
            t: FAR,
            v: V_A,
            x: 3,
            y: 3,
        },
    ];
    // A zero V# has size 0: the texel read is zero, and it is stored. A
    // device named llvmpipe/lavapipe skips this row: its JIT dereferences the
    // guarded load's address (a zero V#'s base, 0) when the loaded texel feeds
    // an `image_store`, the masked-load fault AGENTS.md describes (the same
    // zero V# read into a `buffer_store` is `resources --vkhost --heap`'s case
    // and runs there). Hardware runs it.
    if !software {
        stores.insert(
            2,
            Op::Store {
                t: T_STORE,
                v: UNWRITTEN,
                x: 2,
                y: 2,
            },
        );
    }

    let masked_samples: [(Op, [u8; 4]); 2] = [
        (sample(T_0, S_NEAREST, 3, 1), TEXELS[7]),
        (
            Op::Sample {
                t: T_1,
                s: S_REPEAT,
                u4: 5.5,
                v4: 2.5,
            },
            texels_1()[9],
        ),
    ];
    let base_slots = (samples.len() + loads.len()) as u64;
    let slots = base_slots + (masked_samples.len() as u64) * 4;
    let out_bytes = slots * 16;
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
    let readback = buffer(
        host,
        TEXEL_BYTES,
        BufferUsage::STAGING,
        MemoryClass::Readback,
    )?;

    let list = host.create_command_list(CommandListKind::Compute)?;
    host.begin_command_list(list)?;
    host.barriers(
        list,
        &[
            Barrier::texture(tex_0, colour, Common, CopyDest),
            Barrier::texture(tex_1, colour, Common, CopyDest),
            Barrier::texture(tex_s, colour, Common, CopyDest),
            Barrier::buffer(out, Common, UnorderedAccess),
            Barrier::buffer(readback, Common, CopyDest),
        ],
    )?;
    for (texture, source) in [(tex_0, up[0]), (tex_1, up[1]), (tex_s, up[2])] {
        host.copy_buffer_to_texture(
            list,
            &BufferTextureCopy {
                buffer: source,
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
    }
    host.barriers(
        list,
        &[
            Barrier::texture(tex_0, colour, CopyDest, ShaderResource),
            Barrier::texture(tex_1, colour, CopyDest, ShaderResource),
            Barrier::texture(tex_s, colour, CopyDest, UnorderedAccess),
        ],
    )?;
    host.bind_compute_pipeline(list, sample_pipe)?;
    host.set_descriptor_heaps(list, &[resources, samplers])?;
    host.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 3,
            address: out_address,
            size: out_bytes,
        },
    )?;
    let dispatch = |op: Op, slot: u32| -> Result<()> {
        let constants = match op {
            Op::Sample { t, s, u4, v4 } => [t, s, (u4 / 4.0).to_bits(), (v4 / 4.0).to_bits(), slot],
            Op::Load { t, x, y } => [t, 0, x, y, slot],
            Op::Store { t, v, x, y } => [t, v, x, y, 0],
        };
        host.set_root_constants(list, RootConstants::new(2, &constants))?;
        host.dispatch(list, DispatchArgs::new(1, 1, 1))?;
        Ok(())
    };
    let mut slot = 0;
    for (op, _) in &samples {
        dispatch(*op, slot)?;
        slot += 1;
    }
    host.bind_compute_pipeline(list, load_pipe)?;
    for (op, _) in &loads {
        dispatch(*op, slot)?;
        slot += 1;
    }
    host.bind_compute_pipeline(list, masked_sample_pipe)?;
    for (op, _) in &masked_samples {
        dispatch(*op, slot)?;
        slot += 4;
    }
    host.bind_compute_pipeline(list, store_pipe)?;
    for op in &stores {
        dispatch(*op, 0)?;
    }
    host.barriers(
        list,
        &[Barrier::texture(tex_s, colour, UnorderedAccess, CopySource)],
    )?;
    host.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: readback,
            buffer_offset: 0,
            row_pitch: 4 * SIZE,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: tex_s,
                subresource: colour,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(SIZE, SIZE),
        },
    )?;
    host.end_command_list(list)?;
    let fence = host.create_fence(0)?;
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    host.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    // Samples and loads.
    let got = read(host, out, out_bytes as usize)?;
    let floats: Vec<f32> = got
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut sentinel = [0.0f32; 4];
    for (i, (op, want)) in samples.iter().chain(loads.iter()).enumerate() {
        let texel: [f32; 4] = floats[4 * i..4 * i + 4].try_into().unwrap();
        let what = match op {
            Op::Sample { t, s, .. } => format!("sample of T# {t:#x} with S# {s:#x}"),
            Op::Load { t, x, y } => format!("load of T# {t:#x} at ({x}, {y})"),
            Op::Store { .. } => unreachable!(),
        };
        match want {
            // Exact: the right byte, and the float of that byte to within a
            // part in a million (a software rasteriser's unorm conversion can
            // sit one ulp from the nearest float; the three AMD devices do not).
            Want::Exact(bytes) => ensure!(
                to_bytes(texel) == *bytes
                    && (0..4).all(|c| (texel[c] - unorm(bytes[c])).abs() <= 1e-6),
                "{what} read {texel:?}, expected {bytes:?}"
            ),
            Want::Near(model) => {
                for c in 0..4 {
                    ensure!(
                        (texel[c] - model[c]).abs() * 255.0 <= 1.0 + 1e-3,
                        "{what} read {texel:?}, expected {model:?} within one 8-bit step"
                    );
                }
            }
            Want::Zero => {
                ensure!(
                    texel == [0.0; 4],
                    "{what} read {texel:?}, expected slot 0's zero"
                );
                sentinel = texel;
            }
        }
    }

    // Masked Compute `image_sample` (lanes 0..2 active, lanes 2..4 keep 0xDEAD_0004..7).
    let raw_words: Vec<u32> = got
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    for (d, (_, want_bytes)) in masked_samples.iter().enumerate() {
        let base_slot_idx = (samples.len() + loads.len()) + d * 4;
        for lane in 0..4usize {
            let off = (base_slot_idx + lane) * 4;
            if lane < 2 {
                let texel: [f32; 4] = floats[off..off + 4].try_into().unwrap();
                ensure!(
                    to_bytes(texel) == *want_bytes
                        && (0..4).all(|c| (texel[c] - unorm(want_bytes[c])).abs() <= 1e-6),
                    "masked sample dispatch {d} active lane {lane} read {texel:?}, expected {want_bytes:?}"
                );
            } else {
                let kept: [u32; 4] = raw_words[off..off + 4].try_into().unwrap();
                ensure!(
                    kept == [0xDEAD_0004, 0xDEAD_0005, 0xDEAD_0006, 0xDEAD_0007],
                    "masked sample dispatch {d} inactive lane {lane} read {kept:#x?}"
                );
            }
        }
    }

    // The storage texture: the three written texels, every other texel its fill.
    let stored = read(host, readback, TEXEL_BYTES as usize)?;
    let mut expected = vec![FILL; 16];
    expected[2 * 4 + 1] = BUFFER_BYTES[0];
    expected[3] = BUFFER_BYTES[1];
    if !software {
        expected[2 * 4 + 2] = [0; 4];
    }
    for (i, want) in expected.iter().enumerate() {
        let got: [u8; 4] = stored[4 * i..4 * i + 4].try_into().unwrap();
        ensure!(
            got == *want,
            "storage texel ({}, {}) is {got:?}, expected {want:?}",
            i % 4,
            i / 4
        );
    }

    // An S# or a T# index past its heap is not a refusal and not a fault, and
    // an unset heap still is one.
    let unset = GpuError::InvalidArgument("descriptor heap is not set");
    let list2 = host.create_command_list(CommandListKind::Compute)?;
    host.begin_command_list(list2)?;
    host.bind_compute_pipeline(list2, sample_pipe)?;
    host.set_descriptor_heaps(list2, &[resources])?;
    match host.dispatch(list2, DispatchArgs::new(1, 1, 1)) {
        Err(error) if error == unset => {}
        other => return Err(anyhow!("a dispatch with no sampler heap gave {other:?}")),
    }

    host.wait_idle()?;
    host.destroy_command_list(list2);
    host.destroy_command_list(list);
    host.destroy_fence(fence);
    for pipe in [sample_pipe, masked_sample_pipe, load_pipe, store_pipe] {
        host.destroy_compute_pipeline(pipe);
    }
    host.destroy_root_signature(signature);
    for heap in [resources, samplers] {
        host.destroy_descriptor_heap(heap);
    }
    for buffer in [out, readback, texel_buffer, up[0], up[1], up[2]] {
        host.destroy_buffer(buffer);
    }
    for view in [view_0, view_1, view_s] {
        host.destroy_texture_view(view);
    }
    for texture in [tex_0, tex_1, tex_s] {
        host.destroy_texture(texture);
    }
    Ok(format!(
        "texsample --vkhost --heap: T#/S#/V# read from heaps through root constants | point samples of 2 textures exact, 2 bilinear within one step, repeat sampler wraps where S# {SAMPLER_SLOTS}/{S_UNWRITTEN}/{FAR:#x} (sampler slot 0) clamps, masked CS image_sample (lanes 0..2 exact, 2..4 preserved) | {n_loads} loads (extent, zero T#s) | storage texture: {written} stores (2 V# texels{zero_v}), 3 zero-T# stores write nothing, {rest} texels keep their fill | slot 0 sentinel reads {sentinel:?} | {refusal}/masked image sample refused for a lane-varying descriptor under a narrowed EXEC",
        n_loads = loads.len(),
        written = if software { 2 } else { 3 },
        zero_v = if software {
            "; the zero-V# row is skipped on a software device"
        } else {
            ", 1 zero V#"
        },
        rest = if software { 14 } else { 13 },
    ))
}

fn sample(t: u32, s: u32, x: u32, y: u32) -> Op {
    Op::Sample {
        t,
        s,
        u4: x as f32 + 0.5,
        v4: y as f32 + 0.5,
    }
}
