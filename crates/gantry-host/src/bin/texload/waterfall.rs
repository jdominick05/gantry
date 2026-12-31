//! RFC 0013 G3, `texload --waterfall`: `image_load` under a narrowed EXEC with
//! a wave-uniform descriptor, the shape a non-uniform heap index compiles to.
//!
//! One workgroup of 32 invocations (an exact 32-lane subgroup) runs a
//! waterfall loop. Lane `l` picks heap index `l & 7` and loads texel
//! `(l & 3, l >> 2)` from the image that record names:
//!
//! ```text
//!   v1 = lane & 7 ; v2 = lane & 3 ; v3 = lane >> 2 ; v8 = lane * 16
//!   s[2:3] = exec ; s[4:5] = exec        ; the lanes to save, the lanes left
//! loop:
//!   v_readfirstlane_b32 s6, v1           ; the first active lane's index
//!   v_cmpx_eq_u32 s6, v1                 ; EXEC = the lanes with that index
//!   s_lshl_b32 s7, s6, 5                 ; 32-byte records
//!   s_load_dwordx8 s[24:31], s[8:9], s7  ; the T#, uniform now
//!   image_load v[4:7], v[2:3], s[24:31] dmask:0xf dim:2D
//!   s_andn2_wrexec_b32 s4, s4            ; EXEC = left & ~served
//!   s_cbranch_execnz loop
//!   s_mov_b64 exec, s[2:3]
//!   buffer_store_dwordx4 v[4:7], v8, s[40:43] offen
//! ```
//!
//! This is the loop the census measured (`v_cmpx_eq_u32`, the retire step
//! `s_andn2_wrexec_*`, an `s_cbranch_execnz` exit, RFC 0013 A-4). The heap is
//! one `ShaderResourceView` heap of six slots: four 4x4 textures with distinct
//! texels (slots 0-3), two never written (4, 5); indices 6 and 7 are past the
//! heap. Readbacks, each against a CPU model written apart from the emitter:
//! lanes 0-3's textures' own texels, a zero texel for a lane whose `y` is
//! outside the 4x4 extent, and zero (slot 0's sentinel image) for an
//! unwritten slot and for an index past the heap.
//!
//! A second 32-lane waterfall pass exercises `s_ff1_i32_b64` +
//! `v_readlane_b32` + `image_get_resinfo` over 4 multi-mip textures (`4x2` 1
//! mip, `8x4` 2 mips, `12x6` 3 mips, `16x8` 1 mip), 2 unwritten slots, and 2
//! past-heap indices at `mip = lane & 1`, verifying valid mips, OOB mip
//! `[0, 0, 0, levels]`, and null slot 0 `[0, 0, 0, 0]`.
//!
//! A program whose descriptor holds a lane mask in two dwords is refused by
//! name under the same narrowed EXEC (`"masked image load"` for both
//! `image_load` and `image_get_resinfo`); that needs no device. A device with
//! no 32-lane subgroup with size control, BALLOT and SHUFFLE, or whose host
//! refuses the module, prints `SKIPPED` for the loop.
//!
//! `spirv/tests/heap_waterfall.rs` in `gfx10-spv` runs the same loops on an
//! interpreter; change both.

use anyhow::{anyhow, ensure, Result};
use gantry_host::context::{validation_errors, Context, SubgroupOps};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, CommandListKind, DispatchArgs, Extent3, Offset3, RootDescriptor,
    SubmitDesc, TextureSubresource,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc, TextureViewDimension,
};
use gantry_host_api::{BufferId, GpuError, HostGpu};
use gfx10_spv::io::{Input, Io};
use gfx10_spv::spirv::{
    emit_compute_root, HeapBinding, HeapKind, RootBlock, RootShape, SgprBinding,
};
use gfx10_spv::ShaderError;

const DEADLINE_NS: u64 = 10_000_000_000;
const NULL: u32 = gfx10_spv::gfx10::NULL as u32;
const SIZE: u32 = 4;
const TEXTURES: u32 = 4;
/// Heap slots: four written, two never written; indices 6 and 7 are past it.
const SLOTS: u32 = 6;
const LANES: u32 = 32;
const OUT_BYTES: u64 = LANES as u64 * 16;
const IMAGE_LOAD: u32 = 0x00;
const BUFFER_STORE_DWORDX4: u32 = 0x1E;

const fn s_mov_zero(sdst: u32) -> u32 {
    0xBE80_0380 | (sdst << 16)
}

const fn s_lshl(sdst: u32, ssrc: u32, shift: u32) -> u32 {
    0x8F00_0000 | (sdst << 16) | ((128 + shift) << 8) | ssrc
}

const fn s_load(op: u32, sdata: u32, sbase: u32, soffset: u32) -> [u32; 2] {
    [
        0xF400_0000 | (op << 18) | (sdata << 6) | (sbase >> 1),
        soffset << 25,
    ]
}

/// An `image_*` word pair, 2D, `dmask:0xf`.
const fn mimg(op: u32, vdata: u32, vaddr: u32, srsrc: u32) -> [u32; 2] {
    [
        0xF000_0000 | (op << 18) | (0xF << 8) | (1 << 3),
        vaddr | (vdata << 8) | ((srsrc >> 2) << 16),
    ]
}

fn mubuf(opcode: u32, data: u32, addr: u32, base: u32) -> [u32; 2] {
    [
        0xE000_0000 | (opcode << 18) | (1 << 12),
        (NULL << 24) | ((base / 4) << 16) | (data << 8) | addr,
    ]
}

/// The waterfall, in the registers the header documents.
fn waterfall_words() -> Vec<u32> {
    let mut w = vec![
        s_mov_zero(9),
        s_mov_zero(11),
        0x3602_0087, // v_and_b32 v1, 7, v0
        0x3410_0084, // v_lshlrev_b32 v8, 4, v0
        0x2C06_0082, // v_lshrrev_b32 v3, 2, v0
        0x3604_0083, // v_and_b32 v2, 3, v0
    ];
    for k in 4..8u32 {
        w.extend([0x7E00_02FF | (k << 17), 0xDEAD_0000 | k]); // v_mov_b32 vk, literal
    }
    w.extend([
        0xBE82_047E, // s_mov_b64 s[2:3], exec
        0xBE84_047E, // s_mov_b64 s[4:5], exec
    ]);
    let top = w.len();
    w.push(0x7E0C_0501); // v_readfirstlane_b32 s6, v1
    w.push(0x7DA4_0206); // v_cmpx_eq_u32 s6, v1
    w.push(s_lshl(7, 6, 5));
    w.extend(s_load(3, 24, 8, 7));
    w.extend(mimg(IMAGE_LOAD, 4, 2, 24));
    w.push(0xBE84_4704); // s_andn2_wrexec_b32 s4, s4
    let back = (top as i32 - (w.len() as i32 + 1)) as u16 as u32;
    w.push(0xBF89_0000 | back); // s_cbranch_execnz top
    w.push(0xBEFE_0402); // s_mov_b64 exec, s[2:3]
    w.extend(mubuf(BUFFER_STORE_DWORDX4, 4, 8, 40));
    w.push(0xBF81_0000);
    w
}

/// Waterfall loop using `s_ff1_i32_b64` + `v_readlane_b32` + `image_get_resinfo`
/// at `mip = lane & 1` over `v1 = lane & 7`.
fn resinfo_waterfall_words() -> Vec<u32> {
    let mut w = vec![
        s_mov_zero(9),
        0x3602_0087, // v_and_b32 v1, 7, v0
        0x3604_0081, // v_and_b32 v2, 1, v0 (mip = lane & 1)
        0x3410_0084, // v_lshlrev_b32 v8, 4, v0
    ];
    for k in 4..8u32 {
        w.extend([0x7E00_02FF | (k << 17), 0xDEAD_0000 | k]);
    }
    w.extend([
        0xBE82_047E, // s_mov_b64 s[2:3], exec
        0xBE84_047E, // s_mov_b64 s[4:5], exec
    ]);
    let top = w.len();
    w.push(0xBE86_147E); // s_ff1_i32_b64 s6, exec
    w.extend([0xD760_0006, 0x0000_0D01]); // v_readlane_b32 s6, v1, s6
    w.push(0x7DA4_0206); // v_cmpx_eq_u32 s6, v1
    w.push(s_lshl(7, 6, 5));
    w.extend(s_load(3, 24, 8, 7));
    w.extend(mimg(0x0E, 4, 2, 24)); // image_get_resinfo v[4:7], v2, s[24:31] dmask:0xf dim:2D
    w.push(0xBE84_4704); // s_andn2_wrexec_b32 s4, s4
    let back = (top as i32 - (w.len() as i32 + 1)) as u16 as u32;
    w.push(0xBF89_0000 | back); // s_cbranch_execnz top
    w.push(0xBEFE_0402); // s_mov_b64 exec, s[2:3]
    w.extend(mubuf(BUFFER_STORE_DWORDX4, 4, 8, 40));
    w.push(0xBF81_0000);
    w
}

fn block() -> Result<RootBlock> {
    Ok(RootBlock::layout(
        &[RootShape::Heap(HeapKind::Resource), RootShape::Descriptor],
        false,
    )?)
}

fn bindings() -> Vec<(u8, SgprBinding)> {
    let mut bindings = vec![(8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 }))];
    bindings.extend((0..4).map(|d| (40 + d as u8, SgprBinding::Descriptor { field: 1, dword: d })));
    bindings
}

fn io_of(program: &gfx10_spv::ir::Program) -> Result<Io> {
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == gfx10_spv::ir::Reg::V(0))
        .map(|(_, value)| *value)
        .ok_or_else(|| anyhow!("the program does not read v0"))?;
    Ok(Io {
        inputs: vec![(thread, Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    })
}

fn build(words: &[u32]) -> Result<gfx10_spv::ir::Program> {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    Ok(gfx10_spv::ir::build(&bytes, false, 32)?)
}

/// A T# whose dwords 2 and 3 are the lane mask `s_and_saveexec_b64 s[26:27]`
/// saved, under the EXEC it narrowed: not wave-uniform, so refused by name.
fn lane_mask_refusal() -> Result<&'static str> {
    let mut w = vec![s_mov_zero(9), s_mov_zero(6), s_lshl(7, 6, 5)];
    w.extend(s_load(3, 24, 8, 7));
    w.extend([
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE9A_246A, // s_and_saveexec_b64 s[26:27], vcc
    ]);
    w.extend(mimg(IMAGE_LOAD, 4, 2, 24));
    w.push(0xBEFE_041A); // s_mov_b64 exec, s[26:27]
    w.push(0xBF81_0000);
    let program = build(&w)?;
    match emit_compute_root(
        &program,
        &io_of(&program)?,
        &block()?,
        &bindings(),
        [32, 1, 1],
        0,
    ) {
        Err(ShaderError::Unsupported {
            what: "masked image load",
            ..
        }) => {}
        Err(other) => return Err(anyhow!("expected \"masked image load\", got {other:?}")),
        Ok(_) => return Err(anyhow!("a lane mask in a descriptor was accepted")),
    }
    let mut wr = vec![s_mov_zero(9), s_mov_zero(6), s_lshl(7, 6, 5)];
    wr.extend(s_load(3, 24, 8, 7));
    wr.extend([
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE9A_246A, // s_and_saveexec_b64 s[26:27], vcc
    ]);
    wr.extend(mimg(0x0E, 4, 2, 24)); // image_get_resinfo v[4:7], v2, s[24:31]
    wr.extend([
        0xBEFE_041A, // s_mov_b64 exec, s[26:27]
        0xBF81_0000,
    ]);
    let rprog = build(&wr)?;
    match emit_compute_root(
        &rprog,
        &io_of(&rprog)?,
        &block()?,
        &bindings(),
        [32, 1, 1],
        0,
    ) {
        Err(ShaderError::Unsupported {
            what: "masked image load",
            ..
        }) => Ok("masked image load"),
        Err(other) => Err(anyhow!("expected \"masked image load\", got {other:?}")),
        Ok(_) => Err(anyhow!("a lane mask in a resinfo descriptor was accepted")),
    }
}

/// Texel `(x, y)` of texture `k`: every texel of every texture differs.
fn texel(k: u32, x: u32, y: u32) -> [u8; 4] {
    [
        (40 * k + 8 * x) as u8,
        (16 * y + k) as u8,
        (60 * k + 3 * x + y) as u8,
        255,
    ]
}

fn unorm(byte: u8) -> f32 {
    byte as f32 / 255.0
}

fn to_bytes(texel: [f32; 4]) -> [u8; 4] {
    texel.map(|c| (c * 255.0).round() as u8)
}

fn fill(host: &dyn HostGpu, buffer: BufferId, bytes: &[u8]) -> Result<()> {
    let mut window = host.map_buffer(buffer, 0, bytes.len() as u64)?;
    window.write(0, bytes)?;
    host.unmap_buffer(window);
    Ok(())
}

pub fn run(context: Context) -> Result<()> {
    let name = context.name.clone();
    let f = &context.features;
    // RFC 0024's shared predicate: plain explicit size control, or the exact
    // default-width fallback (a device whose reported default subgroup width
    // is 32 and that supports compute subgroup operations).
    let wave32 = f
        .subgroup_size_plan(
            32,
            ash::vk::ShaderStageFlags::COMPUTE,
            SubgroupOps {
                ballot: true,
                shuffle: true,
                arithmetic: false,
                vote: true,
                broadcast_dynamic_id: false,
            },
            false,
            Some([LANES, 1, 1]),
        )
        .is_ok();
    let refusal = lane_mask_refusal()?;
    let host: Box<dyn HostGpu> = Box::new(VkHost::new(context)?);
    let line = if wave32 {
        waterfall(&*host, refusal)?
    } else {
        "SKIPPED: waterfall: device has no 32-lane subgroup with size control, BALLOT and SHUFFLE"
            .to_string()
    };
    drop(host);
    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    println!("device: {name} | {line}");
    Ok(())
}

fn waterfall(host: &dyn HostGpu, refusal: &str) -> Result<String> {
    use ResourceState::{Common, CopyDest, ShaderResource, UnorderedAccess};
    ensure!(
        host.features().descriptor_heap_roots,
        "Features::descriptor_heap_roots is false"
    );
    let program = build(&waterfall_words())?;
    let module = emit_compute_root(
        &program,
        &io_of(&program)?,
        &block()?,
        &bindings(),
        [LANES, 1, 1],
        0,
    )?;
    ensure!(
        module.required_subgroup_size == Some(32),
        "the waterfall module reports {:?}, not a 32-lane wave",
        module.required_subgroup_size
    );
    let parameters = [
        RootParameter::ResourceHeap,
        RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
    ];
    let signature = host.create_root_signature(&RootSignatureDesc::new(&parameters))?;
    // The device's own refusal of the exact wave width is a skip, as for the
    // wave-state demos; anything else is a failure.
    let pipeline = match host.create_compute_pipeline(
        &ComputePipelineDesc::new(
            signature,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&module.words),
                "main",
            ),
        )
        .with_subgroup_size(32),
    ) {
        Ok(pipeline) => pipeline,
        Err(GpuError::Unsupported(what)) => {
            host.destroy_root_signature(signature);
            return Ok(format!(
                "SKIPPED: waterfall: the host refuses the module: {what}"
            ));
        }
        Err(error) => return Err(error.into()),
    };
    let resinfo_program = build(&resinfo_waterfall_words())?;
    let resinfo_module = emit_compute_root(
        &resinfo_program,
        &io_of(&resinfo_program)?,
        &block()?,
        &bindings(),
        [LANES, 1, 1],
        0,
    )?;
    ensure!(
        resinfo_module.required_subgroup_size == Some(32),
        "the resinfo waterfall module reports {:?}, not a 32-lane wave",
        resinfo_module.required_subgroup_size
    );
    let resinfo_pipeline = host.create_compute_pipeline(
        &ComputePipelineDesc::new(
            signature,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&resinfo_module.words),
                "main",
            ),
        )
        .with_subgroup_size(32),
    )?;

    let format = Format::R8G8B8A8Unorm;
    let colour = SubresourceRange::single(TextureAspect::Color);
    let textures: Vec<_> = (0..TEXTURES)
        .map(|_| {
            host.create_texture(&TextureDesc::texture_2d(
                SIZE,
                SIZE,
                format,
                TextureUsage {
                    copy_dest: true,
                    ..TextureUsage::SAMPLED
                },
            ))
        })
        .collect::<Result<_, _>>()?;
    let views: Vec<_> = textures
        .iter()
        .map(|&t| host.create_texture_view(&TextureViewDesc::level_zero(t, format)))
        .collect::<Result<_, _>>()?;
    let upload = BufferUsage {
        copy_source: true,
        ..BufferUsage::NONE
    };
    let uploads: Vec<BufferId> = (0..TEXTURES)
        .map(|k| {
            let bytes: Vec<u8> = (0..SIZE * SIZE)
                .flat_map(|i| texel(k, i % SIZE, i / SIZE))
                .collect();
            let buffer = host.create_buffer(
                &BufferDesc::new(bytes.len() as u64, upload).in_memory(MemoryClass::Upload),
            )?;
            fill(host, buffer, &bytes)?;
            Ok(buffer)
        })
        .collect::<Result<_>>()?;

    let heap = host.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        SLOTS,
    ))?;
    let descriptors: Vec<Descriptor> = views.iter().map(|&v| Descriptor::Texture(v)).collect();
    host.write_descriptors(heap, 0, &descriptors)?;
    host.descriptors_written(DescriptorRange::new(heap, 0, TEXTURES));

    let out = host.create_buffer(
        &BufferDesc::new(
            OUT_BYTES,
            BufferUsage {
                unordered_access: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    fill(host, out, &vec![0xEE; OUT_BYTES as usize])?;

    let resinfo_dims = [(4u32, 2u32, 1u32), (8, 4, 2), (12, 6, 3), (16, 8, 1)];
    let resinfo_textures: Vec<_> = resinfo_dims
        .iter()
        .map(|&(w, h, mips)| {
            host.create_texture(
                &TextureDesc::texture_2d(w, h, format, TextureUsage::SAMPLED).with_mips(mips),
            )
        })
        .collect::<Result<_, _>>()?;
    let resinfo_views: Vec<_> = resinfo_textures
        .iter()
        .zip(&resinfo_dims)
        .map(|(&t, &(_, _, mips))| {
            host.create_texture_view(&TextureViewDesc {
                texture: t,
                dimension: TextureViewDimension::D2,
                format,
                aspect: TextureAspect::Color,
                base_mip: 0,
                mip_count: mips,
                base_layer: 0,
                layer_count: 1,
            })
        })
        .collect::<Result<_, _>>()?;
    let resinfo_heap = host.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        SLOTS,
    ))?;
    let resinfo_descriptors: Vec<Descriptor> = resinfo_views
        .iter()
        .map(|&v| Descriptor::Texture(v))
        .collect();
    host.write_descriptors(resinfo_heap, 0, &resinfo_descriptors)?;
    host.descriptors_written(DescriptorRange::new(resinfo_heap, 0, TEXTURES));
    let resinfo_out = host.create_buffer(
        &BufferDesc::new(
            OUT_BYTES,
            BufferUsage {
                unordered_access: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    fill(host, resinfo_out, &vec![0xEE; OUT_BYTES as usize])?;

    let list = host.create_command_list(CommandListKind::Compute)?;
    host.begin_command_list(list)?;
    let mut before: Vec<Barrier> = textures
        .iter()
        .map(|&t| Barrier::texture(t, colour, Common, CopyDest))
        .collect();
    before.push(Barrier::buffer(out, Common, UnorderedAccess));
    before.push(Barrier::buffer(resinfo_out, Common, UnorderedAccess));
    for (&t, &(_, _, mips)) in resinfo_textures.iter().zip(&resinfo_dims) {
        before.push(Barrier::texture(
            t,
            SubresourceRange::whole(TextureAspect::Color, mips, 1),
            Common,
            ShaderResource,
        ));
    }
    host.barriers(list, &before)?;
    for (&texture, &source) in textures.iter().zip(&uploads) {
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
    let after: Vec<Barrier> = textures
        .iter()
        .map(|&t| Barrier::texture(t, colour, CopyDest, ShaderResource))
        .collect();
    host.barriers(list, &after)?;
    host.bind_compute_pipeline(list, pipeline)?;
    host.set_descriptor_heaps(list, &[heap])?;
    host.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 1,
            address: host.buffer_address(out)?,
            size: OUT_BYTES,
        },
    )?;
    host.dispatch(list, DispatchArgs::new(1, 1, 1))?;
    host.bind_compute_pipeline(list, resinfo_pipeline)?;
    host.set_descriptor_heaps(list, &[resinfo_heap])?;
    host.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 1,
            address: host.buffer_address(resinfo_out)?,
            size: OUT_BYTES,
        },
    )?;
    host.dispatch(list, DispatchArgs::new(1, 1, 1))?;
    host.end_command_list(list)?;
    let fence = host.create_fence(0)?;
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    host.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let mut bytes = vec![0u8; OUT_BYTES as usize];
    let mut window = host.map_buffer(out, 0, OUT_BYTES)?;
    window.read(0, &mut bytes)?;
    host.unmap_buffer(window);
    let mut own = 0;
    let mut outside = 0;
    let mut zero_slots = 0;
    for lane in 0..LANES {
        let (index, x, y) = (lane & 7, lane & 3, lane >> 2);
        let got: [f32; 4] = std::array::from_fn(|c| {
            let at = 16 * lane as usize + 4 * c;
            f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
        });
        let want = if index < TEXTURES && y < SIZE {
            own += 1;
            Some(texel(index, x, y))
        } else {
            if index >= TEXTURES {
                zero_slots += 1;
            } else {
                outside += 1;
            }
            None
        };
        match want {
            // A software rasteriser's unorm conversion can sit one ulp from the
            // nearest float; the AMD devices do not.
            Some(want) => ensure!(
                to_bytes(got) == want && (0..4).all(|c| (got[c] - unorm(want[c])).abs() <= 1e-6),
                "lane {lane} (heap index {index}, texel {x},{y}) read {got:?}, expected {want:?}"
            ),
            None => ensure!(
                got == [0.0; 4],
                "lane {lane} (heap index {index}, texel {x},{y}) read {got:?}, expected zero"
            ),
        }
    }

    let mut resinfo_bytes = vec![0u8; OUT_BYTES as usize];
    let mut window = host.map_buffer(resinfo_out, 0, OUT_BYTES)?;
    window.read(0, &mut resinfo_bytes)?;
    host.unmap_buffer(window);
    for lane in 0..LANES {
        let (index, mip) = (lane & 7, lane & 1);
        let got: [u32; 4] = std::array::from_fn(|c| {
            let at = 16 * lane as usize + 4 * c;
            u32::from_le_bytes([
                resinfo_bytes[at],
                resinfo_bytes[at + 1],
                resinfo_bytes[at + 2],
                resinfo_bytes[at + 3],
            ])
        });
        let want = if let Some(&(w, h, levels)) = resinfo_dims.get(index as usize) {
            if mip < levels {
                [(w >> mip).max(1), (h >> mip).max(1), 0, levels]
            } else {
                [0, 0, 0, levels]
            }
        } else {
            [0, 0, 0, 0]
        };
        ensure!(
            got == want,
            "resinfo waterfall lane {lane} (heap index {index}, mip {mip}) read {got:?}, expected {want:?}"
        );
    }

    host.wait_idle()?;
    host.destroy_command_list(list);
    host.destroy_fence(fence);
    host.destroy_compute_pipeline(pipeline);
    host.destroy_compute_pipeline(resinfo_pipeline);
    host.destroy_root_signature(signature);
    host.destroy_descriptor_heap(heap);
    host.destroy_descriptor_heap(resinfo_heap);
    host.destroy_buffer(out);
    host.destroy_buffer(resinfo_out);
    for buffer in uploads {
        host.destroy_buffer(buffer);
    }
    for view in views.into_iter().chain(resinfo_views) {
        host.destroy_texture_view(view);
    }
    for texture in textures.into_iter().chain(resinfo_textures) {
        host.destroy_texture(texture);
    }
    Ok(format!(
        "texload --waterfall: {LANES} lanes over 8 heap indices through v_cmpx_eq_u32 / s_andn2_wrexec_b32 / s_cbranch_execnz | {own} lanes read their own texture's texel exactly | {outside} lanes outside the {SIZE}x{SIZE} extent and {zero_slots} lanes at unwritten or past-heap indices read zero (slot 0) | s_ff1_i32_b64 + v_readlane_b32 + image_get_resinfo: {LANES}/32 lanes exact (valid mips, OOB mip, null slot 0) | a lane mask in a descriptor: {refusal} refused under a narrowed EXEC"
    ))
}
