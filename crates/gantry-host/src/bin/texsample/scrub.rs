//! RFC 0013 VH2, `texsample --vkhost --heap --scrub`: slot budgets and scrub on
//! release (sections 8.3 and 8.4).
//!
//! One run, on the heap signature of `texsample --vkhost --heap`, three
//! programs: a `peek` (raw words 0-3 of a heap record, so a scrubbed record is
//! seen as zero bytes whatever it held), `image_load` through a record's T#
//! and `image_sample` through a record's T# and an S#.
//!
//! Scrub. A view V is written as a T# into a shader-visible heap's record 5,
//! copied from there to record 7 and, through a staging heap, to record 6; a
//! storage view S is written into record 4. All four read back what they name
//! (the peek shows the image slot in word 0, `image_load` V's texel). V and S
//! are destroyed, the GPU is waited for, and a view W is created and written
//! into record 3: it takes V's slot (asserted, through
//! `VkHost::image_slot`), and records 4-7 now read zero bytes and a zero
//! `image_load` where, without the scrub, record 5 would read W's texel (which
//! differs from V's and from zero). A copy of a scrubbed record and of the
//! stale staging record copies a zero record. A live view Z in record 1 and a
//! heap destroyed before the release are untouched and unwritten.
//!
//! Budgets. `VkHost::texture_slot_counts` is printed with the OD-1 proposal
//! it is measured against. Every sampler slot but slot 0 is filled with a
//! distinct description through one sampler heap (its S# is the last record
//! sampled: a wrapping sampler, where slot 0's clamps), and the next distinct
//! description is `"sampler slots exhausted"` by name.

use anyhow::{anyhow, ensure, Result};
use gantry_host::context::{validation_errors, Context};
use gantry_host::texture::{self, SlotCounts};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, CommandListKind, DispatchArgs, Extent3, Offset3, RootConstants,
    RootDescriptor, SubmitDesc, TextureSubresource,
};
use gantry_host_api::descriptor::{
    AddressMode, Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
    Filter,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{
    BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect, TextureDesc,
    TextureUsage, TextureViewDesc,
};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, HostGpu,
    TextureId, TextureViewId,
};

use super::heap::{
    buffer, fill, mubuf, read, s_load, s_lshl, s_mov_zero, sampler, texels_0, texels_1, translate,
    translate_words, v_mov_sgpr, Use, BUFFER_STORE_DWORDX4, DEADLINE_NS,
};
use super::{SIZE, TEXEL_BYTES};

/// The resource heap: Z, W, S, V and its three copies, then two copies made
/// after the scrub.
const Z_AT: u32 = 1;
const W_AT: u32 = 3;
const S_AT: u32 = 4;
const V_AT: u32 = 5;
const V_VIA_STAGING: u32 = 6;
const V_COPIED: u32 = 7;
const COPY_OF_SCRUBBED: u32 = 8;
const COPY_OF_STALE: u32 = 9;
const RES_SLOTS: u32 = 10;

/// The raw words of record `index`'s first four dwords into the out slot:
/// `s_load_dwordx8` as a T# does, then the first four to memory.
fn peek_words() -> Vec<u32> {
    let mut w = vec![s_mov_zero(9), s_lshl(7, 16, 5)];
    w.extend(s_load(3, 24, 8, 7));
    w.push(s_lshl(5, 20, 4));
    for lane in 0..4 {
        w.push(v_mov_sgpr(4 + lane, 24 + lane));
    }
    w.push(v_mov_sgpr(1, 5));
    w.extend(mubuf(BUFFER_STORE_DWORDX4, 4, 1, 40, 0, true));
    w.push(0xBF81_0000);
    w
}

#[derive(Clone, Copy)]
enum Op {
    Peek {
        record: u32,
    },
    Load {
        record: u32,
        x: u32,
        y: u32,
    },
    Sample {
        record: u32,
        s: u32,
        u4: f32,
        v4: f32,
    },
}

/// The pipelines, the heaps they read, the output buffer and the fence.
struct Rig<'a> {
    host: &'a VkHost,
    peek: ComputePipelineId,
    load: ComputePipelineId,
    sample: ComputePipelineId,
    resources: DescriptorHeapId,
    samplers: DescriptorHeapId,
    out: BufferId,
    out_address: u64,
    fence: FenceId,
    value: std::cell::Cell<u64>,
}

const OUT_SLOTS: u64 = 16;

impl Rig<'_> {
    fn submit(&self, list: CommandListId) -> Result<()> {
        let value = self.value.get() + 1;
        self.value.set(value);
        self.host
            .submit(&SubmitDesc::new(&[list]).signalling(self.fence, value))?;
        self.host.wait_fence(self.fence, value, Some(DEADLINE_NS))?;
        Ok(())
    }

    /// Run `ops` in one list, one dispatch each, and read each op's four
    /// output dwords.
    fn run(&self, ops: &[Op]) -> Result<Vec<[u32; 4]>> {
        ensure!(ops.len() as u64 <= OUT_SLOTS, "more ops than output slots");
        let host = self.host;
        fill(host, self.out, &[0xEE; (OUT_SLOTS * 16) as usize])?;
        let list = host.create_command_list(CommandListKind::Compute)?;
        host.begin_command_list(list)?;
        host.barriers(
            list,
            &[Barrier::buffer(
                self.out,
                ResourceState::Common,
                ResourceState::UnorderedAccess,
            )],
        )?;
        let mut bound = None;
        for (slot, op) in ops.iter().enumerate() {
            let (kind, pipeline, constants) = match *op {
                Op::Peek { record } => (0, self.peek, [record, 0, 0, 0, slot as u32]),
                Op::Load { record, x, y } => (1, self.load, [record, 0, x, y, slot as u32]),
                Op::Sample { record, s, u4, v4 } => (
                    2,
                    self.sample,
                    [
                        record,
                        s,
                        (u4 / 4.0).to_bits(),
                        (v4 / 4.0).to_bits(),
                        slot as u32,
                    ],
                ),
            };
            if bound != Some(kind) {
                host.bind_compute_pipeline(list, pipeline)?;
                host.set_descriptor_heaps(list, &[self.resources, self.samplers])?;
                host.set_root_descriptor(
                    list,
                    RootDescriptor {
                        parameter: 3,
                        address: self.out_address,
                        size: OUT_SLOTS * 16,
                    },
                )?;
                bound = Some(kind);
            }
            host.set_root_constants(list, RootConstants::new(2, &constants))?;
            host.dispatch(list, DispatchArgs::new(1, 1, 1))?;
        }
        host.end_command_list(list)?;
        self.submit(list)?;
        host.destroy_command_list(list);
        let bytes = read(host, self.out, (ops.len() * 16).max(16))?;
        Ok(bytes
            .chunks_exact(16)
            .take(ops.len())
            .map(|chunk| {
                let word =
                    |i: usize| u32::from_le_bytes(chunk[4 * i..4 * i + 4].try_into().unwrap());
                [word(0), word(1), word(2), word(3)]
            })
            .collect())
    }
}

/// A 4x4 RGBA8 sampled texture holding `texels`, uploaded and left in the
/// shader-resource state.
fn sampled(rig: &Rig, texels: &[[u8; 4]]) -> Result<(TextureId, TextureViewId)> {
    let host = rig.host;
    let format = Format::R8G8B8A8Unorm;
    let colour = SubresourceRange::single(TextureAspect::Color);
    let texture = host.create_texture(&TextureDesc::texture_2d(
        SIZE,
        SIZE,
        format,
        TextureUsage::SAMPLED,
    ))?;
    let view = host.create_texture_view(&TextureViewDesc::level_zero(texture, format))?;
    let staging = buffer(
        host,
        TEXEL_BYTES,
        BufferUsage {
            copy_source: true,
            ..BufferUsage::NONE
        },
        MemoryClass::Upload,
    )?;
    fill(host, staging, &texels.concat())?;
    let list = host.create_command_list(CommandListKind::Compute)?;
    host.begin_command_list(list)?;
    host.barriers(
        list,
        &[Barrier::texture(
            texture,
            colour,
            ResourceState::Common,
            ResourceState::CopyDest,
        )],
    )?;
    host.copy_buffer_to_texture(
        list,
        &BufferTextureCopy {
            buffer: staging,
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
    host.barriers(
        list,
        &[Barrier::texture(
            texture,
            colour,
            ResourceState::CopyDest,
            ResourceState::ShaderResource,
        )],
    )?;
    host.end_command_list(list)?;
    rig.submit(list)?;
    host.destroy_command_list(list);
    host.destroy_buffer(staging);
    Ok((texture, view))
}

/// A loaded texel against its bytes as the heap demo compares loads: rounded
/// back to a byte, so a device that converts unorm8 one ulp off (lavapipe)
/// still passes.
fn expect_texel(what: &str, got: [u32; 4], want: [u8; 4]) -> Result<()> {
    let texel = got.map(f32::from_bits);
    ensure!(
        super::heap::to_bytes(texel) == want,
        "{what} read {texel:?}, expected bytes {want:?}"
    );
    Ok(())
}

fn expect(what: &str, got: [u32; 4], want: [u32; 4]) -> Result<()> {
    ensure!(got == want, "{what} read {got:x?}, expected {want:x?}");
    Ok(())
}

pub fn run(context: Context) -> Result<()> {
    texture::check_features(&context)?;
    let name = context.name.clone();
    let host = VkHost::new(context)?;
    let line = check(&host)?;
    drop(host);
    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    println!("device: {name} | {line}");
    Ok(())
}

fn check(host: &VkHost) -> Result<String> {
    let gpu: &dyn HostGpu = host;
    ensure!(
        gpu.features().descriptor_heap_roots,
        "Features::descriptor_heap_roots is false"
    );

    // The slot budgets the device holds, against the OD-1 proposal.
    let counts = host.texture_slot_counts()?;
    let short = counts.shortfalls(SlotCounts::BINDLESS);
    let usable_samplers = counts.samplers - 1;
    ensure!(usable_samplers >= 1, "the sampler array has no usable slot");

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
    let signature = gpu.create_root_signature(&RootSignatureDesc::new(&parameters))?;
    let pipeline = |words: &[u32]| {
        gpu.create_compute_pipeline(&ComputePipelineDesc::new(
            signature,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(words), "main"),
        ))
    };
    let peek = pipeline(&translate_words(&peek_words())?)?;
    let load = pipeline(&translate(Use::Load)?)?;
    let sample = pipeline(&translate(Use::Sample)?)?;

    let resources = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        RES_SLOTS,
    ))?;
    // A sampler heap with room for one record past the usable slots; every
    // record is unwritten (a zero S#) until the budget part fills it.
    let samplers = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::Sampler,
        usable_samplers + 1,
    ))?;
    let staging_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc {
        shader_visible: false,
        ..DescriptorHeapDesc::new(DescriptorKind::ShaderResourceView, 2)
    })?;
    let out = buffer(
        gpu,
        OUT_SLOTS * 16,
        BufferUsage {
            unordered_access: true,
            ..BufferUsage::NONE
        },
        MemoryClass::Upload,
    )?;
    let rig = Rig {
        host,
        peek,
        load,
        sample,
        resources,
        samplers,
        out,
        out_address: gpu.buffer_address(out)?,
        fence: gpu.create_fence(0)?,
        value: std::cell::Cell::new(0),
    };

    // ---- scrub on release (section 8.4) ----
    let (tex_z, view_z) = sampled(&rig, &texels_1())?;
    let (tex_v, view_v) = sampled(&rig, &texels_0())?;
    let storage_usage = TextureUsage {
        unordered_access: true,
        copy_source: true,
        ..TextureUsage::NONE
    };
    let tex_s = gpu.create_texture(&TextureDesc::texture_2d(
        SIZE,
        SIZE,
        Format::R8G8B8A8Unorm,
        storage_usage,
    ))?;
    let view_s =
        gpu.create_texture_view(&TextureViewDesc::level_zero(tex_s, Format::R8G8B8A8Unorm))?;
    // A third view named only by a heap that is destroyed before the release.
    let (tex_x, view_x) = sampled(&rig, &texels_0())?;
    let scratch = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        1,
    ))?;

    gpu.write_descriptors(resources, Z_AT, &[Descriptor::Texture(view_z)])?;
    gpu.write_descriptors(resources, S_AT, &[Descriptor::StorageTexture(view_s)])?;
    gpu.write_descriptors(resources, V_AT, &[Descriptor::Texture(view_v)])?;
    gpu.write_descriptors(staging_heap, 0, &[Descriptor::Texture(view_v)])?;
    gpu.write_descriptors(scratch, 0, &[Descriptor::Texture(view_x)])?;
    gpu.copy_descriptors(&[
        DescriptorCopy::new(
            DescriptorRange::new(resources, V_VIA_STAGING, 1),
            DescriptorRange::new(staging_heap, 0, 1),
        ),
        DescriptorCopy::new(
            DescriptorRange::new(resources, V_COPIED, 1),
            DescriptorRange::new(resources, V_AT, 1),
        ),
    ])?;
    gpu.descriptors_written(DescriptorRange::new(resources, 0, RES_SLOTS));
    let slot_v = host.image_slot(view_v)?;
    let slot_z = host.image_slot(view_z)?;
    let slot_s = host.storage_image_slot(view_s)?;
    ensure!(
        slot_v != 0 && slot_z != 0 && slot_v != slot_z,
        "distinct nonzero slots"
    );

    let (v_texel, z_texel) = (texels_0()[5], texels_1()[5]);
    let before = rig.run(&[
        Op::Peek { record: V_AT },
        Op::Peek {
            record: V_VIA_STAGING,
        },
        Op::Peek { record: V_COPIED },
        Op::Peek { record: S_AT },
        Op::Peek { record: Z_AT },
        Op::Load {
            record: V_AT,
            x: 1,
            y: 1,
        },
        Op::Load {
            record: V_VIA_STAGING,
            x: 1,
            y: 1,
        },
        Op::Load {
            record: V_COPIED,
            x: 1,
            y: 1,
        },
        Op::Load {
            record: Z_AT,
            x: 1,
            y: 1,
        },
    ])?;
    for (i, what) in ["V", "V via staging", "V copied"].iter().enumerate() {
        ensure!(
            before[i][0] == slot_v,
            "record of {what} names slot {:#x}, expected V's slot {slot_v:#x}",
            before[i][0]
        );
        expect_texel(
            &format!("load through the record of {what}"),
            before[5 + i],
            v_texel,
        )?;
    }
    ensure!(
        before[3][0] == slot_s,
        "the storage record names {:#x}",
        before[3][0]
    );
    ensure!(
        before[4][0] == slot_z,
        "Z's record names {:#x}",
        before[4][0]
    );
    expect_texel("load through Z's record", before[8], z_texel)?;

    // Destroy V, S and X (and the heap that held X), and wait for the GPU:
    // their slots are released the next time the set is asked for one.
    gpu.destroy_descriptor_heap(scratch);
    for view in [view_v, view_s, view_x] {
        gpu.destroy_texture_view(view);
    }
    for texture in [tex_v, tex_s, tex_x] {
        gpu.destroy_texture(texture);
    }
    gpu.wait_idle()?;

    // W reuses V's slot. Its record is written last, which is what releases
    // V's and S's slots.
    let texels_w: Vec<[u8; 4]> = texels_1().iter().map(|t| [t[2], t[0], t[1], 255]).collect();
    let (tex_w, view_w) = sampled(&rig, &texels_w)?;
    let w_texel = texels_w[5];
    ensure!(
        w_texel != v_texel && w_texel != [0; 4],
        "W's texel must differ from V's and zero"
    );
    gpu.write_descriptors(resources, W_AT, &[Descriptor::Texture(view_w)])?;
    let slot_w = host.image_slot(view_w)?;
    ensure!(
        slot_w == slot_v,
        "W took slot {slot_w:#x}, expected V's reused slot {slot_v:#x}"
    );
    gpu.copy_descriptors(&[
        DescriptorCopy::new(
            DescriptorRange::new(resources, COPY_OF_SCRUBBED, 1),
            DescriptorRange::new(resources, V_AT, 1),
        ),
        DescriptorCopy::new(
            DescriptorRange::new(resources, COPY_OF_STALE, 1),
            DescriptorRange::new(staging_heap, 0, 1),
        ),
    ])?;
    gpu.descriptors_written(DescriptorRange::new(resources, 0, RES_SLOTS));

    let after = rig.run(&[
        Op::Peek { record: V_AT },
        Op::Peek {
            record: V_VIA_STAGING,
        },
        Op::Peek { record: V_COPIED },
        Op::Peek { record: S_AT },
        Op::Peek {
            record: COPY_OF_SCRUBBED,
        },
        Op::Peek {
            record: COPY_OF_STALE,
        },
        Op::Peek { record: W_AT },
        Op::Peek { record: Z_AT },
        Op::Load {
            record: V_AT,
            x: 1,
            y: 1,
        },
        Op::Load {
            record: V_VIA_STAGING,
            x: 1,
            y: 1,
        },
        Op::Load {
            record: V_COPIED,
            x: 1,
            y: 1,
        },
        Op::Load {
            record: COPY_OF_SCRUBBED,
            x: 1,
            y: 1,
        },
        Op::Load {
            record: COPY_OF_STALE,
            x: 1,
            y: 1,
        },
        Op::Load {
            record: W_AT,
            x: 1,
            y: 1,
        },
        Op::Load {
            record: Z_AT,
            x: 1,
            y: 1,
        },
    ])?;
    let names = [
        "V",
        "V via staging",
        "V copied",
        "S",
        "the copy of a scrubbed record",
        "the copy of a stale staging record",
    ];
    for (i, what) in names.iter().enumerate() {
        expect(
            &format!("record of {what}, after the release"),
            after[i],
            [0; 4],
        )?;
    }
    // The loads follow the peeks: V, staging, copied, copy of a scrubbed
    // record, copy of a stale one (S has no sampled load).
    for (i, what) in [0usize, 1, 2, 4, 5]
        .iter()
        .map(|&n| (n, names[n]))
        .enumerate()
    {
        expect(
            &format!("load through the record of {}", what.1),
            after[8 + i],
            [0; 4],
        )?;
    }
    ensure!(after[6][0] == slot_w, "W's record names {:#x}", after[6][0]);
    ensure!(
        after[7][0] == slot_z,
        "the live Z's record was scrubbed: {:#x}",
        after[7][0]
    );
    expect_texel("load through W's record", after[13], w_texel)?;
    expect_texel("load through the live Z's record", after[14], z_texel)?;
    // The check that makes the zero reads mean something: without the scrub
    // record 5 names slot_v == slot_w and reads exactly W's texel.
    ensure!(
        after[8] != after[13],
        "a scrubbed record reads as W's image"
    );

    // ---- sampler budget (section 8.3) ----
    // Every usable slot, each a distinct description (nearest, wrapping, a
    // distinct LOD bias: one mip, so the bias changes no result).
    let descriptions: Vec<Descriptor> = (0..usable_samplers)
        .map(|i| {
            let mut desc = sampler(Filter::Nearest, AddressMode::Wrap);
            desc.mip_lod_bias = i as f32 / 4096.0;
            Descriptor::Sampler(desc)
        })
        .collect();
    gpu.write_descriptors(samplers, 0, &descriptions)?;
    let extra = {
        let mut desc = sampler(Filter::Nearest, AddressMode::Wrap);
        desc.mip_lod_bias = usable_samplers as f32 / 4096.0;
        Descriptor::Sampler(desc)
    };
    match gpu.write_descriptors(samplers, usable_samplers, &[extra]) {
        Err(GpuError::Unsupported("sampler slots exhausted")) => {}
        other => {
            return Err(anyhow!(
                "the description after {usable_samplers} distinct ones gave {other:?}, expected \"sampler slots exhausted\""
            ))
        }
    }
    // The last filled record and the first sample through the wrapping
    // sampler (u = 1.375, v = 0.625 wraps to texel (1, 2); slot 0's
    // point/clamp sampler would read (3, 2)).
    let wrapped = texels_1()[9];
    let clamped = texels_1()[11];
    ensure!(
        wrapped != clamped,
        "the sampler check needs distinct texels"
    );
    let read = rig.run(&[
        Op::Sample {
            record: Z_AT,
            s: 0,
            u4: 5.5,
            v4: 2.5,
        },
        Op::Sample {
            record: Z_AT,
            s: usable_samplers - 1,
            u4: 5.5,
            v4: 2.5,
        },
        Op::Sample {
            record: Z_AT,
            s: usable_samplers,
            u4: 5.5,
            v4: 2.5,
        },
    ])?;
    for (i, want) in [(0, wrapped), (1, wrapped), (2, clamped)] {
        let got = read[i].map(f32::from_bits);
        ensure!(
            super::heap::to_bytes(got) == want,
            "sample {i} read {got:?}, expected {want:?}"
        );
    }

    gpu.wait_idle()?;
    gpu.destroy_fence(rig.fence);
    for pipeline in [peek, load, sample] {
        gpu.destroy_compute_pipeline(pipeline);
    }
    gpu.destroy_root_signature(signature);
    for heap in [resources, samplers, staging_heap] {
        gpu.destroy_descriptor_heap(heap);
    }
    gpu.destroy_buffer(out);
    for view in [view_z, view_w] {
        gpu.destroy_texture_view(view);
    }
    for texture in [tex_z, tex_w] {
        gpu.destroy_texture(texture);
    }

    let budget = if short.is_empty() {
        "the OD-1 proposal is reached".to_string()
    } else {
        format!("BELOW the OD-1 proposal: {short:?}")
    };
    Ok(format!(
        "texsample --vkhost --heap --scrub: slot budgets {} images / {} samplers / {} storage images (proposal {} / {} / {}; {budget}) | scrub: V's slot {slot_v:#x} reused by W, records of V (3 copies) and of S read zero bytes and a zero load, W's own and the live Z's untouched, a copy of a scrubbed or stale record is zero | {} distinct samplers fill the array, the next is \"sampler slots exhausted\", the last record wraps where slot 0 clamps",
        counts.images,
        counts.samplers,
        counts.storage_images,
        SlotCounts::BINDLESS.images,
        SlotCounts::BINDLESS.samplers,
        SlotCounts::BINDLESS.storage_images,
        usable_samplers,
    ))
}
