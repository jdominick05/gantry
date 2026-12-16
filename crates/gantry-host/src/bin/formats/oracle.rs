//! RFC 0011 section 10.3 (F2b, #198): the dual-path oracle. One script of
//! `A8Unorm` shapes runs on a host and returns a [`Transcript`] of named
//! readbacks; two hosts run the same script and their transcripts are
//! compared byte for byte. Native A8 (the driver's own alpha format) is the
//! ground truth for `VkHost`'s `R8_UNORM` convention, so a convention bug
//! shows up as a difference from the driver, and a mistake shared by the
//! expected values cannot hide in both. Every shape is also checked against
//! the documented expected values, so a fallback run on a device with no
//! native A8 still proves something.
//!
//! The script covers: buffer -> A8 -> buffer, A8 -> A8 (whole and a sub-box)
//! between every pair of usage classes (so a mixed host meets the cross-path
//! copy), clears to six alphas with unrelated colour outside a pass, inside
//! one and as a clear load, `image_load` and point `image_sample` of 0..=255,
//! a bilinear sample at the midpoint of two texels, draws whose output is
//! `(r, g, b, k / 255)` read back by a copy and sampled through the slot, and
//! a two-target draw through each path combination (native-native,
//! fallback-fallback, fallback-native, native-fallback). The usage classes
//! are `render` (render target and copies, native on a mixed host),
//! `sampled` (sampled and copies, fallback on a mixed host) and
//! `sampled+render` (a sampled render target, fallback on a mixed host).

use anyhow::{anyhow, ensure, Result};

use super::*;

/// What one host observed: named readbacks, in script order.
#[derive(Default)]
pub struct Transcript {
    entries: Vec<(String, Vec<u8>)>,
}

impl Transcript {
    fn put(&mut self, name: String, bytes: Vec<u8>) {
        self.entries.push((name, bytes));
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Compare two transcripts of the same script entry by entry and byte by
/// byte; returns the number of entries compared. `reference` and `other`
/// name the hosts for the error.
pub fn compare(
    reference: &Transcript,
    other: &Transcript,
    reference_name: &str,
    other_name: &str,
) -> Result<usize> {
    ensure!(
        reference.entries.len() == other.entries.len(),
        "{reference_name} observed {} readbacks and {other_name} {}",
        reference.entries.len(),
        other.entries.len()
    );
    for ((name, a), (other_entry, b)) in reference.entries.iter().zip(&other.entries) {
        ensure!(
            name == other_entry,
            "the transcripts diverge: {name:?} and {other_entry:?}"
        );
        if let Some(at) = first_difference(a, b) {
            return Err(anyhow!(
                "{name}: byte {at} is {:#04x} on {reference_name} and {:#04x} on {other_name} ({} and {} bytes)",
                a.get(at).copied().unwrap_or(0),
                b.get(at).copied().unwrap_or(0),
                a.len(),
                b.len()
            ));
        }
    }
    Ok(reference.entries.len())
}

/// A usage the script creates textures with.
#[derive(Clone, Copy)]
struct Class {
    name: &'static str,
    usage: TextureUsage,
}

const SAMPLED: Class = Class {
    name: "sampled",
    usage: TextureUsage::SAMPLED,
};
const RENDER: Class = Class {
    name: "render",
    usage: TextureUsage::RENDER_TARGET,
};
const SAMPLED_RENDER: Class = Class {
    name: "sampled+render",
    usage: TextureUsage {
        sampled: true,
        ..TextureUsage::RENDER_TARGET
    },
};

/// Whether `rule` gives `usage` at `samples` samples the path `expected`,
/// recomputed here (an independent copy of `A8Support::path`) so a wrong rule
/// is a failed run and not a shared mistake.
fn expected_path(usage: TextureUsage, samples: u32, rule: &A8Support) -> Option<A8Path> {
    let within = |allowed| first_uncarried(usage, allowed).is_none();
    if !usage.any() {
        None
    } else if within(rule.native) {
        Some(A8Path::Native)
    } else if rule.fallback && within(A8Support::FALLBACK_USAGE) && samples == 1 {
        Some(A8Path::Fallback)
    } else {
        None
    }
}

fn path_name(path: Option<A8Path>) -> &'static str {
    match path {
        Some(A8Path::Native) => "native",
        Some(A8Path::Fallback) => "fallback",
        _ => "none",
    }
}

/// A `width x height` `A8Unorm` texture of `class`, which must be created on
/// the path the rule gives its usage.
fn a8_texture(
    run: &Run<'_>,
    class: Class,
    width: u32,
    height: u32,
    rule: &A8Support,
) -> Result<TextureId> {
    let gpu = run.gpu();
    let desc = TextureDesc::texture_2d(width, height, Format::A8Unorm, class.usage);
    let expected = expected_path(class.usage, 1, rule);
    ensure!(
        expected.is_some(),
        "{}: the rule {rule:?} gives no path",
        class.name
    );
    ensure!(
        rule.path(&desc) == expected,
        "{}: path {:?}, expected {}",
        class.name,
        rule.path(&desc),
        path_name(expected)
    );
    Ok(gpu.create_texture(&desc)?)
}

/// `bytes` as rows of `PITCH` bytes with `fill` between rows.
fn rows_of(bytes: &[u8], row: usize, fill: u8) -> Vec<u8> {
    let rows = bytes.len() / row;
    let mut out = vec![fill; rows * PITCH as usize];
    for y in 0..rows {
        out[y * PITCH as usize..][..row].copy_from_slice(&bytes[y * row..][..row]);
    }
    out
}

fn expect(what: &str, got: &[u8], want: &[u8]) -> Result<()> {
    if let Some(at) = first_difference(got, want) {
        return Err(anyhow!(
            "{what}: byte {at} is {:#04x}, expected {:#04x}",
            got.get(at).copied().unwrap_or(0),
            want.get(at).copied().unwrap_or(0)
        ));
    }
    Ok(())
}

// -- buffer and texture copies -----------------------------------------------

/// Bytes 0..=255 (16x16, 256-byte pitch) buffer -> A8 -> buffer, A8 -> A8
/// whole and A8 -> A8 over a sub-box, between every pair of classes: one
/// path per image, and a mixed host's two classes cross paths.
fn copies(run: &Run<'_>, rule: &A8Support, t: &mut Transcript) -> Result<String> {
    let gpu = run.gpu();
    let side = 16u32;
    let total = u64::from(PITCH) * u64::from(side);
    let bytes: Vec<u8> = (0..=255u8).collect();
    let upload_bytes = rows_of(&bytes, side as usize, 0xAB);
    let base_bytes = rows_of(&[0x55; 256], side as usize, 0x55);
    // Sub-box: (3, 2) 7x5 of the first lands at (5, 4) of the third.
    let mut want_box = vec![0xCD; total as usize];
    for y in 0..side as usize {
        for x in 0..side as usize {
            let inside = (5..12).contains(&x) && (4..9).contains(&y);
            want_box[y * PITCH as usize + x] = if inside {
                bytes[(y - 4 + 2) * side as usize + (x - 5 + 3)]
            } else {
                0x55
            };
        }
    }
    let mut crossed = 0;
    for (a, b) in [
        (SAMPLED, SAMPLED),
        (SAMPLED, RENDER),
        (RENDER, SAMPLED),
        (RENDER, RENDER),
    ] {
        let tag = format!("copy {} -> {}", a.name, b.name);
        let upload = buffer(gpu, total, COPY_SOURCE, MemoryClass::Upload)?;
        fill(gpu, upload, &upload_bytes)?;
        let base = buffer(gpu, total, COPY_SOURCE, MemoryClass::Upload)?;
        fill(gpu, base, &base_bytes)?;
        let readbacks = [(); 3].map(|()| {
            buffer(gpu, total, BufferUsage::STAGING, MemoryClass::Readback)
                .expect("readback buffer")
        });
        for readback in readbacks {
            fill(gpu, readback, &vec![0xCD; total as usize])?;
        }
        let first = a8_texture(run, a, side, side, rule)?;
        let (second, third) = (
            a8_texture(run, b, side, side, rule)?,
            a8_texture(run, b, side, side, rule)?,
        );
        // The two uploads are their own submission: the sub-box copy then
        // overwrites part of what the base upload wrote.
        run.exec(CommandListKind::Graphics, |gpu, list| {
            use ResourceState::{Common, CopyDest, CopySource};
            gpu.barriers(
                list,
                &[
                    Barrier::texture(first, colour(), Common, CopyDest),
                    Barrier::texture(second, colour(), Common, CopyDest),
                    Barrier::texture(third, colour(), Common, CopyDest),
                    Barrier::buffer(readbacks[0], Common, CopyDest),
                    Barrier::buffer(readbacks[1], Common, CopyDest),
                    Barrier::buffer(readbacks[2], Common, CopyDest),
                ],
            )?;
            gpu.copy_buffer_to_texture(list, &copy_of(upload, first, side, side, PITCH, 0))?;
            gpu.copy_buffer_to_texture(list, &copy_of(base, third, side, side, PITCH, 0))?;
            gpu.barriers(
                list,
                &[Barrier::texture(first, colour(), CopyDest, CopySource)],
            )?;
            Ok(())
        })?;
        run.exec(CommandListKind::Graphics, |gpu, list| {
            use ResourceState::{CopyDest, CopySource};
            gpu.copy_texture_to_buffer(list, &copy_of(readbacks[0], first, side, side, PITCH, 0))?;
            gpu.copy_texture(
                list,
                &TextureCopy {
                    src: TextureSubresource::whole(first, TextureAspect::Color),
                    dst: TextureSubresource::whole(second, TextureAspect::Color),
                    extent: Extent3::texture_2d(side, side),
                },
            )?;
            gpu.copy_texture(
                list,
                &TextureCopy {
                    src: TextureSubresource {
                        texture: first,
                        subresource: colour(),
                        offset: Offset3::new(3, 2, 0),
                    },
                    dst: TextureSubresource {
                        texture: third,
                        subresource: colour(),
                        offset: Offset3::new(5, 4, 0),
                    },
                    extent: Extent3::texture_2d(7, 5),
                },
            )?;
            gpu.barriers(
                list,
                &[
                    Barrier::texture(second, colour(), CopyDest, CopySource),
                    Barrier::texture(third, colour(), CopyDest, CopySource),
                ],
            )?;
            gpu.copy_texture_to_buffer(list, &copy_of(readbacks[1], second, side, side, PITCH, 0))?;
            gpu.copy_texture_to_buffer(list, &copy_of(readbacks[2], third, side, side, PITCH, 0))?;
            Ok(())
        })?;
        let expected = [
            ("buffer -> A8 -> buffer", rows_of(&bytes, 16, 0xCD)),
            ("A8 -> A8", rows_of(&bytes, 16, 0xCD)),
            ("A8 -> A8 sub-box", want_box.clone()),
        ];
        for (readback, (what, want)) in readbacks.into_iter().zip(expected) {
            let got = read(gpu, readback, total)?;
            expect(&format!("{tag} {what}"), &got, &want)?;
            t.put(format!("{tag} {what}"), got);
        }
        if expected_path(a.usage, 1, rule) != expected_path(b.usage, 1, rule) {
            crossed += 1;
        }
        for readback in readbacks {
            gpu.destroy_buffer(readback);
        }
        for made in [third, second, first] {
            gpu.destroy_texture(made);
        }
        gpu.destroy_buffer(base);
        gpu.destroy_buffer(upload);
    }
    Ok(format!(
        "bytes 0..=255 round trip buffer -> A8 -> buffer and A8 -> A8 (whole and a 7x5 sub-box) over four class pairs, {crossed} of them across paths, byte-exact"
    ))
}

// -- clears --------------------------------------------------------------------

/// One 1x1 `class` target per value, cleared in three places (outside a pass,
/// inside one, as the pass's clear load) and read back; the bytes per place.
fn clear_places(
    run: &Run<'_>,
    class: Class,
    rule: &A8Support,
    values: &[[f32; 4]],
) -> Result<[Vec<u8>; 3]> {
    let gpu = run.gpu();
    let mut places: [Vec<u8>; 3] = Default::default();
    for (place, got) in places.iter_mut().enumerate() {
        let targets = values
            .iter()
            .map(|_| a8_texture(run, class, 1, 1, rule))
            .collect::<Result<Vec<_>>>()?;
        let views = targets
            .iter()
            .map(|&target| {
                gpu.create_texture_view(&TextureViewDesc::level_zero(target, Format::A8Unorm))
            })
            .collect::<GpuResult<Vec<_>>>()?;
        let stride = 512u64;
        let size = stride * values.len() as u64;
        let readback = buffer(gpu, size, BufferUsage::STAGING, MemoryClass::Readback)?;
        fill(gpu, readback, &vec![0xCD; size as usize])?;
        run.exec(CommandListKind::Graphics, |gpu, list| {
            gpu.barriers(
                list,
                &[Barrier::buffer(
                    readback,
                    ResourceState::Common,
                    ResourceState::CopyDest,
                )],
            )?;
            for (at, &color) in values.iter().enumerate() {
                let (target, view) = (targets[at], views[at]);
                gpu.barriers(
                    list,
                    &[Barrier::texture(
                        target,
                        colour(),
                        ResourceState::Common,
                        ResourceState::RenderTarget,
                    )],
                )?;
                match place {
                    0 => gpu.clear_render_target(list, view, color)?,
                    1 => {
                        let attachments = [ColorAttachment::load(view)];
                        gpu.begin_render_pass(list, &RenderPassDesc::color(&attachments))?;
                        gpu.clear_render_target(list, view, color)?;
                        gpu.end_render_pass(list)?;
                    }
                    _ => {
                        let attachments = [ColorAttachment::clear(view, color)];
                        gpu.begin_render_pass(list, &RenderPassDesc::color(&attachments))?;
                        gpu.end_render_pass(list)?;
                    }
                }
                gpu.barriers(
                    list,
                    &[Barrier::texture(
                        target,
                        colour(),
                        ResourceState::RenderTarget,
                        ResourceState::CopySource,
                    )],
                )?;
                gpu.copy_texture_to_buffer(
                    list,
                    &copy_of(readback, target, 1, 1, 1, at as u64 * stride),
                )?;
            }
            Ok(())
        })?;
        let bytes = read(gpu, readback, size)?;
        for at in 0..values.len() {
            let start = at * stride as usize;
            got.push(bytes[start]);
            ensure!(
                bytes[start + 1..start + stride as usize]
                    .iter()
                    .all(|&byte| byte == 0xCD),
                "A8 clear {at}: the copy wrote past its texel"
            );
        }
        gpu.destroy_buffer(readback);
        for (view, target) in views.into_iter().zip(targets) {
            gpu.destroy_texture_view(view);
            gpu.destroy_texture(target);
        }
    }
    Ok(places)
}

/// Clears to alpha 0, 1/255, 77/255, 128/255, 254/255 and 1 with unrelated
/// colour, in each place, on each render class.
fn clears(run: &Run<'_>, rule: &A8Support, t: &mut Transcript) -> Result<String> {
    const PLACES: [&str; 3] = ["outside a pass", "inside a pass", "as a load"];
    let alphas: [u8; 6] = [0, 1, 77, 128, 254, 255];
    let rgb: [[f32; 3]; 6] = [
        [1.0, 1.0, 1.0],
        [0.25, 0.5, 0.75],
        [0.9, 0.1, 0.6],
        [0.0, 1.0, 0.5],
        [0.5, 0.5, 0.5],
        [0.0, 0.0, 0.0],
    ];
    let values: Vec<[f32; 4]> = alphas
        .iter()
        .zip(rgb)
        .map(|(&k, [r, g, b])| [r, g, b, f32::from(k) / 255.0])
        .collect();
    for class in [RENDER, SAMPLED_RENDER] {
        let places = clear_places(run, class, rule, &values)?;
        for (place, got) in places.into_iter().enumerate() {
            expect(
                &format!("A8 clears {} {}", class.name, PLACES[place]),
                &got,
                &alphas,
            )?;
            t.put(format!("clear {} {}", class.name, PLACES[place]), got);
        }
    }
    Ok(format!(
        "clears (r, g, b, a) with a = {alphas:?} store a: outside a pass, inside one and as a load, on render and sampled+render targets"
    ))
}

// -- sampled reads -------------------------------------------------------------

/// One dispatch of a texture-reading `pipeline` over an existing 4x4
/// `texture` (it is not uploaded to): move it from `before` to
/// `ShaderResource`, run one group with the table, the output and, when
/// given, the sample coordinates, and return the `LOAD_OUTPUT_BYTES` stored.
fn dispatch_read(
    run: &Run<'_>,
    pipeline: ComputePipelineId,
    texture: TextureId,
    before: ResourceState,
    table: &[u8],
    coordinates: Option<&[u8]>,
) -> Result<Vec<u8>> {
    let gpu = run.gpu();
    let shader_read = BufferUsage {
        shader_read: true,
        ..BufferUsage::NONE
    };
    let table_buffer = buffer(gpu, table.len() as u64, shader_read, MemoryClass::Upload)?;
    fill(gpu, table_buffer, table)?;
    let coordinate_buffer = match coordinates {
        Some(bytes) => {
            let made = buffer(gpu, bytes.len() as u64, shader_read, MemoryClass::Upload)?;
            fill(gpu, made, bytes)?;
            Some(made)
        }
        None => None,
    };
    let clear = buffer(gpu, LOAD_OUTPUT_BYTES, COPY_SOURCE, MemoryClass::Upload)?;
    fill(gpu, clear, &vec![0xCC; LOAD_OUTPUT_BYTES as usize])?;
    let output = buffer(
        gpu,
        LOAD_OUTPUT_BYTES,
        BufferUsage {
            unordered_access: true,
            copy_source: true,
            copy_dest: true,
            ..BufferUsage::NONE
        },
        MemoryClass::Device,
    )?;
    let readback = buffer(
        gpu,
        LOAD_OUTPUT_BYTES,
        BufferUsage::STAGING,
        MemoryClass::Readback,
    )?;
    run.exec(CommandListKind::Compute, |gpu, list| {
        use ResourceState::{CopyDest, CopySource, ShaderResource, UnorderedAccess};
        gpu.barriers(
            list,
            &[
                Barrier::texture(texture, colour(), before, ShaderResource),
                Barrier::buffer(output, ResourceState::Common, CopyDest),
            ],
        )?;
        gpu.copy_buffer(
            list,
            &BufferCopy::new(BufferRange::new(clear, 0, LOAD_OUTPUT_BYTES), output, 0),
        )?;
        gpu.barriers(list, &[Barrier::buffer(output, CopyDest, UnorderedAccess)])?;
        gpu.bind_compute_pipeline(list, pipeline)?;
        let mut push = Vec::new();
        for buffer in [Some(table_buffer), Some(output), coordinate_buffer]
            .into_iter()
            .flatten()
        {
            let address = gpu.buffer_address(buffer)?;
            push.extend([address as u32, (address >> 32) as u32]);
        }
        gpu.set_root_constants(list, RootConstants::new(0, &push))?;
        gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;
        gpu.barriers(
            list,
            &[
                Barrier::buffer(output, UnorderedAccess, CopySource),
                Barrier::buffer(readback, ResourceState::Common, CopyDest),
            ],
        )?;
        gpu.copy_buffer(
            list,
            &BufferCopy::new(BufferRange::new(output, 0, LOAD_OUTPUT_BYTES), readback, 0),
        )?;
        Ok(())
    })?;
    let got = read(gpu, readback, LOAD_OUTPUT_BYTES)?;
    for made in [readback, output, clear, table_buffer]
        .into_iter()
        .chain(coordinate_buffer)
    {
        gpu.destroy_buffer(made);
    }
    Ok(got)
}

/// Upload 4x4 `texels` into `texture` from `before`, leaving it in
/// `CopyDest`.
fn upload_4x4(
    run: &Run<'_>,
    texture: TextureId,
    before: ResourceState,
    texels: &[u8],
) -> Result<()> {
    let gpu = run.gpu();
    let upload = buffer(gpu, 4 * u64::from(PITCH), COPY_SOURCE, MemoryClass::Upload)?;
    fill(gpu, upload, &rows_of(texels, 4, 0xAB))?;
    run.exec(CommandListKind::Graphics, |gpu, list| {
        gpu.barriers(
            list,
            &[Barrier::texture(
                texture,
                colour(),
                before,
                ResourceState::CopyDest,
            )],
        )?;
        gpu.copy_buffer_to_texture(list, &copy_of(upload, texture, 4, 4, PITCH, 0))?;
        Ok(())
    })?;
    gpu.destroy_buffer(upload);
    Ok(())
}

fn words(got: &[u8]) -> Vec<f32> {
    got.chunks(4)
        .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
        .collect()
}

/// Lane `tid` of a 48-lane read samples texel `(x, y) = ((tid & 7) - 2,
/// (tid >> 3) - 1)`; the coordinates here are the midpoint between texel `x`
/// and `x + 1` along u and the centre of row `y` along v, normalised.
fn midpoint_coordinates() -> Vec<u8> {
    (0..LOAD_INVOCATIONS as i32)
        .flat_map(|tid| {
            let (x, y) = ((tid & 7) - 2, (tid >> 3) - 1);
            [(x as f32 + 1.0) / 4.0, (y as f32 + 0.5) / 4.0]
        })
        .flat_map(f32::to_le_bytes)
        .collect()
}

/// `image_load` and point `image_sample` of 0..=255, and a bilinear sample at
/// the midpoint of two texels, of a `sampled` texture through its image slot.
fn reads(run: &Run<'_>, rule: &A8Support, t: &mut Transcript) -> Result<String> {
    let gpu = run.gpu();
    let host = run.host;
    let (load_signature, load_pipeline) = compute_pipeline(gpu, &load_module()?, LOAD_PUSH_DWORDS)?;
    let sample_module = texture_module(
        &SAMPLE_PROGRAM,
        SAMPLE_PUSH_DWORDS,
        TextureReflection::image_and_sampler(),
    )?;
    let (sample_signature, sample_pipeline) =
        compute_pipeline(gpu, &sample_module, SAMPLE_PUSH_DWORDS)?;
    let target = |filter| SamplerDesc {
        filter,
        address_u: AddressMode::Clamp,
        address_v: AddressMode::Clamp,
        address_w: AddressMode::Clamp,
        ..SamplerDesc::default()
    };
    let nearest = host.acquire_sampler_slot(&target(Filter::Nearest))?;
    let linear = host.acquire_sampler_slot(&target(Filter::Linear))?;

    let texture = a8_texture(run, SAMPLED, LOAD_SIZE, LOAD_SIZE, rule)?;
    let view = gpu.create_texture_view(&TextureViewDesc::level_zero(texture, Format::A8Unorm))?;
    let slot = host.image_slot(view)?;
    let load_table = image_table(slot)?;
    let sample_table = |sampler: u32| -> Vec<u8> {
        [
            load_table.clone(),
            [sampler, 0, 0, 0]
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect(),
        ]
        .concat()
    };
    let coordinates = sample_coordinates();
    let slack = u32::from(run.software);
    let mut before = ResourceState::Common;
    for chunk in 0..16u32 {
        let bytes: Vec<u8> = (0..16).map(|at| (chunk * 16 + at) as u8).collect();
        let expected: Vec<[u32; 4]> = bytes
            .iter()
            .map(|&k| [0, 0, 0, (f32::from(k) / 255.0).to_bits()])
            .collect();
        upload_4x4(run, texture, before, &bytes)?;
        let loaded = dispatch_read(
            run,
            load_pipeline,
            texture,
            ResourceState::CopyDest,
            &load_table,
            None,
        )?;
        check_reads("A8Unorm image_load", &loaded, &expected, false, slack)?;
        t.put(format!("image_load bytes {chunk}"), loaded);
        let sampled = dispatch_read(
            run,
            sample_pipeline,
            texture,
            ResourceState::ShaderResource,
            &sample_table(nearest),
            Some(&coordinates),
        )?;
        check_reads("A8Unorm image_sample", &sampled, &expected, true, slack)?;
        t.put(format!("image_sample point bytes {chunk}"), sampled);
        before = ResourceState::ShaderResource;
    }

    // A bilinear sample at the midpoint of two texels: ideally their mean,
    // exact between the two paths.
    let texels: Vec<u8> = (0..16u32).map(|at| ((at * 37 + 11) % 256) as u8).collect();
    upload_4x4(run, texture, ResourceState::ShaderResource, &texels)?;
    let got = dispatch_read(
        run,
        sample_pipeline,
        texture,
        ResourceState::CopyDest,
        &sample_table(linear),
        Some(&midpoint_coordinates()),
    )?;
    let values = words(&got);
    let mut inside = 0;
    for tid in 0..LOAD_INVOCATIONS as i32 {
        let (x, y) = ((tid & 7) - 2, (tid >> 3) - 1);
        if (0..3).contains(&x) && (0..4).contains(&y) {
            let at = (y * 4 + x) as usize;
            let ideal = (f32::from(texels[at]) + f32::from(texels[at + 1])) / 2.0 / 255.0;
            let [r, g, b, a] = [0, 1, 2, 3].map(|channel| values[tid as usize * 4 + channel]);
            ensure!(
                (r, g, b) == (0.0, 0.0, 0.0) && (a - ideal).abs() <= 1.0 / 255.0,
                "A8 bilinear lane {tid} texel ({x}, {y}) read ({r}, {g}, {b}, {a}), expected (0, 0, 0, ~{ideal})"
            );
            inside += 1;
        }
    }
    ensure!(inside == 12, "{inside} bilinear lanes inside");
    t.put("image_sample bilinear midpoint".into(), got);

    host.release_sampler_slot(linear);
    host.release_sampler_slot(nearest);
    gpu.destroy_texture_view(view);
    gpu.destroy_texture(texture);
    gpu.destroy_compute_pipeline(sample_pipeline);
    gpu.destroy_root_signature(sample_signature);
    gpu.destroy_compute_pipeline(load_pipeline);
    gpu.destroy_root_signature(load_signature);
    Ok(
        "image_load and point image_sample read (0, 0, 0, k/255) for all 256 k, and a bilinear midpoint sample within 1/255 of the mean (12 lanes)"
            .to_string(),
    )
}

// -- draws ---------------------------------------------------------------------

/// Sixteen `(r, g, b, a = k / 255)` colours: alpha away from ties, red, green
/// and blue varying and never equal to the alpha.
fn draw_colors() -> Vec<([f32; 4], u8)> {
    let alphas: [u8; 16] = [
        0, 1, 2, 77, 100, 120, 128, 150, 180, 200, 230, 250, 253, 254, 255, 33,
    ];
    alphas
        .iter()
        .enumerate()
        .map(|(at, &k)| {
            let at = at as u32;
            let channel = |step: u32| ((at * step + 13) % 251) as f32 / 255.0;
            (
                [channel(31), channel(57), channel(91), f32::from(k) / 255.0],
                k,
            )
        })
        .collect()
}

/// One draw per pixel of a 4x4 `class` target cleared to 200/255: its copy
/// out, and for a sampled class what `image_load` reads through the slot.
fn draws(run: &Run<'_>, rule: &A8Support, t: &mut Transcript) -> Result<String> {
    let gpu = run.gpu();
    let host = run.host;
    let colors = draw_colors();
    let want: Vec<u8> = colors.iter().map(|&(_, k)| k).collect();
    let signature = color_signature(gpu)?;
    let pipeline = color_pipeline(gpu, signature, RenderTargetState::new(Format::A8Unorm), 1)?;
    let (vertices, vertex_bytes) = corner_buffer(gpu)?;
    let (load_signature, load_pipeline) = compute_pipeline(gpu, &load_module()?, LOAD_PUSH_DWORDS)?;
    for class in [RENDER, SAMPLED_RENDER] {
        let target = a8_texture(run, class, 4, 4, rule)?;
        let view =
            gpu.create_texture_view(&TextureViewDesc::level_zero(target, Format::A8Unorm))?;
        let readback = buffer(
            gpu,
            4 * u64::from(PITCH),
            BufferUsage::STAGING,
            MemoryClass::Readback,
        )?;
        fill(gpu, readback, &vec![0xCD; 4 * PITCH as usize])?;
        run.exec(CommandListKind::Graphics, |gpu, list| {
            gpu.barriers(
                list,
                &[Barrier::texture(
                    target,
                    colour(),
                    ResourceState::Common,
                    ResourceState::RenderTarget,
                )],
            )?;
            let attachments = [ColorAttachment::clear(view, [0.0, 0.0, 0.0, 200.0 / 255.0])];
            gpu.begin_render_pass(list, &RenderPassDesc::color(&attachments))?;
            gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, 4.0, 4.0)])?;
            gpu.bind_graphics_pipeline(list, pipeline)?;
            gpu.set_vertex_buffers(
                list,
                0,
                &[VertexBufferView {
                    buffer: vertices,
                    offset: 0,
                    stride: 12,
                    size: vertex_bytes,
                }],
            )?;
            for (at, &(color, _)) in colors.iter().enumerate() {
                let (x, y) = (at % 4, at / 4);
                gpu.set_scissors(list, &[ScissorRect::new(x as i32, y as i32, 1, 1)])?;
                gpu.set_root_constants(list, RootConstants::new(0, &color.map(f32::to_bits)))?;
                gpu.draw(list, DrawArgs::new(3))?;
            }
            gpu.end_render_pass(list)?;
            gpu.barriers(
                list,
                &[
                    Barrier::texture(
                        target,
                        colour(),
                        ResourceState::RenderTarget,
                        ResourceState::CopySource,
                    ),
                    Barrier::buffer(readback, ResourceState::Common, ResourceState::CopyDest),
                ],
            )?;
            gpu.copy_texture_to_buffer(list, &copy_of(readback, target, 4, 4, PITCH, 0))?;
            Ok(())
        })?;
        let bytes = read(gpu, readback, 4 * u64::from(PITCH))?;
        let got: Vec<u8> = (0..4)
            .flat_map(|y| bytes[y * PITCH as usize..][..4].to_vec())
            .collect();
        expect(&format!("A8 draws on a {} target", class.name), &got, &want)?;
        for y in 0..4 {
            ensure!(
                bytes[y * PITCH as usize + 4..(y + 1) * PITCH as usize]
                    .iter()
                    .all(|&byte| byte == 0xCD),
                "A8 draw copy-out wrote past its row"
            );
        }
        t.put(format!("draw {} copy-out", class.name), bytes);
        if class.usage.sampled {
            // The result sampled through the slot, from the render state.
            let slot = host.image_slot(view)?;
            let got = dispatch_read(
                run,
                load_pipeline,
                target,
                ResourceState::CopySource,
                &image_table(slot)?,
                None,
            )?;
            let expected: Vec<[u32; 4]> = want
                .iter()
                .map(|&k| [0, 0, 0, (f32::from(k) / 255.0).to_bits()])
                .collect();
            check_reads(
                "A8Unorm image_load of a draw",
                &got,
                &expected,
                false,
                u32::from(run.software),
            )?;
            t.put(format!("draw {} sampled", class.name), got);
        }
        gpu.destroy_buffer(readback);
        gpu.destroy_texture_view(view);
        gpu.destroy_texture(target);
    }
    gpu.destroy_compute_pipeline(load_pipeline);
    gpu.destroy_root_signature(load_signature);
    gpu.destroy_buffer(vertices);
    gpu.destroy_graphics_pipeline(pipeline);
    gpu.destroy_root_signature(signature);
    Ok(format!(
        "draws (r, g, b, k/255) with varying colour store k = {want:?}, read back by a copy on render and sampled+render targets and sampled through the slot on the latter"
    ))
}

/// #331: one draw per pixel of a 4x1 `RENDER` A8 target cleared to 200/255,
/// each through its own colour write mask, with colour channels that are not
/// the alpha. The alpha bit alone decides what an A8 target keeps: the full
/// mask and the alpha mask store `k`, a mask without alpha and the empty
/// mask keep the clear, on the native `A8_UNORM` attachment and on the
/// `R8_UNORM` fallback (whose byte is the alpha) alike, so the transcripts of
/// the hosts agree byte for byte.
fn masked_draws(run: &Run<'_>, rule: &A8Support, t: &mut Transcript) -> Result<String> {
    use gantry_host_api::pipeline::ColorWriteMask as M;
    let gpu = run.gpu();
    let masks = [
        ("all", M::ALL, true),
        ("alpha", M::ALPHA, true),
        ("rgb", M::RED | M::GREEN | M::BLUE, false),
        ("none", M::NONE, false),
    ];
    let (clear, k) = (200u8, 77u8);
    let want: Vec<u8> = masks
        .iter()
        .map(|&(_, _, writes)| if writes { k } else { clear })
        .collect();
    let width = masks.len() as u32;
    let signature = color_signature(gpu)?;
    let pipelines = masks
        .iter()
        .map(|&(_, mask, _)| {
            let target = RenderTargetState::new(Format::A8Unorm).with_write_mask(mask);
            color_pipeline(gpu, signature, target, 1)
        })
        .collect::<GpuResult<Vec<_>>>()?;
    let (vertices, vertex_bytes) = corner_buffer(gpu)?;
    let target = a8_texture(run, RENDER, width, 1, rule)?;
    let view = gpu.create_texture_view(&TextureViewDesc::level_zero(target, Format::A8Unorm))?;
    let readback = buffer(
        gpu,
        u64::from(PITCH),
        BufferUsage::STAGING,
        MemoryClass::Readback,
    )?;
    fill(gpu, readback, &[0xCD; PITCH as usize])?;
    run.exec(CommandListKind::Graphics, |gpu, list| {
        gpu.barriers(
            list,
            &[Barrier::texture(
                target,
                colour(),
                ResourceState::Common,
                ResourceState::RenderTarget,
            )],
        )?;
        let attachments = [ColorAttachment::clear(
            view,
            [0.0, 0.0, 0.0, f32::from(clear) / 255.0],
        )];
        gpu.begin_render_pass(list, &RenderPassDesc::color(&attachments))?;
        gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, width as f32, 1.0)])?;
        gpu.set_vertex_buffers(
            list,
            0,
            &[VertexBufferView {
                buffer: vertices,
                offset: 0,
                stride: 12,
                size: vertex_bytes,
            }],
        )?;
        let color = [0.25, 0.5, 0.75, f32::from(k) / 255.0];
        for (at, &pipeline) in pipelines.iter().enumerate() {
            gpu.bind_graphics_pipeline(list, pipeline)?;
            gpu.set_scissors(list, &[ScissorRect::new(at as i32, 0, 1, 1)])?;
            gpu.set_root_constants(list, RootConstants::new(0, &color.map(f32::to_bits)))?;
            gpu.draw(list, DrawArgs::new(3))?;
        }
        gpu.end_render_pass(list)?;
        gpu.barriers(
            list,
            &[
                Barrier::texture(
                    target,
                    colour(),
                    ResourceState::RenderTarget,
                    ResourceState::CopySource,
                ),
                Barrier::buffer(readback, ResourceState::Common, ResourceState::CopyDest),
            ],
        )?;
        gpu.copy_texture_to_buffer(list, &copy_of(readback, target, width, 1, PITCH, 0))?;
        Ok(())
    })?;
    let bytes = read(gpu, readback, u64::from(PITCH))?;
    expect("A8 masked draws", &bytes[..want.len()], &want)?;
    ensure!(
        bytes[want.len()..].iter().all(|&byte| byte == 0xCD),
        "A8 masked draw copy-out wrote past its row"
    );
    t.put("masked draws copy-out".to_string(), bytes);
    gpu.destroy_buffer(readback);
    gpu.destroy_texture_view(view);
    gpu.destroy_texture(target);
    gpu.destroy_buffer(vertices);
    for pipeline in pipelines {
        gpu.destroy_graphics_pipeline(pipeline);
    }
    gpu.destroy_root_signature(signature);
    Ok(format!(
        "write masks on a {clear}/255 target store {want:?} for (all, alpha, rgb, none): only the alpha bit acts"
    ))
}

// -- two targets ---------------------------------------------------------------

/// A pass over two A8 targets (one root-constant block of 8 floats: the
/// colour of location 0, then of location 1): the two targets' classes, the
/// bytes each ends with, and the pipeline's variants.
struct Pair {
    first: Vec<u8>,
    second: Vec<u8>,
    variants: Vec<gantry_host::vkhost::GraphicsVariant>,
    module_words: Vec<u32>,
}

/// Six pixels with alpha `k / 255` at both locations and different colour at
/// each, into `(a, b)` cleared to 200/255.
fn pair_draw(
    run: &Run<'_>,
    rule: &A8Support,
    a: Class,
    b: Class,
    alphas: &[u8],
    blend: BlendState,
) -> Result<Pair> {
    let gpu = run.gpu();
    let width = alphas.len() as u32;
    let (first, second) = (
        a8_texture(run, a, width, 1, rule)?,
        a8_texture(run, b, width, 1, rule)?,
    );
    let views = [first, second].map(|target| {
        gpu.create_texture_view(&TextureViewDesc::level_zero(target, Format::A8Unorm))
            .expect("view")
    });
    let parameters = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 8,
    }];
    let signature = gpu.create_root_signature(&RootSignatureDesc::new(&parameters))?;
    let fragment = spirv::fragment_two_colors();
    let targets = [
        RenderTargetState::new(Format::A8Unorm).with_blend(blend),
        RenderTargetState::new(Format::A8Unorm),
    ];
    let pipeline = graphics_pipeline_targets(gpu, signature, 8, &fragment, &targets, 1)?;
    let variants = run.host.graphics_variants(pipeline)?;
    let (vertices, vertex_bytes) = corner_buffer(gpu)?;
    let readbacks = [(); 2].map(|()| {
        let made = buffer(
            gpu,
            u64::from(PITCH),
            BufferUsage::STAGING,
            MemoryClass::Readback,
        )
        .expect("readback");
        fill(gpu, made, &[0xCD; PITCH as usize]).expect("fill");
        made
    });
    let result = run.exec(CommandListKind::Graphics, |gpu, list| {
        gpu.barriers(
            list,
            &[
                Barrier::texture(
                    first,
                    colour(),
                    ResourceState::Common,
                    ResourceState::RenderTarget,
                ),
                Barrier::texture(
                    second,
                    colour(),
                    ResourceState::Common,
                    ResourceState::RenderTarget,
                ),
            ],
        )?;
        let clear = [0.0, 0.0, 0.0, 200.0 / 255.0];
        let attachments = [
            ColorAttachment::clear(views[0], clear),
            ColorAttachment::clear(views[1], clear),
        ];
        gpu.begin_render_pass(list, &RenderPassDesc::color(&attachments))?;
        gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, width as f32, 1.0)])?;
        gpu.bind_graphics_pipeline(list, pipeline)?;
        gpu.set_vertex_buffers(
            list,
            0,
            &[VertexBufferView {
                buffer: vertices,
                offset: 0,
                stride: 12,
                size: vertex_bytes,
            }],
        )?;
        for (at, &k) in alphas.iter().enumerate() {
            let alpha = f32::from(k) / 255.0;
            // Different colour at each location, and neither is the alpha.
            let channel = |step: u32, shift: u32| ((at as u32 * step + shift) % 251) as f32 / 255.0;
            let colors = [
                channel(31, 13),
                channel(57, 29),
                channel(91, 41),
                alpha,
                channel(67, 101),
                channel(17, 7),
                channel(43, 59),
                alpha,
            ];
            gpu.set_scissors(list, &[ScissorRect::new(at as i32, 0, 1, 1)])?;
            gpu.set_root_constants(list, RootConstants::new(0, &colors.map(f32::to_bits)))?;
            gpu.draw(list, DrawArgs::new(3))?;
        }
        gpu.end_render_pass(list)?;
        for (target, readback) in [first, second].into_iter().zip(readbacks) {
            gpu.barriers(
                list,
                &[
                    Barrier::texture(
                        target,
                        colour(),
                        ResourceState::RenderTarget,
                        ResourceState::CopySource,
                    ),
                    Barrier::buffer(readback, ResourceState::Common, ResourceState::CopyDest),
                ],
            )?;
            gpu.copy_texture_to_buffer(list, &copy_of(readback, target, width, 1, PITCH, 0))?;
        }
        Ok(())
    });
    let outcome = result
        .map(|()| readbacks.map(|readback| read(gpu, readback, u64::from(PITCH)).expect("read")));
    for readback in readbacks {
        gpu.destroy_buffer(readback);
    }
    gpu.destroy_buffer(vertices);
    gpu.destroy_graphics_pipeline(pipeline);
    gpu.destroy_root_signature(signature);
    for view in views {
        gpu.destroy_texture_view(view);
    }
    gpu.destroy_texture(second);
    gpu.destroy_texture(first);
    let [first, second] = outcome?;
    let row = alphas.len();
    ensure!(
        first[row..]
            .iter()
            .chain(&second[row..])
            .all(|&byte| byte == 0xCD),
        "a two-target copy-out wrote past its row"
    );
    Ok(Pair {
        first: first[..row].to_vec(),
        second: second[..row].to_vec(),
        variants,
        module_words: fragment,
    })
}

/// One two-target draw through each path combination: the stored alpha at
/// each location is `k` whatever its path, and the two locations differ in
/// colour only.
fn pairs(run: &Run<'_>, rule: &A8Support, t: &mut Transcript) -> Result<String> {
    let alphas: [u8; 6] = [0, 1, 77, 128, 254, 255];
    let mut combos = Vec::new();
    for (name, a, b) in [
        ("render+render", RENDER, RENDER),
        ("sampled+render", SAMPLED_RENDER, RENDER),
        ("render+sampled", RENDER, SAMPLED_RENDER),
        ("sampled+sampled", SAMPLED_RENDER, SAMPLED_RENDER),
    ] {
        let pair = pair_draw(run, rule, a, b, &alphas, BlendState::replace())?;
        expect(&format!("pair {name} location 0"), &pair.first, &alphas)?;
        expect(&format!("pair {name} location 1"), &pair.second, &alphas)?;
        t.put(format!("pair {name} location 0"), pair.first);
        t.put(format!("pair {name} location 1"), pair.second);
        combos.push(format!(
            "{name} ({} + {})",
            path_name(expected_path(a.usage, 1, rule)),
            path_name(expected_path(b.usage, 1, rule))
        ));
    }
    Ok(format!(
        "two-target draws store alpha at both locations through {}",
        combos.join(", ")
    ))
}

/// The `(location, variable id, storage class)` of every output the words of
/// `module` declare, by decoration: a minimal reader of what the export
/// wrapper changes.
fn module_outputs(words: &[u32]) -> Vec<(u32, u32, u32)> {
    let mut locations = Vec::new();
    let mut storage = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        let operands = &words[at + 1..at + count];
        match words[at] & 0xFFFF {
            // OpDecorate %target Location n
            71 if operands[1] == 30 => locations.push((operands[0], operands[2])),
            // OpVariable %type %id storage
            59 => storage.push((operands[1], operands[2])),
            _ => {}
        }
        at += count;
    }
    locations
        .into_iter()
        .filter_map(|(variable, location)| {
            let (_, class) = storage.iter().find(|(id, _)| *id == variable)?;
            Some((location, variable, *class))
        })
        .collect()
}

/// Whether `module` still declares an `Output` variable with `variable`'s id
/// at `location`.
fn keeps_output(module: &[u32], location: u32, variable: u32) -> bool {
    module_outputs(module)
        .iter()
        .any(|&(at, id, class)| at == location && id == variable && class == 3)
}

/// The simultaneous mixed-attachment draw (mixed host only): one pass attaches
/// a render-only A8 texture (native) at location 0 and a sampled render
/// target (fallback) at location 1; the shader writes `(r0, g0, b0, a)` and
/// `(r1, g1, b1, a)`. Location 0's bytes must be the native reference's,
/// location 1's R byte the same alpha, and the variant's module must leave
/// location 0 the shader's own variable and replace location 1's.
fn simultaneous(run: &Run<'_>, rule: &A8Support) -> Result<String> {
    let alphas: [u8; 6] = [0, 1, 77, 128, 254, 255];
    let pair = pair_draw(
        run,
        rule,
        RENDER,
        SAMPLED_RENDER,
        &alphas,
        BlendState::replace(),
    )?;
    expect("simultaneous location 0 (native)", &pair.first, &alphas)?;
    expect(
        "simultaneous location 1 (fallback R)",
        &pair.second,
        &alphas,
    )?;
    // Four variants on a mixed host, in the order the rule builds them.
    ensure!(
        pair.variants.len() == 4,
        "the two-target pipeline has {} variants, expected 4",
        pair.variants.len()
    );
    let (native, fallback) = (Some(A8Path::Native), Some(A8Path::Fallback));
    let expected_paths = [
        vec![native, native],
        vec![native, fallback],
        vec![fallback, native],
        vec![fallback, fallback],
    ];
    let original = module_outputs(&pair.module_words);
    let own = |location| {
        original
            .iter()
            .find(|&&(at, _, _)| at == location)
            .map(|&(_, id, _)| id)
            .ok_or_else(|| anyhow!("the shader declares no output at location {location}"))
    };
    let (zero, one) = (own(0)?, own(1)?);
    for (variant, paths) in pair.variants.iter().zip(&expected_paths) {
        ensure!(
            &variant.paths == paths,
            "variant paths {:?}, expected {paths:?}",
            variant.paths
        );
        match &variant.fragment {
            None => ensure!(
                paths == &[native, native],
                "{paths:?} should have rewritten a fallback location"
            ),
            Some(words) => {
                ensure!(
                    paths != &[native, native],
                    "the all-native variant must use the shader's own module"
                );
                for (location, (path, variable)) in paths.iter().zip([zero, one]).enumerate() {
                    let kept = keeps_output(words, location as u32, variable);
                    ensure!(
                        kept == (*path == native),
                        "variant {paths:?} location {location}: the shader's own variable {} (should be {})",
                        if kept { "stays" } else { "is gone" },
                        if *path == native { "kept" } else { "replaced" }
                    );
                }
            }
        }
    }
    // The native-fallback variant, the one this draw used: location 0 is the
    // shader's own variable, and only location 1 was rewritten.
    let used = pair.variants[1]
        .fragment
        .as_ref()
        .ok_or_else(|| anyhow!("no rewritten module"))?;
    ensure!(
        keeps_output(used, 0, zero) && !keeps_output(used, 1, one),
        "the native-fallback variant's module rewrote the wrong location"
    );
    Ok(
        "a render-only (native) target at location 0 and a sampled render target (fallback) at location 1 store the same alpha; the variant module keeps location 0's own output variable and replaces only location 1's"
            .to_string(),
    )
}

// -- refusals ------------------------------------------------------------------

/// The refusal `create_texture` must answer for `desc` under `rule`, which
/// gives it no path: the first usage neither path carries, else
/// `a8 multisampling`.
fn expected_refusal(desc: &TextureDesc, rule: &A8Support) -> String {
    let carried = if rule.fallback {
        TextureUsage {
            sampled: rule.native.sampled || A8Support::FALLBACK_USAGE.sampled,
            render_target: rule.native.render_target || A8Support::FALLBACK_USAGE.render_target,
            depth_stencil: rule.native.depth_stencil,
            unordered_access: rule.native.unordered_access,
            copy_source: rule.native.copy_source || A8Support::FALLBACK_USAGE.copy_source,
            copy_dest: rule.native.copy_dest || A8Support::FALLBACK_USAGE.copy_dest,
        }
    } else {
        rule.native
    };
    match first_uncarried(desc.usage, carried) {
        Some(name) => format!("texture format usage: A8Unorm {name}"),
        None => "a8 multisampling".to_string(),
    }
}

/// Every host refusal row of RFC 0011 section 7.5, asserted by name, as far
/// as the host's rule meets it: storage and multisampling at `create_texture`,
/// and blending at `create_graphics_pipeline`.
fn refusals(run: &Run<'_>, rule: &A8Support) -> Result<String> {
    let gpu = run.gpu();
    let mut rows = Vec::new();
    let storage = TextureUsage {
        unordered_access: true,
        ..TextureUsage::NONE
    };
    let storage_sampled = TextureUsage {
        unordered_access: true,
        ..TextureUsage::SAMPLED
    };
    let probes: [(&str, TextureDesc); 4] = [
        (
            "storage",
            TextureDesc::texture_2d(8, 8, Format::A8Unorm, storage),
        ),
        (
            "sampled storage",
            TextureDesc::texture_2d(8, 8, Format::A8Unorm, storage_sampled),
        ),
        (
            "multisampled render target",
            TextureDesc {
                sample_count: 4,
                ..TextureDesc::texture_2d(8, 8, Format::A8Unorm, TextureUsage::RENDER_TARGET)
            },
        ),
        (
            "multisampled sampled render target",
            TextureDesc {
                sample_count: 4,
                ..TextureDesc::texture_2d(8, 8, Format::A8Unorm, SAMPLED_RENDER.usage)
            },
        ),
    ];
    for (what, desc) in probes {
        match expected_path(desc.usage, desc.sample_count, rule) {
            None => {
                let name = expected_refusal(&desc, rule);
                let got = gpu.create_texture(&desc);
                match got {
                    Err(GpuError::Unsupported(found)) if found == name => {
                        rows.push(format!("{what}: \"{name}\""));
                    }
                    other => {
                        return Err(anyhow!("{what}: expected {name:?}, got {other:?}"));
                    }
                }
            }
            // The rule carries it: the device decides, which is the F2a
            // evidence's. Nothing to refuse here.
            Some(_) => {}
        }
    }

    // Blending: with a native render target it is built (native only); with
    // only the fallback no combination exists and the pipeline is refused.
    let signature = color_signature(gpu)?;
    let blended = RenderTargetState::new(Format::A8Unorm).with_blend(BlendState::alpha());
    let created = color_pipeline(gpu, signature, blended, 1);
    if rule.native.render_target {
        let pipeline = created.map_err(|error| anyhow!("a blended native A8 target: {error:?}"))?;
        let variants = run.host.graphics_variants(pipeline)?;
        ensure!(
            variants.len() == 1 && variants[0].paths == [Some(A8Path::Native)],
            "a blended A8 target has a fallback variant: {variants:?}"
        );
        gpu.destroy_graphics_pipeline(pipeline);
        rows.push("a blended target is built native only".to_string());
    } else {
        refused(
            "a blended A8 target with no native render target",
            created,
            GpuError::Unsupported("a8 blending"),
        )?;
        rows.push("blended target at create_graphics_pipeline: \"a8 blending\"".to_string());
    }
    gpu.destroy_root_signature(signature);
    Ok(if rows.is_empty() {
        "no host refusal row applies to this rule".to_string()
    } else {
        rows.join("; ")
    })
}

/// The refusal at a draw (mixed host only): a pipeline that blends its A8
/// target has only the native variant, so a pass that attaches a fallback
/// view there is `a8 blending`, and a native view draws.
fn blended_draw(run: &Run<'_>, rule: &A8Support) -> Result<String> {
    let gpu = run.gpu();
    let signature = color_signature(gpu)?;
    let blended = RenderTargetState::new(Format::A8Unorm).with_blend(BlendState::alpha());
    let pipeline = color_pipeline(gpu, signature, blended, 1)?;
    let (vertices, vertex_bytes) = corner_buffer(gpu)?;
    let mut answers = Vec::new();
    for class in [RENDER, SAMPLED_RENDER] {
        let target = a8_texture(run, class, 4, 4, rule)?;
        let view =
            gpu.create_texture_view(&TextureViewDesc::level_zero(target, Format::A8Unorm))?;
        let list = gpu.create_command_list(CommandListKind::Graphics)?;
        gpu.begin_command_list(list)?;
        gpu.barriers(
            list,
            &[Barrier::texture(
                target,
                colour(),
                ResourceState::Common,
                ResourceState::RenderTarget,
            )],
        )?;
        let attachments = [ColorAttachment::clear(view, [0.0; 4])];
        gpu.begin_render_pass(list, &RenderPassDesc::color(&attachments))?;
        gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, 4.0, 4.0)])?;
        gpu.set_scissors(list, &[ScissorRect::new(0, 0, 4, 4)])?;
        gpu.bind_graphics_pipeline(list, pipeline)?;
        gpu.set_vertex_buffers(
            list,
            0,
            &[VertexBufferView {
                buffer: vertices,
                offset: 0,
                stride: 12,
                size: vertex_bytes,
            }],
        )?;
        gpu.set_root_constants(list, RootConstants::new(0, &[0.0f32; 4].map(f32::to_bits)))?;
        let drawn = gpu.draw(list, DrawArgs::new(3));
        let path = expected_path(class.usage, 1, rule);
        match (path, &drawn) {
            (Some(A8Path::Fallback), Err(error))
                if *error == GpuError::Unsupported("a8 blending") =>
            {
                answers.push(format!("{}: \"a8 blending\"", class.name));
            }
            (Some(A8Path::Native), Ok(())) => {
                answers.push(format!("{}: drawn native", class.name));
            }
            (path, other) => {
                return Err(anyhow!(
                    "a blended pipeline over a {} view ({}) answered {other:?}",
                    class.name,
                    path_name(path)
                ));
            }
        }
        // The pass is recorded no further; drop the recording.
        gpu.reset_command_list(list)?;
        gpu.destroy_command_list(list);
        gpu.destroy_texture_view(view);
        gpu.destroy_texture(target);
    }
    gpu.destroy_buffer(vertices);
    gpu.destroy_graphics_pipeline(pipeline);
    gpu.destroy_root_signature(signature);
    Ok(format!(
        "a blended pipeline draws into a native view and is refused at a fallback view ({})",
        answers.join(", ")
    ))
}

// -- the script ----------------------------------------------------------------

/// What one host's script run produced.
pub struct Observed {
    pub transcript: Transcript,
    /// One line per shape group, for the result line.
    pub notes: Vec<String>,
}

/// The oracle script on one host with `rule`: every comparable shape (checked
/// against its documented expected values as it runs), then the refusals the
/// rule meets, and on a mixed host the draw-time and simultaneous
/// mixed-attachment shapes. The caller compares transcripts.
pub fn script(run: &Run<'_>, rule: &A8Support) -> Result<Observed> {
    let mut t = Transcript::default();
    let mut notes = Vec::new();
    notes.push(copies(run, rule, &mut t)?);
    notes.push(clears(run, rule, &mut t)?);
    notes.push(reads(run, rule, &mut t)?);
    notes.push(draws(run, rule, &mut t)?);
    notes.push(masked_draws(run, rule, &mut t)?);
    notes.push(pairs(run, rule, &mut t)?);
    notes.push(refusals(run, rule)?);
    // Mixed: native render-target-only textures and fallback sampled ones on
    // one host.
    let mixed = expected_path(RENDER.usage, 1, rule) == Some(A8Path::Native)
        && expected_path(SAMPLED_RENDER.usage, 1, rule) == Some(A8Path::Fallback);
    if mixed {
        notes.push(simultaneous(run, rule)?);
        notes.push(blended_draw(run, rule)?);
    }
    Ok(Observed {
        transcript: t,
        notes,
    })
}
