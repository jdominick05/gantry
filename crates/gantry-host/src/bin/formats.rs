//! F1, F2a, F2b and #204 (RFC 0011, #193, #197, #198, #204): the neutral
//! formats `R32G32Float`, `R16G16Unorm`, `R16Uint`, `R8Uint`, the native
//! `A8Unorm` path and its `R8_UNORM` fallback, and the copy and clear rules
//! that came with them, through `VkHost`.
//!
//! Every readback is synthetic (hand-written patterns and seeded xorshift32
//! data) and exact. The run proves, on the device it opens:
//!
//! - **Round trips.** For each format, buffer -> texture -> buffer over an odd
//!   13x7 extent with a 256-byte row pitch is byte-exact, padding included;
//!   `R32G32Float` carries NaN, infinity, negative-zero and denormal bit
//!   patterns, because a copy moves bits.
//! - **Sampled reads** through RFC 0005's set (`image_load`, the `texload`
//!   program on a `VkHost::image_slot`): `R32G32Float` reads `(r, g, 0, 1)`
//!   bit for bit and `R16G16Unorm` reads `(r, g, 0, 1)` as the `f32` nearest
//!   `c / 65535`; an out-of-bounds coordinate reads zero.
//! - **Draws.** `R32G32Float` writes `(1.5, -2.25)` exactly; `R16G16Unorm`
//!   writes 0.0, 1.0, 2.0 (stored as 65535), -1.0 (stored as 0) and values
//!   away from a rounding tie; `R8Uint` writes 0, 7 and 255 and `R16Uint`
//!   writes 0, 256 and 65535 through a `uvec4` output, and the run records
//!   the device's answer for 300 / 70000.
//! - **Clears.** `R8Uint` cleared with 0.0, 7.0, 255.0, 256.0, 3.7, -2.0, NaN
//!   and +inf reads 0, 7, 255, 255, 3, 0, 0 and 255 outside a pass, inside
//!   one (`vkCmdClearAttachments`) and as a pass's clear load; `R16Uint`
//!   cleared with 0.0, 0.9, 42.7, 65535.0, 70000.0, -1.0, NaN, +inf and -inf
//!   reads 0, 0, 42, 65535, 65535, 0, 0, 65535 and 0 across all three places;
//!   `R32Uint` clamps at `u32::MAX`; the float formats read their clear values.
//! - **Copy groups.** `R8Unorm` <-> `R8Uint`, `R16Float` <-> `R16Uint` and
//!   `R16G16Float` <-> `R16G16Unorm` texture copies are byte-exact both ways;
//!   `R32G32Float` <-> `R16G16Float` and cross-group copies are refused
//!   (`"copy formats are incompatible"`), and a view of the other group
//!   member is refused too.
//! - **Block copy groups.** Size-compatible compressed <-> uncompressed
//!   `copy_texture` round trips (128-bit `R32G32B32A32Uint` <-> `Bc3Unorm` /
//!   `Bc3UnormSrgb` with hardware BC3 `image_load` decoding, 64-bit
//!   `R32G32Uint` <-> `Bc1Unorm` with subrect copy, and `R16G16B16A16Uint` <->
//!   `Bc4Unorm`), partial-block tail mips (`1x1` <-> `2x2` / `1x1`) and `6x6`
//!   edge blocks via the staging fallback, and named refusals.
//! - **Exact or refused usages.** Every mapped format, asked for with every
//!   usage on its own, is created or refused as
//!   `"texture format usage: <Format> <usage>"` exactly when the device's own
//!   format features lack that usage (the demo reads the features itself).
//! - **Refusals by name:** an `R8Uint`/`R16Uint` blend, an `R8Uint`/`R16Uint`
//!   image slot, a float output at an `R8Uint`/`R16Uint` target, an integer
//!   output at a float target, a one-component output at an `R32G32Float`
//!   target.
//! - **Native A8 (F2a).** The rule `VkHost` reports is recomputed here from
//!   `maintenance5` and the device's own `A8_UNORM` features, and every A8
//!   usage is created or refused by name exactly as that rule says. Where
//!   the rule carries sampling, rendering and copies: bytes 0..=255 round
//!   trip buffer -> A8 -> buffer and A8 -> A8 (16x16, 256-byte pitch,
//!   padding included); `image_load` and point `image_sample` read
//!   `(0, 0, 0, k / 255)` for every k; a draw's alpha is stored and its
//!   colour is not; clears with unrelated colour store the alpha byte
//!   outside a pass, inside one and as a load; blending is exact in 8 bits;
//!   a multisampled target is created, cleared and drawn where the device
//!   allows; and an `A8Unorm` view of an `R8Unorm` texture, an A8 <-> R8
//!   copy and a two-component output at an A8 target are refused by name.
//!
//! - **The fallback and the dual-path oracle (F2b, #198).** `--a8` picks the
//!   hosts: `both` (the default) creates an `Auto` host, whose rule must make
//!   every scripted texture native, runs F2a's evidence on it, then a
//!   `Fallback` host (native `NONE`, `R8_UNORM` + swizzle), runs the same
//!   script on each and compares every readback byte for byte; `native` and
//!   `fallback` run one host; `mixed` runs a `NativeOnly(render target,
//!   copies)` host so sampled textures fall back while render-target-only
//!   ones stay native, and compares it with the native bytes, including the
//!   cross-path copy and the simultaneous mixed-attachment draw. The script
//!   (`formats/oracle.rs`) is every comparable shape of RFC 0011 section
//!   10.3 and each shape is also checked against its documented value. A
//!   device with no native A8 prints `SKIPPED: a8 cross-check: device has no
//!   native A8` and runs the fallback against the documented values alone.
//!
//! The hand-encoded `image_load` program is `texload`'s (`spirv/tests.rs`
//! holds the same words) and the `image_sample` program is `texsample`'s
//! first sample alone (the same words, minus the other four samplers);
//! change them together.
//!
//! `cargo run --release --bin formats -- --vkhost [--a8 native|fallback|both|mixed] [--device N] [--validation]`

use std::cell::Cell;

use anyhow::{anyhow, ensure, Result};
use ash::vk;
use gantry_host::context::{validation_errors, Context};
use gantry_host::texture::{self, TranslatedImageDescriptor, FORMAT_RGBA8_UNORM};
use gantry_host::vkhost::{A8Hook, VkHost};
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferRange, BufferTextureCopy, ColorAttachment, CommandListKind,
    DescriptorTable, DispatchArgs, DrawArgs, Extent3, Offset3, RenderPassDesc, RootConstants,
    ScissorRect, SubmitDesc, TextureCopy, TextureSubresource, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    AddressMode, Descriptor, DescriptorHeapDesc, DescriptorKind, DescriptorRange, Filter,
    SamplerDesc,
};
use gantry_host_api::device::{A8Path, A8Support};
use gantry_host_api::pipeline::{
    BlendFactor, BlendOp, BlendState, ComputePipelineDesc, DepthState, GraphicsPipelineDesc,
    PrimitiveTopology, RasterState, RenderTargetState, RootParameter, RootSignatureDesc,
    ShaderCode, ShaderDesc, ShaderStage, TableRange, VertexElement, VertexFormat,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, MemoryHeapDesc, ResourceState, SubresourceRange,
    TextureAspect, TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, FenceId, GpuError, GpuResult, HostGpu,
    RootSignatureId, TextureId,
};
use gfx10_spv::io::{Input, Io};
use gfx10_spv::spirv::{
    emit_compute, emit_compute_root, RootBlock, RootShape, SgprBinding, SpirvModule,
    TextureReflection,
};

// The dual-path oracle (F2b, RFC 0011 section 10.3). Cargo's bin discovery
// would take `src/bin/oracle.rs` for a binary of its own, so the file lives
// under this one's name.
#[path = "formats/oracle.rs"]
mod oracle;

/// Long enough to never race, short enough that a lost signal fails.
const DEADLINE_NS: u64 = 10_000_000_000;

/// The odd extent and the pitch the round trips use.
const WIDTH: u32 = 13;
const HEIGHT: u32 = 7;
const PITCH: u32 = 256;

/// `texload`'s program: 48 invocations, `x = (tid & 7) - 2` and
/// `y = (tid >> 3) - 1`, each loading one texel of the T# at the table
/// address in the push block and storing its four floats.
const LOAD_PROGRAM: [u32; 21] = [
    0x3608_0087,
    0x2C0A_0083,
    0x7E02_02FF,
    0xFFFF_FFFF,
    0x4A08_0304,
    0x4A08_0304,
    0x4A0A_0305,
    0xF40C_0200,
    0xFA00_0000,
    0xF000_0F08,
    0x0002_0604,
    0x3414_0084,
    0xDC70_8000,
    0x0002_060A,
    0xDC70_8004,
    0x0002_070A,
    0xDC70_8008,
    0x0002_080A,
    0xDC70_800C,
    0x0002_090A,
    0xBF81_0000,
];
const LOAD_INVOCATIONS: u32 = 48;
const LOAD_SIZE: u32 = 4;
const LOAD_OUTPUT_BYTES: u64 = LOAD_INVOCATIONS as u64 * 16;
const LOAD_PUSH_DWORDS: u32 = 4;

/// `texsample`'s program cut to its first sample: the same 48 invocations
/// (`x = (tid & 7) - 2`, `y = (tid >> 3) - 1` as normalized coordinates from
/// the third push address), one T# and one S# loaded from the table at the
/// first, one plain `image_sample`, and its four floats stored at 16 bytes
/// per invocation.
///
/// ```text
/// v_lshlrev_b32   v4, 3, v0                       ; coordinate offset = tid * 8
/// v_lshlrev_b32   v5, 4, v0                       ; output offset = tid * 16
/// s_load_dwordx8  s[8:15], s[0:1], null           ; the translated T#
/// s_load_dwordx4  s[16:19], s[0:1], 32            ; the translated S#
/// global_load_dword v6, v4, s[4:5]                ; u
/// global_load_dword v7, v4, s[4:5] offset:4       ; v
/// image_sample    v[8:11], v[6:7], s[8:15], s[16:19] dmask:0xf dim:2D
/// global_store_dword v5, v8..v11, s[2:3]
/// s_endpgm
/// ```
const SAMPLE_PROGRAM: [u32; 21] = [
    0x3408_0083,
    0x340A_0084,
    0xF40C_0200,
    0xFA00_0000,
    0xF408_0400,
    0xFA00_0020,
    0xDC30_8000,
    0x0604_0004,
    0xDC30_8004,
    0x0704_0004,
    0xF080_0F08,
    0x0082_0806,
    0xDC70_8000,
    0x0002_0805,
    0xDC70_8004,
    0x0002_0905,
    0xDC70_8008,
    0x0002_0A05,
    0xDC70_800C,
    0x0002_0B05,
    0xBF81_0000,
];
const SAMPLE_PUSH_DWORDS: u32 = 6;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let validation = args.iter().any(|arg| arg == "--validation");
    let device = args
        .windows(2)
        .find(|window| window[0] == "--device")
        .and_then(|window| window[1].parse::<usize>().ok());
    ensure!(
        args.iter().any(|arg| arg == "--vkhost"),
        "formats runs through VkHost: pass --vkhost"
    );
    let mode = a8_mode(&args)?;
    let (name, line) = match mode {
        A8Mode::Native => native_run(validation, device)?,
        A8Mode::Fallback => fallback_run(validation, device)?,
        A8Mode::Both => both_run(validation, device)?,
        A8Mode::Mixed => mixed_run(validation, device)?,
    };
    println!("device: {name} | {line}");
    Ok(())
}

// -- the A8 modes (RFC 0011 section 10.3) ---------------------------------------

/// `--a8`: which hosts the run creates on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum A8Mode {
    /// An `Auto` host alone: native A8, and fails where the device has none.
    Native,
    /// A `Fallback` host alone, against the documented expected values.
    Fallback,
    /// The default: an `Auto` host and a `Fallback` host, every readback of
    /// the script compared.
    Both,
    /// A `NativeOnly(render target, copies)` host, so sampled textures fall
    /// back and render-target-only ones stay native, compared with the
    /// native bytes.
    Mixed,
}

fn a8_mode(args: &[String]) -> Result<A8Mode> {
    match args.windows(2).find(|window| window[0] == "--a8") {
        None => Ok(A8Mode::Both),
        Some(window) => match window[1].as_str() {
            "native" => Ok(A8Mode::Native),
            "fallback" => Ok(A8Mode::Fallback),
            "both" => Ok(A8Mode::Both),
            "mixed" => Ok(A8Mode::Mixed),
            other => Err(anyhow!(
                "--a8 takes native, fallback, both or mixed, not {other:?}"
            )),
        },
    }
}

/// One host on the device with a hook, and what the run reads of its device.
struct Opened {
    host: VkHost,
    physical: Physical,
    name: String,
}

/// A fresh context, device and `VkHost` limited by `hook`.
fn open(validation: bool, device: Option<usize>, hook: A8Hook) -> Result<Opened> {
    let context = Context::new(validation, device, None)?;
    // RFC 0005 section 6: no fallback when a feature is missing.
    texture::check_features(&context)?;
    let name = context.name.clone();
    let physical = Physical::of(&context);
    let host = VkHost::with_a8_hook(context, hook)?;
    Ok(Opened {
        host,
        physical,
        name,
    })
}

impl Opened {
    fn rule(&self) -> A8Support {
        let gpu: &dyn HostGpu = &self.host;
        gpu.features().a8
    }

    /// Run the oracle script on this host.
    fn observe(&self) -> Result<oracle::Observed> {
        let rule = self.rule();
        let run = Run::new(&self.host, self.physical.software)?;
        let observed = oracle::script(&run, &rule)?;
        HostGpu::destroy_fence(&self.host, run.fence);
        Ok(observed)
    }

    /// Drop the host, which destroys the device, so anything the validation
    /// layer reports there is counted, and require none.
    fn finish(self, what: &str) -> Result<String> {
        let Opened { host, name, .. } = self;
        drop(host);
        let errors = validation_errors();
        ensure!(errors == 0, "{what}: {errors} Vulkan validation error(s)");
        Ok(name)
    }
}

/// The usages `--a8 mixed` keeps native: render target and both copies.
const MIXED_NATIVE: TextureUsage = TextureUsage {
    sampled: false,
    render_target: true,
    depth_stencil: false,
    unordered_access: false,
    copy_source: true,
    copy_dest: true,
};

/// `--a8 native`: an `Auto` host alone, F2a's evidence and the script against
/// the documented expected values. A device with no native A8 fails with the
/// refusal its rule names.
fn native_run(validation: bool, device: Option<usize>) -> Result<(String, String)> {
    let host = open(validation, device, A8Hook::Auto)?;
    let rule = host.rule();
    if rule.fallback {
        let missing = first_uncarried(A8Support::FALLBACK_USAGE, rule.native).unwrap_or("usage");
        return Err(anyhow!(
            "--a8 native: the device has no native A8 for every usage the script needs: native A8 refuses it as \"texture format usage: A8Unorm {missing}\" (rule {rule:?}); run --a8 fallback or --a8 both"
        ));
    }
    let evidence = check(&host.host, &host.physical)?;
    let observed = host.observe()?;
    let name = host.finish("native host")?;
    Ok((
        name,
        format!(
            "a8 native: {evidence} | oracle script, native, {} readbacks equal their documented values: {}",
            observed.transcript.len(),
            observed.notes.join("; ")
        ),
    ))
}

/// `--a8 fallback`: a `Fallback` host alone, against the documented expected
/// values of RFC 0011 section 10.2 and every host refusal by name.
fn fallback_run(validation: bool, device: Option<usize>) -> Result<(String, String)> {
    let host = open(validation, device, A8Hook::Fallback)?;
    let rule = host.rule();
    ensure!(
        rule == A8Support {
            native: TextureUsage::NONE,
            fallback: true
        },
        "the Fallback hook reports {rule:?}, expected native NONE and fallback true"
    );
    let observed = host.observe()?;
    let name = host.finish("fallback host")?;
    Ok((
        name,
        format!(
            "a8 fallback: A8Support {rule:?} (every scripted texture on A8Path::Fallback, R8_UNORM); {} readbacks equal their documented values: {}",
            observed.transcript.len(),
            observed.notes.join("; ")
        ),
    ))
}

/// `--a8 both` (the default): an `Auto` host whose rule must make every
/// scripted texture native, and a `Fallback` host, running one script and
/// comparing every readback byte for byte. A device without native A8 prints
/// the named skip and runs the fallback against the expected values alone.
fn both_run(validation: bool, device: Option<usize>) -> Result<(String, String)> {
    let native = open(validation, device, A8Hook::Auto)?;
    let rule = native.rule();
    if rule.fallback {
        println!("SKIPPED: a8 cross-check: device has no native A8");
        let evidence = check(&native.host, &native.physical)?;
        native.finish("auto host")?;
        let (name, line) = fallback_run(validation, device)?;
        return Ok((
            name,
            format!("a8 both: cross-check skipped (device has no native A8; rule {rule:?}) | {evidence} | {line}"),
        ));
    }
    let evidence = check(&native.host, &native.physical)?;
    let reference = native.observe()?;
    native.finish("auto host")?;
    let fallback = open(validation, device, A8Hook::Fallback)?;
    let observed = fallback.observe()?;
    let name = fallback.finish("fallback host")?;
    let compared = oracle::compare(
        &reference.transcript,
        &observed.transcript,
        "native",
        "fallback",
    )?;
    Ok((
        name,
        format!(
            "a8 both: {evidence} | dual-path oracle: {compared} readbacks identical, byte for byte, on native A8 (the Auto host, every scripted texture A8Path::Native) and on R8_UNORM + swizzle (the Fallback host, every one A8Path::Fallback); each equals its documented value. Native host: {}. Fallback host: {}",
            reference.notes.join("; "),
            observed.notes.join("; ")
        ),
    ))
}

/// `--a8 mixed`: one host at `NativeOnly(render target, copies)`, compared
/// with the native host's bytes. Sampled textures fall back and
/// render-target-only ones stay native, so the run exercises per-texture
/// paths, every path combination of a two-target pipeline, the cross-path
/// copy and the simultaneous mixed-attachment draw.
fn mixed_run(validation: bool, device: Option<usize>) -> Result<(String, String)> {
    let native = open(validation, device, A8Hook::Auto)?;
    let rule = native.rule();
    if rule.fallback {
        println!("SKIPPED: a8 mixed: device has no native A8");
        let name = native.finish("auto host")?;
        return Ok((
            name,
            format!("a8 mixed: skipped, the device has no native A8 (rule {rule:?})"),
        ));
    }
    let reference = native.observe()?;
    native.finish("auto host")?;
    let mixed = open(validation, device, A8Hook::NativeOnly(MIXED_NATIVE))?;
    let mixed_rule = mixed.rule();
    ensure!(
        mixed_rule
            == A8Support {
                native: MIXED_NATIVE,
                fallback: true
            },
        "the NativeOnly hook reports {mixed_rule:?}"
    );
    let observed = mixed.observe()?;
    let name = mixed.finish("mixed host")?;
    let compared = oracle::compare(
        &reference.transcript,
        &observed.transcript,
        "native",
        "mixed",
    )?;
    Ok((
        name,
        format!(
            "a8 mixed: A8Support {mixed_rule:?}; {compared} readbacks identical to the native host's, byte for byte: {}",
            observed.notes.join("; ")
        ),
    ))
}

// â”€â”€ the device's own answers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

/// Every format `VkHost` maps, with the Vulkan format this demo expects it
/// to map to: an independent copy of the table, so a wrong mapping is a
/// failed run, not a shared mistake.
const MAPPED: [(Format, vk::Format); 64] = [
    (Format::R8Unorm, vk::Format::R8_UNORM),
    (Format::R8Snorm, vk::Format::R8_SNORM),
    (Format::R8Uint, vk::Format::R8_UINT),
    (Format::R8Sint, vk::Format::R8_SINT),
    (Format::A8Unorm, vk::Format::A8_UNORM_KHR),
    (Format::R8G8Unorm, vk::Format::R8G8_UNORM),
    (Format::R8G8Snorm, vk::Format::R8G8_SNORM),
    (Format::R8G8Uint, vk::Format::R8G8_UINT),
    (Format::R8G8Sint, vk::Format::R8G8_SINT),
    (Format::R8G8B8A8Unorm, vk::Format::R8G8B8A8_UNORM),
    (Format::R8G8B8A8UnormSrgb, vk::Format::R8G8B8A8_SRGB),
    (Format::R8G8B8A8Snorm, vk::Format::R8G8B8A8_SNORM),
    (Format::R8G8B8A8Uint, vk::Format::R8G8B8A8_UINT),
    (Format::R8G8B8A8Sint, vk::Format::R8G8B8A8_SINT),
    (Format::B8G8R8A8Unorm, vk::Format::B8G8R8A8_UNORM),
    (Format::B8G8R8A8UnormSrgb, vk::Format::B8G8R8A8_SRGB),
    (Format::R16Unorm, vk::Format::R16_UNORM),
    (Format::R16Snorm, vk::Format::R16_SNORM),
    (Format::R16Float, vk::Format::R16_SFLOAT),
    (Format::R16Uint, vk::Format::R16_UINT),
    (Format::R16Sint, vk::Format::R16_SINT),
    (Format::R16G16Unorm, vk::Format::R16G16_UNORM),
    (Format::R16G16Snorm, vk::Format::R16G16_SNORM),
    (Format::R16G16Float, vk::Format::R16G16_SFLOAT),
    (Format::R16G16Uint, vk::Format::R16G16_UINT),
    (Format::R16G16Sint, vk::Format::R16G16_SINT),
    (Format::R16G16B16A16Unorm, vk::Format::R16G16B16A16_UNORM),
    (Format::R16G16B16A16Snorm, vk::Format::R16G16B16A16_SNORM),
    (Format::R16G16B16A16Float, vk::Format::R16G16B16A16_SFLOAT),
    (Format::R16G16B16A16Uint, vk::Format::R16G16B16A16_UINT),
    (Format::R16G16B16A16Sint, vk::Format::R16G16B16A16_SINT),
    (
        Format::R10G10B10A2Unorm,
        vk::Format::A2B10G10R10_UNORM_PACK32,
    ),
    (Format::R10G10B10A2Uint, vk::Format::A2B10G10R10_UINT_PACK32),
    (Format::R11G11B10Float, vk::Format::B10G11R11_UFLOAT_PACK32),
    (Format::R9G9B9E5Ufloat, vk::Format::E5B9G9R9_UFLOAT_PACK32),
    (Format::B5G6R5Unorm, vk::Format::R5G6B5_UNORM_PACK16),
    (Format::B5G5R5A1Unorm, vk::Format::A1R5G5B5_UNORM_PACK16),
    (Format::R32Float, vk::Format::R32_SFLOAT),
    (Format::R32Uint, vk::Format::R32_UINT),
    (Format::R32Sint, vk::Format::R32_SINT),
    (Format::R32G32Float, vk::Format::R32G32_SFLOAT),
    (Format::R32G32Uint, vk::Format::R32G32_UINT),
    (Format::R32G32Sint, vk::Format::R32G32_SINT),
    (Format::R32G32B32A32Float, vk::Format::R32G32B32A32_SFLOAT),
    (Format::R32G32B32A32Uint, vk::Format::R32G32B32A32_UINT),
    (Format::R32G32B32A32Sint, vk::Format::R32G32B32A32_SINT),
    (Format::Bc1Unorm, vk::Format::BC1_RGBA_UNORM_BLOCK),
    (Format::Bc1UnormSrgb, vk::Format::BC1_RGBA_SRGB_BLOCK),
    (Format::Bc2Unorm, vk::Format::BC2_UNORM_BLOCK),
    (Format::Bc2UnormSrgb, vk::Format::BC2_SRGB_BLOCK),
    (Format::Bc3Unorm, vk::Format::BC3_UNORM_BLOCK),
    (Format::Bc3UnormSrgb, vk::Format::BC3_SRGB_BLOCK),
    (Format::Bc4Unorm, vk::Format::BC4_UNORM_BLOCK),
    (Format::Bc4Snorm, vk::Format::BC4_SNORM_BLOCK),
    (Format::Bc5Unorm, vk::Format::BC5_UNORM_BLOCK),
    (Format::Bc5Snorm, vk::Format::BC5_SNORM_BLOCK),
    (Format::Bc6hUfloat, vk::Format::BC6H_UFLOAT_BLOCK),
    (Format::Bc6hSfloat, vk::Format::BC6H_SFLOAT_BLOCK),
    (Format::Bc7Unorm, vk::Format::BC7_UNORM_BLOCK),
    (Format::Bc7UnormSrgb, vk::Format::BC7_SRGB_BLOCK),
    (Format::D16Unorm, vk::Format::D16_UNORM),
    (Format::D24UnormS8Uint, vk::Format::D24_UNORM_S8_UINT),
    (Format::D32Float, vk::Format::D32_SFLOAT),
    (Format::D32FloatS8Uint, vk::Format::D32_SFLOAT_S8_UINT),
];

/// The optimal-tiling features the device reports for each mapped format.
struct Physical {
    features: Vec<(Format, vk::FormatFeatureFlags)>,
    /// Whether the context enabled `VK_KHR_maintenance5`'s feature.
    maintenance5: bool,
    /// Whether the device is a CPU implementation (lavapipe): its unorm8 ->
    /// float conversion is a multiply by `1/255`, up to one ulp from the
    /// correctly rounded `k / 255` the hardware devices return.
    software: bool,
}

impl Physical {
    fn of(context: &Context) -> Self {
        let maintenance5 = context.features.maintenance5;
        let features = MAPPED
            .iter()
            .map(|&(format, vulkan)| {
                // `A8_UNORM` belongs to the extension: without the feature
                // the device has no such format, and it is not asked about.
                if vulkan == vk::Format::A8_UNORM_KHR && !maintenance5 {
                    return (format, vk::FormatFeatureFlags::empty());
                }
                let properties = unsafe {
                    context
                        .instance
                        .get_physical_device_format_properties(context.pd, vulkan)
                };
                (format, properties.optimal_tiling_features)
            })
            .collect();
        let software = unsafe { context.instance.get_physical_device_properties(context.pd) }
            .device_type
            == vk::PhysicalDeviceType::CPU;
        Self {
            features,
            maintenance5,
            software,
        }
    }

    fn features(&self, format: Format) -> vk::FormatFeatureFlags {
        self.features
            .iter()
            .find(|(candidate, _)| *candidate == format)
            .map_or(vk::FormatFeatureFlags::empty(), |(_, features)| *features)
    }
}

// â”€â”€ plumbing â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

/// One host, one fence, and a list recorded and run to completion per step.
struct Run<'a> {
    host: &'a VkHost,
    fence: FenceId,
    value: Cell<u64>,
    /// `Physical::software`: the one place a read may be one ulp off.
    software: bool,
}

impl<'a> Run<'a> {
    fn new(host: &'a VkHost, software: bool) -> Result<Self> {
        let fence = HostGpu::create_fence(host, 0)?;
        Ok(Self {
            host,
            fence,
            value: Cell::new(0),
            software,
        })
    }

    fn gpu(&self) -> &'a dyn HostGpu {
        self.host
    }

    /// Record `record` on a fresh list of `kind`, submit it and wait.
    fn exec(
        &self,
        kind: CommandListKind,
        record: impl FnOnce(&dyn HostGpu, CommandListId) -> Result<()>,
    ) -> Result<()> {
        let gpu = self.gpu();
        let list = gpu.create_command_list(kind)?;
        gpu.begin_command_list(list)?;
        record(gpu, list)?;
        gpu.end_command_list(list)?;
        let value = self.value.get() + 1;
        gpu.submit(&SubmitDesc::new(&[list]).signalling(self.fence, value))?;
        gpu.wait_fence(self.fence, value, Some(DEADLINE_NS))?;
        self.value.set(value);
        gpu.destroy_command_list(list);
        Ok(())
    }
}

fn buffer(
    gpu: &dyn HostGpu,
    size: u64,
    usage: BufferUsage,
    memory: MemoryClass,
) -> Result<BufferId> {
    Ok(gpu.create_buffer(&BufferDesc::new(size, usage).in_memory(memory))?)
}

fn fill(gpu: &dyn HostGpu, buffer: BufferId, bytes: &[u8]) -> Result<()> {
    let mut window = gpu.map_buffer(buffer, 0, bytes.len() as u64)?;
    window.write(0, bytes)?;
    gpu.unmap_buffer(window);
    Ok(())
}

fn read(gpu: &dyn HostGpu, buffer: BufferId, len: u64) -> Result<Vec<u8>> {
    let mut bytes = vec![0u8; len as usize];
    let mut window = gpu.map_buffer(buffer, 0, len)?;
    window.read(0, &mut bytes)?;
    gpu.unmap_buffer(window);
    Ok(bytes)
}

const COPY_SOURCE: BufferUsage = BufferUsage {
    copy_source: true,
    ..BufferUsage::NONE
};

fn colour() -> SubresourceRange {
    SubresourceRange::single(TextureAspect::Color)
}

/// `result` must be exactly the refusal `expected`.
fn refused<T>(what: &str, result: GpuResult<T>, expected: GpuError) -> Result<()> {
    match result {
        Err(error) if error == expected => Ok(()),
        Err(error) => Err(anyhow!("{what}: expected {expected:?}, got {error:?}")),
        Ok(_) => Err(anyhow!("{what}: expected {expected:?}, got success")),
    }
}

fn xorshift32(state: &mut u32) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    x
}

fn first_difference(got: &[u8], want: &[u8]) -> Option<usize> {
    got.iter()
        .zip(want)
        .position(|(a, b)| a != b)
        .or((got.len() != want.len()).then_some(got.len().min(want.len())))
}

fn copy_of(
    buffer: BufferId,
    texture: TextureId,
    width: u32,
    height: u32,
    pitch: u32,
    offset: u64,
) -> BufferTextureCopy {
    BufferTextureCopy {
        buffer,
        buffer_offset: offset,
        row_pitch: pitch,
        slice_pitch: 0,
        texture: TextureSubresource {
            texture,
            subresource: colour(),
            offset: Offset3::new(0, 0, 0),
        },
        extent: Extent3::texture_2d(width, height),
    }
}

// â”€â”€ the script â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

fn check(host: &VkHost, physical: &Physical) -> Result<String> {
    let run = Run::new(host, physical.software)?;
    let gpu = run.gpu();

    let (rule, rule_line) = a8_rule(host, physical)?;
    let trips = ordinary_formats()
        .into_iter()
        .map(|format| round_trip(&run, format))
        .collect::<Result<Vec<_>>>()?;
    let (reads, loaded) = sampled_reads(&run)?;
    let drawn = draws(&run)?;
    let cleared = clears(&run)?;
    let groups = copy_groups(&run)?;
    let block_copies = block_copy_groups(&run)?;
    let depth_color = depth_color_copies(&run)?;
    let usages = usage_matrix(&run, physical)?;
    let refusals = refusals(&run, &rule)?;
    let native = a8_native(&run, physical, &rule)?;
    let sweep = format_and_bc_sweep(&run)?;
    let rgb9e5_views = rgb9e5_mutable_views(&run)?;

    gpu.destroy_fence(run.fence);
    Ok(format!(
        "formats: {rule_line} | round trips 13x7 pitch 256 byte-exact: {} | image_load {reads} | draws {drawn} | clears {cleared} | copy groups {groups} | block copies {block_copies} | depth-color copies {depth_color} | usages {usages} | refused by name: {refusals} ({loaded} texels read) | native A8: {native} | sweep: {sweep} | rgb9e5 mutable views: {rgb9e5_views}",
        trips.join(", "),
    ))
}

/// The ordinary formats proved by round trips.
fn ordinary_formats() -> [Format; 4] {
    [
        Format::R32G32Float,
        Format::R16G16Unorm,
        Format::R16Uint,
        Format::R8Uint,
    ]
}

/// A usage's six flags with the names `create_texture` refuses them by, in
/// its order: sampled, render target, depth stencil, storage, copy source,
/// copy destination.
fn usage_list(usage: TextureUsage) -> [(bool, &'static str); 6] {
    [
        (usage.sampled, "sampled"),
        (usage.render_target, "render target"),
        (usage.depth_stencil, "depth stencil"),
        (usage.unordered_access, "storage"),
        (usage.copy_source, "copy source"),
        (usage.copy_dest, "copy destination"),
    ]
}

/// The first usage `asked` has that `carried` lacks, by name.
fn first_uncarried(asked: TextureUsage, carried: TextureUsage) -> Option<&'static str> {
    usage_list(asked)
        .into_iter()
        .zip(usage_list(carried))
        .find(|((asked, _), (carried, _))| *asked && !*carried)
        .map(|((_, name), _)| name)
}

/// RFC 0011 section 6.2's table, recomputed from the device's own answers and
/// not from the host's code: with `maintenance5` each usage is set when every
/// feature of its row is present, `sampled` also needing linear filtering,
/// and nothing else is native. (F2b) `fallback` is true exactly when native
/// does not cover `FALLBACK_USAGE`, recomputed here as the four usages.
fn expected_a8(maintenance5: bool, device: vk::FormatFeatureFlags) -> A8Support {
    use vk::FormatFeatureFlags as F;
    let row = |needed: &[F]| maintenance5 && needed.iter().all(|&flag| device.contains(flag));
    let native = TextureUsage {
        sampled: row(&[F::SAMPLED_IMAGE, F::SAMPLED_IMAGE_FILTER_LINEAR]),
        render_target: row(&[F::COLOR_ATTACHMENT]),
        depth_stencil: false,
        unordered_access: row(&[F::STORAGE_IMAGE]),
        copy_source: row(&[F::TRANSFER_SRC]),
        copy_dest: row(&[F::TRANSFER_DST]),
    };
    A8Support {
        native,
        fallback: first_uncarried(A8Support::FALLBACK_USAGE, native).is_some(),
    }
}

/// What `rule` carries on some path: its native usages, and the fallback's
/// when it has one.
fn carried_by(rule: &A8Support) -> TextureUsage {
    let fallback = A8Support::FALLBACK_USAGE;
    let on = |native: bool, fallback: bool| native || (rule.fallback && fallback);
    TextureUsage {
        sampled: on(rule.native.sampled, fallback.sampled),
        render_target: on(rule.native.render_target, fallback.render_target),
        depth_stencil: on(rule.native.depth_stencil, fallback.depth_stencil),
        unordered_access: on(rule.native.unordered_access, fallback.unordered_access),
        copy_source: on(rule.native.copy_source, fallback.copy_source),
        copy_dest: on(rule.native.copy_dest, fallback.copy_dest),
    }
}

/// The rule `VkHost` reports is exactly the one recomputed from the device,
/// and every A8 usage, alone and in the two usual sets, is created on the
/// native path or refused by the first usage's name as the rule says.
/// Returns the rule and the line for the result.
fn a8_rule(host: &VkHost, physical: &Physical) -> Result<(A8Support, String)> {
    let gpu: &dyn HostGpu = host;
    let rule = gpu.features().a8;
    let device = physical.features(Format::A8Unorm);
    let expected = expected_a8(physical.maintenance5, device);
    ensure!(
        rule == expected,
        "VkHost reports the A8 rule {rule:?}; recomputed from maintenance5 {} and {device:?} it is {expected:?}",
        physical.maintenance5
    );
    ensure!(
        !rule.native.depth_stencil,
        "no A8 usage is native for depth: {rule:?}"
    );

    let only = |set: fn(&mut TextureUsage)| {
        let mut usage = TextureUsage::NONE;
        set(&mut usage);
        usage
    };
    let cases: [(&str, TextureUsage); 8] = [
        ("sampled + copies", TextureUsage::SAMPLED),
        ("render target + copies", TextureUsage::RENDER_TARGET),
        ("sampled", only(|usage| usage.sampled = true)),
        ("render target", only(|usage| usage.render_target = true)),
        ("depth stencil", only(|usage| usage.depth_stencil = true)),
        ("storage", only(|usage| usage.unordered_access = true)),
        ("copy source", only(|usage| usage.copy_source = true)),
        ("copy destination", only(|usage| usage.copy_dest = true)),
    ];
    let (mut created, mut on_fallback, mut refusals) = (Vec::new(), Vec::new(), Vec::new());
    for (label, usage) in cases {
        let desc = TextureDesc::texture_2d(8, 8, Format::A8Unorm, usage);
        // The rule's path, recomputed: native when every usage is native,
        // else the fallback when it has one and the usage is within
        // `FALLBACK_USAGE`, else none and the first usage neither carries.
        let expected = if first_uncarried(usage, rule.native).is_none() {
            Some(A8Path::Native)
        } else if rule.fallback && first_uncarried(usage, A8Support::FALLBACK_USAGE).is_none() {
            Some(A8Path::Fallback)
        } else {
            None
        };
        let missing = first_uncarried(usage, carried_by(&rule));
        // `path` decides, before any texture exists.
        ensure!(
            rule.path(&desc) == expected,
            "A8 {label}: path {:?} for the rule {rule:?}, expected {expected:?}",
            rule.path(&desc)
        );
        match (gpu.create_texture(&desc), expected, missing) {
            (Ok(texture), Some(A8Path::Native), _) => {
                created.push(label);
                gpu.destroy_texture(texture);
            }
            (Ok(texture), Some(_), _) => {
                on_fallback.push(label);
                gpu.destroy_texture(texture);
            }
            (Err(GpuError::Unsupported(what)), None, Some(name))
                if what == format!("texture format usage: A8Unorm {name}") =>
            {
                refusals.push(format!("{label} ({name})"));
            }
            (other, expected, missing) => {
                let wanted = match (expected, missing) {
                    (Some(path), _) => format!("a {path:?} texture"),
                    (None, Some(name)) => format!("\"texture format usage: A8Unorm {name}\""),
                    (None, None) => "a refusal".to_string(),
                };
                return Err(anyhow!(
                    "A8 {label} with the rule {rule:?}: create_texture answered {other:?}, expected {wanted}"
                ));
            }
        }
    }
    let carried: Vec<&str> = usage_list(rule.native)
        .into_iter()
        .filter(|(on, _)| *on)
        .map(|(_, name)| name)
        .collect();
    let line = format!(
        "maintenance5 {}, A8_UNORM optimal {device:?}, A8Support native [{}] fallback {} == recomputed; A8 textures created on A8Path::Native: [{}], on A8Path::Fallback: [{}], refused by usage name: [{}]",
        physical.maintenance5,
        carried.join(", "),
        rule.fallback,
        created.join("; "),
        on_fallback.join("; "),
        refusals.join("; "),
    );
    Ok((rule, line))
}

/// What the rule must carry for the behaviour sections: sampling, rendering
/// and both copy directions (`TextureUsage::SAMPLED` and `RENDER_TARGET`).
/// Otherwise the section is skipped and the named refusals above stand.
fn a8_carries_behaviour(rule: &A8Support) -> bool {
    first_uncarried(TextureUsage::SAMPLED, rule.native).is_none()
        && first_uncarried(TextureUsage::RENDER_TARGET, rule.native).is_none()
}

// â”€â”€ round trips â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

/// `R32G32Float` bit patterns a copy must carry: quiet NaNs (one with a
/// payload), both infinities, negative zero, two denormals, 1.5, -2.25 and
/// the extremes.
const SPECIAL: [u32; 12] = [
    0x7FC0_0000,
    0x7F80_0000,
    0xFF80_0000,
    0x8000_0000,
    0x0000_0001,
    0x007F_FFFF,
    0x8000_0001,
    0x3FC0_0000,
    0xC010_0000,
    0x7F7F_FFFF,
    0x0080_0000,
    0xFFC0_0001,
];

/// One texel's bytes, `index` counting texels in raster order.
fn texel_bytes(format: Format, index: u32, state: &mut u32) -> Vec<u8> {
    match format {
        Format::R32G32Float => {
            let (r, g) = if (index as usize) < 2 * SPECIAL.len() {
                let at = index as usize;
                (SPECIAL[at % 12], SPECIAL[(at * 5 + 3) % 12])
            } else {
                (xorshift32(state), xorshift32(state))
            };
            [r.to_le_bytes(), g.to_le_bytes()].concat()
        }
        Format::R16G16Unorm | Format::R16G16Float => {
            let (r, g) = match index {
                0 => (0, 65535),
                1 => (65535, 0),
                _ => (xorshift32(state) as u16, (xorshift32(state) >> 7) as u16),
            };
            [r.to_le_bytes(), g.to_le_bytes()].concat()
        }
        Format::R16Uint | Format::R16Float | Format::B5G6R5Unorm | Format::B5G5R5A1Unorm => {
            let value = match index {
                0 => 0u16,
                1 => u16::MAX,
                _ => xorshift32(state) as u16,
            };
            value.to_le_bytes().to_vec()
        }
        Format::R32Sint | Format::R32Uint | Format::R9G9B9E5Ufloat => {
            let value: i32 = match index {
                0 => 0,
                1 => i32::MIN,
                2 => i32::MAX,
                _ => xorshift32(state) as i32,
            };
            value.to_le_bytes().to_vec()
        }
        _ => vec![match index {
            0 => 0,
            1 => 255,
            _ => (xorshift32(state) >> 11) as u8,
        }],
    }
}

/// The 13x7 pattern, `width * texel` bytes per row.
fn pattern(format: Format, width: u32, height: u32) -> Vec<Vec<u8>> {
    let mut state = 0x1234_5678;
    (0..height)
        .map(|y| {
            (0..width)
                .flat_map(|x| texel_bytes(format, y * width + x, &mut state))
                .collect()
        })
        .collect()
}

/// Buffer -> texture -> buffer, 13x7 at a 256-byte pitch, byte-exact, with the
/// padding between rows left exactly as the destination was.
fn round_trip(run: &Run<'_>, format: Format) -> Result<String> {
    let gpu = run.gpu();
    let texel = u64::from(format.bytes_per_pixel().unwrap());
    let rows = pattern(format, WIDTH, HEIGHT);
    let total = u64::from(PITCH) * u64::from(HEIGHT);
    let mut upload_bytes = vec![0xAB; total as usize];
    for (y, row) in rows.iter().enumerate() {
        upload_bytes[y * PITCH as usize..][..row.len()].copy_from_slice(row);
    }
    let upload = buffer(gpu, total, COPY_SOURCE, MemoryClass::Upload)?;
    fill(gpu, upload, &upload_bytes)?;
    let readback = buffer(gpu, total, BufferUsage::STAGING, MemoryClass::Readback)?;
    fill(gpu, readback, &vec![0xCD; total as usize])?;
    let texture = gpu.create_texture(&TextureDesc::texture_2d(
        WIDTH,
        HEIGHT,
        format,
        TextureUsage::SAMPLED,
    ))?;
    run.exec(CommandListKind::Graphics, |gpu, list| {
        gpu.barriers(
            list,
            &[Barrier::texture(
                texture,
                colour(),
                ResourceState::Common,
                ResourceState::CopyDest,
            )],
        )?;
        gpu.copy_buffer_to_texture(list, &copy_of(upload, texture, WIDTH, HEIGHT, PITCH, 0))?;
        gpu.barriers(
            list,
            &[
                Barrier::texture(
                    texture,
                    colour(),
                    ResourceState::CopyDest,
                    ResourceState::CopySource,
                ),
                Barrier::buffer(readback, ResourceState::Common, ResourceState::CopyDest),
            ],
        )?;
        gpu.copy_texture_to_buffer(list, &copy_of(readback, texture, WIDTH, HEIGHT, PITCH, 0))?;
        Ok(())
    })?;
    let got = read(gpu, readback, total)?;
    let row_bytes = (texel * u64::from(WIDTH)) as usize;
    for (y, row) in rows.iter().enumerate() {
        let at = y * PITCH as usize;
        if let Some(byte) = first_difference(&got[at..at + row_bytes], row) {
            return Err(anyhow!(
                "{format:?} row {y} byte {byte} is {:#04x}, expected {:#04x}",
                got[at + byte],
                row[byte]
            ));
        }
        ensure!(
            got[at + row_bytes..at + PITCH as usize]
                .iter()
                .all(|&byte| byte == 0xCD),
            "{format:?} row {y}: the copy wrote past its row"
        );
    }
    gpu.destroy_texture(texture);
    gpu.destroy_buffer(readback);
    gpu.destroy_buffer(upload);
    Ok(format!("{format:?} {} B", row_bytes * HEIGHT as usize))
}

// â”€â”€ sampled reads (RFC 0005) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

/// The `texload` program's module, with the fixed set from its reflection.
fn load_module() -> Result<SpirvModule> {
    texture_module(
        &LOAD_PROGRAM,
        LOAD_PUSH_DWORDS,
        TextureReflection {
            uses_storage_images: true,
            ..TextureReflection::image_only()
        },
    )
}

/// A 48-invocation texture-reading program's module: the fixed set it
/// declares must be exactly `expected`.
fn texture_module(
    program: &[u32],
    push_dwords: u32,
    expected: TextureReflection,
) -> Result<SpirvModule> {
    let code: Vec<u8> = program.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 4)?;
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == gfx10_spv::ir::Reg::V(0))
        .map(|(_, value)| *value)
        .ok_or_else(|| anyhow!("the program does not read v0"))?;
    let io = Io {
        inputs: vec![(thread, Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute(&program, &io, push_dwords, [LOAD_INVOCATIONS, 1, 1])?;
    let reflection = module
        .texture
        .ok_or_else(|| anyhow!("the texture module declares no fixed set"))?;
    ensure!(
        reflection == expected,
        "unexpected texture reflection {reflection:?}, expected {expected:?}"
    );
    Ok(module)
}

/// The 4x4 texels of a sampled read: bytes, and each texel's `(r, g, b, a)`
/// expectation as `f32` bits.
fn sampled_texels(format: Format) -> (Vec<u8>, Vec<[u32; 4]>) {
    let mut state = 0x0BAD_CAFE;
    let mut bytes = Vec::new();
    let mut expected = Vec::new();
    for index in 0..LOAD_SIZE * LOAD_SIZE {
        match format {
            Format::R32G32Float => {
                // Finite values, the infinities, and both zeros: the
                // load returns the texel's bits, so each must come back
                // unchanged.
                let pick = |at: u32| match at % 8 {
                    0 => 1.5f32,
                    1 => -2.25,
                    2 => 0.0,
                    3 => -0.0,
                    4 => f32::INFINITY,
                    5 => f32::NEG_INFINITY,
                    6 => 1.0e-10,
                    _ => f32::MAX,
                };
                let (r, g) = if index < 8 {
                    (pick(index), pick(index * 3 + 1))
                } else {
                    // Exponent 0x60..0x7F: normal and finite, never a denormal
                    // a sampler may flush.
                    (
                        f32::from_bits(0x3000_0000 | (xorshift32(&mut state) & 0x0FFF_FFFF)),
                        -f32::from_bits(0x3000_0000 | (xorshift32(&mut state) & 0x0FFF_FFFF)),
                    )
                };
                bytes.extend(r.to_le_bytes());
                bytes.extend(g.to_le_bytes());
                expected.push([r.to_bits(), g.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits()]);
            }
            _ => {
                let (r, g) = match index {
                    0 => (0u16, 65535u16),
                    1 => (65535, 0),
                    2 => (1, 65534),
                    3 => (32767, 32768),
                    _ => (
                        xorshift32(&mut state) as u16,
                        (xorshift32(&mut state) >> 5) as u16,
                    ),
                };
                bytes.extend(r.to_le_bytes());
                bytes.extend(g.to_le_bytes());
                // The `f32` nearest `c / 65535`: one correctly rounded
                // division.
                expected.push([
                    (f32::from(r) / 65535.0).to_bits(),
                    (f32::from(g) / 65535.0).to_bits(),
                    0.0f32.to_bits(),
                    1.0f32.to_bits(),
                ]);
            }
        }
    }
    (bytes, expected)
}

/// One compute pipeline over a `[Constants { dwords }]` signature.
fn compute_pipeline(
    gpu: &dyn HostGpu,
    module: &SpirvModule,
    dwords: u32,
) -> Result<(RootSignatureId, ComputePipelineId)> {
    let parameters = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: dwords,
    }];
    let signature = gpu.create_root_signature(&RootSignatureDesc::new(&parameters))?;
    let pipeline = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
        signature,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&module.words),
            "main",
        ),
    ))?;
    Ok((signature, pipeline))
}

/// One dispatch of a texture-reading `pipeline`: upload `texels` (four rows)
/// into the 4x4 `texture` from the state `before`, move it to
/// `ShaderResource`, run one group with the table, the output and, when
/// given, the sample coordinates in the push block, and return the
/// `LOAD_OUTPUT_BYTES` the shader stored (pre-filled with 0xCC).
fn read_dispatch(
    run: &Run<'_>,
    pipeline: ComputePipelineId,
    texture: TextureId,
    before: ResourceState,
    texels: &[u8],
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
    let upload = buffer(gpu, texels.len() as u64, COPY_SOURCE, MemoryClass::Upload)?;
    fill(gpu, upload, texels)?;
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
    let row_bytes = texels.len() as u32 / LOAD_SIZE;
    run.exec(CommandListKind::Compute, |gpu, list| {
        use ResourceState::{CopyDest, CopySource, ShaderResource, UnorderedAccess};
        gpu.barriers(
            list,
            &[
                Barrier::texture(texture, colour(), before, CopyDest),
                Barrier::buffer(output, ResourceState::Common, CopyDest),
            ],
        )?;
        gpu.copy_buffer_to_texture(
            list,
            &copy_of(upload, texture, LOAD_SIZE, LOAD_SIZE, row_bytes, 0),
        )?;
        gpu.copy_buffer(
            list,
            &BufferCopy::new(BufferRange::new(clear, 0, LOAD_OUTPUT_BYTES), output, 0),
        )?;
        gpu.barriers(
            list,
            &[
                Barrier::texture(texture, colour(), CopyDest, ShaderResource),
                Barrier::buffer(output, CopyDest, UnorderedAccess),
            ],
        )?;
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
    for made in [readback, output, clear, upload, table_buffer]
        .into_iter()
        .chain(coordinate_buffer)
    {
        gpu.destroy_buffer(made);
    }
    Ok(got)
}

/// Compare a read's output (one `[f32; 4]` of bits per invocation) with the
/// 4x4 texels' expectation: invocation `tid` reads texel `(x, y) =
/// ((tid & 7) - 2, (tid >> 3) - 1)`. A texel inside is `expected[y * 4 + x]`;
/// one outside is zero for `image_load` (`clamp` false) and the edge texel
/// for a clamp-to-edge point sample (`clamp` true). Every channel must be
/// bit-exact, except that `ulps` (0 on hardware) lets a CPU implementation's
/// reciprocal-multiply conversion be that many ulps off, provided it still
/// converts back to the same 8-bit value. Returns the invocations inside and
/// outside.
fn check_reads(
    what: &str,
    got: &[u8],
    expected: &[[u32; 4]],
    clamp: bool,
    ulps: u32,
) -> Result<(usize, usize)> {
    let word = |at: usize| u32::from_le_bytes(got[4 * at..4 * at + 4].try_into().unwrap());
    let size = LOAD_SIZE as i32;
    let (mut inside, mut outside) = (0, 0);
    for tid in 0..LOAD_INVOCATIONS as i32 {
        let (x, y) = ((tid & 7) - 2, (tid >> 3) - 1);
        let want: [u32; 4] = if (0..size).contains(&x) && (0..size).contains(&y) {
            inside += 1;
            expected[(y * size + x) as usize]
        } else {
            outside += 1;
            if clamp {
                expected[(y.clamp(0, size - 1) * size + x.clamp(0, size - 1)) as usize]
            } else {
                [0; 4]
            }
        };
        for (channel, &want) in want.iter().enumerate() {
            let got = word(tid as usize * 4 + channel);
            let back = |bits: u32| (f32::from_bits(bits) * 255.0).round();
            ensure!(
                got == want || (got.abs_diff(want) <= ulps && back(got) == back(want)),
                "{what} invocation {tid} texel ({x}, {y}) channel {channel} is {:#010x} ({}), expected {:#010x} ({})",
                got,
                f32::from_bits(got),
                want,
                f32::from_bits(want),
            );
        }
    }
    ensure!(
        (inside, outside) == (16, 32),
        "{what}: coordinate coverage is {inside} inside and {outside} outside, expected 16 and 32"
    );
    Ok((inside, outside))
}

/// `image_load` of a 4x4 texture of `format` through `VkHost::image_slot`:
/// `(r, g, 0, 1)` in bounds, zero outside.
fn sampled_reads(run: &Run<'_>) -> Result<(String, usize)> {
    let gpu = run.gpu();
    let host = run.host;
    let module = load_module()?;
    let (signature, pipeline) = compute_pipeline(gpu, &module, LOAD_PUSH_DWORDS)?;

    let mut summary = Vec::new();
    let mut texels = 0;
    for format in [Format::R32G32Float, Format::R16G16Unorm] {
        let (bytes, expected) = sampled_texels(format);
        let texture = gpu.create_texture(&TextureDesc::texture_2d(
            LOAD_SIZE,
            LOAD_SIZE,
            format,
            TextureUsage::SAMPLED,
        ))?;
        let view = gpu.create_texture_view(&TextureViewDesc::level_zero(texture, format))?;
        let slot = host.image_slot(view)?;
        let table = image_table(slot)?;
        let got = read_dispatch(
            run,
            pipeline,
            texture,
            ResourceState::Common,
            &bytes,
            &table,
            None,
        )?;
        let (inside, _) = check_reads(&format!("{format:?}"), &got, &expected, false, 0)?;
        texels += inside;
        summary.push(format!(
            "{format:?} (r, g, 0, 1) {} (slot {slot})",
            if format == Format::R32G32Float {
                "bit-exact"
            } else {
                "= nearest f32 of c/65535"
            }
        ));
        gpu.destroy_texture_view(view);
        gpu.destroy_texture(texture);
    }
    gpu.destroy_compute_pipeline(pipeline);
    gpu.destroy_root_signature(signature);
    Ok((summary.join(", "), texels))
}

/// The translated T# of a 4x4 view at image slot `slot`, as table bytes. The
/// shader reads only word 0 (the slot) and the extent; the runtime's
/// translated T# carries no format the host reads.
fn image_table(slot: u32) -> Result<Vec<u8>> {
    let descriptor =
        TranslatedImageDescriptor::new(slot, FORMAT_RGBA8_UNORM, LOAD_SIZE, LOAD_SIZE)?;
    Ok(descriptor
        .words()
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect())
}

/// The sample points `texsample` uses: texel centres of `(x, y) = ((tid & 7)
/// - 2, (tid >> 3) - 1)` normalized by the 4x4 extent, two `f32` each.
fn sample_coordinates() -> Vec<u8> {
    (0..LOAD_INVOCATIONS as i32)
        .flat_map(|tid| {
            let (x, y) = ((tid & 7) - 2, (tid >> 3) - 1);
            [(x as f32 + 0.5) / 4.0, (y as f32 + 0.5) / 4.0]
        })
        .flat_map(f32::to_le_bytes)
        .collect()
}

/// A8's `image_load` and point `image_sample`: every byte 0..=255, sixteen
/// texels at a time, reads `(0, 0, 0, k / 255)` where `k / 255` is the `f32`
/// nearest (one correctly rounded division), bit for bit; outside the image
/// `image_load` reads zero and the clamp-to-edge sampler the edge texel.
fn a8_reads(run: &Run<'_>) -> Result<String> {
    let gpu = run.gpu();
    let host = run.host;
    let format = Format::A8Unorm;
    let (load_signature, load_pipeline) = compute_pipeline(gpu, &load_module()?, LOAD_PUSH_DWORDS)?;
    let sample_module = texture_module(
        &SAMPLE_PROGRAM,
        SAMPLE_PUSH_DWORDS,
        TextureReflection::image_and_sampler(),
    )?;
    let (sample_signature, sample_pipeline) =
        compute_pipeline(gpu, &sample_module, SAMPLE_PUSH_DWORDS)?;

    let texture = gpu.create_texture(&TextureDesc::texture_2d(
        LOAD_SIZE,
        LOAD_SIZE,
        format,
        TextureUsage::SAMPLED,
    ))?;
    let view = gpu.create_texture_view(&TextureViewDesc::level_zero(texture, format))?;
    let slot = host.image_slot(view)?;
    let nearest = SamplerDesc {
        filter: Filter::Nearest,
        address_u: AddressMode::Clamp,
        address_v: AddressMode::Clamp,
        address_w: AddressMode::Clamp,
        ..SamplerDesc::default()
    };
    let sampler_slot = host.acquire_sampler_slot(&nearest)?;
    let load_table = image_table(slot)?;
    // A translated S#: word 0 the sampler slot, words 1-3 as the title wrote
    // them (zero here).
    let sample_table = [
        load_table.clone(),
        [sampler_slot, 0, 0, 0]
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect(),
    ]
    .concat();
    let coordinates = sample_coordinates();

    // Hardware reads the correctly rounded `k / 255` bit for bit; a CPU
    // implementation (lavapipe) multiplies by `1/255` and may be one ulp off.
    let slack = u32::from(run.software);
    let mut before = ResourceState::Common;
    for chunk in 0..16u32 {
        let bytes: Vec<u8> = (0..16).map(|at| (chunk * 16 + at) as u8).collect();
        let expected: Vec<[u32; 4]> = bytes
            .iter()
            .map(|&k| [0, 0, 0, (f32::from(k) / 255.0).to_bits()])
            .collect();
        let loaded = read_dispatch(
            run,
            load_pipeline,
            texture,
            before,
            &bytes,
            &load_table,
            None,
        )?;
        check_reads("A8Unorm image_load", &loaded, &expected, false, slack)?;
        before = ResourceState::ShaderResource;
        let sampled = read_dispatch(
            run,
            sample_pipeline,
            texture,
            before,
            &bytes,
            &sample_table,
            Some(&coordinates),
        )?;
        check_reads("A8Unorm image_sample", &sampled, &expected, true, slack)?;
    }

    host.release_sampler_slot(sampler_slot);
    gpu.destroy_texture_view(view);
    gpu.destroy_texture(texture);
    gpu.destroy_compute_pipeline(sample_pipeline);
    gpu.destroy_root_signature(sample_signature);
    gpu.destroy_compute_pipeline(load_pipeline);
    gpu.destroy_root_signature(load_signature);
    let exactness = if run.software {
        "within 1 ulp of the nearest f32 and the same 8-bit value (a CPU device multiplies by 1/255)"
    } else {
        "the nearest f32, bit-exact"
    };
    Ok(format!(
        "image_load and point image_sample read (0, 0, 0, k/255) = {exactness}, for all 256 k (16 dispatches each; image slot {slot}, sampler slot {sampler_slot}), outside the image zero and the edge texel"
    ))
}

// â”€â”€ draws â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

/// Hand-written SPIR-V 1.5 for the draws: a vertex stage that passes
/// location 0's position through and a fragment stage that writes its
/// output from the two root constants. Both declare the `[Constants { 2 }]`
/// push block their signature names.
mod spirv {
    struct Writer {
        words: Vec<u32>,
        next: u32,
    }

    impl Writer {
        fn new() -> Self {
            Self {
                words: vec![0x0723_0203, 0x0001_0500, 0, 0, 0],
                next: 1,
            }
        }

        fn id(&mut self) -> u32 {
            self.next += 1;
            self.next - 1
        }

        fn op(&mut self, opcode: u32, operands: &[u32]) {
            self.words
                .push(((operands.len() as u32 + 1) << 16) | opcode);
            self.words.extend_from_slice(operands);
        }

        fn finish(mut self) -> Vec<u32> {
            self.words[3] = self.next;
            self.words
        }
    }

    const MAIN: [u32; 2] = [u32::from_le_bytes(*b"main"), 0];

    /// A fragment output: a float or unsigned vector of `components`
    /// (1 is a scalar), written from the two root constants `(a, b)` as
    /// `(a, b, 0, 1)` or `(a, b, 0, 0)` truncated to `components`.
    #[derive(Clone, Copy, Debug)]
    pub struct Output {
        pub float: bool,
        pub components: u32,
    }

    /// The scalar types, `void`'s function type, and the push block of
    /// `members` `uint`s (two for the F1 draws, four for the A8 colour) and
    /// its variable; returns `(void, function, uint, float)`.
    fn common(w: &mut Writer, block: u32, push: u32, members: u32) -> (u32, u32, u32, u32) {
        let (void, function, uint, float) = (w.id(), w.id(), w.id(), w.id());
        w.op(19, &[void]);
        w.op(33, &[function, void]);
        w.op(21, &[uint, 32, 0]);
        w.op(22, &[float, 32]);
        let mut fields = vec![block];
        fields.extend((0..members).map(|_| uint));
        w.op(30, &fields);
        let push_pointer = w.id();
        w.op(32, &[push_pointer, 9, block]);
        w.op(59, &[push_pointer, push, 9]);
        (void, function, uint, float)
    }

    fn block(w: &mut Writer, block: u32, members: u32) {
        w.op(71, &[block, 2]); // Block
        for member in 0..members {
            w.op(72, &[block, member, 35, 4 * member]); // Offset 4 * member
        }
    }

    /// `gl_Position = vec4(position, 1)`, declaring the push block of
    /// `members` constants its signature names.
    pub fn vertex(members: u32) -> Vec<u32> {
        let mut w = Writer::new();
        w.op(17, &[1]); // Shader
        w.op(14, &[0, 1]); // Logical GLSL450
        let (main, push, position, input, blk) = (w.id(), w.id(), w.id(), w.id(), w.id());
        let mut entry = vec![0, main];
        entry.extend(MAIN);
        entry.extend([push, position, input]);
        w.op(15, &entry);
        block(&mut w, blk, members);
        w.op(71, &[position, 11, 0]); // BuiltIn Position
        w.op(71, &[input, 30, 0]); // Location 0
        let (void, function, _, float) = common(&mut w, blk, push, members);
        let (vec3, vec4, input_pointer, output_pointer, one) =
            (w.id(), w.id(), w.id(), w.id(), w.id());
        w.op(23, &[vec3, float, 3]);
        w.op(23, &[vec4, float, 4]);
        w.op(32, &[input_pointer, 1, vec3]);
        w.op(59, &[input_pointer, input, 1]);
        w.op(32, &[output_pointer, 3, vec4]);
        w.op(59, &[output_pointer, position, 3]);
        w.op(43, &[float, one, 1.0f32.to_bits()]);
        let label = w.id();
        w.op(54, &[void, main, 0, function]);
        w.op(248, &[label]);
        let (read, x, y, z, out) = (w.id(), w.id(), w.id(), w.id(), w.id());
        w.op(61, &[vec3, read, input]);
        w.op(81, &[float, x, read, 0]);
        w.op(81, &[float, y, read, 1]);
        w.op(81, &[float, z, read, 2]);
        w.op(80, &[vec4, out, x, y, z, one]);
        w.op(62, &[position, out]);
        w.op(253, &[]);
        w.op(56, &[]);
        w.finish()
    }

    /// `out = (a, b, 0, 1)` (float) or `(a, b, 0, 0)` (unsigned), cut to
    /// `output.components`, at location 0; a float output reads `a` and `b`
    /// as the bits of `f32`s.
    pub fn fragment(output: Output) -> Vec<u32> {
        let mut w = Writer::new();
        w.op(17, &[1]); // Shader
        w.op(14, &[0, 1]);
        let (main, push, out, blk) = (w.id(), w.id(), w.id(), w.id());
        let mut entry = vec![4, main];
        entry.extend(MAIN);
        entry.extend([push, out]);
        w.op(15, &entry);
        w.op(16, &[main, 7]); // OriginUpperLeft
        block(&mut w, blk, 2);
        w.op(71, &[out, 30, 0]); // Location 0
        let (void, function, uint, float) = common(&mut w, blk, push, 2);
        let scalar = if output.float { float } else { uint };
        let value_type = if output.components == 1 {
            scalar
        } else {
            let vector = w.id();
            w.op(23, &[vector, scalar, output.components]);
            vector
        };
        let (push_uint, output_pointer) = (w.id(), w.id());
        w.op(32, &[push_uint, 9, uint]);
        w.op(32, &[output_pointer, 3, value_type]);
        w.op(59, &[output_pointer, out, 3]);
        let (index_a, index_b, zero, one) = (w.id(), w.id(), w.id(), w.id());
        w.op(43, &[uint, index_a, 0]);
        w.op(43, &[uint, index_b, 1]);
        if output.float {
            w.op(43, &[float, zero, 0.0f32.to_bits()]);
            w.op(43, &[float, one, 1.0f32.to_bits()]);
        } else {
            w.op(43, &[uint, zero, 0]);
            w.op(43, &[uint, one, 0]);
        }
        let label = w.id();
        w.op(54, &[void, main, 0, function]);
        w.op(248, &[label]);
        let (pointer_a, pointer_b, a, b) = (w.id(), w.id(), w.id(), w.id());
        w.op(65, &[push_uint, pointer_a, push, index_a]);
        w.op(65, &[push_uint, pointer_b, push, index_b]);
        w.op(61, &[uint, a, pointer_a]);
        w.op(61, &[uint, b, pointer_b]);
        let (fa, fb) = if output.float {
            let (fa, fb) = (w.id(), w.id());
            w.op(124, &[float, fa, a]); // Bitcast
            w.op(124, &[float, fb, b]);
            (fa, fb)
        } else {
            (a, b)
        };
        let components = [fa, fb, zero, one];
        let value = if output.components == 1 {
            components[0]
        } else {
            let composite = w.id();
            let mut operands = vec![value_type, composite];
            operands.extend(&components[..output.components as usize]);
            w.op(80, &operands);
            composite
        };
        w.op(62, &[out, value]);
        w.op(253, &[]);
        w.op(56, &[]);
        w.finish()
    }

    /// `out = (r, g, b, a)`, a float `vec4` at location 0, each channel the
    /// bits of an `f32` in one of four root constants.
    pub fn fragment_color() -> Vec<u32> {
        let mut w = Writer::new();
        w.op(17, &[1]); // Shader
        w.op(14, &[0, 1]);
        let (main, push, out, blk) = (w.id(), w.id(), w.id(), w.id());
        let mut entry = vec![4, main];
        entry.extend(MAIN);
        entry.extend([push, out]);
        w.op(15, &entry);
        w.op(16, &[main, 7]); // OriginUpperLeft
        block(&mut w, blk, 4);
        w.op(71, &[out, 30, 0]); // Location 0
        let (void, function, uint, float) = common(&mut w, blk, push, 4);
        let vec4 = w.id();
        w.op(23, &[vec4, float, 4]);
        let (push_uint, output_pointer) = (w.id(), w.id());
        w.op(32, &[push_uint, 9, uint]);
        w.op(32, &[output_pointer, 3, vec4]);
        w.op(59, &[output_pointer, out, 3]);
        let indices = [w.id(), w.id(), w.id(), w.id()];
        for (at, &index) in indices.iter().enumerate() {
            w.op(43, &[uint, index, at as u32]);
        }
        let label = w.id();
        w.op(54, &[void, main, 0, function]);
        w.op(248, &[label]);
        let mut channels = [0u32; 4];
        for (channel, &index) in channels.iter_mut().zip(&indices) {
            let (pointer, word, value) = (w.id(), w.id(), w.id());
            w.op(65, &[push_uint, pointer, push, index]);
            w.op(61, &[uint, word, pointer]);
            w.op(124, &[float, value, word]); // Bitcast
            *channel = value;
        }
        let composite = w.id();
        let mut operands = vec![vec4, composite];
        operands.extend(channels);
        w.op(80, &operands);
        w.op(62, &[out, composite]);
        w.op(253, &[]);
        w.op(56, &[]);
        w.finish()
    }

    /// (F2b) Two float `vec4` outputs, at locations 0 and 1, each channel the
    /// bits of an `f32` in one of eight root constants: location 0 is
    /// `(c0, c1, c2, c3)` and location 1 `(c4, c5, c6, c7)`. SPIR-V 1.5, so
    /// the export wrapper keeps the rewritten variable in the interface.
    pub fn fragment_two_colors() -> Vec<u32> {
        let mut w = Writer::new();
        w.op(17, &[1]); // Shader
        w.op(14, &[0, 1]);
        let (main, push, out0, out1, blk) = (w.id(), w.id(), w.id(), w.id(), w.id());
        let mut entry = vec![4, main];
        entry.extend(MAIN);
        entry.extend([push, out0, out1]);
        w.op(15, &entry);
        w.op(16, &[main, 7]); // OriginUpperLeft
        block(&mut w, blk, 8);
        w.op(71, &[out0, 30, 0]); // Location 0
        w.op(71, &[out1, 30, 1]); // Location 1
        let (void, function, uint, float) = common(&mut w, blk, push, 8);
        let vec4 = w.id();
        w.op(23, &[vec4, float, 4]);
        let (push_uint, output_pointer) = (w.id(), w.id());
        w.op(32, &[push_uint, 9, uint]);
        w.op(32, &[output_pointer, 3, vec4]);
        w.op(59, &[output_pointer, out0, 3]);
        w.op(59, &[output_pointer, out1, 3]);
        let indices: Vec<u32> = (0..8).map(|_| w.id()).collect();
        for (at, &index) in indices.iter().enumerate() {
            w.op(43, &[uint, index, at as u32]);
        }
        let label = w.id();
        w.op(54, &[void, main, 0, function]);
        w.op(248, &[label]);
        let mut channels = [0u32; 8];
        for (channel, &index) in channels.iter_mut().zip(&indices) {
            let (pointer, word, value) = (w.id(), w.id(), w.id());
            w.op(65, &[push_uint, pointer, push, index]);
            w.op(61, &[uint, word, pointer]);
            w.op(124, &[float, value, word]); // Bitcast
            *channel = value;
        }
        for (out, channels) in [(out0, &channels[..4]), (out1, &channels[4..])] {
            let composite = w.id();
            let mut operands = vec![vec4, composite];
            operands.extend(channels);
            w.op(80, &operands);
            w.op(62, &[out, composite]);
        }
        w.op(253, &[]);
        w.op(56, &[]);
        w.finish()
    }
}

/// The root signature of every draw: two constants.
fn draw_signature(gpu: &dyn HostGpu) -> GpuResult<RootSignatureId> {
    let parameters = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 2,
    }];
    gpu.create_root_signature(&RootSignatureDesc::new(&parameters))
}

/// A graphics pipeline over `signature` writing `output` to one target of
/// `target`.
fn draw_pipeline(
    gpu: &dyn HostGpu,
    signature: RootSignatureId,
    output: spirv::Output,
    target: RenderTargetState,
) -> GpuResult<gantry_host_api::GraphicsPipelineId> {
    graphics_pipeline(gpu, signature, 2, &spirv::fragment(output), target, 1)
}

/// A graphics pipeline over `signature` (`constants` root constants) running
/// the fragment stage `fragment` into one target of `target`, with
/// `sample_count` samples.
fn graphics_pipeline(
    gpu: &dyn HostGpu,
    signature: RootSignatureId,
    constants: u32,
    fragment: &[u32],
    target: RenderTargetState,
    sample_count: u32,
) -> GpuResult<gantry_host_api::GraphicsPipelineId> {
    graphics_pipeline_targets(gpu, signature, constants, fragment, &[target], sample_count)
}

/// [`graphics_pipeline`] over several colour targets (F2b's two-target draws).
fn graphics_pipeline_targets(
    gpu: &dyn HostGpu,
    signature: RootSignatureId,
    constants: u32,
    fragment: &[u32],
    targets: &[RenderTargetState],
    sample_count: u32,
) -> GpuResult<gantry_host_api::GraphicsPipelineId> {
    let vertex = spirv::vertex(constants);
    let vertices = [VertexElement::new(0, 0, 0, VertexFormat::Float32x3)];
    gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: signature,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vertex), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(fragment), "main"),
        vertices: &vertices,
        topology: PrimitiveTopology::TriangleList,
        render_targets: targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count,
    })
}

/// Draw one pixel per `(a, b)` of `pixels` into a `pixels.len() x 1` target
/// of `format`, scissoring each draw to its pixel, and return the target's
/// row of texels.
fn draw_row(
    run: &Run<'_>,
    format: Format,
    output: spirv::Output,
    pixels: &[[u32; 2]],
) -> Result<Vec<u8>> {
    let gpu = run.gpu();
    let width = pixels.len() as u32;
    let target = gpu.create_texture(&TextureDesc::texture_2d(
        width,
        1,
        format,
        TextureUsage::RENDER_TARGET,
    ))?;
    let view = gpu.create_texture_view(&TextureViewDesc::level_zero(target, format))?;
    let signature = draw_signature(gpu)?;
    let pipeline = draw_pipeline(gpu, signature, output, RenderTargetState::new(format))?;
    let corners: [[f32; 3]; 3] = [[-1.0, -1.0, 0.0], [3.0, -1.0, 0.0], [-1.0, 3.0, 0.0]];
    let corner_bytes: Vec<u8> = corners
        .iter()
        .flatten()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let vertices = buffer(
        gpu,
        corner_bytes.len() as u64,
        BufferUsage::VERTEX,
        MemoryClass::Upload,
    )?;
    fill(gpu, vertices, &corner_bytes)?;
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
        let attachments = [ColorAttachment::clear(view, [0.0; 4])];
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
                size: corner_bytes.len() as u64,
            }],
        )?;
        for (at, pixel) in pixels.iter().enumerate() {
            gpu.set_scissors(list, &[ScissorRect::new(at as i32, 0, 1, 1)])?;
            gpu.set_root_constants(list, RootConstants::new(0, pixel))?;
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
    let row_bytes = u64::from(width) * u64::from(format.bytes_per_pixel().unwrap());
    let got = read(gpu, readback, u64::from(PITCH))?;
    ensure!(
        got[row_bytes as usize..].iter().all(|&byte| byte == 0xCD),
        "{format:?}: the copy wrote past the row"
    );
    gpu.destroy_buffer(readback);
    gpu.destroy_buffer(vertices);
    gpu.destroy_graphics_pipeline(pipeline);
    gpu.destroy_root_signature(signature);
    gpu.destroy_texture_view(view);
    gpu.destroy_texture(target);
    Ok(got[..row_bytes as usize].to_vec())
}

fn draws(run: &Run<'_>) -> Result<String> {
    let float2 = spirv::Output {
        float: true,
        components: 2,
    };
    let uint4 = spirv::Output {
        float: false,
        components: 4,
    };
    let bits = |a: f32, b: f32| [a.to_bits(), b.to_bits()];

    // R32G32Float: stored as f32, exactly.
    let pairs = [(1.5f32, -2.25f32), (-0.0, f32::MAX)];
    let pixels: Vec<[u32; 2]> = pairs.iter().map(|&(a, b)| bits(a, b)).collect();
    let got = draw_row(run, Format::R32G32Float, float2, &pixels)?;
    let want: Vec<u8> = pairs
        .iter()
        .flat_map(|&(a, b)| [a.to_le_bytes(), b.to_le_bytes()].concat())
        .collect();
    if let Some(byte) = first_difference(&got, &want) {
        return Err(anyhow!(
            "R32G32Float draw byte {byte} is {:#04x}, expected {:#04x} (got {got:02x?})",
            got[byte],
            want[byte]
        ));
    }

    // R16G16Unorm: clamped to [0, 1], then round to nearest.
    let unorm = [
        (0.0f32, 1.0f32, [0u16, 65535]),
        (2.0, -1.0, [65535, 0]),
        // 0.25 * 65535 = 16383.75 and 0.75 * 65535 = 49151.25: neither is a
        // rounding tie.
        (0.25, 0.75, [16384, 49151]),
    ];
    let pixels: Vec<[u32; 2]> = unorm.iter().map(|&(a, b, _)| bits(a, b)).collect();
    let got = draw_row(run, Format::R16G16Unorm, float2, &pixels)?;
    let want: Vec<u8> = unorm
        .iter()
        .flat_map(|&(_, _, [r, g])| [r.to_le_bytes(), g.to_le_bytes()].concat())
        .collect();
    if let Some(byte) = first_difference(&got, &want) {
        return Err(anyhow!(
            "R16G16Unorm draw byte {byte} is {:#04x}, expected {:#04x} (got {got:02x?})",
            got[byte],
            want[byte]
        ));
    }

    // R8Uint: component 0 of an unsigned output. 300 is outside the format:
    // the run records the device's answer and asserts nothing about it.
    let values = [0u32, 7, 255, 300];
    let pixels: Vec<[u32; 2]> = values.iter().map(|&value| [value, 0]).collect();
    let got = draw_row(run, Format::R8Uint, uint4, &pixels)?;
    ensure!(
        got[..3] == [0, 7, 255],
        "R8Uint draw wrote {:?}, expected [0, 7, 255]",
        &got[..3]
    );
    let out_of_range = got[3];

    // R16Uint: component 0 of an unsigned output. 70000 is outside the format:
    // the run records the device's answer and asserts nothing about it.
    let values16 = [0u32, 256, 65535, 70000];
    let pixels: Vec<[u32; 2]> = values16.iter().map(|&value| [value, 0]).collect();
    let got16 = draw_row(run, Format::R16Uint, uint4, &pixels)?;
    let words16: Vec<u16> = got16
        .chunks_exact(2)
        .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]))
        .collect();
    ensure!(
        words16[..3] == [0, 256, 65535],
        "R16Uint draw wrote {:?}, expected [0, 256, 65535]",
        &words16[..3]
    );
    let out_of_range_16 = words16[3];
    Ok(format!(
        "R32G32Float (1.5, -2.25) and (-0, f32::MAX) exact, R16G16Unorm {unorm:?} exact, R8Uint [0, 7, 255] exact (300 -> {out_of_range} on this device), R16Uint [0, 256, 65535] exact (70000 -> {out_of_range_16} on this device)",
        unorm = unorm.iter().map(|&(a, b, _)| (a, b)).collect::<Vec<_>>(),
    ))
}

// â”€â”€ clears â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

/// One clear per value, each on a 1x1 target of `format`, in three places:
/// `clear_render_target` outside a pass, inside an open pass
/// (`vkCmdClearAttachments`) and as the pass's clear load. Returns each
/// place's readback bytes per value.
fn clear_all(run: &Run<'_>, format: Format, values: &[[f32; 4]]) -> Result<[Vec<Vec<u8>>; 3]> {
    let gpu = run.gpu();
    let texel = u64::from(format.bytes_per_pixel().unwrap());
    let mut places: [Vec<Vec<u8>>; 3] = Default::default();
    for (place, got) in places.iter_mut().enumerate() {
        let targets = values
            .iter()
            .map(|_| {
                gpu.create_texture(&TextureDesc::texture_2d(
                    1,
                    1,
                    format,
                    TextureUsage::RENDER_TARGET,
                ))
            })
            .collect::<GpuResult<Vec<_>>>()?;
        let views = targets
            .iter()
            .map(|&target| gpu.create_texture_view(&TextureViewDesc::level_zero(target, format)))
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
                        // A pass that keeps the contents, then the clear
                        // inside it.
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
                    &copy_of(readback, target, 1, 1, texel as u32, at as u64 * stride),
                )?;
            }
            Ok(())
        })?;
        let bytes = read(gpu, readback, size)?;
        for at in 0..values.len() {
            let start = at * stride as usize;
            got.push(bytes[start..start + texel as usize].to_vec());
            ensure!(
                bytes[start + texel as usize..start + stride as usize]
                    .iter()
                    .all(|&byte| byte == 0xCD),
                "{format:?} clear {at}: the copy wrote past its texel"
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

fn clears(run: &Run<'_>) -> Result<String> {
    const PLACES: [&str; 3] = ["outside a pass", "inside a pass", "as a load"];

    // RFC 0011 section 10.1's table: round toward zero, NaN to 0, clamp.
    let table: [(f32, u8); 8] = [
        (0.0, 0),
        (7.0, 7),
        (255.0, 255),
        (256.0, 255),
        (3.7, 3),
        (-2.0, 0),
        (f32::NAN, 0),
        (f32::INFINITY, 255),
    ];
    let values: Vec<[f32; 4]> = table.iter().map(|&(value, _)| [value; 4]).collect();
    let want: Vec<Vec<u8>> = table.iter().map(|&(_, byte)| vec![byte]).collect();
    let places = clear_all(run, Format::R8Uint, &values)?;
    for (place, got) in places.iter().enumerate() {
        ensure!(
            *got == want,
            "R8Uint clears {}: {got:?}, expected {want:?}",
            PLACES[place]
        );
    }

    // R16Uint takes 0..=65535: round toward zero, NaN -> 0, clamp.
    let table16: [(f32, u16); 9] = [
        (0.0, 0),
        (0.9, 0),
        (42.7, 42),
        (65535.0, 65535),
        (70000.0, 65535),
        (-1.0, 0),
        (f32::NAN, 0),
        (f32::INFINITY, 65535),
        (f32::NEG_INFINITY, 0),
    ];
    let values16: Vec<[f32; 4]> = table16.iter().map(|&(value, _)| [value; 4]).collect();
    let want16: Vec<Vec<u8>> = table16
        .iter()
        .map(|&(_, word)| word.to_le_bytes().to_vec())
        .collect();
    let places16 = clear_all(run, Format::R16Uint, &values16)?;
    for (place, got) in places16.iter().enumerate() {
        ensure!(
            *got == want16,
            "R16Uint clears {}: {got:?}, expected {want16:?}",
            PLACES[place]
        );
    }

    // R32Uint takes the whole u32 range: 2^24, one past u32::MAX, a negative
    // value and NaN.
    let table: [(f32, u32); 4] = [
        (16_777_216.0, 16_777_216),
        (4_294_967_296.0, u32::MAX),
        (-1.0, 0),
        (f32::NAN, 0),
    ];
    let values: Vec<[f32; 4]> = table.iter().map(|&(value, _)| [value; 4]).collect();
    let want: Vec<Vec<u8>> = table
        .iter()
        .map(|&(_, word)| word.to_le_bytes().to_vec())
        .collect();
    let places = clear_all(run, Format::R32Uint, &values)?;
    for (place, got) in places.iter().enumerate() {
        ensure!(
            *got == want,
            "R32Uint clears {}: {got:?}, expected {want:?}",
            PLACES[place]
        );
    }

    // The float formats read their clear values back.
    let floats = [[1.5f32, -2.25, 9.0, 9.0]];
    let want = vec![[1.5f32.to_le_bytes(), (-2.25f32).to_le_bytes()].concat()];
    for (place, got) in clear_all(run, Format::R32G32Float, &floats)?
        .iter()
        .enumerate()
    {
        ensure!(
            *got == want,
            "R32G32Float clears {}: {got:?}, expected {want:?}",
            PLACES[place]
        );
    }
    let unorm = [[0.25f32, 0.75, 0.0, 0.0]];
    let want = vec![[16384u16.to_le_bytes(), 49151u16.to_le_bytes()].concat()];
    for (place, got) in clear_all(run, Format::R16G16Unorm, &unorm)?
        .iter()
        .enumerate()
    {
        ensure!(
            *got == want,
            "R16G16Unorm clears {}: {got:?}, expected {want:?}",
            PLACES[place]
        );
    }
    Ok("R8Uint [0.0, 7.0, 255.0, 256.0, 3.7, -2.0, NaN, +inf] -> [0, 7, 255, 255, 3, 0, 0, 255] outside a pass, inside one and as a load; R16Uint [0.0, 0.9, 42.7, 65535.0, 70000.0, -1.0, NaN, +inf, -inf] -> [0, 0, 42, 65535, 65535, 0, 0, 65535, 0]; R32Uint [2^24, 2^32, -1, NaN] -> [16777216, 4294967295, 0, 0]; R32G32Float (1.5, -2.25) and R16G16Unorm (0.25, 0.75) -> (16384, 49151) exact".to_string())
}

// â”€â”€ copy groups â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

/// Fill an `a` texture, copy it to a `b` texture of the same shape, read the
/// `b` back: the bytes must be the pattern.
fn copy_through(run: &Run<'_>, a: Format, b: Format) -> Result<usize> {
    let gpu = run.gpu();
    let texel = u64::from(a.bytes_per_pixel().unwrap());
    ensure!(
        Some(texel as u32) == b.bytes_per_pixel(),
        "{a:?} and {b:?} differ in size"
    );
    let rows = pattern(a, WIDTH, HEIGHT);
    let total = u64::from(PITCH) * u64::from(HEIGHT);
    let mut upload_bytes = vec![0xAB; total as usize];
    for (y, row) in rows.iter().enumerate() {
        upload_bytes[y * PITCH as usize..][..row.len()].copy_from_slice(row);
    }
    let upload = buffer(gpu, total, COPY_SOURCE, MemoryClass::Upload)?;
    fill(gpu, upload, &upload_bytes)?;
    let readback = buffer(gpu, total, BufferUsage::STAGING, MemoryClass::Readback)?;
    fill(gpu, readback, &vec![0xCD; total as usize])?;
    let desc = |format| TextureDesc::texture_2d(WIDTH, HEIGHT, format, TextureUsage::SAMPLED);
    let (from, to) = (gpu.create_texture(&desc(a))?, gpu.create_texture(&desc(b))?);
    run.exec(CommandListKind::Graphics, |gpu, list| {
        use ResourceState::{Common, CopyDest, CopySource};
        gpu.barriers(
            list,
            &[
                Barrier::texture(from, colour(), Common, CopyDest),
                Barrier::texture(to, colour(), Common, CopyDest),
            ],
        )?;
        gpu.copy_buffer_to_texture(list, &copy_of(upload, from, WIDTH, HEIGHT, PITCH, 0))?;
        gpu.barriers(
            list,
            &[Barrier::texture(from, colour(), CopyDest, CopySource)],
        )?;
        gpu.copy_texture(
            list,
            &TextureCopy {
                src: TextureSubresource::whole(from, TextureAspect::Color),
                dst: TextureSubresource::whole(to, TextureAspect::Color),
                extent: Extent3::texture_2d(WIDTH, HEIGHT),
            },
        )?;
        gpu.barriers(
            list,
            &[
                Barrier::texture(to, colour(), CopyDest, CopySource),
                Barrier::buffer(readback, Common, CopyDest),
            ],
        )?;
        gpu.copy_texture_to_buffer(list, &copy_of(readback, to, WIDTH, HEIGHT, PITCH, 0))?;
        Ok(())
    })?;
    let got = read(gpu, readback, total)?;
    let row_bytes = (texel * u64::from(WIDTH)) as usize;
    for (y, row) in rows.iter().enumerate() {
        let at = y * PITCH as usize;
        if let Some(byte) = first_difference(&got[at..at + row_bytes], row) {
            return Err(anyhow!(
                "{a:?} -> {b:?} row {y} byte {byte} is {:#04x}, expected {:#04x}",
                got[at + byte],
                row[byte]
            ));
        }
    }
    gpu.destroy_texture(to);
    gpu.destroy_texture(from);
    gpu.destroy_buffer(readback);
    gpu.destroy_buffer(upload);
    Ok(row_bytes * HEIGHT as usize)
}

fn copy_groups(run: &Run<'_>) -> Result<String> {
    let gpu = run.gpu();
    let mut bytes = 0;
    let pairs = [
        (Format::R8Unorm, Format::R8Uint),
        (Format::R8Uint, Format::R8Unorm),
        (Format::R16Float, Format::R16Uint),
        (Format::R16Uint, Format::R16Float),
        (Format::R16G16Float, Format::R16G16Unorm),
        (Format::R16G16Unorm, Format::R16G16Float),
        (Format::R9G9B9E5Ufloat, Format::R32Uint),
        (Format::R32Uint, Format::R9G9B9E5Ufloat),
    ];
    for (a, b) in pairs {
        bytes += copy_through(run, a, b)?;
    }

    // Across groups, and views of the other member: refused by name before
    // anything is recorded.
    let desc = |format| TextureDesc::texture_2d(WIDTH, HEIGHT, format, TextureUsage::SAMPLED);
    let wide = gpu.create_texture(&desc(Format::R32G32Float))?;
    let half = gpu.create_texture(&desc(Format::R16G16Float))?;
    let unorm = gpu.create_texture(&desc(Format::R8Unorm))?;
    let alpha_like = gpu.create_texture(&desc(Format::R8Uint))?;
    let r16_float = gpu.create_texture(&desc(Format::R16Float))?;
    let r16_uint = gpu.create_texture(&desc(Format::R16Uint))?;
    run.exec(CommandListKind::Graphics, |gpu, list| {
        let copy = |src, dst| TextureCopy {
            src: TextureSubresource::whole(src, TextureAspect::Color),
            dst: TextureSubresource::whole(dst, TextureAspect::Color),
            extent: Extent3::texture_2d(WIDTH, HEIGHT),
        };
        let incompatible = GpuError::InvalidArgument("copy formats are incompatible");
        refused(
            "R32G32Float -> R16G16Float",
            gpu.copy_texture(list, &copy(wide, half)),
            incompatible,
        )?;
        refused(
            "R16G16Float -> R32G32Float",
            gpu.copy_texture(list, &copy(half, wide)),
            incompatible,
        )?;
        refused(
            "R8Unorm -> R16G16Float",
            gpu.copy_texture(list, &copy(unorm, half)),
            incompatible,
        )?;
        refused(
            "R16Uint -> R8Uint",
            gpu.copy_texture(list, &copy(r16_uint, alpha_like)),
            incompatible,
        )?;
        refused(
            "R16Uint -> R16G16Float",
            gpu.copy_texture(list, &copy(r16_uint, half)),
            incompatible,
        )?;
        refused(
            "R16Float -> R16G16Float",
            gpu.copy_texture(list, &copy(r16_float, half)),
            incompatible,
        )
    })?;
    let cast = GpuError::InvalidArgument("view format is incompatible with the texture");
    refused(
        "an R8Uint view of an R8Unorm texture",
        gpu.create_texture_view(&TextureViewDesc::level_zero(unorm, Format::R8Uint)),
        cast,
    )?;
    refused(
        "an R16Uint view of an R16Float texture",
        gpu.create_texture_view(&TextureViewDesc::level_zero(r16_float, Format::R16Uint)),
        cast,
    )?;
    refused(
        "an R16Float view of an R16Uint texture",
        gpu.create_texture_view(&TextureViewDesc::level_zero(r16_uint, Format::R16Float)),
        cast,
    )?;
    refused(
        "an R16G16Unorm view of an R16G16Float texture",
        gpu.create_texture_view(&TextureViewDesc::level_zero(half, Format::R16G16Unorm)),
        cast,
    )?;
    for texture in [r16_uint, r16_float, alpha_like, unorm, half, wide] {
        gpu.destroy_texture(texture);
    }
    Ok(format!(
        "R8Unorm<->R8Uint, R16Float<->R16Uint and R16G16Float<->R16G16Unorm byte-exact both ways ({bytes} B), R32G32Float<->R16G16Float and the casts refused"
    ))
}

/// Internal raw bit-preserving `copy_texture` round trips between
/// single-aspect depth formats and equal-width colour formats (`D16Unorm` <->
/// `R16Unorm`/`R16Uint`/`R16Float`, `D32Float` <->
/// `R32Float`/`R32Uint`/`R32Sint`), both single-layer and 6-layer 2D arrays
/// (odd `5x3` extent), plus `R16Unorm`/`R16Uint` `STORAGE_IMAGE`
/// (`unordered_access`) alongside `copy_texture` and explicit refusals.
fn depth_color_copies(run: &Run<'_>) -> Result<String> {
    let gpu = run.gpu();
    let depth_usage = TextureUsage {
        depth_stencil: true,
        copy_source: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let color_usage = TextureUsage {
        sampled: true,
        copy_source: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let color_uav_usage = TextureUsage {
        unordered_access: true,
        ..color_usage
    };

    const W: u32 = 5;
    const H: u32 = 3;
    const LAYERS: u32 = 6;
    const BUF_BYTES: u64 = (H as u64) * (PITCH as u64);

    let upload = buffer(gpu, BUF_BYTES, COPY_SOURCE, MemoryClass::Upload)?;
    let readback = buffer(gpu, BUF_BYTES, BufferUsage::STAGING, MemoryClass::Readback)?;

    let single_sub = |tex, aspect, layer| TextureSubresource {
        texture: tex,
        subresource: SubresourceRange {
            aspect,
            base_mip: 0,
            mip_count: 1,
            base_layer: layer,
            layer_count: 1,
        },
        offset: Offset3::ZERO,
    };
    let range_of = |aspect, base_layer, layer_count| SubresourceRange {
        aspect,
        base_mip: 0,
        mip_count: 1,
        base_layer,
        layer_count,
    };
    let extent = Extent3::texture_2d(W, H);

    let pack = |raw: &[u8], bpp: usize| -> Vec<u8> {
        let row_bytes = (W as usize) * bpp;
        let mut buf = vec![0xA5u8; BUF_BYTES as usize];
        for r in 0..(H as usize) {
            buf[r * PITCH as usize..][..row_bytes]
                .copy_from_slice(&raw[r * row_bytes..(r + 1) * row_bytes]);
        }
        buf
    };
    let check_rows = |label: &str, got: &[u8], want: &[u8], bpp: usize| -> Result<()> {
        let row_bytes = (W as usize) * bpp;
        for r in 0..(H as usize) {
            let at = r * PITCH as usize;
            let expected = &want[r * row_bytes..(r + 1) * row_bytes];
            if let Some(byte) = first_difference(&got[at..at + row_bytes], expected) {
                return Err(anyhow!(
                    "{label} row {r} byte {byte}: got {:#04x}, expected {:#04x}",
                    got[at + byte],
                    expected[byte]
                ));
            }
        }
        Ok(())
    };

    let pairs = [
        (Format::D16Unorm, Format::R16Unorm, 2usize, true),
        (Format::D16Unorm, Format::R16Uint, 2usize, true),
        (Format::D16Unorm, Format::R16Float, 2usize, false),
        (Format::D32Float, Format::R32Float, 4usize, false),
        (Format::D32Float, Format::R32Uint, 4usize, false),
        (Format::D32Float, Format::R32Sint, 4usize, false),
    ];

    let mut uav_checked = Vec::new();
    let mut uav_skipped = Vec::new();

    for (depth_fmt, color_fmt, bpp, try_uav) in pairs {
        let c_usage = if try_uav {
            match gpu.create_texture(
                &TextureDesc::texture_2d(W, H, color_fmt, color_uav_usage).with_layers(1),
            ) {
                Ok(probe) => {
                    gpu.destroy_texture(probe);
                    uav_checked.push(format!("{color_fmt:?}"));
                    color_uav_usage
                }
                Err(GpuError::Unsupported(reason)) => {
                    uav_skipped.push(format!("{color_fmt:?} ({reason})"));
                    color_usage
                }
                Err(err) => return Err(anyhow!("{color_fmt:?} UAV probe: {err:?}")),
            }
        } else {
            color_usage
        };

        for layers in [1u32, LAYERS] {
            let depth_tex = match gpu.create_texture(
                &TextureDesc::texture_2d(W, H, depth_fmt, depth_usage).with_layers(layers),
            ) {
                Ok(tex) => tex,
                Err(GpuError::Unsupported(reason)) => {
                    gpu.destroy_buffer(readback);
                    gpu.destroy_buffer(upload);
                    return Ok(format!(
                        "SKIPPED: {depth_fmt:?} lacks transfer usage ({reason})"
                    ));
                }
                Err(err) => return Err(anyhow!("{depth_fmt:?} create: {err:?}")),
            };
            let color_in = gpu.create_texture(
                &TextureDesc::texture_2d(W, H, color_fmt, c_usage).with_layers(layers),
            )?;
            let color_out = gpu.create_texture(
                &TextureDesc::texture_2d(W, H, color_fmt, c_usage).with_layers(layers),
            )?;

            let layer_bytes = (W as usize) * (H as usize) * bpp;
            let mut seed =
                0xD16C_0001u32 ^ (depth_fmt as u32 * 31) ^ (color_fmt as u32 * 7) ^ layers;
            let mut layer_data: Vec<Vec<u8>> = Vec::with_capacity(layers as usize);
            for _ in 0..layers {
                let mut raw = Vec::with_capacity(layer_bytes);
                while raw.len() < layer_bytes {
                    let word = xorshift32(&mut seed).to_le_bytes();
                    let take = word.len().min(layer_bytes - raw.len());
                    raw.extend_from_slice(&word[..take]);
                }
                layer_data.push(raw);
            }

            // Upload each layer into color_in.
            for (l, raw) in layer_data.iter().enumerate() {
                let l = l as u32;
                fill(gpu, upload, &pack(raw, bpp))?;
                run.exec(CommandListKind::Graphics, |gpu, list| {
                    use ResourceState::{Common, CopyDest};
                    gpu.barriers(
                        list,
                        &[Barrier::texture(
                            color_in,
                            range_of(TextureAspect::Color, l, 1),
                            Common,
                            CopyDest,
                        )],
                    )?;
                    gpu.copy_buffer_to_texture(
                        list,
                        &BufferTextureCopy {
                            buffer: upload,
                            buffer_offset: 0,
                            row_pitch: PITCH,
                            slice_pitch: 0,
                            texture: single_sub(color_in, TextureAspect::Color, l),
                            extent,
                        },
                    )?;
                    gpu.barriers(
                        list,
                        &[Barrier::texture(
                            color_in,
                            range_of(TextureAspect::Color, l, 1),
                            CopyDest,
                            Common,
                        )],
                    )?;
                    Ok(())
                })?;
            }

            // All layers at once: color_in -> depth_tex -> color_out.
            let all_color = range_of(TextureAspect::Color, 0, layers);
            let all_depth = range_of(TextureAspect::Depth, 0, layers);
            run.exec(CommandListKind::Graphics, |gpu, list| {
                use ResourceState::{Common, CopyDest, CopySource};
                gpu.barriers(
                    list,
                    &[
                        Barrier::texture(color_in, all_color, Common, CopySource),
                        Barrier::texture(depth_tex, all_depth, Common, CopyDest),
                        Barrier::texture(color_out, all_color, Common, CopyDest),
                    ],
                )?;
                gpu.copy_texture(
                    list,
                    &TextureCopy {
                        src: TextureSubresource {
                            texture: color_in,
                            subresource: all_color,
                            offset: Offset3::ZERO,
                        },
                        dst: TextureSubresource {
                            texture: depth_tex,
                            subresource: all_depth,
                            offset: Offset3::ZERO,
                        },
                        extent,
                    },
                )?;
                gpu.barriers(
                    list,
                    &[Barrier::texture(depth_tex, all_depth, CopyDest, CopySource)],
                )?;
                gpu.copy_texture(
                    list,
                    &TextureCopy {
                        src: TextureSubresource {
                            texture: depth_tex,
                            subresource: all_depth,
                            offset: Offset3::ZERO,
                        },
                        dst: TextureSubresource {
                            texture: color_out,
                            subresource: all_color,
                            offset: Offset3::ZERO,
                        },
                        extent,
                    },
                )?;
                gpu.barriers(
                    list,
                    &[
                        Barrier::texture(color_in, all_color, CopySource, Common),
                        Barrier::texture(depth_tex, all_depth, CopySource, Common),
                        Barrier::texture(color_out, all_color, CopyDest, Common),
                    ],
                )?;
                Ok(())
            })?;

            // Read back every layer from both depth_tex and color_out.
            for (l, want) in layer_data.iter().enumerate() {
                let l = l as u32;
                for (tex, aspect, side) in [
                    (depth_tex, TextureAspect::Depth, "depth"),
                    (color_out, TextureAspect::Color, "color"),
                ] {
                    fill(gpu, readback, &vec![0xCDu8; BUF_BYTES as usize])?;
                    run.exec(CommandListKind::Graphics, |gpu, list| {
                        use ResourceState::{Common, CopyDest, CopySource};
                        let one = range_of(aspect, l, 1);
                        gpu.barriers(
                            list,
                            &[
                                Barrier::texture(tex, one, Common, CopySource),
                                Barrier::buffer(readback, Common, CopyDest),
                            ],
                        )?;
                        gpu.copy_texture_to_buffer(
                            list,
                            &BufferTextureCopy {
                                buffer: readback,
                                buffer_offset: 0,
                                row_pitch: PITCH,
                                slice_pitch: 0,
                                texture: single_sub(tex, aspect, l),
                                extent,
                            },
                        )?;
                        gpu.barriers(
                            list,
                            &[
                                Barrier::texture(tex, one, CopySource, Common),
                                Barrier::buffer(readback, CopyDest, Common),
                            ],
                        )?;
                        Ok(())
                    })?;
                    let got = read(gpu, readback, BUF_BYTES)?;
                    check_rows(
                        &format!("{color_fmt:?}<->{depth_fmt:?} ({layers}L) layer {l} {side}"),
                        &got,
                        want,
                        bpp,
                    )?;
                }
            }

            // Also verify direct depth->color upload path with a sub-range slice copy.
            if layers == LAYERS {
                let sub_c = range_of(TextureAspect::Color, 1, 2);
                let sub_d = range_of(TextureAspect::Depth, 3, 2);
                run.exec(CommandListKind::Graphics, |gpu, list| {
                    use ResourceState::{Common, CopyDest, CopySource};
                    gpu.barriers(
                        list,
                        &[
                            Barrier::texture(depth_tex, sub_d, Common, CopySource),
                            Barrier::texture(color_out, sub_c, Common, CopyDest),
                        ],
                    )?;
                    gpu.copy_texture(
                        list,
                        &TextureCopy {
                            src: TextureSubresource {
                                texture: depth_tex,
                                subresource: sub_d,
                                offset: Offset3::ZERO,
                            },
                            dst: TextureSubresource {
                                texture: color_out,
                                subresource: sub_c,
                                offset: Offset3::ZERO,
                            },
                            extent,
                        },
                    )?;
                    gpu.barriers(
                        list,
                        &[
                            Barrier::texture(depth_tex, sub_d, CopySource, Common),
                            Barrier::texture(color_out, sub_c, CopyDest, Common),
                        ],
                    )?;
                    Ok(())
                })?;
                for offset_l in 0..2u32 {
                    let dst_l = 1 + offset_l;
                    let src_l = (3 + offset_l) as usize;
                    fill(gpu, readback, &vec![0xEFu8; BUF_BYTES as usize])?;
                    run.exec(CommandListKind::Graphics, |gpu, list| {
                        use ResourceState::{Common, CopyDest, CopySource};
                        let one = range_of(TextureAspect::Color, dst_l, 1);
                        gpu.barriers(
                            list,
                            &[
                                Barrier::texture(color_out, one, Common, CopySource),
                                Barrier::buffer(readback, Common, CopyDest),
                            ],
                        )?;
                        gpu.copy_texture_to_buffer(
                            list,
                            &BufferTextureCopy {
                                buffer: readback,
                                buffer_offset: 0,
                                row_pitch: PITCH,
                                slice_pitch: 0,
                                texture: single_sub(color_out, TextureAspect::Color, dst_l),
                                extent,
                            },
                        )?;
                        gpu.barriers(
                            list,
                            &[
                                Barrier::texture(color_out, one, CopySource, Common),
                                Barrier::buffer(readback, CopyDest, Common),
                            ],
                        )?;
                        Ok(())
                    })?;
                    let got = read(gpu, readback, BUF_BYTES)?;
                    check_rows(
                        &format!("{depth_fmt:?}->{color_fmt:?} slice 3..5 -> 1..3 +{offset_l}"),
                        &got,
                        &layer_data[src_l],
                        bpp,
                    )?;
                }
            }

            gpu.destroy_texture(color_out);
            gpu.destroy_texture(color_in);
            gpu.destroy_texture(depth_tex);
        }
    }

    // Explicit refusals on VkHost::copy_texture.
    let d16 = gpu.create_texture(&TextureDesc::texture_2d(
        4,
        4,
        Format::D16Unorm,
        depth_usage,
    ))?;
    let r32 = gpu.create_texture(&TextureDesc::texture_2d(4, 4, Format::R32Uint, color_usage))?;
    let d32s8 = gpu.create_texture(&TextureDesc::texture_2d(
        4,
        4,
        Format::D32FloatS8Uint,
        depth_usage,
    ))?;
    let r32f = gpu.create_texture(&TextureDesc::texture_2d(
        4,
        4,
        Format::R32Float,
        color_usage,
    ))?;
    let d24s8 = match gpu.create_texture(&TextureDesc::texture_2d(
        4,
        4,
        Format::D24UnormS8Uint,
        depth_usage,
    )) {
        Ok(tex) => Some(tex),
        Err(GpuError::Unsupported(_)) => None,
        Err(err) => return Err(anyhow!("D24UnormS8Uint create: {err:?}")),
    };
    run.exec(CommandListKind::Graphics, |gpu, list| {
        let ext4 = Extent3::texture_2d(4, 4);
        refused(
            "D16Unorm->R32Uint",
            gpu.copy_texture(
                list,
                &TextureCopy {
                    src: single_sub(d16, TextureAspect::Depth, 0),
                    dst: single_sub(r32, TextureAspect::Color, 0),
                    extent: ext4,
                },
            ),
            GpuError::InvalidArgument("copy aspects differ"),
        )?;
        if let Some(d24s8) = d24s8 {
            refused(
                "D24UnormS8Uint->R32Uint",
                gpu.copy_texture(
                    list,
                    &TextureCopy {
                        src: single_sub(d24s8, TextureAspect::Depth, 0),
                        dst: single_sub(r32, TextureAspect::Color, 0),
                        extent: ext4,
                    },
                ),
                GpuError::InvalidArgument("copy aspects differ"),
            )?;
        }
        refused(
            "D32FloatS8Uint->R32Float",
            gpu.copy_texture(
                list,
                &TextureCopy {
                    src: single_sub(d32s8, TextureAspect::Depth, 0),
                    dst: single_sub(r32f, TextureAspect::Color, 0),
                    extent: ext4,
                },
            ),
            GpuError::InvalidArgument("copy aspects differ"),
        )?;
        Ok(())
    })?;
    if let Some(d24s8) = d24s8 {
        gpu.destroy_texture(d24s8);
    }
    gpu.destroy_texture(r32f);
    gpu.destroy_texture(d32s8);
    gpu.destroy_texture(r32);
    gpu.destroy_texture(d16);

    // MSAA refusal when device supports 4x on both D32Float and R32Uint.
    let msaa_note = match (
        gpu.create_texture(&TextureDesc {
            sample_count: 4,
            ..TextureDesc::texture_2d(4, 4, Format::D32Float, depth_usage)
        }),
        gpu.create_texture(&TextureDesc {
            sample_count: 4,
            ..TextureDesc::texture_2d(4, 4, Format::R32Uint, color_usage)
        }),
    ) {
        (Ok(d_msaa), Ok(r_msaa)) => {
            run.exec(CommandListKind::Graphics, |gpu, list| {
                refused(
                    "MSAA D32Float->R32Uint",
                    gpu.copy_texture(
                        list,
                        &TextureCopy {
                            src: single_sub(d_msaa, TextureAspect::Depth, 0),
                            dst: single_sub(r_msaa, TextureAspect::Color, 0),
                            extent: Extent3::texture_2d(4, 4),
                        },
                    ),
                    GpuError::InvalidArgument("multisampled depth-color copy"),
                )
            })?;
            gpu.destroy_texture(r_msaa);
            gpu.destroy_texture(d_msaa);
            "MSAA 4x refused"
        }
        (a, b) => {
            if let Ok(t) = a {
                gpu.destroy_texture(t);
            }
            if let Ok(t) = b {
                gpu.destroy_texture(t);
            }
            "MSAA 4x unavailable"
        }
    };

    gpu.destroy_buffer(readback);
    gpu.destroy_buffer(upload);
    let uav_note = if uav_skipped.is_empty() {
        format!("UAV {}", uav_checked.join("/"))
    } else {
        format!("UAV checked {:?} skipped {:?}", uav_checked, uav_skipped)
    };
    Ok(format!(
        "D16Unorm<->R16Unorm/R16Uint/R16Float and D32Float<->R32Float/R32Uint/R32Sint bit-exact both ways (5x3 1L + 6L + slice 3..5->1..3, {uav_note}), invalid pairs and {msaa_note}"
    ))
}

/// Size-compatible compressed <-> uncompressed `copy_texture` verification:
/// direct fast-path copies (`R32G32B32A32Uint` <-> `Bc3Unorm` + `Bc3UnormSrgb`,
/// `R32G32Uint` <-> `Bc1Unorm` with subrects, `R16G16B16A16Uint` <-> `Bc4Unorm`),
/// hardware BC3 decoding via `image_load`, partial-block tail mips (`1x1` <->
/// `2x2` / `1x1`) and `6x6` edge blocks via staging fallback, and named refusals.
fn block_copy_groups(run: &Run<'_>) -> Result<String> {
    let gpu = run.gpu();
    if !gpu.features().texture_compression_bc {
        return Ok("SKIPPED: device lacks textureCompressionBC".to_string());
    }

    let host = run.host;
    let unique_blocks = |mut seed: u32, count: usize, block_bytes: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(count * block_bytes);
        for _ in 0..(count * block_bytes / 4) {
            out.extend_from_slice(&xorshift32(&mut seed).to_le_bytes());
        }
        out
    };
    let mip_range = |mip: u32| SubresourceRange {
        aspect: TextureAspect::Color,
        base_mip: mip,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    };
    let tex_sub = |texture, mip, offset| TextureSubresource {
        texture,
        subresource: mip_range(mip),
        offset,
    };
    let buf_copy = |buf, texture, mip, extent| BufferTextureCopy {
        buffer: buf,
        buffer_offset: 0,
        row_pitch: PITCH,
        slice_pitch: 0,
        texture: tex_sub(texture, mip, Offset3::ZERO),
        extent,
    };
    let pack_rows = |blocks: &[u8], cols: usize, rows: usize, block_bytes: usize| -> Vec<u8> {
        let row_bytes = cols * block_bytes;
        let mut buf = vec![0xAB; rows * PITCH as usize];
        for r in 0..rows {
            buf[r * PITCH as usize..][..row_bytes]
                .copy_from_slice(&blocks[r * row_bytes..(r + 1) * row_bytes]);
        }
        buf
    };
    let check_rows = |what: &str,
                      got: &[u8],
                      want_blocks: &[u8],
                      cols: usize,
                      rows: usize,
                      block_bytes: usize|
     -> Result<()> {
        let row_bytes = cols * block_bytes;
        for r in 0..rows {
            let at = r * PITCH as usize;
            let want = &want_blocks[r * row_bytes..(r + 1) * row_bytes];
            if let Some(byte) = first_difference(&got[at..at + row_bytes], want) {
                return Err(anyhow!(
                    "{what} row {r} byte {byte}: got {:#04x}, expected {:#04x}",
                    got[at + byte],
                    want[byte]
                ));
            }
        }
        Ok(())
    };

    const BUF_BYTES: u64 = 4 * PITCH as u64;
    let upload = buffer(gpu, BUF_BYTES, COPY_SOURCE, MemoryClass::Upload)?;
    let readback = buffer(gpu, BUF_BYTES, BufferUsage::STAGING, MemoryClass::Readback)?;

    // Helper: upload `blocks` into `(src_tex, src_mip)` of extent `src_ext`,
    // `copy_texture` to `(dst_tex, dst_mip)` with `copy_ext`, read back
    // `(dst_tex, dst_mip)` of extent `dst_ext`, and compare every block byte.
    let copy_roundtrip = |label: &str,
                          src_tex: TextureId,
                          src_mip: u32,
                          src_ext: Extent3,
                          dst_tex: TextureId,
                          dst_mip: u32,
                          dst_ext: Extent3,
                          copy_ext: Extent3,
                          blocks: &[u8],
                          cols: usize,
                          rows: usize,
                          block_bytes: usize|
     -> Result<()> {
        fill(gpu, upload, &pack_rows(blocks, cols, rows, block_bytes))?;
        fill(gpu, readback, &vec![0xCD; BUF_BYTES as usize])?;
        run.exec(CommandListKind::Graphics, |gpu, list| {
            use ResourceState::{Common, CopyDest, CopySource};
            gpu.barriers(
                list,
                &[
                    Barrier::texture(src_tex, mip_range(src_mip), Common, CopyDest),
                    Barrier::texture(dst_tex, mip_range(dst_mip), Common, CopyDest),
                    Barrier::buffer(readback, Common, CopyDest),
                ],
            )?;
            gpu.copy_buffer_to_texture(list, &buf_copy(upload, src_tex, src_mip, src_ext))?;
            gpu.barriers(
                list,
                &[Barrier::texture(
                    src_tex,
                    mip_range(src_mip),
                    CopyDest,
                    CopySource,
                )],
            )?;
            gpu.copy_texture(
                list,
                &TextureCopy {
                    src: tex_sub(src_tex, src_mip, Offset3::ZERO),
                    dst: tex_sub(dst_tex, dst_mip, Offset3::ZERO),
                    extent: copy_ext,
                },
            )?;
            gpu.barriers(
                list,
                &[Barrier::texture(
                    dst_tex,
                    mip_range(dst_mip),
                    CopyDest,
                    CopySource,
                )],
            )?;
            gpu.copy_texture_to_buffer(list, &buf_copy(readback, dst_tex, dst_mip, dst_ext))?;
            gpu.barriers(
                list,
                &[
                    Barrier::texture(src_tex, mip_range(src_mip), CopySource, Common),
                    Barrier::texture(dst_tex, mip_range(dst_mip), CopySource, Common),
                    Barrier::buffer(readback, CopyDest, Common),
                ],
            )?;
            Ok(())
        })?;
        let got = read(gpu, readback, (rows as u64) * u64::from(PITCH))?;
        check_rows(label, &got, blocks, cols, rows, block_bytes)
    };

    // 1. 128-bit `R32G32B32A32Uint` (2x2) <-> `Bc3Unorm` (8x8) + `Bc3UnormSrgb` (8x8),
    // plus hardware BC3 decoding via `image_load` on the copied `Bc3Unorm`.
    let u128_2x2 = gpu.create_texture(
        &TextureDesc::texture_2d(2, 2, Format::R32G32B32A32Uint, TextureUsage::SAMPLED)
            .with_mips(2),
    )?;
    let bc3_8x8 = gpu.create_texture(
        &TextureDesc::texture_2d(8, 8, Format::Bc3Unorm, TextureUsage::SAMPLED).with_mips(4),
    )?;
    let bc3_srgb_8x8 = gpu.create_texture(&TextureDesc::texture_2d(
        8,
        8,
        Format::Bc3UnormSrgb,
        TextureUsage::SAMPLED,
    ))?;

    // Four distinct constant-colour BC3 blocks: red, green, blue, white.
    let bc3_blocks: Vec<u8> = [
        [
            0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0x00, 0xF8, 0x00, 0xF8, 0, 0, 0, 0,
        ],
        [
            0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0xE0, 0x07, 0xE0, 0x07, 0, 0, 0, 0,
        ],
        [
            0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0x1F, 0x00, 0x1F, 0x00, 0, 0, 0, 0,
        ],
        [
            0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0,
        ],
    ]
    .concat();
    copy_roundtrip(
        "R32G32B32A32Uint -> Bc3Unorm",
        u128_2x2,
        0,
        Extent3::texture_2d(2, 2),
        bc3_8x8,
        0,
        Extent3::texture_2d(8, 8),
        Extent3::texture_2d(2, 2),
        &bc3_blocks,
        2,
        2,
        16,
    )?;

    // Hardware decode check on the copied `Bc3Unorm` (8x8) via `image_load`.
    let module = load_module()?;
    let (signature, pipeline) = compute_pipeline(gpu, &module, LOAD_PUSH_DWORDS)?;
    let bc3_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(bc3_8x8, Format::Bc3Unorm))?;
    let table_bytes: Vec<u8> =
        TranslatedImageDescriptor::new(host.image_slot(bc3_view)?, FORMAT_RGBA8_UNORM, 8, 8)?
            .words()
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
    let shader_read = BufferUsage {
        shader_read: true,
        ..BufferUsage::NONE
    };
    let table_buf = buffer(
        gpu,
        table_bytes.len() as u64,
        shader_read,
        MemoryClass::Upload,
    )?;
    fill(gpu, table_buf, &table_bytes)?;
    let clear_buf = buffer(gpu, LOAD_OUTPUT_BYTES, COPY_SOURCE, MemoryClass::Upload)?;
    fill(gpu, clear_buf, &vec![0xCC; LOAD_OUTPUT_BYTES as usize])?;
    let output_buf = buffer(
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
    let out_rb = buffer(
        gpu,
        LOAD_OUTPUT_BYTES,
        BufferUsage::STAGING,
        MemoryClass::Readback,
    )?;
    fill(gpu, out_rb, &vec![0xCD; LOAD_OUTPUT_BYTES as usize])?;
    run.exec(CommandListKind::Compute, |gpu, list| {
        use ResourceState::{Common, CopyDest, CopySource, ShaderResource, UnorderedAccess};
        gpu.barriers(
            list,
            &[
                Barrier::texture(bc3_8x8, mip_range(0), Common, ShaderResource),
                Barrier::buffer(output_buf, Common, CopyDest),
                Barrier::buffer(out_rb, Common, CopyDest),
            ],
        )?;
        gpu.copy_buffer(
            list,
            &BufferCopy::new(
                BufferRange::new(clear_buf, 0, LOAD_OUTPUT_BYTES),
                output_buf,
                0,
            ),
        )?;
        gpu.barriers(
            list,
            &[Barrier::buffer(output_buf, CopyDest, UnorderedAccess)],
        )?;
        gpu.bind_compute_pipeline(list, pipeline)?;
        let push = [
            gpu.buffer_address(table_buf)?,
            gpu.buffer_address(output_buf)?,
        ];
        let dwords: Vec<u32> = push
            .into_iter()
            .flat_map(|addr| [addr as u32, (addr >> 32) as u32])
            .collect();
        gpu.set_root_constants(list, RootConstants::new(0, &dwords))?;
        gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;
        gpu.barriers(
            list,
            &[Barrier::buffer(output_buf, UnorderedAccess, CopySource)],
        )?;
        gpu.copy_buffer(
            list,
            &BufferCopy::new(
                BufferRange::new(output_buf, 0, LOAD_OUTPUT_BYTES),
                out_rb,
                0,
            ),
        )?;
        gpu.barriers(
            list,
            &[
                Barrier::texture(bc3_8x8, mip_range(0), ShaderResource, Common),
                Barrier::buffer(output_buf, CopySource, Common),
                Barrier::buffer(out_rb, CopyDest, Common),
            ],
        )?;
        Ok(())
    })?;
    let loaded = read(gpu, out_rb, LOAD_OUTPUT_BYTES)?;
    for tid in 0..LOAD_INVOCATIONS {
        let x = (tid & 7) as i32 - 2;
        let y = (tid >> 3) as i32 - 1;
        let want = if !(0..8).contains(&x) || !(0..8).contains(&y) {
            [0.0f32, 0.0, 0.0, 0.0]
        } else {
            match (x >= 4, y >= 4) {
                (false, false) => [1.0, 0.0, 0.0, 1.0],
                (true, false) => [0.0, 1.0, 0.0, 1.0],
                (false, true) => [0.0, 0.0, 1.0, 1.0],
                (true, true) => [1.0, 1.0, 1.0, 1.0],
            }
        }
        .map(f32::to_bits);
        let at = tid as usize * 16;
        let got = [
            u32::from_le_bytes(loaded[at..at + 4].try_into().unwrap()),
            u32::from_le_bytes(loaded[at + 4..at + 8].try_into().unwrap()),
            u32::from_le_bytes(loaded[at + 8..at + 12].try_into().unwrap()),
            u32::from_le_bytes(loaded[at + 12..at + 16].try_into().unwrap()),
        ];
        ensure!(
            got == want,
            "Bc3Unorm block-copy image_load tid {tid} ({x},{y}): got {got:?}, expected {want:?}"
        );
    }
    gpu.destroy_buffer(out_rb);
    gpu.destroy_buffer(output_buf);
    gpu.destroy_buffer(clear_buf);
    gpu.destroy_buffer(table_buf);
    gpu.destroy_texture_view(bc3_view);
    gpu.destroy_compute_pipeline(pipeline);
    gpu.destroy_root_signature(signature);

    // 2. Reverse 128-bit `Bc3Unorm` -> `R32G32B32A32Uint` + `Bc3UnormSrgb` both ways.
    copy_roundtrip(
        "Bc3Unorm -> R32G32B32A32Uint",
        bc3_8x8,
        0,
        Extent3::texture_2d(8, 8),
        u128_2x2,
        0,
        Extent3::texture_2d(2, 2),
        Extent3::texture_2d(8, 8),
        &unique_blocks(0x1122_3344, 4, 16),
        2,
        2,
        16,
    )?;
    copy_roundtrip(
        "R32G32B32A32Uint -> Bc3UnormSrgb",
        u128_2x2,
        0,
        Extent3::texture_2d(2, 2),
        bc3_srgb_8x8,
        0,
        Extent3::texture_2d(8, 8),
        Extent3::texture_2d(2, 2),
        &unique_blocks(0x2233_4455, 4, 16),
        2,
        2,
        16,
    )?;
    copy_roundtrip(
        "Bc3UnormSrgb -> R32G32B32A32Uint",
        bc3_srgb_8x8,
        0,
        Extent3::texture_2d(8, 8),
        u128_2x2,
        0,
        Extent3::texture_2d(2, 2),
        Extent3::texture_2d(8, 8),
        &unique_blocks(0x3344_5566, 4, 16),
        2,
        2,
        16,
    )?;

    // 3. 64-bit `R32G32Uint` (4x2) <-> `Bc1Unorm` (16x8) + subrect copy, and
    // `R16G16B16A16Uint` (2x2) <-> `Bc4Unorm` (8x8).
    let u64_4x2 = gpu.create_texture(&TextureDesc::texture_2d(
        4,
        2,
        Format::R32G32Uint,
        TextureUsage::SAMPLED,
    ))?;
    let bc1_16x8 = gpu.create_texture(&TextureDesc::texture_2d(
        16,
        8,
        Format::Bc1Unorm,
        TextureUsage::SAMPLED,
    ))?;
    copy_roundtrip(
        "R32G32Uint -> Bc1Unorm",
        u64_4x2,
        0,
        Extent3::texture_2d(4, 2),
        bc1_16x8,
        0,
        Extent3::texture_2d(16, 8),
        Extent3::texture_2d(4, 2),
        &unique_blocks(0x4455_6677, 8, 8),
        4,
        2,
        8,
    )?;

    // Subrect `Bc1Unorm` (16x8) -> `R32G32Uint` (4x2): copy 2x1 blocks at (4,4) -> (1,1).
    let sentinel_64 = unique_blocks(0xAAAA_0001, 8, 8);
    let patch_64 = unique_blocks(0xBBBB_0002, 8, 8);
    let upload_patch = buffer(gpu, BUF_BYTES, COPY_SOURCE, MemoryClass::Upload)?;
    fill(gpu, upload, &pack_rows(&sentinel_64, 4, 2, 8))?;
    fill(gpu, upload_patch, &pack_rows(&patch_64, 4, 2, 8))?;
    fill(gpu, readback, &vec![0xCD; BUF_BYTES as usize])?;
    run.exec(CommandListKind::Graphics, |gpu, list| {
        use ResourceState::{Common, CopyDest, CopySource};
        gpu.barriers(
            list,
            &[
                Barrier::texture(u64_4x2, mip_range(0), Common, CopyDest),
                Barrier::texture(bc1_16x8, mip_range(0), Common, CopyDest),
                Barrier::buffer(readback, Common, CopyDest),
            ],
        )?;
        gpu.copy_buffer_to_texture(
            list,
            &buf_copy(upload, u64_4x2, 0, Extent3::texture_2d(4, 2)),
        )?;
        gpu.copy_buffer_to_texture(
            list,
            &buf_copy(upload_patch, bc1_16x8, 0, Extent3::texture_2d(16, 8)),
        )?;
        gpu.barriers(
            list,
            &[
                Barrier::texture(bc1_16x8, mip_range(0), CopyDest, CopySource),
                Barrier::texture(u64_4x2, mip_range(0), CopyDest, CopyDest),
            ],
        )?;
        gpu.copy_texture(
            list,
            &TextureCopy {
                src: tex_sub(bc1_16x8, 0, Offset3::new(4, 4, 0)),
                dst: tex_sub(u64_4x2, 0, Offset3::new(1, 1, 0)),
                extent: Extent3::texture_2d(8, 4),
            },
        )?;
        gpu.barriers(
            list,
            &[Barrier::texture(
                u64_4x2,
                mip_range(0),
                CopyDest,
                CopySource,
            )],
        )?;
        gpu.copy_texture_to_buffer(
            list,
            &buf_copy(readback, u64_4x2, 0, Extent3::texture_2d(4, 2)),
        )?;
        gpu.barriers(
            list,
            &[
                Barrier::texture(u64_4x2, mip_range(0), CopySource, Common),
                Barrier::texture(bc1_16x8, mip_range(0), CopySource, Common),
                Barrier::buffer(readback, CopyDest, Common),
            ],
        )?;
        Ok(())
    })?;
    let mut expected_subrect = sentinel_64.clone();
    expected_subrect[5 * 8..7 * 8].copy_from_slice(&patch_64[5 * 8..7 * 8]);
    let got_subrect = read(gpu, readback, 2 * u64::from(PITCH))?;
    check_rows(
        "Bc1Unorm -> R32G32Uint subrect",
        &got_subrect,
        &expected_subrect,
        4,
        2,
        8,
    )?;
    gpu.destroy_buffer(upload_patch);

    let u64_16_2x2 = gpu.create_texture(&TextureDesc::texture_2d(
        2,
        2,
        Format::R16G16B16A16Uint,
        TextureUsage::SAMPLED,
    ))?;
    let bc4_8x8 = gpu.create_texture(&TextureDesc::texture_2d(
        8,
        8,
        Format::Bc4Unorm,
        TextureUsage::SAMPLED,
    ))?;
    copy_roundtrip(
        "R16G16B16A16Uint -> Bc4Unorm",
        u64_16_2x2,
        0,
        Extent3::texture_2d(2, 2),
        bc4_8x8,
        0,
        Extent3::texture_2d(8, 8),
        Extent3::texture_2d(2, 2),
        &unique_blocks(0x5566_7788, 4, 8),
        2,
        2,
        8,
    )?;
    copy_roundtrip(
        "Bc4Unorm -> R16G16B16A16Uint",
        bc4_8x8,
        0,
        Extent3::texture_2d(8, 8),
        u64_16_2x2,
        0,
        Extent3::texture_2d(2, 2),
        Extent3::texture_2d(8, 8),
        &unique_blocks(0x6677_8899, 4, 8),
        2,
        2,
        8,
    )?;

    // 4. Tail mips (1x1 <-> 2x2 and 1x1 <-> 1x1) and 6x6 non-multiple-of-4 edge blocks.
    copy_roundtrip(
        "tail mip 1x1 R32G32B32A32Uint -> 2x2 Bc3Unorm",
        u128_2x2,
        1,
        Extent3::texture_2d(1, 1),
        bc3_8x8,
        2,
        Extent3::texture_2d(2, 2),
        Extent3::texture_2d(1, 1),
        &unique_blocks(0x7788_99AA, 1, 16),
        1,
        1,
        16,
    )?;
    copy_roundtrip(
        "tail mip 2x2 Bc3Unorm -> 1x1 R32G32B32A32Uint",
        bc3_8x8,
        2,
        Extent3::texture_2d(2, 2),
        u128_2x2,
        1,
        Extent3::texture_2d(1, 1),
        Extent3::texture_2d(2, 2),
        &unique_blocks(0x8899_AABB, 1, 16),
        1,
        1,
        16,
    )?;
    copy_roundtrip(
        "tail mip 1x1 R32G32B32A32Uint -> 1x1 Bc3Unorm",
        u128_2x2,
        1,
        Extent3::texture_2d(1, 1),
        bc3_8x8,
        3,
        Extent3::texture_2d(1, 1),
        Extent3::texture_2d(1, 1),
        &unique_blocks(0x99AA_BBCC, 1, 16),
        1,
        1,
        16,
    )?;
    copy_roundtrip(
        "tail mip 1x1 Bc3Unorm -> 1x1 R32G32B32A32Uint",
        bc3_8x8,
        3,
        Extent3::texture_2d(1, 1),
        u128_2x2,
        1,
        Extent3::texture_2d(1, 1),
        Extent3::texture_2d(1, 1),
        &unique_blocks(0xAABB_CCDD, 1, 16),
        1,
        1,
        16,
    )?;

    let u64_1x1 = gpu.create_texture(&TextureDesc::texture_2d(
        1,
        1,
        Format::R32G32Uint,
        TextureUsage::SAMPLED,
    ))?;
    let bc1_2x2 = gpu.create_texture(&TextureDesc::texture_2d(
        2,
        2,
        Format::Bc1Unorm,
        TextureUsage::SAMPLED,
    ))?;
    copy_roundtrip(
        "tail mip 1x1 R32G32Uint -> 2x2 Bc1Unorm",
        u64_1x1,
        0,
        Extent3::texture_2d(1, 1),
        bc1_2x2,
        0,
        Extent3::texture_2d(2, 2),
        Extent3::texture_2d(1, 1),
        &unique_blocks(0xBBCC_DDEE, 1, 8),
        1,
        1,
        8,
    )?;
    copy_roundtrip(
        "tail mip 2x2 Bc1Unorm -> 1x1 R32G32Uint",
        bc1_2x2,
        0,
        Extent3::texture_2d(2, 2),
        u64_1x1,
        0,
        Extent3::texture_2d(1, 1),
        Extent3::texture_2d(2, 2),
        &unique_blocks(0xCCDD_EEFF, 1, 8),
        1,
        1,
        8,
    )?;

    let bc3_6x6 = gpu.create_texture(&TextureDesc::texture_2d(
        6,
        6,
        Format::Bc3Unorm,
        TextureUsage::SAMPLED,
    ))?;
    copy_roundtrip(
        "edge 2x2 R32G32B32A32Uint -> 6x6 Bc3Unorm",
        u128_2x2,
        0,
        Extent3::texture_2d(2, 2),
        bc3_6x6,
        0,
        Extent3::texture_2d(6, 6),
        Extent3::texture_2d(2, 2),
        &unique_blocks(0xDDEE_FF00, 4, 16),
        2,
        2,
        16,
    )?;
    // Single edge block copy (1,1) -> (4,4) leaving (0,0), (1,0), (0,1) intact.
    let base_6x6 = unique_blocks(0xDEAD_0001, 4, 16);
    let edge_2x2 = unique_blocks(0xBEEF_0002, 4, 16);
    let upload_edge = buffer(gpu, BUF_BYTES, COPY_SOURCE, MemoryClass::Upload)?;
    fill(gpu, upload, &pack_rows(&base_6x6, 2, 2, 16))?;
    fill(gpu, upload_edge, &pack_rows(&edge_2x2, 2, 2, 16))?;
    fill(gpu, readback, &vec![0xCD; BUF_BYTES as usize])?;
    run.exec(CommandListKind::Graphics, |gpu, list| {
        use ResourceState::{Common, CopyDest, CopySource};
        gpu.barriers(
            list,
            &[
                Barrier::texture(bc3_6x6, mip_range(0), Common, CopyDest),
                Barrier::texture(u128_2x2, mip_range(0), Common, CopyDest),
                Barrier::buffer(readback, Common, CopyDest),
            ],
        )?;
        gpu.copy_buffer_to_texture(
            list,
            &buf_copy(upload, bc3_6x6, 0, Extent3::texture_2d(6, 6)),
        )?;
        gpu.copy_buffer_to_texture(
            list,
            &buf_copy(upload_edge, u128_2x2, 0, Extent3::texture_2d(2, 2)),
        )?;
        gpu.barriers(
            list,
            &[
                Barrier::texture(u128_2x2, mip_range(0), CopyDest, CopySource),
                Barrier::texture(bc3_6x6, mip_range(0), CopyDest, CopyDest),
            ],
        )?;
        gpu.copy_texture(
            list,
            &TextureCopy {
                src: tex_sub(u128_2x2, 0, Offset3::new(1, 1, 0)),
                dst: tex_sub(bc3_6x6, 0, Offset3::new(4, 4, 0)),
                extent: Extent3::texture_2d(1, 1),
            },
        )?;
        gpu.barriers(
            list,
            &[Barrier::texture(
                bc3_6x6,
                mip_range(0),
                CopyDest,
                CopySource,
            )],
        )?;
        gpu.copy_texture_to_buffer(
            list,
            &buf_copy(readback, bc3_6x6, 0, Extent3::texture_2d(6, 6)),
        )?;
        gpu.barriers(
            list,
            &[
                Barrier::texture(bc3_6x6, mip_range(0), CopySource, Common),
                Barrier::texture(u128_2x2, mip_range(0), CopySource, Common),
                Barrier::buffer(readback, CopyDest, Common),
            ],
        )?;
        Ok(())
    })?;
    let mut expected_6x6 = base_6x6.clone();
    expected_6x6[3 * 16..4 * 16].copy_from_slice(&edge_2x2[3 * 16..4 * 16]);
    let got_6x6 = read(gpu, readback, 2 * u64::from(PITCH))?;
    check_rows(
        "edge block (1,1) -> 6x6 (4,4)",
        &got_6x6,
        &expected_6x6,
        2,
        2,
        16,
    )?;
    gpu.destroy_buffer(upload_edge);

    copy_roundtrip(
        "edge 6x6 Bc3Unorm -> 2x2 R32G32B32A32Uint",
        bc3_6x6,
        0,
        Extent3::texture_2d(6, 6),
        u128_2x2,
        0,
        Extent3::texture_2d(2, 2),
        Extent3::texture_2d(6, 6),
        &unique_blocks(0xEEFF_0011, 4, 16),
        2,
        2,
        16,
    )?;

    // 5. Named refusals before recording (0 validation errors).
    let bc1_8x8 = gpu.create_texture(&TextureDesc::texture_2d(
        8,
        8,
        Format::Bc1Unorm,
        TextureUsage::SAMPLED,
    ))?;
    let u64_2x2 = gpu.create_texture(&TextureDesc::texture_2d(
        2,
        2,
        Format::R32G32Uint,
        TextureUsage::SAMPLED,
    ))?;
    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    gpu.begin_command_list(list)?;
    let incompatible = GpuError::InvalidArgument("copy formats are incompatible");
    refused(
        "Bc1Unorm -> R32G32B32A32Uint",
        gpu.copy_texture(
            list,
            &TextureCopy {
                src: tex_sub(bc1_8x8, 0, Offset3::ZERO),
                dst: tex_sub(u128_2x2, 0, Offset3::ZERO),
                extent: Extent3::texture_2d(8, 8),
            },
        ),
        incompatible,
    )?;
    refused(
        "R32G32B32A32Uint -> Bc1Unorm",
        gpu.copy_texture(
            list,
            &TextureCopy {
                src: tex_sub(u128_2x2, 0, Offset3::ZERO),
                dst: tex_sub(bc1_8x8, 0, Offset3::ZERO),
                extent: Extent3::texture_2d(2, 2),
            },
        ),
        incompatible,
    )?;
    refused(
        "Bc3Unorm -> R32G32Uint",
        gpu.copy_texture(
            list,
            &TextureCopy {
                src: tex_sub(bc3_8x8, 0, Offset3::ZERO),
                dst: tex_sub(u64_2x2, 0, Offset3::ZERO),
                extent: Extent3::texture_2d(8, 8),
            },
        ),
        incompatible,
    )?;
    refused(
        "R32G32Uint -> Bc3Unorm",
        gpu.copy_texture(
            list,
            &TextureCopy {
                src: tex_sub(u64_2x2, 0, Offset3::ZERO),
                dst: tex_sub(bc3_8x8, 0, Offset3::ZERO),
                extent: Extent3::texture_2d(2, 2),
            },
        ),
        incompatible,
    )?;
    refused(
        "Bc1Unorm -> Bc4Unorm",
        gpu.copy_texture(
            list,
            &TextureCopy {
                src: tex_sub(bc1_8x8, 0, Offset3::ZERO),
                dst: tex_sub(bc4_8x8, 0, Offset3::ZERO),
                extent: Extent3::texture_2d(8, 8),
            },
        ),
        incompatible,
    )?;
    refused(
        "R32G32Uint -> R16G16B16A16Uint",
        gpu.copy_texture(
            list,
            &TextureCopy {
                src: tex_sub(u64_2x2, 0, Offset3::ZERO),
                dst: tex_sub(u64_16_2x2, 0, Offset3::ZERO),
                extent: Extent3::texture_2d(2, 2),
            },
        ),
        incompatible,
    )?;
    refused(
        "R32G32B32A32Uint -> Bc3Unorm unaligned dstOffset",
        gpu.copy_texture(
            list,
            &TextureCopy {
                src: tex_sub(u128_2x2, 1, Offset3::ZERO),
                dst: tex_sub(bc3_8x8, 0, Offset3::new(2, 0, 0)),
                extent: Extent3::texture_2d(1, 1),
            },
        ),
        GpuError::InvalidArgument("block-compressed copy offset is not block-aligned"),
    )?;
    refused(
        "Bc3Unorm -> R32G32B32A32Uint unaligned extent",
        gpu.copy_texture(
            list,
            &TextureCopy {
                src: tex_sub(bc3_8x8, 0, Offset3::ZERO),
                dst: tex_sub(u128_2x2, 0, Offset3::ZERO),
                extent: Extent3::texture_2d(2, 2),
            },
        ),
        GpuError::InvalidArgument("block-compressed copy extent is not block-aligned"),
    )?;
    refused(
        "R32G32B32A32Uint -> Bc3Unorm mip 2 out-of-range",
        gpu.copy_texture(
            list,
            &TextureCopy {
                src: tex_sub(u128_2x2, 0, Offset3::ZERO),
                dst: tex_sub(bc3_8x8, 2, Offset3::ZERO),
                extent: Extent3::texture_2d(2, 1),
            },
        ),
        GpuError::OutOfRange,
    )?;
    gpu.end_command_list(list)?;
    gpu.destroy_command_list(list);

    let cast = GpuError::InvalidArgument("view format is incompatible with the texture");
    refused(
        "Bc3Unorm view of R32G32B32A32Uint",
        gpu.create_texture_view(&TextureViewDesc::level_zero(u128_2x2, Format::Bc3Unorm)),
        cast,
    )?;
    refused(
        "R32G32B32A32Uint view of Bc3Unorm",
        gpu.create_texture_view(&TextureViewDesc::level_zero(
            bc3_8x8,
            Format::R32G32B32A32Uint,
        )),
        cast,
    )?;

    for texture in [
        u64_2x2,
        bc1_8x8,
        bc3_6x6,
        bc1_2x2,
        u64_1x1,
        bc4_8x8,
        u64_16_2x2,
        bc1_16x8,
        u64_4x2,
        bc3_srgb_8x8,
        bc3_8x8,
        u128_2x2,
    ] {
        gpu.destroy_texture(texture);
    }
    gpu.destroy_buffer(readback);
    gpu.destroy_buffer(upload);
    Ok("128-bit R32G32B32A32Uint<->Bc3Unorm/Srgb (incl. image_load), 64-bit R32G32Uint<->Bc1Unorm (subrect) & R16G16B16A16Uint<->Bc4Unorm, 1x1<->2x2/1x1 tail mips, 2x2<->6x6 edge blocks byte-exact, refusals clean".to_string())
}

// â”€â”€ every mapped format and usage â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

/// Each mapped format with each usage on its own: created exactly when the
/// device's format features carry it, else refused as `"texture format
/// usage: <Format> <usage>"`.
fn usage_matrix(run: &Run<'_>, physical: &Physical) -> Result<String> {
    use vk::FormatFeatureFlags as F;
    let gpu = run.gpu();
    let usages: [(&str, F, fn(&mut TextureUsage)); 6] = [
        ("sampled", F::SAMPLED_IMAGE, |usage| usage.sampled = true),
        ("render target", F::COLOR_ATTACHMENT, |usage| {
            usage.render_target = true
        }),
        ("depth stencil", F::DEPTH_STENCIL_ATTACHMENT, |usage| {
            usage.depth_stencil = true
        }),
        ("storage", F::STORAGE_IMAGE, |usage| {
            usage.unordered_access = true
        }),
        ("copy source", F::TRANSFER_SRC, |usage| {
            usage.copy_source = true
        }),
        ("copy destination", F::TRANSFER_DST, |usage| {
            usage.copy_dest = true
        }),
    ];
    let (mut accepted, mut refusals) = (0, Vec::new());
    // `A8Unorm` is the one format whose answer is the host's own reported
    // rule (`a8_rule` holds that rule to the device's features): sampling
    // there also needs linear filtering.
    let a8 = usage_list(gpu.features().a8.native);
    for (format, _) in MAPPED {
        if format.is_block_compressed() && !gpu.features().texture_compression_bc {
            for (_, _, set) in usages {
                let mut usage = TextureUsage::NONE;
                set(&mut usage);
                let desc = TextureDesc::texture_2d(4, 4, format, usage);
                if !(usage.depth_stencil || (usage.render_target && format.is_depth())) {
                    refused(
                        "missing BC feature",
                        gpu.create_texture(&desc),
                        GpuError::Unsupported("texture compression bc"),
                    )?;
                }
            }
            refusals.push(format!("{format:?} (no BC feature)"));
            continue;
        }
        for (index, (name, feature, set)) in usages.into_iter().enumerate() {
            // A depth usage on a colour format and a colour attachment on a
            // depth format are not textures at all, whatever the device says.
            let depth_usage = name == "depth stencil";
            if (depth_usage && !format.is_depth()) || (name == "render target" && format.is_depth())
            {
                continue;
            }
            let mut usage = TextureUsage::NONE;
            set(&mut usage);
            let desc = TextureDesc::texture_2d(4, 4, format, usage);
            // (#328) An sRGB/linear pair lets the partner carry a usage a view
            // exercises (sampling, a colour attachment, storage): the image is
            // created mutable-format and extended-usage. A copy acts on the
            // image itself, so a transfer usage is the format's own.
            // View-only mutable pairs (such as `R32Uint <-> R9G9B9E5Ufloat`)
            // never borrow creation usages from their partner.
            let is_srgb_partner = |a: Format, b: Format| {
                matches!(
                    (a, b),
                    (Format::R8G8B8A8Unorm, Format::R8G8B8A8UnormSrgb)
                        | (Format::R8G8B8A8UnormSrgb, Format::R8G8B8A8Unorm)
                        | (Format::B8G8R8A8Unorm, Format::B8G8R8A8UnormSrgb)
                        | (Format::B8G8R8A8UnormSrgb, Format::B8G8R8A8Unorm)
                        | (Format::Bc1Unorm, Format::Bc1UnormSrgb)
                        | (Format::Bc1UnormSrgb, Format::Bc1Unorm)
                        | (Format::Bc2Unorm, Format::Bc2UnormSrgb)
                        | (Format::Bc2UnormSrgb, Format::Bc2Unorm)
                        | (Format::Bc3Unorm, Format::Bc3UnormSrgb)
                        | (Format::Bc3UnormSrgb, Format::Bc3Unorm)
                        | (Format::Bc7Unorm, Format::Bc7UnormSrgb)
                        | (Format::Bc7UnormSrgb, Format::Bc7Unorm)
                )
            };
            let partner_carries = || {
                matches!(name, "sampled" | "render target" | "storage")
                    && MAPPED.iter().any(|&(other, _)| {
                        is_srgb_partner(format, other) && physical.features(other).contains(feature)
                    })
            };
            let own = physical.features(format).contains(feature);
            let via_partner = format != Format::A8Unorm && !own && partner_carries();
            let offered = if format == Format::A8Unorm {
                a8[index].0
            } else {
                own || via_partner
            };
            let expected = format!("texture format usage: {format:?} {name}");
            match (gpu.create_texture(&desc), offered) {
                (Ok(texture), true) => {
                    accepted += 1;
                    gpu.destroy_texture(texture);
                }
                (Err(GpuError::Unsupported(what)), false) if what == expected => {
                    refusals.push(format!("{format:?} {name}"));
                }
                // A driver that will not extend an image's usage to the
                // partner's view keeps the format's own refusal.
                (Err(GpuError::Unsupported(what)), true) if what == expected && via_partner => {
                    refusals.push(format!("{format:?} {name} (partner usage not extended)"));
                }
                (Ok(_), false) => {
                    return Err(anyhow!(
                        "{format:?} with {name} was created, but the device lacks {feature:?}"
                    ))
                }
                (other, offered) => {
                    return Err(anyhow!(
                        "{format:?} with {name}: the device {} {feature:?}, create_texture answered {other:?}, expected {}",
                        if offered { "has" } else { "lacks" },
                        if offered { "success" } else { expected.as_str() },
                    ))
                }
            }
        }
    }
    let refused = if refusals.is_empty() {
        "none refused".to_string()
    } else {
        format!("refused: {}", refusals.join(", "))
    };
    Ok(format!(
        "{} formats, {accepted} created exactly where the device has the feature, {refused}",
        MAPPED.len()
    ))
}

// â”€â”€ named refusals â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

fn refusals(run: &Run<'_>, rule: &A8Support) -> Result<String> {
    let gpu = run.gpu();
    let host = run.host;
    let float = |components| spirv::Output {
        float: true,
        components,
    };
    let uint = |components| spirv::Output {
        float: false,
        components,
    };
    let signature = draw_signature(gpu)?;
    let output = GpuError::Unsupported("render target output");
    let pipeline = |output, target| draw_pipeline(gpu, signature, output, target);

    // The pipelines the outputs are right for are accepted.
    for (output, format) in [
        (uint(4), Format::R8Uint),
        (uint(1), Format::R8Uint),
        (uint(4), Format::R16Uint),
        (uint(1), Format::R16Uint),
        (float(2), Format::R32G32Float),
        (float(2), Format::R16G16Unorm),
        (float(4), Format::R16G16Unorm),
    ] {
        let created = pipeline(output, RenderTargetState::new(format))
            .map_err(|error| anyhow!("{output:?} at {format:?}: {error:?}"))?;
        gpu.destroy_graphics_pipeline(created);
    }

    refused(
        "a float output at R8Uint",
        pipeline(float(4), RenderTargetState::new(Format::R8Uint)),
        output,
    )?;
    refused(
        "a one-component float output at R8Uint",
        pipeline(float(1), RenderTargetState::new(Format::R8Uint)),
        output,
    )?;
    refused(
        "a float output at R16Uint",
        pipeline(float(4), RenderTargetState::new(Format::R16Uint)),
        output,
    )?;
    refused(
        "a one-component float output at R16Uint",
        pipeline(float(1), RenderTargetState::new(Format::R16Uint)),
        output,
    )?;
    refused(
        "an integer output at R32G32Float",
        pipeline(uint(4), RenderTargetState::new(Format::R32G32Float)),
        output,
    )?;
    refused(
        "a one-component output at R32G32Float",
        pipeline(float(1), RenderTargetState::new(Format::R32G32Float)),
        output,
    )?;
    refused(
        "a one-component output at R16G16Unorm",
        pipeline(float(1), RenderTargetState::new(Format::R16G16Unorm)),
        output,
    )?;
    refused(
        "an R8Uint blend",
        pipeline(
            uint(4),
            RenderTargetState::new(Format::R8Uint).with_blend(BlendState::alpha()),
        ),
        GpuError::Unsupported("render target blend"),
    )?;
    refused(
        "an R16Uint blend",
        pipeline(
            uint(4),
            RenderTargetState::new(Format::R16Uint).with_blend(BlendState::alpha()),
        ),
        GpuError::Unsupported("render target blend"),
    )?;

    // Integer and stencil-only views are accepted in RFC 0005 sampled slots,
    // while combined DepthStencil views remain refused as `"texture slot format"`.
    for format in [Format::R8Uint, Format::R16Uint, Format::R32Sint] {
        let texture = gpu.create_texture(&TextureDesc::texture_2d(
            4,
            4,
            format,
            TextureUsage::SAMPLED,
        ))?;
        let view = gpu.create_texture_view(&TextureViewDesc::level_zero(texture, format))?;
        let slot = host.image_slot(view)?;
        ensure!(slot > 0, "{format:?} image slot was 0");
        gpu.destroy_texture_view(view);
        gpu.destroy_texture(texture);
    }
    let ds_tex = gpu.create_texture(&TextureDesc::texture_2d(
        4,
        4,
        Format::D32FloatS8Uint,
        TextureUsage::SAMPLED,
    ))?;
    let ds_combined =
        gpu.create_texture_view(&TextureViewDesc::level_zero(ds_tex, Format::D32FloatS8Uint))?;
    let ds_stencil = gpu.create_texture_view(&TextureViewDesc {
        aspect: TextureAspect::Stencil,
        ..TextureViewDesc::level_zero(ds_tex, Format::D32FloatS8Uint)
    })?;
    let stencil_slot = host.image_slot(ds_stencil)?;
    ensure!(stencil_slot > 0, "stencil image slot was 0");
    refused(
        "a combined DepthStencil image slot",
        host.image_slot(ds_combined),
        GpuError::Unsupported("texture slot format"),
    )?;
    gpu.destroy_texture_view(ds_stencil);
    gpu.destroy_texture_view(ds_combined);
    gpu.destroy_texture(ds_tex);

    // A8 (F2a): a two-component output at an A8 target, and the other outputs
    // the A8 target cannot take. A host whose rule has no native render
    // target refuses the target itself before it looks at the output.
    let a8_target = RenderTargetState::new(Format::A8Unorm);
    let a8_refusal = if rule.native.render_target || rule.fallback {
        let created = pipeline(float(4), a8_target)
            .map_err(|error| anyhow!("a four-component float output at A8Unorm: {error:?}"))?;
        gpu.destroy_graphics_pipeline(created);
        output
    } else {
        GpuError::Unsupported("render target format")
    };
    refused(
        "a two-component output at A8Unorm",
        pipeline(float(2), a8_target),
        a8_refusal,
    )?;
    refused(
        "a one-component output at A8Unorm",
        pipeline(float(1), a8_target),
        a8_refusal,
    )?;
    refused(
        "an integer output at A8Unorm",
        pipeline(uint(4), a8_target),
        a8_refusal,
    )?;
    gpu.destroy_root_signature(signature);

    // An `A8Unorm` view of an `R8Unorm` texture is refused as the other
    // typeless-group casts are, and so is the reverse and an A8 <-> R8 copy.
    let cast = GpuError::InvalidArgument("view format is incompatible with the texture");
    let desc = |format| TextureDesc::texture_2d(WIDTH, HEIGHT, format, TextureUsage::SAMPLED);
    let r8 = gpu.create_texture(&desc(Format::R8Unorm))?;
    refused(
        "an A8Unorm view of an R8Unorm texture",
        gpu.create_texture_view(&TextureViewDesc::level_zero(r8, Format::A8Unorm)),
        cast,
    )?;
    // Reachable whenever the rule gives a sampled A8 texture a path, native
    // or fallback.
    let copies = if rule.path(&desc(Format::A8Unorm)).is_some() {
        let a8 = gpu.create_texture(&desc(Format::A8Unorm))?;
        refused(
            "an R8Unorm view of an A8Unorm texture",
            gpu.create_texture_view(&TextureViewDesc::level_zero(a8, Format::R8Unorm)),
            cast,
        )?;
        run.exec(CommandListKind::Graphics, |gpu, list| {
            let copy = |src, dst| TextureCopy {
                src: TextureSubresource::whole(src, TextureAspect::Color),
                dst: TextureSubresource::whole(dst, TextureAspect::Color),
                extent: Extent3::texture_2d(WIDTH, HEIGHT),
            };
            let incompatible = GpuError::InvalidArgument("copy formats are incompatible");
            refused(
                "A8Unorm -> R8Unorm",
                gpu.copy_texture(list, &copy(a8, r8)),
                incompatible,
            )?;
            refused(
                "R8Unorm -> A8Unorm",
                gpu.copy_texture(list, &copy(r8, a8)),
                incompatible,
            )
        })?;
        gpu.destroy_texture(a8);
        ", an R8Unorm view of an A8Unorm texture and A8Unorm <-> R8Unorm copies (\"copy formats are incompatible\")"
    } else {
        " (the A8 texture copies and its R8Unorm view are not reachable: the rule creates no A8 texture)"
    };
    gpu.destroy_texture(r8);
    Ok(format!("an R8Uint/R16Uint blend, a combined DepthStencil image slot (with R8Uint/R16Uint/R32Sint/Stencil accepted), a float output at R8Uint/R16Uint, an integer output and a one-component output at R32G32Float, a one-component output at R16G16Unorm; for A8Unorm: a one- and a two-component float output and an integer output (\"{}\"), an A8Unorm view of an R8Unorm texture (\"view format is incompatible with the texture\"){copies}", match a8_refusal { GpuError::Unsupported(what) => what, _ => "render target output" }))
}

// -- native A8 (RFC 0011 F2a) ------------------------------------------------

/// The root signature of the A8 colour draws: four constants, the bits of
/// `r, g, b, a` as `f32`s.
fn color_signature(gpu: &dyn HostGpu) -> GpuResult<RootSignatureId> {
    let parameters = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 4,
    }];
    gpu.create_root_signature(&RootSignatureDesc::new(&parameters))
}

/// A pipeline writing a float `vec4` colour to one target of `target`.
fn color_pipeline(
    gpu: &dyn HostGpu,
    signature: RootSignatureId,
    target: RenderTargetState,
    samples: u32,
) -> GpuResult<gantry_host_api::GraphicsPipelineId> {
    graphics_pipeline(gpu, signature, 4, &spirv::fragment_color(), target, samples)
}

/// The full-screen triangle every draw uses, in an upload buffer.
fn corner_buffer(gpu: &dyn HostGpu) -> Result<(BufferId, u64)> {
    let corners: [[f32; 3]; 3] = [[-1.0, -1.0, 0.0], [3.0, -1.0, 0.0], [-1.0, 3.0, 0.0]];
    let bytes: Vec<u8> = corners
        .iter()
        .flatten()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let vertices = buffer(
        gpu,
        bytes.len() as u64,
        BufferUsage::VERTEX,
        MemoryClass::Upload,
    )?;
    fill(gpu, vertices, &bytes)?;
    Ok((vertices, bytes.len() as u64))
}

/// One pipeline's draws in an A8 pass: its blend, and `(pixel, colour)` per
/// scissored draw.
struct Step {
    blend: BlendState,
    pixels: Vec<(u32, [f32; 4])>,
}

/// Clear a `width x 1` native A8 target to `clear` as the pass's clear load,
/// run each step's draws in that one pass, and return the texels.
fn draw_a8(run: &Run<'_>, width: u32, clear: [f32; 4], steps: &[Step]) -> Result<Vec<u8>> {
    let gpu = run.gpu();
    let format = Format::A8Unorm;
    let target = gpu.create_texture(&TextureDesc::texture_2d(
        width,
        1,
        format,
        TextureUsage::RENDER_TARGET,
    ))?;
    let view = gpu.create_texture_view(&TextureViewDesc::level_zero(target, format))?;
    let signature = color_signature(gpu)?;
    let pipelines = steps
        .iter()
        .map(|step| {
            color_pipeline(
                gpu,
                signature,
                RenderTargetState::new(format).with_blend(step.blend),
                1,
            )
        })
        .collect::<GpuResult<Vec<_>>>()?;
    let (vertices, vertex_bytes) = corner_buffer(gpu)?;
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
        let attachments = [ColorAttachment::clear(view, clear)];
        gpu.begin_render_pass(list, &RenderPassDesc::color(&attachments))?;
        gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, width as f32, 1.0)])?;
        for (step, &pipeline) in steps.iter().zip(&pipelines) {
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
            for &(pixel, colour) in &step.pixels {
                gpu.set_scissors(list, &[ScissorRect::new(pixel as i32, 0, 1, 1)])?;
                gpu.set_root_constants(list, RootConstants::new(0, &colour.map(f32::to_bits)))?;
                gpu.draw(list, DrawArgs::new(3))?;
            }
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
    let got = read(gpu, readback, u64::from(PITCH))?;
    ensure!(
        got[width as usize..].iter().all(|&byte| byte == 0xCD),
        "A8: the copy wrote past the row"
    );
    gpu.destroy_buffer(readback);
    gpu.destroy_buffer(vertices);
    for pipeline in pipelines {
        gpu.destroy_graphics_pipeline(pipeline);
    }
    gpu.destroy_root_signature(signature);
    gpu.destroy_texture_view(view);
    gpu.destroy_texture(target);
    Ok(got[..width as usize].to_vec())
}

/// Everything native A8 does where the rule carries sampling, rendering and
/// copies; otherwise the named refusals checked by `a8_rule` stand alone.
fn a8_native(run: &Run<'_>, physical: &Physical, rule: &A8Support) -> Result<String> {
    if !a8_carries_behaviour(rule) {
        return Ok(format!(
            "skipped, the reported rule {rule:?} carries no sampled, render target and copy textures, so none can be created"
        ));
    }
    let parts = [
        a8_round_trips(run)?,
        a8_reads(run)?,
        a8_draws(run)?,
        a8_clears(run)?,
        a8_blends(run, physical)?,
        a8_multisampled(run)?,
    ];
    Ok(parts.join(" | "))
}

/// Bytes 0..=255, in a 16x16 texture at a 256-byte pitch: buffer -> A8 ->
/// buffer, then A8 -> A8 -> buffer, byte-exact with the row padding left as
/// the destination was.
fn a8_round_trips(run: &Run<'_>) -> Result<String> {
    let gpu = run.gpu();
    let (side, format) = (16u32, Format::A8Unorm);
    let total = u64::from(PITCH) * u64::from(side);
    let rows: Vec<Vec<u8>> = (0..side)
        .map(|y| (0..side).map(|x| (y * side + x) as u8).collect())
        .collect();
    let mut upload_bytes = vec![0xAB; total as usize];
    for (y, row) in rows.iter().enumerate() {
        upload_bytes[y * PITCH as usize..][..row.len()].copy_from_slice(row);
    }
    let upload = buffer(gpu, total, COPY_SOURCE, MemoryClass::Upload)?;
    fill(gpu, upload, &upload_bytes)?;
    let readbacks = [
        buffer(gpu, total, BufferUsage::STAGING, MemoryClass::Readback)?,
        buffer(gpu, total, BufferUsage::STAGING, MemoryClass::Readback)?,
    ];
    for readback in readbacks {
        fill(gpu, readback, &vec![0xCD; total as usize])?;
    }
    let desc = TextureDesc::texture_2d(side, side, format, TextureUsage::SAMPLED);
    let (first, second) = (gpu.create_texture(&desc)?, gpu.create_texture(&desc)?);
    run.exec(CommandListKind::Graphics, |gpu, list| {
        use ResourceState::{Common, CopyDest, CopySource};
        gpu.barriers(
            list,
            &[
                Barrier::texture(first, colour(), Common, CopyDest),
                Barrier::texture(second, colour(), Common, CopyDest),
                Barrier::buffer(readbacks[0], Common, CopyDest),
                Barrier::buffer(readbacks[1], Common, CopyDest),
            ],
        )?;
        gpu.copy_buffer_to_texture(list, &copy_of(upload, first, side, side, PITCH, 0))?;
        gpu.barriers(
            list,
            &[Barrier::texture(first, colour(), CopyDest, CopySource)],
        )?;
        gpu.copy_texture_to_buffer(list, &copy_of(readbacks[0], first, side, side, PITCH, 0))?;
        gpu.copy_texture(
            list,
            &TextureCopy {
                src: TextureSubresource::whole(first, TextureAspect::Color),
                dst: TextureSubresource::whole(second, TextureAspect::Color),
                extent: Extent3::texture_2d(side, side),
            },
        )?;
        gpu.barriers(
            list,
            &[Barrier::texture(second, colour(), CopyDest, CopySource)],
        )?;
        gpu.copy_texture_to_buffer(list, &copy_of(readbacks[1], second, side, side, PITCH, 0))?;
        Ok(())
    })?;
    for (what, readback) in ["buffer -> A8 -> buffer", "A8 -> A8 -> buffer"]
        .into_iter()
        .zip(readbacks)
    {
        let got = read(gpu, readback, total)?;
        for (y, row) in rows.iter().enumerate() {
            let at = y * PITCH as usize;
            if let Some(byte) = first_difference(&got[at..at + row.len()], row) {
                return Err(anyhow!(
                    "A8 {what} row {y} byte {byte} is {:#04x}, expected {:#04x}",
                    got[at + byte],
                    row[byte]
                ));
            }
            ensure!(
                got[at + row.len()..at + PITCH as usize]
                    .iter()
                    .all(|&byte| byte == 0xCD),
                "A8 {what} row {y}: the copy wrote past its row"
            );
        }
    }
    for readback in readbacks {
        gpu.destroy_buffer(readback);
    }
    gpu.destroy_texture(second);
    gpu.destroy_texture(first);
    gpu.destroy_buffer(upload);
    Ok(format!(
        "bytes 0..=255 round trip buffer -> A8 -> buffer and A8 -> A8 -> buffer ({side}x{side}, pitch {PITCH}, {total} B each, padding untouched) byte-exact"
    ))
}

/// A draw whose output is `(r, g, b, a)` stores `a` and nothing of `r, g, b`:
/// each alpha with white and with unrelated colour, over a target cleared to
/// 200 so a draw that stored nothing shows.
fn a8_draws(run: &Run<'_>) -> Result<String> {
    let alphas: [u8; 6] = [0, 1, 77, 128, 254, 255];
    let colours: [[f32; 3]; 2] = [[1.0, 1.0, 1.0], [0.25, 0.5, 0.75]];
    let mut pixels = Vec::new();
    let mut want = Vec::new();
    for rgb in colours {
        for &k in &alphas {
            pixels.push((
                pixels.len() as u32,
                [rgb[0], rgb[1], rgb[2], f32::from(k) / 255.0],
            ));
            want.push(k);
        }
    }
    let steps = [Step {
        blend: BlendState::replace(),
        pixels,
    }];
    let got = draw_a8(
        run,
        want.len() as u32,
        [0.0, 0.0, 0.0, 200.0 / 255.0],
        &steps,
    )?;
    ensure!(
        got == want,
        "A8 draws (r, g, b, k/255) stored {got:?}, expected {want:?}"
    );
    Ok(format!(
        "draws (1, 1, 1, a) and (0.25, 0.5, 0.75, a) store a = {alphas:?} exactly (colour never stored; (r, g, b, 0) stores 0)"
    ))
}

/// Clears with unrelated RGB store exactly the alpha byte: outside a pass,
/// inside one and as a clear load.
fn a8_clears(run: &Run<'_>) -> Result<String> {
    const PLACES: [&str; 3] = ["outside a pass", "inside a pass", "as a load"];
    let alphas: [u8; 6] = [0, 1, 77, 128, 254, 255];
    // White under alpha 0 and black under alpha 1 are the cases a colour
    // that leaked into the one channel would show.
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
    let want: Vec<Vec<u8>> = alphas.iter().map(|&k| vec![k]).collect();
    for (place, got) in clear_all(run, Format::A8Unorm, &values)?.iter().enumerate() {
        ensure!(
            *got == want,
            "A8 clears {}: {got:?}, expected {want:?}",
            PLACES[place]
        );
    }
    Ok(format!(
        "clears (r, g, b, a) with a = {alphas:?} and unrelated rgb store exactly a outside a pass, inside one and as a load"
    ))
}

/// The alpha D3D12's alpha equation stores for source alpha `source` and
/// destination alpha `dest` (bytes), in `f64`: a colour factor on an alpha-only
/// target is its alpha form, `Min` and `Max` ignore the factors, and the
/// result clamps to 0..=1 and rounds to the nearest 8-bit value.
fn blended(blend: BlendState, source: u8, dest: u8) -> u8 {
    let (s, d) = (f64::from(source) / 255.0, f64::from(dest) / 255.0);
    let factor = |factor: BlendFactor| match factor {
        BlendFactor::Zero => 0.0,
        BlendFactor::One => 1.0,
        BlendFactor::SrcColor | BlendFactor::SrcAlpha => s,
        BlendFactor::OneMinusSrcColor | BlendFactor::OneMinusSrcAlpha => 1.0 - s,
        BlendFactor::DstColor => d,
        BlendFactor::OneMinusDstColor => 1.0 - d,
        _ => unreachable!("a factor this demo does not use"),
    };
    let (from_source, from_dest) = (s * factor(blend.src_alpha), d * factor(blend.dst_alpha));
    let value = match blend.alpha_op {
        BlendOp::Add => from_source + from_dest,
        BlendOp::Subtract => from_source - from_dest,
        BlendOp::ReverseSubtract => from_dest - from_source,
        BlendOp::Min => s.min(d),
        BlendOp::Max => s.max(d),
        _ => unreachable!("an operation this demo does not use"),
    };
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Native blending, exact in 8 bits. Each case draws its destination alphas
/// without blending, then its source alphas with the blend, in one pass; the
/// stored bytes must be `blended`'s. `DstColor` with source alpha 1 reads the
/// destination alpha (not 1), and `One`/`One` saturates.
fn a8_blends(run: &Run<'_>, physical: &Physical) -> Result<String> {
    let gpu = run.gpu();
    let on = |src, dst, op| BlendState::separate(src, dst, op, src, dst, op);
    use BlendFactor::{
        DstColor, One, OneMinusDstColor, OneMinusSrcAlpha, SrcAlpha, SrcColor, Zero,
    };
    // (source alpha, destination alpha) pairs per case.
    let cases: [(&str, BlendState, &[(u8, u8)]); 11] = [
        (
            "One/One Add",
            on(One, One, BlendOp::Add),
            &[(100, 50), (200, 100), (255, 255), (0, 0), (1, 254)],
        ),
        (
            "Zero/One Add",
            on(Zero, One, BlendOp::Add),
            &[(255, 77), (0, 200), (128, 1)],
        ),
        (
            "DstColor/Zero Add",
            on(DstColor, Zero, BlendOp::Add),
            &[(255, 77), (255, 0), (255, 255), (255, 128), (0, 77)],
        ),
        (
            "OneMinusDstColor/Zero Add",
            on(OneMinusDstColor, Zero, BlendOp::Add),
            &[(255, 77), (255, 0), (255, 255), (0, 77)],
        ),
        (
            "One/One Max",
            on(One, One, BlendOp::Max),
            &[(10, 200), (200, 10), (77, 77)],
        ),
        (
            "One/One Min",
            on(One, One, BlendOp::Min),
            &[(10, 200), (200, 10), (77, 77)],
        ),
        (
            "One/One Subtract",
            on(One, One, BlendOp::Subtract),
            &[(200, 50), (50, 200), (77, 77)],
        ),
        (
            "One/One ReverseSubtract",
            on(One, One, BlendOp::ReverseSubtract),
            &[(50, 200), (200, 50), (77, 77)],
        ),
        (
            "SrcAlpha/OneMinusSrcAlpha Add",
            on(SrcAlpha, OneMinusSrcAlpha, BlendOp::Add),
            &[(255, 77), (0, 77), (255, 0), (0, 255)],
        ),
        (
            "SrcColor/OneMinusSrcAlpha Add",
            on(SrcColor, OneMinusSrcAlpha, BlendOp::Add),
            &[(255, 77), (0, 77)],
        ),
        (
            "DstColor/One Add",
            on(DstColor, One, BlendOp::Add),
            &[(255, 77), (255, 200), (0, 200)],
        ),
    ];

    // A device without blending on A8 refuses the pipeline by name.
    if !physical
        .features(Format::A8Unorm)
        .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND)
    {
        let signature = color_signature(gpu)?;
        refused(
            "an A8 blend without COLOR_ATTACHMENT_BLEND",
            color_pipeline(
                gpu,
                signature,
                RenderTargetState::new(Format::A8Unorm).with_blend(BlendState::alpha()),
                1,
            ),
            GpuError::Unsupported("render target blend"),
        )?;
        gpu.destroy_root_signature(signature);
        return Ok(
            "blend refused by name: the device lacks COLOR_ATTACHMENT_BLEND for A8_UNORM"
                .to_string(),
        );
    }

    let mut pairs = 0;
    for (name, blend, cases) in cases {
        let width = cases.len() as u32;
        let steps = [
            Step {
                blend: BlendState::replace(),
                pixels: cases
                    .iter()
                    .enumerate()
                    .map(|(at, &(_, dest))| (at as u32, [0.25, 0.5, 0.75, f32::from(dest) / 255.0]))
                    .collect(),
            },
            Step {
                blend,
                pixels: cases
                    .iter()
                    .enumerate()
                    .map(|(at, &(source, _))| {
                        (at as u32, [0.9, 0.1, 0.6, f32::from(source) / 255.0])
                    })
                    .collect(),
            },
        ];
        let got = draw_a8(run, width, [0.0; 4], &steps)?;
        let want: Vec<u8> = cases
            .iter()
            .map(|&(source, dest)| blended(blend, source, dest))
            .collect();
        ensure!(
            got == want,
            "A8 blend {name}: (source, destination) {cases:?} stored {got:?}, expected {want:?}"
        );
        pairs += cases.len();
    }
    // The cases the RFC names, as hard-coded bytes: not the model's.
    let named = [
        (
            "One/One of (200, 100)",
            blended(on(One, One, BlendOp::Add), 200, 100),
            255,
        ),
        (
            "Zero/One of (255, 77)",
            blended(on(Zero, One, BlendOp::Add), 255, 77),
            77,
        ),
        (
            "DstColor/Zero of (255, 77)",
            blended(on(DstColor, Zero, BlendOp::Add), 255, 77),
            77,
        ),
        (
            "OneMinusDstColor/Zero of (255, 77)",
            blended(on(OneMinusDstColor, Zero, BlendOp::Add), 255, 77),
            178,
        ),
    ];
    for (what, model, bytes) in named {
        ensure!(
            model == bytes,
            "the blend model: {what} is {model}, expected {bytes}"
        );
    }
    Ok(format!(
        "{pairs} blends exact in 8 bits across {} cases (One/One saturates 100+50 -> 150, 200+100 -> 255; Zero/One keeps 77; DstColor/Zero with source alpha 1 stores Ad 77; OneMinusDstColor/Zero 77 -> 178; Max, Min, Subtract, ReverseSubtract, SrcAlpha, SrcColor and DstColor/One too)",
        cases.len()
    ))
}

/// GPU upload, sampling, clear and readback proof for the standard uncompressed
/// sweep (`R16Unorm`, `R8G8Snorm`, `R10G10B10A2Unorm`, `R9G9B9E5Ufloat`,
/// `R16G16B16A16Unorm`, `R32Sint`) and all 14 `BC1`–`BC7` compressed formats,
/// including a `6x6 -> 3x3 -> 1x1` mip tail and BC sRGB view aliasing.
fn format_and_bc_sweep(run: &Run<'_>) -> Result<String> {
    let gpu = run.gpu();
    let host = run.host;
    let module = load_module()?;
    let (signature, pipeline) = compute_pipeline(gpu, &module, LOAD_PUSH_DWORDS)?;

    // 1. Real GPU upload + `image_load` + readback on new uncompressed formats.
    let repeat_4x4 = |texel: &[u8]| -> Vec<u8> { texel.repeat((LOAD_SIZE * LOAD_SIZE) as usize) };
    let r16_bits = [0x8000u16.to_le_bytes()].concat();
    let r8g8_snorm = [127i8 as u8, -127i8 as u8];
    let packed_10_2 = (1023u32 | (0u32 << 10) | (512u32 << 20) | (3u32 << 30)).to_le_bytes();
    let packed_rgb9e5 = (256u32 | (128u32 << 9) | (64u32 << 18) | (15u32 << 27)).to_le_bytes();
    let rgba16_unorm: Vec<u8> = [65535u16, 32768u16, 0u16, 65535u16]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();

    let bgr565 = ((31u16 << 11) | (32u16 << 5) | 8u16).to_le_bytes();
    let bgr555a1_opaque = ((1u16 << 15) | (31u16 << 10) | (16u16 << 5) | 8u16).to_le_bytes();
    let bgr555a1_transp = ((0u16 << 15) | (8u16 << 10) | (24u16 << 5) | 31u16).to_le_bytes();

    let uncompressed_cases: [(&str, Format, Vec<u8>, [f32; 4], u32); 8] = [
        (
            "R16Unorm",
            Format::R16Unorm,
            repeat_4x4(&r16_bits),
            [32768.0 / 65535.0, 0.0, 0.0, 1.0],
            1,
        ),
        (
            "R8G8Snorm",
            Format::R8G8Snorm,
            repeat_4x4(&r8g8_snorm),
            [1.0, -1.0, 0.0, 1.0],
            1,
        ),
        (
            "R10G10B10A2Unorm",
            Format::R10G10B10A2Unorm,
            repeat_4x4(&packed_10_2),
            [1.0, 0.0, 512.0 / 1023.0, 1.0],
            1,
        ),
        (
            "R9G9B9E5Ufloat",
            Format::R9G9B9E5Ufloat,
            repeat_4x4(&packed_rgb9e5),
            [0.5, 0.25, 0.125, 1.0],
            0,
        ),
        (
            "R16G16B16A16Unorm",
            Format::R16G16B16A16Unorm,
            repeat_4x4(&rgba16_unorm),
            [1.0, 32768.0 / 65535.0, 0.0, 1.0],
            1,
        ),
        (
            "B5G6R5Unorm",
            Format::B5G6R5Unorm,
            repeat_4x4(&bgr565),
            [31.0 / 31.0, 32.0 / 63.0, 8.0 / 31.0, 1.0],
            1,
        ),
        (
            "B5G5R5A1Unorm(a=1)",
            Format::B5G5R5A1Unorm,
            repeat_4x4(&bgr555a1_opaque),
            [31.0 / 31.0, 16.0 / 31.0, 8.0 / 31.0, 1.0],
            1,
        ),
        (
            "B5G5R5A1Unorm(a=0)",
            Format::B5G5R5A1Unorm,
            repeat_4x4(&bgr555a1_transp),
            [8.0 / 31.0, 24.0 / 31.0, 31.0 / 31.0, 0.0],
            1,
        ),
    ];

    for (label, format, bytes, rgba, ulps) in &uncompressed_cases {
        let texture = gpu.create_texture(&TextureDesc::texture_2d(
            LOAD_SIZE,
            LOAD_SIZE,
            *format,
            TextureUsage::SAMPLED,
        ))?;
        let view = gpu.create_texture_view(&TextureViewDesc::level_zero(texture, *format))?;
        let slot = host.image_slot(view)?;
        let table = image_table(slot)?;
        let got = read_dispatch(
            run,
            pipeline,
            texture,
            ResourceState::Common,
            bytes,
            &table,
            None,
        )?;
        let want = vec![rgba.map(f32::to_bits); (LOAD_SIZE * LOAD_SIZE) as usize];
        check_reads(label, &got, &want, false, *ulps)?;
        gpu.destroy_texture_view(view);
        gpu.destroy_texture(texture);
    }

    // `B5G6R5Unorm` and `B5G5R5A1Unorm`: byte-exact 13x7 round trips + exact
    // channel clear readbacks across all three clear paths.
    round_trip(run, Format::B5G6R5Unorm)?;
    let b5g6r5_clears: [([f32; 4], u16); 3] = [
        ([1.0, 0.0, 0.0, 0.0], 0xF800),
        ([0.0, 1.0, 0.0, 0.0], 0x07E0),
        ([0.0, 0.0, 1.0, 0.0], 0x001F),
    ];
    let b5g6r5_values: Vec<[f32; 4]> = b5g6r5_clears.iter().map(|&(c, _)| c).collect();
    let b5g6r5_want: Vec<Vec<u8>> = b5g6r5_clears
        .iter()
        .map(|&(_, bits)| bits.to_le_bytes().to_vec())
        .collect();
    for (place, got) in clear_all(run, Format::B5G6R5Unorm, &b5g6r5_values)?
        .iter()
        .enumerate()
    {
        ensure!(
            *got == b5g6r5_want,
            "B5G6R5Unorm clear place {place}: got {got:?}, expected {b5g6r5_want:?}"
        );
    }

    round_trip(run, Format::B5G5R5A1Unorm)?;
    let b5g5r5a1_clears: [([f32; 4], u16); 3] = [
        ([1.0, 0.0, 0.0, 1.0], 0xFC00),
        ([0.0, 1.0, 0.0, 0.0], 0x03E0),
        ([0.0, 0.0, 1.0, 1.0], 0x801F),
    ];
    let b5g5r5a1_values: Vec<[f32; 4]> = b5g5r5a1_clears.iter().map(|&(c, _)| c).collect();
    let b5g5r5a1_want: Vec<Vec<u8>> = b5g5r5a1_clears
        .iter()
        .map(|&(_, bits)| bits.to_le_bytes().to_vec())
        .collect();
    for (place, got) in clear_all(run, Format::B5G5R5A1Unorm, &b5g5r5a1_values)?
        .iter()
        .enumerate()
    {
        ensure!(
            *got == b5g5r5a1_want,
            "B5G5R5A1Unorm clear place {place}: got {got:?}, expected {b5g5r5a1_want:?}"
        );
    }

    // `R32Sint`: byte-exact 13x7 round trip + negative/positive pass clear readback.
    round_trip(run, Format::R32Sint)?;
    let sint_clears: [(f32, i32); 6] = [
        (0.0, 0),
        (-42.9, -42),
        (123456.7, 123456),
        (f32::NAN, 0),
        (f32::INFINITY, i32::MAX),
        (f32::NEG_INFINITY, i32::MIN),
    ];
    let sint_values: Vec<[f32; 4]> = sint_clears.iter().map(|&(v, _)| [v; 4]).collect();
    let sint_want: Vec<Vec<u8>> = sint_clears
        .iter()
        .map(|&(_, i)| i.to_le_bytes().to_vec())
        .collect();
    let sint_places = clear_all(run, Format::R32Sint, &sint_values)?;
    for (place, got) in sint_places.iter().enumerate() {
        ensure!(
            *got == sint_want,
            "R32Sint clear place {place}: got {got:?}, expected {sint_want:?}"
        );
    }

    // 2. Real GPU upload + `image_load` + `6x6 -> 3x3 -> 1x1` mip-tail readback
    // for every BC1-BC7 format, plus BC sRGB view aliasing.
    let bc_summary = if !gpu.features().texture_compression_bc {
        "BC skipped (device lacks textureCompressionBC)".to_string()
    } else {
        // Constant-color compressed blocks that decode identically on every GPU:
        // BC1 white (c0 = 0xFFFF, idx = 0)
        let bc1_white = [0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        // BC2 white (explicit alpha 0xF, c0 = 0xFFFF, idx = 0)
        let bc2_white = [
            0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00,
        ];
        // BC3 red (alpha = 255, c0 = 0xF800, idx = 0)
        let bc3_red = [
            0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xF8, 0x00, 0xF8, 0x00, 0x00,
            0x00, 0x00,
        ];
        // BC4 unorm 1.0 (r0 = 255) & snorm 1.0 (r0 = 127)
        let bc4_unorm = [0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        let bc4_snorm = [0x7F, 0x7F, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        // BC5 unorm (1.0, 0.0) & snorm (1.0, 0.0)
        let bc5_unorm = [
            0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00,
        ];
        let bc5_snorm = [
            0x7F, 0x7F, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00,
        ];
        // BC6H mode 3 (`0x03`, 10-bit endpoints 0 -> (0, 0, 0, 1))
        let bc6_zero = [
            0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00,
        ];
        // BC7 mode 6 (`0b1_000000` in bits 0..7 + bit 7 = 1 for R0, rest 1s -> white (1, 1, 1, 1))
        let bc7_white = [
            0xC0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
            0xFF, 0xFF,
        ];

        let bc_cases: [(Format, &[u8], [f32; 4]); 14] = [
            (Format::Bc1Unorm, &bc1_white, [1.0, 1.0, 1.0, 1.0]),
            (Format::Bc1UnormSrgb, &bc1_white, [1.0, 1.0, 1.0, 1.0]),
            (Format::Bc2Unorm, &bc2_white, [1.0, 1.0, 1.0, 1.0]),
            (Format::Bc2UnormSrgb, &bc2_white, [1.0, 1.0, 1.0, 1.0]),
            (Format::Bc3Unorm, &bc3_red, [1.0, 0.0, 0.0, 1.0]),
            (Format::Bc3UnormSrgb, &bc3_red, [1.0, 0.0, 0.0, 1.0]),
            (Format::Bc4Unorm, &bc4_unorm, [1.0, 0.0, 0.0, 1.0]),
            (Format::Bc4Snorm, &bc4_snorm, [1.0, 0.0, 0.0, 1.0]),
            (Format::Bc5Unorm, &bc5_unorm, [1.0, 0.0, 0.0, 1.0]),
            (Format::Bc5Snorm, &bc5_snorm, [1.0, 0.0, 0.0, 1.0]),
            (Format::Bc6hUfloat, &bc6_zero, [0.0, 0.0, 0.0, 1.0]),
            (Format::Bc6hSfloat, &bc6_zero, [0.0, 0.0, 0.0, 1.0]),
            (Format::Bc7Unorm, &bc7_white, [1.0, 1.0, 1.0, 1.0]),
            (Format::Bc7UnormSrgb, &bc7_white, [1.0, 1.0, 1.0, 1.0]),
        ];

        let shader_read = BufferUsage {
            shader_read: true,
            ..BufferUsage::NONE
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
        let out_readback = buffer(
            gpu,
            LOAD_OUTPUT_BYTES,
            BufferUsage::STAGING,
            MemoryClass::Readback,
        )?;
        let mut output_state = ResourceState::Common;

        for (format, block, expected_rgba) in bc_cases {
            let block_bytes = format.block_bytes().unwrap() as usize;
            ensure!(block.len() == block_bytes);
            // 6x6 -> 3x3 -> 1x1 mip chain: mip 0 is 2x2 blocks (4 blocks),
            // mip 1 is 1x1 block, mip 2 is 1x1 block.
            let tex = gpu.create_texture(
                &TextureDesc::texture_2d(
                    6,
                    6,
                    format,
                    TextureUsage {
                        sampled: true,
                        copy_source: true,
                        copy_dest: true,
                        ..TextureUsage::NONE
                    },
                )
                .with_mips(3),
            )?;
            let mip0_bytes = block.repeat(4);
            let upload = buffer(
                gpu,
                (mip0_bytes.len() * 2) as u64,
                COPY_SOURCE,
                MemoryClass::Upload,
            )?;
            let mut upload_data = vec![0u8; mip0_bytes.len() * 2];
            upload_data[..mip0_bytes.len()].copy_from_slice(&mip0_bytes);
            fill(gpu, upload, &upload_data)?;

            let mip_rb = buffer(gpu, 512, BufferUsage::STAGING, MemoryClass::Readback)?;
            fill(gpu, mip_rb, &vec![0xCD; 512])?;

            let view = gpu.create_texture_view(&TextureViewDesc::level_zero(tex, format))?;
            let slot = host.image_slot(view)?;
            let table_bytes = image_table(slot)?;
            let table_buf = buffer(
                gpu,
                table_bytes.len() as u64,
                shader_read,
                MemoryClass::Upload,
            )?;
            fill(gpu, table_buf, &table_bytes)?;

            let all_mips = SubresourceRange::whole(TextureAspect::Color, 3, 1);
            let mip_sub = |mip: u32| SubresourceRange {
                aspect: TextureAspect::Color,
                base_mip: mip,
                mip_count: 1,
                base_layer: 0,
                layer_count: 1,
            };
            run.exec(CommandListKind::Compute, |gpu, list| {
                gpu.barriers(
                    list,
                    &[
                        Barrier::texture(
                            tex,
                            all_mips,
                            ResourceState::Common,
                            ResourceState::CopyDest,
                        ),
                        Barrier::buffer(output, output_state, ResourceState::CopyDest),
                    ],
                )?;
                for (mip, ext, blocks) in [
                    (0u32, Extent3::texture_2d(6, 6), 2u32),
                    (1, Extent3::texture_2d(3, 3), 1),
                    (2, Extent3::texture_2d(1, 1), 1),
                ] {
                    gpu.copy_buffer_to_texture(
                        list,
                        &BufferTextureCopy {
                            buffer: upload,
                            buffer_offset: 0,
                            row_pitch: blocks * block_bytes as u32,
                            slice_pitch: 0,
                            texture: TextureSubresource {
                                texture: tex,
                                subresource: mip_sub(mip),
                                offset: Offset3::ZERO,
                            },
                            extent: ext,
                        },
                    )?;
                }
                gpu.barriers(
                    list,
                    &[Barrier::texture(
                        tex,
                        all_mips,
                        ResourceState::CopyDest,
                        ResourceState::CopySource,
                    )],
                )?;
                for (mip, ext, blocks, buf_off) in [
                    (0u32, Extent3::texture_2d(6, 6), 2u32, 0u64),
                    (1, Extent3::texture_2d(3, 3), 1, 256),
                    (2, Extent3::texture_2d(1, 1), 1, 384),
                ] {
                    gpu.copy_texture_to_buffer(
                        list,
                        &BufferTextureCopy {
                            buffer: mip_rb,
                            buffer_offset: buf_off,
                            row_pitch: blocks * block_bytes as u32,
                            slice_pitch: 0,
                            texture: TextureSubresource {
                                texture: tex,
                                subresource: mip_sub(mip),
                                offset: Offset3::ZERO,
                            },
                            extent: ext,
                        },
                    )?;
                }
                gpu.barriers(
                    list,
                    &[Barrier::texture(
                        tex,
                        all_mips,
                        ResourceState::CopySource,
                        ResourceState::ShaderResource,
                    )],
                )?;
                gpu.copy_buffer(
                    list,
                    &BufferCopy::new(BufferRange::new(clear, 0, LOAD_OUTPUT_BYTES), output, 0),
                )?;
                gpu.barriers(
                    list,
                    &[Barrier::buffer(
                        output,
                        ResourceState::CopyDest,
                        ResourceState::UnorderedAccess,
                    )],
                )?;
                gpu.bind_compute_pipeline(list, pipeline)?;
                let push = [gpu.buffer_address(table_buf)?, gpu.buffer_address(output)?];
                let dwords: Vec<u32> = push
                    .into_iter()
                    .flat_map(|addr| [addr as u32, (addr >> 32) as u32])
                    .collect();
                gpu.set_root_constants(list, RootConstants::new(0, &dwords))?;
                gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;
                gpu.barriers(
                    list,
                    &[Barrier::buffer(
                        output,
                        ResourceState::UnorderedAccess,
                        ResourceState::CopySource,
                    )],
                )?;
                gpu.copy_buffer(
                    list,
                    &BufferCopy::new(
                        BufferRange::new(output, 0, LOAD_OUTPUT_BYTES),
                        out_readback,
                        0,
                    ),
                )?;
                Ok(())
            })?;

            let rb = read(gpu, mip_rb, 512)?;
            ensure!(
                rb[..mip0_bytes.len()] == mip0_bytes[..],
                "{format:?} 6x6 mip 0 block round-trip mismatch"
            );
            ensure!(
                rb[256..256 + block_bytes] == *block,
                "{format:?} 3x3 mip 1 tail block mismatch"
            );
            ensure!(
                rb[384..384 + block_bytes] == *block,
                "{format:?} 1x1 mip 2 tail block mismatch"
            );

            // `load_module` fetches (0..4, 0..4) of mip 0, and returns 0 out-of-bounds.
            // Note the texture is 6x6 so (0..4, 0..4) is inside; (-2..0) and (-1) are outside.
            let loaded = read(gpu, out_readback, LOAD_OUTPUT_BYTES)?;
            let want = vec![expected_rgba.map(f32::to_bits); (LOAD_SIZE * LOAD_SIZE) as usize];
            check_reads(
                &format!("{format:?} BC image_load"),
                &loaded,
                &want,
                false,
                0,
            )?;
            output_state = ResourceState::CopySource;

            gpu.destroy_texture_view(view);
            gpu.destroy_texture(tex);
            gpu.destroy_buffer(table_buf);
            gpu.destroy_buffer(mip_rb);
            gpu.destroy_buffer(upload);
        }

        // Verify BC sRGB view aliasing in real shader reads: a mid-gray BC1
        // texture (`c0 = 0x7BEF` -> ~0.492 linear) reads noticeably darker when
        // viewed through a `Bc1UnormSrgb` view (~0.205 linear).
        let midgray_bc1 = [0xEF, 0x7B, 0xEF, 0x7B, 0x00, 0x00, 0x00, 0x00];
        let bc_tex = gpu.create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::Bc1Unorm,
            TextureUsage::SAMPLED,
        ))?;
        let bc_upload = buffer(gpu, 8, COPY_SOURCE, MemoryClass::Upload)?;
        fill(gpu, bc_upload, &midgray_bc1)?;
        let v_lin =
            gpu.create_texture_view(&TextureViewDesc::level_zero(bc_tex, Format::Bc1Unorm))?;
        let v_srgb =
            gpu.create_texture_view(&TextureViewDesc::level_zero(bc_tex, Format::Bc1UnormSrgb))?;
        let lin_table_bytes = image_table(host.image_slot(v_lin)?)?;
        let srgb_table_bytes = image_table(host.image_slot(v_srgb)?)?;
        let lin_table_buf = buffer(
            gpu,
            lin_table_bytes.len() as u64,
            shader_read,
            MemoryClass::Upload,
        )?;
        fill(gpu, lin_table_buf, &lin_table_bytes)?;
        let srgb_table_buf = buffer(
            gpu,
            srgb_table_bytes.len() as u64,
            shader_read,
            MemoryClass::Upload,
        )?;
        fill(gpu, srgb_table_buf, &srgb_table_bytes)?;

        let dispatch_bc1 = |table_buf: BufferId, before_state: ResourceState| -> Result<Vec<u8>> {
            run.exec(CommandListKind::Compute, |gpu, list| {
                if before_state == ResourceState::Common {
                    gpu.barriers(
                        list,
                        &[
                            Barrier::texture(
                                bc_tex,
                                colour(),
                                ResourceState::Common,
                                ResourceState::CopyDest,
                            ),
                            Barrier::buffer(output, output_state, ResourceState::CopyDest),
                        ],
                    )?;
                    gpu.copy_buffer_to_texture(list, &copy_of(bc_upload, bc_tex, 4, 4, 8, 0))?;
                    gpu.barriers(
                        list,
                        &[Barrier::texture(
                            bc_tex,
                            colour(),
                            ResourceState::CopyDest,
                            ResourceState::ShaderResource,
                        )],
                    )?;
                } else {
                    gpu.barriers(
                        list,
                        &[Barrier::buffer(
                            output,
                            ResourceState::CopySource,
                            ResourceState::CopyDest,
                        )],
                    )?;
                }
                gpu.copy_buffer(
                    list,
                    &BufferCopy::new(BufferRange::new(clear, 0, LOAD_OUTPUT_BYTES), output, 0),
                )?;
                gpu.barriers(
                    list,
                    &[Barrier::buffer(
                        output,
                        ResourceState::CopyDest,
                        ResourceState::UnorderedAccess,
                    )],
                )?;
                gpu.bind_compute_pipeline(list, pipeline)?;
                let push = [gpu.buffer_address(table_buf)?, gpu.buffer_address(output)?];
                let dwords: Vec<u32> = push
                    .into_iter()
                    .flat_map(|addr| [addr as u32, (addr >> 32) as u32])
                    .collect();
                gpu.set_root_constants(list, RootConstants::new(0, &dwords))?;
                gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;
                gpu.barriers(
                    list,
                    &[Barrier::buffer(
                        output,
                        ResourceState::UnorderedAccess,
                        ResourceState::CopySource,
                    )],
                )?;
                gpu.copy_buffer(
                    list,
                    &BufferCopy::new(
                        BufferRange::new(output, 0, LOAD_OUTPUT_BYTES),
                        out_readback,
                        0,
                    ),
                )?;
                Ok(())
            })?;
            read(gpu, out_readback, LOAD_OUTPUT_BYTES)
        };
        let got_lin = dispatch_bc1(lin_table_buf, ResourceState::Common)?;
        let got_srgb = dispatch_bc1(srgb_table_buf, ResourceState::ShaderResource)?;
        // Invocation index 10 is texel (0, 0) since tid = (y + 1) * 8 + (x + 2) => 1*8 + 2 = 10.
        let sample_r = |buf: &[u8]| {
            f32::from_bits(u32::from_le_bytes(
                buf[10 * 16..10 * 16 + 4].try_into().unwrap(),
            ))
        };
        let r_lin = sample_r(&got_lin);
        let r_srgb = sample_r(&got_srgb);
        ensure!(
            r_lin > 0.4 && r_srgb < 0.3 && r_lin > r_srgb,
            "BC1 sRGB view aliasing mismatch: linear={r_lin}, srgb={r_srgb}"
        );

        gpu.destroy_buffer(srgb_table_buf);
        gpu.destroy_buffer(lin_table_buf);
        gpu.destroy_texture_view(v_srgb);
        gpu.destroy_texture_view(v_lin);
        gpu.destroy_buffer(bc_upload);
        gpu.destroy_texture(bc_tex);
        gpu.destroy_buffer(out_readback);
        gpu.destroy_buffer(output);
        gpu.destroy_buffer(clear);
        "14 BC1-BC7 compressed formats sampled + 6x6->3x3->1x1 mip tails + sRGB aliasing"
            .to_string()
    };

    gpu.destroy_compute_pipeline(pipeline);
    gpu.destroy_root_signature(signature);
    Ok(format!(
        "{} uncompressed sampled + B5G6R5/B5G5R5A1/R32Sint round-trip/clear + {bc_summary}",
        uncompressed_cases.len()
    ))
}

/// End-to-end GPU proof for `R32Uint <-> R9G9B9E5Ufloat` mutable views:
/// writes packed HDR RGB9E5 words through an `R32Uint` UAV (both committed and
/// placed textures) via a UAV descriptor heap slot, binds an `R9G9B9E5Ufloat`
/// view in an SRV descriptor heap slot, samples it with linear filtering,
/// verifies exact decoded HDR floats (including bilinear midpoints), verifies
/// binding the `R9G9B9E5Ufloat` view as a UAV is refused, checks the reverse
/// `R9G9B9E5Ufloat -> R32Uint` view, and checks multisampled cross-format view
/// refusal.
fn rgb9e5_mutable_views(run: &Run<'_>) -> Result<String> {
    let gpu = run.gpu();
    let host = run.host;

    // Pack exact HDR values using shared exponent e=18 (scale = 2^(18-15-9) = 1/64).
    let pack = |r: u32, g: u32, b: u32, e: u32| r | (g << 9) | (b << 18) | (e << 27);
    let w00 = pack(128, 64, 32, 18); // (2.0, 1.0, 0.5, 1.0)
    let w10 = pack(256, 128, 64, 18); // (4.0, 2.0, 1.0, 1.0)
    let w01 = pack(64, 192, 128, 18); // (1.0, 3.0, 2.0, 1.0)
    let w11 = pack(192, 256, 160, 18); // (3.0, 4.0, 2.5, 1.0)

    // GFX10 compute shader: load UAV T# from TablePtr32(field=0, range=0) and
    // store the four packed RGB9E5 words into a 2x2 R32Uint texture.
    let mimg_w0 = |opcode: u32, dim: u32, dmask: u32| {
        0xF000_0000 | (opcode << 18) | (dim << 3) | (dmask << 8)
    };
    let mimg_w1 = |vdata: u8, vaddr: u8, rsrc: u8| {
        (vaddr as u32) | ((vdata as u32) << 8) | (((rsrc as u32) >> 2) << 16)
    };
    let mut store_words = Vec::new();
    let mov_lit = |w: &mut Vec<u32>, v: u32, imm: u32| {
        w.extend([0x7E00_02FF | (v << 17), imm]);
    };
    let emit_store = |w: &mut Vec<u32>, x: u32, y: u32, word: u32| {
        mov_lit(w, 0, x);
        mov_lit(w, 1, y);
        mov_lit(w, 4, word);
        mov_lit(w, 5, 0);
        mov_lit(w, 6, 0);
        mov_lit(w, 7, 1);
        w.extend([mimg_w0(0x008, 1, 0xF), mimg_w1(4, 0, 16)]);
    };
    store_words.push(0xBE8A_0300); // s_mov_b32 s10, s0
    store_words.push(0xBE8B_0380); // s_mov_b32 s11, 0
    store_words.extend([0xF40C_0405, 0xFA00_0000]); // s_load_dwordx8 s[16:23], s[10:11], 0
    emit_store(&mut store_words, 0, 0, w00);
    emit_store(&mut store_words, 1, 0, w10);
    emit_store(&mut store_words, 0, 1, w01);
    emit_store(&mut store_words, 1, 1, w11);
    store_words.push(0xBF81_0000); // s_endpgm

    let store_code: Vec<u8> = store_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let store_ir = gfx10_spv::ir::build(&store_code, false, 32)?;
    let root_block = RootBlock::layout(&[RootShape::Table(1)], false)?;
    let store_module = emit_compute_root(
        &store_ir,
        &Io::default(),
        &root_block,
        &[(0, SgprBinding::TablePtr32 { field: 0, range: 0 })],
        [1, 1, 1],
        0,
    )?;
    let uav_ranges = [TableRange::new(DescriptorKind::UnorderedAccessView, 1)];
    let store_params = [RootParameter::Table {
        shader_register: 0,
        register_space: 0,
        ranges: &uav_ranges,
    }];
    let store_sig = gpu.create_root_signature(&RootSignatureDesc::new(&store_params))?;
    let store_pipe = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
        store_sig,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&store_module.words),
            "main",
        ),
    ))?;

    let sample_module = texture_module(
        &SAMPLE_PROGRAM,
        SAMPLE_PUSH_DWORDS,
        TextureReflection::image_and_sampler(),
    )?;
    let (sample_sig, sample_pipe) = compute_pipeline(gpu, &sample_module, SAMPLE_PUSH_DWORDS)?;
    let linear = SamplerDesc {
        filter: Filter::Linear,
        address_u: AddressMode::Clamp,
        address_v: AddressMode::Clamp,
        address_w: AddressMode::Clamp,
        ..SamplerDesc::default()
    };
    let sampler_slot = host.acquire_sampler_slot(&linear)?;

    // 4 texel centers + horizontal midpoint (0.5, 0.25) + 4-texel center (0.5, 0.5).
    let probes: [([f32; 2], [f32; 4]); 6] = [
        ([0.25, 0.25], [2.0, 1.0, 0.5, 1.0]),
        ([0.75, 0.25], [4.0, 2.0, 1.0, 1.0]),
        ([0.25, 0.75], [1.0, 3.0, 2.0, 1.0]),
        ([0.75, 0.75], [3.0, 4.0, 2.5, 1.0]),
        ([0.50, 0.25], [3.0, 1.5, 0.75, 1.0]),
        ([0.50, 0.50], [2.5, 2.5, 1.5, 1.0]),
    ];
    let mut coords = Vec::with_capacity(LOAD_INVOCATIONS as usize * 8);
    for i in 0..LOAD_INVOCATIONS as usize {
        let uv = probes.get(i).map_or(probes[0].0, |p| p.0);
        coords.extend_from_slice(&uv[0].to_le_bytes());
        coords.extend_from_slice(&uv[1].to_le_bytes());
    }
    let shader_read = BufferUsage {
        shader_read: true,
        ..BufferUsage::NONE
    };
    let coord_buf = buffer(gpu, coords.len() as u64, shader_read, MemoryClass::Upload)?;
    fill(gpu, coord_buf, &coords)?;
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
    let uav_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::UnorderedAccessView,
        1,
    ))?;
    let srv_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        1,
    ))?;

    let tex_desc = TextureDesc::texture_2d(
        2,
        2,
        Format::R32Uint,
        TextureUsage {
            sampled: true,
            unordered_access: true,
            copy_source: true,
            ..TextureUsage::NONE
        },
    );
    let committed = gpu.create_texture(&tex_desc)?;
    let reqs = gpu.texture_memory_requirements(&tex_desc)?;
    let heap = gpu.create_heap(&MemoryHeapDesc::new(
        reqs.size.max(reqs.alignment),
        MemoryClass::Device,
    ))?;
    let placed = gpu.create_placed_texture(heap, 0, &tex_desc)?;

    for (label, tex) in [("committed", committed), ("placed", placed)] {
        let uav_view =
            gpu.create_texture_view(&TextureViewDesc::level_zero(tex, Format::R32Uint))?;
        let rgb_view =
            gpu.create_texture_view(&TextureViewDesc::level_zero(tex, Format::R9G9B9E5Ufloat))?;

        // Binding the R9G9B9E5Ufloat view as a UAV must be refused.
        refused(
            &format!("{label} R9G9B9E5Ufloat storage_image_slot"),
            host.storage_image_slot(rgb_view),
            GpuError::InvalidArgument("storage slot needs a storage view"),
        )?;

        gpu.write_descriptors(uav_heap, 0, &[Descriptor::StorageTexture(uav_view)])?;
        gpu.descriptors_written(DescriptorRange::new(uav_heap, 0, 1));
        gpu.write_descriptors(srv_heap, 0, &[Descriptor::Texture(rgb_view)])?;
        gpu.descriptors_written(DescriptorRange::new(srv_heap, 0, 1));

        let rgb_slot = host.image_slot(rgb_view)?;
        let table = [
            image_table(rgb_slot)?,
            [sampler_slot, 0, 0, 0]
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect(),
        ]
        .concat();
        let table_buf = buffer(gpu, table.len() as u64, shader_read, MemoryClass::Upload)?;
        fill(gpu, table_buf, &table)?;

        run.exec(CommandListKind::Compute, |gpu, list| {
            use ResourceState::{Common, CopyDest, CopySource, ShaderResource, UnorderedAccess};
            gpu.barriers(
                list,
                &[
                    Barrier::texture(tex, colour(), Common, UnorderedAccess),
                    Barrier::buffer(output, Common, CopyDest),
                ],
            )?;
            gpu.bind_compute_pipeline(list, store_pipe)?;
            gpu.set_descriptor_table(
                list,
                DescriptorTable::new(0, &[DescriptorRange::new(uav_heap, 0, 1)]),
            )?;
            gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;
            gpu.copy_buffer(
                list,
                &BufferCopy::new(BufferRange::new(clear, 0, LOAD_OUTPUT_BYTES), output, 0),
            )?;
            gpu.barriers(
                list,
                &[
                    Barrier::texture(tex, colour(), UnorderedAccess, ShaderResource),
                    Barrier::buffer(output, CopyDest, UnorderedAccess),
                ],
            )?;
            gpu.bind_compute_pipeline(list, sample_pipe)?;
            let mut push = Vec::with_capacity(6);
            for buf in [table_buf, output, coord_buf] {
                let addr = gpu.buffer_address(buf)?;
                push.extend([addr as u32, (addr >> 32) as u32]);
            }
            gpu.set_root_constants(list, RootConstants::new(0, &push))?;
            gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;
            gpu.barriers(
                list,
                &[
                    Barrier::buffer(output, UnorderedAccess, CopySource),
                    Barrier::buffer(readback, Common, CopyDest),
                ],
            )?;
            gpu.copy_buffer(
                list,
                &BufferCopy::new(BufferRange::new(output, 0, LOAD_OUTPUT_BYTES), readback, 0),
            )?;
            Ok(())
        })?;

        let got = read(gpu, readback, LOAD_OUTPUT_BYTES)?;
        for (i, (_, want)) in probes.iter().enumerate() {
            let base = i * 16;
            let decoded = [
                f32::from_bits(u32::from_le_bytes(got[base..base + 4].try_into().unwrap())),
                f32::from_bits(u32::from_le_bytes(
                    got[base + 4..base + 8].try_into().unwrap(),
                )),
                f32::from_bits(u32::from_le_bytes(
                    got[base + 8..base + 12].try_into().unwrap(),
                )),
                f32::from_bits(u32::from_le_bytes(
                    got[base + 12..base + 16].try_into().unwrap(),
                )),
            ];
            ensure!(
                decoded == *want,
                "{label} RGB9E5 probe {i}: got {decoded:?}, expected {want:?}"
            );
        }

        gpu.destroy_buffer(table_buf);
        gpu.destroy_texture_view(rgb_view);
        gpu.destroy_texture_view(uav_view);
    }

    // Reverse direction: R9G9B9E5Ufloat texture viewed as R32Uint.
    let rgb_tex = gpu.create_texture(&TextureDesc::texture_2d(
        2,
        2,
        Format::R9G9B9E5Ufloat,
        TextureUsage::SAMPLED,
    ))?;
    let rev_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(rgb_tex, Format::R32Uint))?;
    let _rev_slot = host.image_slot(rev_view)?;
    refused(
        "reverse R32Uint over R9G9B9E5Ufloat storage_image_slot",
        host.storage_image_slot(rev_view),
        GpuError::InvalidArgument("storage slot needs a storage view"),
    )?;
    gpu.destroy_texture_view(rev_view);
    gpu.destroy_texture(rgb_tex);

    // Multisampled cross-format view must be refused by name.
    let mut msaa_desc = TextureDesc::texture_2d(2, 2, Format::R32Uint, TextureUsage::SAMPLED);
    msaa_desc.sample_count = 4;
    let msaa_note = match gpu.create_texture(&msaa_desc) {
        Ok(msaa_tex) => {
            refused(
                "multisampled R32Uint as R9G9B9E5Ufloat view",
                gpu.create_texture_view(&TextureViewDesc::level_zero(
                    msaa_tex,
                    Format::R9G9B9E5Ufloat,
                )),
                GpuError::Unsupported("multisampled format reinterpretation"),
            )?;
            gpu.destroy_texture(msaa_tex);
            "msaa refused"
        }
        Err(GpuError::Unsupported(_)) => "msaa unsupported by device",
        Err(other) => return Err(other.into()),
    };

    gpu.destroy_texture(placed);
    gpu.destroy_heap(heap);
    gpu.destroy_texture(committed);
    gpu.destroy_descriptor_heap(srv_heap);
    gpu.destroy_descriptor_heap(uav_heap);
    gpu.destroy_buffer(readback);
    gpu.destroy_buffer(output);
    gpu.destroy_buffer(clear);
    gpu.destroy_buffer(coord_buf);
    host.release_sampler_slot(sampler_slot);
    gpu.destroy_compute_pipeline(sample_pipe);
    gpu.destroy_root_signature(sample_sig);
    gpu.destroy_compute_pipeline(store_pipe);
    gpu.destroy_root_signature(store_sig);

    Ok(format!(
        "committed+placed R32Uint UAV -> R9G9B9E5Ufloat linear HDR exact (6 probes), storage slot refused, reverse view ok, {msaa_note}"
    ))
}

/// A multisampled A8 target at every sample count the device offers: created,
/// cleared outside a pass, inside one and as a load, and drawn into. The host
/// has no resolve, so there is nothing to read back; the proof is that the
/// device accepts each and validation stays clean.
fn a8_multisampled(run: &Run<'_>) -> Result<String> {
    let gpu = run.gpu();
    let format = Format::A8Unorm;
    let signature = color_signature(gpu)?;
    let (vertices, vertex_bytes) = corner_buffer(gpu)?;
    let (mut done, mut absent) = (Vec::new(), Vec::new());
    for samples in [2u32, 4, 8, 16] {
        let desc = TextureDesc {
            sample_count: samples,
            ..TextureDesc::texture_2d(8, 8, format, TextureUsage::RENDER_TARGET)
        };
        let target = match gpu.create_texture(&desc) {
            Ok(target) => target,
            Err(GpuError::Unsupported("texture sample count")) => {
                absent.push(samples);
                continue;
            }
            Err(error) => {
                return Err(anyhow!("A8 x{samples} render target: {error:?}"));
            }
        };
        let view = gpu.create_texture_view(&TextureViewDesc::level_zero(target, format))?;
        let pipeline = color_pipeline(gpu, signature, RenderTargetState::new(format), samples)?;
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
            // Outside a pass.
            gpu.clear_render_target(list, view, [1.0, 1.0, 1.0, 0.25])?;
            // Inside one, then a draw.
            let attachments = [ColorAttachment::load(view)];
            gpu.begin_render_pass(list, &RenderPassDesc::color(&attachments))?;
            gpu.clear_render_target(list, view, [0.0, 0.0, 0.0, 0.75])?;
            gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, 8.0, 8.0)])?;
            gpu.set_scissors(list, &[ScissorRect::new(0, 0, 8, 8)])?;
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
            gpu.set_root_constants(
                list,
                RootConstants::new(0, &[0.5f32, 0.5, 0.5, 0.5].map(f32::to_bits)),
            )?;
            gpu.draw(list, DrawArgs::new(3))?;
            gpu.end_render_pass(list)?;
            // As a clear load.
            let attachments = [ColorAttachment::clear(view, [0.0, 0.0, 0.0, 1.0])];
            gpu.begin_render_pass(list, &RenderPassDesc::color(&attachments))?;
            gpu.end_render_pass(list)?;
            Ok(())
        })?;
        gpu.destroy_graphics_pipeline(pipeline);
        gpu.destroy_texture_view(view);
        gpu.destroy_texture(target);
        done.push(samples);
    }
    gpu.destroy_buffer(vertices);
    gpu.destroy_root_signature(signature);
    Ok(format!(
        "multisampled A8 targets created, cleared (outside a pass, inside one, as a load) and drawn at x{done:?} (not offered by the device: x{absent:?}; the host has no resolve, so validation-clean is the readback)"
    ))
}
