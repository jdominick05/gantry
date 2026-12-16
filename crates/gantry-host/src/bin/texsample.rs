//! S5e2: `image_sample` through RFC 0005's fixed texture set, and the
//! sampler address modes.
//!
//! The shader is a console program: it loads a translated T# and five
//! translated S#s (nearest and bilinear clamp-to-edge, nearest repeat, mirror
//! and clamp-to-border) from a descriptor table in memory, samples the same
//! normalized coordinate through each with `OpImageSampleExplicitLod` at LOD
//! 0, and stores twenty floats through a physical address. The host uploads
//! the RFC 0005 section 8 4x4 RGBA8 texture, writes the view at image slot 1
//! and the five `VkSampler`s at sampler slots 1-5 through
//! `VK_EXT_descriptor_buffer`, runs the shader and compares every sample.
//!
//! Invocations 0-47 carry `x = (tid & 7) - 2` and `y = (tid >> 3) - 1` as
//! texel coordinates, so their normalized sample points cover all 16 texel
//! centres plus the negative, `width`/`height` and one-past coordinates. The
//! expected result is defined per address mode: repeat wraps, mirror reflects,
//! clamp-to-edge takes the edge texel and clamp-to-border returns transparent
//! black outside the image. Slot 5 is the last valid sampler slot; writing
//! slot 6 is refused by name.
//!
//! V5 (#168): `--vkhost` runs the same program and texture through `VkHost`
//! instead, so the fixed set is the host's: the texture is uploaded with
//! `HostGpu` copies and barriers, `VkHost::image_slot` writes its view into
//! an image slot (slot 2, after a decoy view's slot 1, which is reused once
//! that view is destroyed and its submissions have completed), and
//! `VkHost::acquire_sampler_slot` holds the sampler slots. The nearest
//! clamp-to-edge sampler shares slot 1 with a root signature's equal static
//! sampler, which is destroyed before the dispatch, and the fifth S# is
//! clamp-to-border transparent black. The compute pipeline is a `HostGpu`
//! pipeline on a `[Constants { 6 }]` signature, and the dispatch binds the
//! set itself. Graphics draws then sample the same 1-mip image slot through a
//! full-screen triangle to verify exact readback for nearest, clamp-to-border
//! (`OpaqueWhite` / `OpaqueBlack`), mixed `filter`/`mip_filter` acceptance and
//! binding on a 1-mip view (while the non-`--vkhost` 2-mip check proves
//! `NEAREST` vs `LINEAR` `mipmap_mode` at fractional LOD), and a `CompareOp`
//! sampler (when `R32_SFLOAT` reports `SAMPLED_IMAGE_FILTER_LINEAR` and
//! `SAMPLED_IMAGE_DEPTH_COMPARISON`); those draws bind the set at the graphics
//! bind point. The run also checks the named slot refusals.
//!
//! #274: `AddressMode::MirrorOnce` (Vulkan's `MIRROR_CLAMP_TO_EDGE`) follows
//! `Features::sampler_mirror_once`. Where the device has
//! `samplerMirrorClampToEdge`, three nearest samplers (mirror-once on every
//! axis, on U alone, on V alone) draw a 16x16 target over the normalized
//! coordinates `[-2, 2]` of the 4x4 image and every pixel is compared exactly
//! with a CPU model: one mirror, then the edge texel. Where it is absent, the
//! run prints the feature as ABSENT by name and checks the `"sampler mirror
//! once"` refusal in a sampler slot and a static sampler.
//!
//! RFC 0012 SX2: `Features::sampler_reduction` (`samplerFilterMinmax` and
//! `filterMinmaxImageComponentMapping`). A 2x2 texture of distinct texels is
//! sampled bilinearly at its centre with `WeightedAverage`, `Min` and `Max`,
//! and the readback is the average, the smallest and the largest of the four,
//! per channel. A `compare` plus `Min` is refused by name, a device without
//! the capability refuses `Min` and `Max` by name, and
//! `VkHost::view_supports_reduction` is asked of a texture of every neutral
//! format, so the run records which formats lack
//! `SAMPLED_IMAGE_FILTER_MINMAX`. The non-`--vkhost` run builds `VkSampler`s
//! from S#s with `FILTER_MODE` 1 and 2.
//!
//! - (RFC 0013 G2) `--vkhost --heap` reads a T# and an S# from descriptor
//!   heaps by an index in a root constant, and a V# for a store's texel
//!   (`texsample/heap.rs`): exact point samples, bilinear samples within one
//!   step, loads, a storage write, and zero records and indices past the heap
//!   reading slot 0.
//! - (RFC 0013 VH2) `--vkhost --heap --scrub` (`texsample/scrub.rs`): the slot
//!   budgets the device holds, a released image slot's heap records zeroed,
//!   and the sampler array filled.
//! - (#372) `--vkhost --static` (`texsample/static.rs`): two static samplers
//!   (nearest/clamp-to-edge, bilinear/repeat) sampled through
//!   `SgprBinding::StaticSampler` with no S# SGPR loads.
//!
//! `cargo run --release --bin texsample -- [--device N] [--validation] [--vkhost [--heap [--scrub] | --static]]`

use anyhow::{anyhow, ensure, Result};
use ash::vk;
use gantry_host::barriers::{Barriers, ResourceState};
use gantry_host::context::Context;
use gantry_host::descriptors::{DescriptorBuffer, Heap};
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};
use gantry_host::texture::{
    self, TranslatedImageDescriptor, TranslatedSamplerDescriptor, FORMAT_RGBA8_UNORM,
};
use gfx10_spv::io::{Input, Io};
use gfx10_spv::spirv::{emit_compute, SpirvModule, TextureReflection};

const SIZE: u32 = 4;
const IMAGE_SLOT: u32 = 1;
const NEAREST_SLOT: u32 = 1;
const BILINEAR_SLOT: u32 = 2;
const REPEAT_SLOT: u32 = 3;
const MIRROR_SLOT: u32 = 4;
const BORDER_SLOT: u32 = 5;
/// Five sampler slots and the null sentinel; slot 5 is the last valid index.
const SLOTS: u32 = 6;
/// `x = (tid & 7) - 2` and `y = (tid >> 3) - 1`, so all 16 texel centres and
/// every outside class (negative, at the edge and one past) are exercised.
/// `v0` is `gl_LocalInvocationID.x`, so a second workgroup would repeat ids.
const INVOCATIONS: u32 = 48;
/// Five samples of four dwords per invocation, padded to a 128-byte stride.
const OUTPUT_BYTES: u64 = INVOCATIONS as u64 * 128;
const TEXEL_BYTES: u64 = (SIZE * SIZE * 4) as u64;
/// T# (32 bytes) plus five 16-byte translated S#s.
const TABLE_BYTES: u64 = 32 + 5 * 16;
/// Two normalized f32 coordinates per invocation.
const COORD_BYTES: u64 = INVOCATIONS as u64 * 8;
const PUSH_BYTES: u32 = 24;

/// RFC 0005 section 8: red, green, blue, white; yellow, cyan, magenta, black;
/// three greys and white; a red row.
const TEXELS: [[u8; 4]; 16] = [
    [255, 0, 0, 255],
    [0, 255, 0, 255],
    [0, 0, 255, 255],
    [255, 255, 255, 255],
    [255, 255, 0, 255],
    [0, 255, 255, 255],
    [255, 0, 255, 255],
    [0, 0, 0, 255],
    [64, 64, 64, 255],
    [128, 128, 128, 255],
    [192, 192, 192, 255],
    [255, 255, 255, 255],
    [255, 0, 0, 255],
    [255, 0, 0, 255],
    [255, 0, 0, 255],
    [255, 0, 0, 255],
];

/// The texel index for a coordinate expressed as `m = 2 * texel + 1` in
/// eighths of the image (`u = m / 8`), for the three wrap modes. `m` is odd,
/// so none of the coordinates lands on a texel boundary or a mirror seam.
fn repeat_texel(m: i32) -> usize {
    (m.rem_euclid(8) / 2) as usize
}

fn mirror_texel(m: i32) -> usize {
    let quarter = m.rem_euclid(8);
    let mirror = if m.div_euclid(8).rem_euclid(2) == 0 {
        quarter
    } else {
        8 - quarter
    };
    (mirror / 2) as usize
}

fn clamp_texel(m: i32) -> usize {
    (m.clamp(1, 7) / 2) as usize
}

/// The console program, hand-encoded from the ISA:
///
/// ```text
/// v_lshlrev_b32   v4, 3, v0                       ; coordinate offset = tid * 8
/// v_lshlrev_b32   v5, 7, v0                       ; output offset = tid * 128
/// s_load_dwordx8  s[8:15], s[0:1], null           ; the translated T#
/// s_load_dwordx4  s[16:19], s[0:1], 32            ; nearest clamp S#
/// s_load_dwordx4  s[20:23], s[0:1], 48            ; bilinear clamp S#
/// s_load_dwordx4  s[24:27], s[0:1], 64            ; repeat S#
/// s_load_dwordx4  s[28:31], s[0:1], 80            ; mirror S#
/// s_load_dwordx4  s[32:35], s[0:1], 96            ; border S#
/// global_load_dword v6, v4, s[4:5]                ; u
/// global_load_dword v7, v4, s[4:5] offset:4       ; v
/// image_sample    v[8:11], v[6:7], s[8:15], s[16:19] dmask:0xf dim:2D
/// image_sample    v[12:15], v[6:7], s[8:15], s[20:23]
/// image_sample    v[16:19], v[6:7], s[8:15], s[24:27]
/// image_sample    v[20:23], v[6:7], s[8:15], s[28:31]
/// image_sample    v[24:27], v[6:7], s[8:15], s[32:35]
/// global_store_dword v5, v8, s[2:3]
/// ... one store per sample dword ...
/// s_endpgm
/// ```
///
/// `spirv/tests.rs` duplicates these words in
/// `texsample_demo_program_declares_the_sampler_half`; change both.
const PROGRAM: [u32; 69] = [
    0x3408_0083, // v_lshlrev_b32 v4, 3, v0
    0x340A_0087, // v_lshlrev_b32 v5, 7, v0
    0xF40C_0200, // s_load_dwordx8 s[8:15], s[0:1], null
    0xFA00_0000,
    0xF408_0400, // s_load_dwordx4 s[16:19], s[0:1], 32
    0xFA00_0020,
    0xF408_0500, // s_load_dwordx4 s[20:23], s[0:1], 48
    0xFA00_0030,
    0xF408_0600, // s_load_dwordx4 s[24:27], s[0:1], 64
    0xFA00_0040,
    0xF408_0700, // s_load_dwordx4 s[28:31], s[0:1], 80
    0xFA00_0050,
    0xF408_0800, // s_load_dwordx4 s[32:35], s[0:1], 96
    0xFA00_0060,
    0xDC30_8000, // global_load_dword v6, v4, s[4:5]
    0x0604_0004,
    0xDC30_8004, // global_load_dword v7, v4, s[4:5] offset:4
    0x0704_0004,
    0xF080_0F08, // image_sample v[8:11], v[6:7], s[8:15], s[16:19]
    0x0082_0806,
    0xF080_0F08, // image_sample v[12:15], ..., s[20:23]
    0x00A2_0C06,
    0xF080_0F08, // image_sample v[16:19], ..., s[24:27]
    0x00C2_1006,
    0xF080_0F08, // image_sample v[20:23], ..., s[28:31]
    0x00E2_1406,
    0xF080_0F08, // image_sample v[24:27], ..., s[32:35]
    0x0102_1806,
    0xDC70_8000, // global_store_dword v5, v8, s[2:3]
    0x0002_0805,
    0xDC70_8004, // global_store_dword v5, v9, s[2:3] offset:4
    0x0002_0905,
    0xDC70_8008,
    0x0002_0A05,
    0xDC70_800C,
    0x0002_0B05,
    0xDC70_8010,
    0x0002_0C05,
    0xDC70_8014,
    0x0002_0D05,
    0xDC70_8018,
    0x0002_0E05,
    0xDC70_801C,
    0x0002_0F05,
    0xDC70_8020,
    0x0002_1005,
    0xDC70_8024,
    0x0002_1105,
    0xDC70_8028,
    0x0002_1205,
    0xDC70_802C,
    0x0002_1305,
    0xDC70_8030,
    0x0002_1405,
    0xDC70_8034,
    0x0002_1505,
    0xDC70_8038,
    0x0002_1605,
    0xDC70_803C,
    0x0002_1705,
    0xDC70_8040,
    0x0002_1805,
    0xDC70_8044,
    0x0002_1905,
    0xDC70_8048,
    0x0002_1A05,
    0xDC70_804C,
    0x0002_1B05,
    0xBF81_0000, // s_endpgm
];

/// Partial `dmask` exercise (#230): `image_load` with `dmask:0x3` (R, G) and
/// `image_sample` with `dmask:0x5` (R, B), packed into consecutive output dwords.
const PARTIAL_DMASK_PROGRAM: [u32; 30] = [
    0x3608_0087, // v_and_b32 v4, 7, v0
    0x2C0A_0083, // v_lshrrev_b32 v5, 3, v0
    0x7E02_02FF, // v_mov_b32 v1, -1
    0xFFFF_FFFF,
    0x4A08_0304, // v_add_nc_u32 v4, v4, v1
    0x4A08_0304, // v_add_nc_u32 v4, v4, v1
    0x4A0A_0305, // v_add_nc_u32 v5, v5, v1
    0x3404_0083, // v_lshlrev_b32 v2, 3, v0
    0x3406_0084, // v_lshlrev_b32 v3, 4, v0
    0xF40C_0200, // s_load_dwordx8 s[8:15], s[0:1], null
    0xFA00_0000,
    0xF408_0400, // s_load_dwordx4 s[16:19], s[0:1], 32
    0xFA00_0020,
    0xDC30_8000, // global_load_dword v6, v2, s[4:5]
    0x0604_0002,
    0xDC30_8004, // global_load_dword v7, v2, s[4:5] offset:4
    0x0704_0002,
    0xF000_0308, // image_load v[8:9], v[4:5], s[8:15] dmask:0x3 dim:2D
    0x0002_0804,
    0xF080_0508, // image_sample v[10:11], v[6:7], s[8:15], s[16:19] dmask:0x5 dim:2D
    0x0082_0A06,
    0xDC70_8000, // global_store_dword v3, v8, s[2:3]
    0x0002_0803,
    0xDC70_8004, // global_store_dword v3, v9, s[2:3] offset:4
    0x0002_0903,
    0xDC70_8008, // global_store_dword v3, v10, s[2:3] offset:8
    0x0002_0A03,
    0xDC70_800C, // global_store_dword v3, v11, s[2:3] offset:12
    0x0002_0B03,
    0xBF81_0000, // s_endpgm
];

/// Narrowed-EXEC `image_gather4_lz` (#423): active even lanes gather R at
/// `(0.25/0.50, 0.25/0.50)` through wave-uniform T#/S#, while inactive odd
/// lanes carry `(qNaN, -5.0)` coordinates and must preserve their sentinel
/// destination VGPRs `0xDEAD_0008..=0xDEAD_000B`.
const MASKED_GATHER_LZ_PROGRAM: [u32; 49] = [
    0xF40C_0200, // s_load_dwordx8 s[8:15], s[0:1], null
    0xFA00_0000,
    0xF408_0400, // s_load_dwordx4 s[16:19], s[0:1], 32
    0xFA00_0020,
    0x3602_0081, // v_and_b32 v1, 1, v0
    0x2C08_0081, // v_lshrrev_b32 v4, 1, v0
    0x3608_0881, // v_and_b32 v4, 1, v4
    0x7E0C_0D04, // v_cvt_f32_u32 v6, v4
    0x100C_0CFF, // v_mul_f32 v6, 0.25, v6
    0x3E80_0000,
    0x060C_0CFF, // v_add_f32 v6, 0.25, v6
    0x3E80_0000,
    0x2C0A_0082, // v_lshrrev_b32 v5, 2, v0
    0x360A_0A81, // v_and_b32 v5, 1, v5
    0x7E0E_0D05, // v_cvt_f32_u32 v7, v5
    0x100E_0EFF, // v_mul_f32 v7, 0.25, v7
    0x3E80_0000,
    0x060E_0EFF, // v_add_f32 v7, 0.25, v7
    0x3E80_0000,
    0x7D84_0280, // v_cmp_eq_u32 vcc, 0, v1
    0x7E08_02FF, // v_mov_b32 v4, qNaN
    0x7FC0_0000,
    0x020C_0D04, // v_cndmask_b32 v6, v4, v6, vcc
    0x7E0A_02FF, // v_mov_b32 v5, -5.0
    0xC0A0_0000,
    0x020E_0F05, // v_cndmask_b32 v7, v5, v7, vcc
    0x7E10_02FF, // v_mov_b32 v8, 0xDEAD_0008
    0xDEAD_0008,
    0x7E12_02FF, // v_mov_b32 v9, 0xDEAD_0009
    0xDEAD_0009,
    0x7E14_02FF, // v_mov_b32 v10, 0xDEAD_000A
    0xDEAD_000A,
    0x7E16_02FF, // v_mov_b32 v11, 0xDEAD_000B
    0xDEAD_000B,
    0xBE94_047E, // s_mov_b64 s[20:21], exec
    0x7DA4_0280, // v_cmpx_eq_u32 0, v1
    0xF11C_0108, // image_gather4_lz v[8:11], v[6:7], s[8:15], s[16:19] dmask:0x1 dim:2D
    0x0082_0806,
    0xBEFE_0414, // s_mov_b64 exec, s[20:21]
    0x3406_0084, // v_lshlrev_b32 v3, 4, v0
    0xDC70_8000, // global_store_dword v3, v8, s[2:3]
    0x0002_0803,
    0xDC70_8004, // global_store_dword v3, v9, s[2:3] offset:4
    0x0002_0903,
    0xDC70_8008, // global_store_dword v3, v10, s[2:3] offset:8
    0x0002_0A03,
    0xDC70_800C, // global_store_dword v3, v11, s[2:3] offset:12
    0x0002_0B03,
    0xBF81_0000, // s_endpgm
];

#[path = "texsample/heap.rs"]
mod heap;
#[path = "texsample/intstencil.rs"]
mod intstencil;
#[path = "texsample/scrub.rs"]
mod scrub;
#[path = "texsample/static.rs"]
mod static_sampler;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let validation = args.iter().any(|arg| arg == "--validation");
    let device = args
        .windows(2)
        .find(|window| window[0] == "--device")
        .and_then(|window| window[1].parse::<usize>().ok());

    let context = Context::new(validation, device, None)?;
    if args.iter().any(|arg| arg == "--vkhost") {
        if args.iter().any(|arg| arg == "--static") {
            return static_sampler::run(context);
        }
        if args.iter().any(|arg| arg == "--heap") {
            if args.iter().any(|arg| arg == "--scrub") {
                return scrub::run(context);
            }
            return heap::run(context);
        }
        return vkhost::run(context, validation, device);
    }
    run(&context)?;
    context.finish()
}

/// The program's module, with the fixed set from its reflection rather than
/// the demo's constants.
fn program_module() -> Result<SpirvModule> {
    compile_program(&PROGRAM)
}

fn compile_program(words: &[u32]) -> Result<SpirvModule> {
    let program = {
        let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        gfx10_spv::ir::build(&code, false, 4)?
    };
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
    let module = emit_compute(&program, &io, PUSH_BYTES / 4, [INVOCATIONS, 1, 1])?;
    let reflection = module
        .texture
        .ok_or_else(|| anyhow!("the texture module declares no fixed set"))?;
    ensure!(
        reflection == TextureReflection::image_and_sampler(),
        "unexpected texture reflection {reflection:?}"
    );
    Ok(module)
}

/// The sample points: texel coordinates x = (tid & 7) - 2 and
/// y = (tid >> 3) - 1, normalized to the texel centre. A negative value is
/// outside on the low side; 4 and 5 are the edge and one past it.
fn coordinate_bytes() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(COORD_BYTES as usize);
    for tid in 0..INVOCATIONS as i32 {
        let x = (tid & 7) - 2;
        let y = (tid >> 3) - 1;
        for value in [(x as f32 + 0.5) / 4.0, (y as f32 + 0.5) / 4.0] {
            bytes.extend_from_slice(&value.to_ne_bytes());
        }
    }
    bytes
}

/// Compare every sample with the address-mode model; returns the channels
/// compared and how many of them were bit-exact.
///
/// Sample 0 is nearest clamp-to-edge, 1 bilinear clamp-to-edge, 2 repeat, 3
/// mirror, and 4 clamp-to-border when `border`, nearest clamp-to-edge
/// otherwise. All are nearest (or exact at a texel centre, for bilinear), so
/// the expected texel is an index. Border returns (0, 0, 0, 0) outside the
/// image, and every channel must match exactly: corners are 0.0/1.0 and the
/// greys round-trip through u8.
fn check_samples(got: &[f32], border: bool) -> Result<(usize, usize)> {
    let mut channels = 0;
    let mut bit_exact = 0;
    let mut seen = [false; 16];
    let mut inside = 0;
    let mut outside = 0;
    let mut saw = [false; 5]; // negative x, past x, negative y, past y, far
    for tid in 0..INVOCATIONS as i32 {
        let x = (tid & 7) - 2;
        let y = (tid >> 3) - 1;
        let in_bounds = (0..SIZE as i32).contains(&x) && (0..SIZE as i32).contains(&y);
        if in_bounds {
            inside += 1;
            seen[(y * SIZE as i32 + x) as usize] = true;
        } else {
            outside += 1;
        }
        saw[0] |= x < 0;
        saw[1] |= x >= SIZE as i32;
        saw[2] |= y < 0;
        saw[3] |= y >= SIZE as i32;
        saw[4] |= x < -1 || y < -1;
        let mx = 2 * x + 1;
        let my = 2 * y + 1;
        let texel = (y * SIZE as i32 + x) as usize;
        let clamped = clamp_texel(my) * SIZE as usize + clamp_texel(mx);
        // Clamp-to-edge puts an outside coordinate at the texel centre just
        // inside the edge (1/(2N) or 1 - 1/(2N)), where the linear filter's
        // fraction is exactly zero: bilinear returns the edge texel, the same
        // as nearest. The inside coordinates are texel centres too.
        let results = [
            clamped,
            clamped,
            repeat_texel(my) * SIZE as usize + repeat_texel(mx),
            mirror_texel(my) * SIZE as usize + mirror_texel(mx),
            // Border: the texel inside, transparent black outside.
            if border { texel } else { clamped },
        ];
        for sample in 0..5 {
            let expected: [u8; 4] = if border && sample == 4 && !in_bounds {
                [0, 0, 0, 0]
            } else {
                TEXELS[results[sample]]
            };
            for (channel, &byte) in expected.iter().enumerate() {
                let value = got[tid as usize * 32 + sample * 4 + channel];
                let want = f32::from(byte) / 255.0;
                if byte == 0 || byte == 255 {
                    if value.to_bits() != want.to_bits() {
                        return Err(anyhow!(
                            "invocation {tid} ({x}, {y}) sample {sample} channel {channel} is {value}, expected exactly {want}"
                        ));
                    }
                    bit_exact += 1;
                }
                let round_trip = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
                if round_trip != byte {
                    return Err(anyhow!(
                        "invocation {tid} ({x}, {y}) sample {sample} channel {channel} reads {value} ({round_trip}), expected {byte}"
                    ));
                }
                channels += 1;
            }
        }
    }
    ensure!(
        (inside, outside) == (16, 32),
        "coordinate coverage is {inside} inside and {outside} outside, expected 16 and 32"
    );
    ensure!(seen.iter().all(|&seen| seen), "not every texel was sampled");
    ensure!(
        saw.iter().all(|&seen| seen),
        "the out-of-bounds coordinate classes were not all exercised: {saw:?}"
    );
    Ok((channels, bit_exact))
}

fn run(context: &Context) -> Result<()> {
    let device = &context.device;
    // RFC 0005 section 6: no fallback when a feature is missing.
    texture::check_features(context)?;
    let mem = unsafe {
        context
            .instance
            .get_physical_device_memory_properties(context.pd)
    };
    let allocator = Allocator::new(
        context.device.clone(),
        mem,
        context.limits.buffer_image_granularity as u64,
    );
    let mut frames = Frames::new(device, context.family, 2)?;

    // The upload is linear RGBA8; the image is OPTIMAL and uploaded with
    // vkCmdCopyBufferToImage, as the RFC requires (no detile path in S5e).
    let upload = allocator.create_buffer(
        TEXEL_BYTES,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let texels: Vec<u8> = TEXELS.iter().flatten().copied().collect();
    unsafe { upload.allocation.write(&texels) }
        .ok_or_else(|| anyhow!("texture upload buffer is not mapped"))?;
    let image = allocator.create_image(
        vk::Extent3D {
            width: SIZE,
            height: SIZE,
            depth: 1,
        },
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::SAMPLED,
        MemoryKind::Device,
    )?;
    let output = allocator.create_buffer(
        OUTPUT_BYTES,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        OUTPUT_BYTES,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    // Pre-fill the output so an invocation that never ran leaves 0xCCCCCCCC
    // rather than a zero that a texture channel could be mistaken for.
    let clear = allocator.create_buffer(
        OUTPUT_BYTES,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    unsafe { clear.allocation.write(&vec![0xCC; OUTPUT_BYTES as usize]) }
        .ok_or_else(|| anyhow!("clear buffer is not mapped"))?;

    // The translated T# the runtime would write: slot 1, RGBA8, 4x4. It lives
    // in GPU memory because the shader loads it like any table entry.
    let descriptor = TranslatedImageDescriptor::new(IMAGE_SLOT, FORMAT_RGBA8_UNORM, SIZE, SIZE)?;
    ensure!(
        TranslatedImageDescriptor::decode(descriptor.words())? == descriptor,
        "the translated T# does not round-trip"
    );
    ensure!(
        descriptor.vk_format() == image.format,
        "the T# format and the view format differ"
    );
    ensure!(
        descriptor.matches_extent(image.extent),
        "the T# extent and the view extent differ"
    );
    // The translated S#s: the runtime decodes the original word 0 into a
    // `VkSampler` and replaces it with the sampler-array slot. Words 1-3 stay.
    // All five are nearest or bilinear, so the expected texel is exact; the
    // address mode is the only difference. The repeat S# is nonzero (a point
    // mip filter) so it is not a null descriptor.
    let nearest = TranslatedSamplerDescriptor::nearest_clamp(NEAREST_SLOT)?;
    let bilinear = TranslatedSamplerDescriptor::bilinear_clamp(BILINEAR_SLOT)?;
    let repeat = TranslatedSamplerDescriptor::new(REPEAT_SLOT, [0, 0, 1 << 26, 0])?;
    let mirror =
        TranslatedSamplerDescriptor::new(MIRROR_SLOT, [1 | (1 << 3) | (1 << 6), 0, 1 << 26, 0])?;
    let border =
        TranslatedSamplerDescriptor::new(BORDER_SLOT, [6 | (6 << 3) | (6 << 6), 0, 1 << 26, 0])?;
    let samplers = [&nearest, &bilinear, &repeat, &mirror, &border];
    for sampler in samplers {
        ensure!(
            TranslatedSamplerDescriptor::decode(sampler.original_words())? == sampler.state(),
            "the translated S# does not round-trip"
        );
        ensure!(
            TranslatedSamplerDescriptor::translated_slot(sampler.words())? == sampler.slot(),
            "the translated S# lost its slot"
        );
    }
    ensure!(
        nearest.create_info().mag_filter == vk::Filter::NEAREST
            && bilinear.create_info().mag_filter == vk::Filter::LINEAR
            && repeat.create_info().address_mode_u == vk::SamplerAddressMode::REPEAT
            && mirror.create_info().address_mode_u == vk::SamplerAddressMode::MIRRORED_REPEAT
            && border.create_info().address_mode_u == vk::SamplerAddressMode::CLAMP_TO_BORDER,
        "the demo samplers do not carry the five expected states"
    );
    // RFC 0012 SX2: S# `FILTER_MODE` [30:29] 1 and 2 are the min and max
    // reductions (Table 46). Where the device reports the capability a
    // `VkSampler` is built from each (the validation layer judges the chain);
    // where it does not, `create_sampler` refuses by name. Mode 3 is reserved.
    let mut reduction_note = String::new();
    for (mode, want, what) in [
        (1u32, vk::SamplerReductionMode::MIN, "min"),
        (2, vk::SamplerReductionMode::MAX, "max"),
    ] {
        let words = [
            (2 | (2 << 3) | (2 << 6)) | (mode << 29),
            0,
            (1 << 20) | (1 << 22),
            0,
        ];
        let reducing = TranslatedSamplerDescriptor::new(NEAREST_SLOT, words)?;
        ensure!(
            reducing.state().reduction_mode == want,
            "S# FILTER_MODE {mode} did not decode to {what}"
        );
        if context.features.sampler_reduction() {
            let sampler = reducing.create_sampler(context)?;
            unsafe { context.device.destroy_sampler(sampler, None) };
            reduction_note.push_str(what);
            reduction_note.push(' ');
        } else {
            let error = reducing
                .create_sampler(context)
                .map(|sampler| unsafe { context.device.destroy_sampler(sampler, None) })
                .expect_err("a reduction S# needs Features::sampler_reduction");
            ensure!(
                error.to_string() == "sampler min/max filter",
                "a {what} S# on a device without reduction: {error}"
            );
        }
    }
    ensure!(
        TranslatedSamplerDescriptor::new(NEAREST_SLOT, [(3 << 29) | 0b10_010_010, 0, 0, 0])
            .is_err_and(|error| error.to_string() == "sampler min/max filter"),
        "S# FILTER_MODE 3 is reserved"
    );
    let reduction_note = if reduction_note.is_empty() {
        "S# FILTER_MODE min/max refused (no reduction)".to_string()
    } else {
        format!("S# FILTER_MODE {}built", reduction_note)
    };
    let nearest_sampler = nearest.create_sampler(context)?;
    let bilinear_sampler = bilinear.create_sampler(context)?;
    let repeat_sampler = repeat.create_sampler(context)?;
    let mirror_sampler = mirror.create_sampler(context)?;
    let border_sampler = border.create_sampler(context)?;

    let table = allocator.create_buffer(
        TABLE_BYTES,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        MemoryKind::Upload,
    )?;
    let mut table_words = Vec::new();
    table_words.extend(descriptor.words());
    for sampler in samplers {
        table_words.extend(sampler.words());
    }
    let table_bytes: Vec<u8> = table_words
        .iter()
        .flat_map(|word| word.to_ne_bytes())
        .collect();
    unsafe { table.allocation.write(&table_bytes) }
        .ok_or_else(|| anyhow!("descriptor table buffer is not mapped"))?;

    let coordinates = allocator.create_buffer(
        COORD_BYTES,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        MemoryKind::Upload,
    )?;
    unsafe { coordinates.allocation.write(&coordinate_bytes()) }
        .ok_or_else(|| anyhow!("coordinate buffer is not mapped"))?;

    let module = program_module()?;
    let reflection = TextureReflection::image_and_sampler();

    let descriptor_buffer = DescriptorBuffer::new(context)?;
    let (slots, layout) = texture::layout(device, &descriptor_buffer, &context.limits, SLOTS)?;
    ensure!(
        slots > BORDER_SLOT,
        "the device's texture budget of {slots} slots cannot hold sampler slot {BORDER_SLOT}"
    );
    let mut heap = Heap::new(&descriptor_buffer, &allocator, &layout, 1)?;
    heap.write_sampled_image(
        &descriptor_buffer,
        0,
        reflection.image_binding,
        IMAGE_SLOT,
        image.view,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )?;
    let past = heap
        .write_sampled_image(
            &descriptor_buffer,
            0,
            reflection.image_binding,
            slots,
            image.view,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )
        .unwrap_err()
        .to_string();
    ensure!(
        past == format!("image slot {slots} is outside the {slots}-entry binding 0"),
        "unexpected one-past image slot error: {past}"
    );
    for (slot, sampler) in [
        (NEAREST_SLOT, nearest_sampler),
        (BILINEAR_SLOT, bilinear_sampler),
        (REPEAT_SLOT, repeat_sampler),
        (MIRROR_SLOT, mirror_sampler),
        (BORDER_SLOT, border_sampler),
    ] {
        heap.write_sampler(
            &descriptor_buffer,
            0,
            reflection.sampler_binding,
            slot,
            sampler,
        )?;
    }
    // One past the fixed set's sampler array is refused by name, before any
    // command records the bad slot.
    let past = heap
        .write_sampler(
            &descriptor_buffer,
            0,
            reflection.sampler_binding,
            slots,
            nearest_sampler,
        )
        .unwrap_err()
        .to_string();
    ensure!(
        past == format!("sampler slot {slots} is outside the {slots}-entry binding 1"),
        "unexpected one-past sampler slot error: {past}"
    );

    let pipeline = ComputePipeline::new(
        context,
        Some(layout.layout),
        &module.words,
        PUSH_BYTES,
        context.limits.max_push_constants_size,
        module.required_subgroup_size,
        module.lds_array_bytes,
        true,
    )?;

    let mut push = [0u8; PUSH_BYTES as usize];
    push[0..4].copy_from_slice(&(table.address as u32).to_ne_bytes());
    push[4..8].copy_from_slice(&((table.address >> 32) as u32).to_ne_bytes());
    push[8..12].copy_from_slice(&(output.address as u32).to_ne_bytes());
    push[12..16].copy_from_slice(&((output.address >> 32) as u32).to_ne_bytes());
    push[16..20].copy_from_slice(&(coordinates.address as u32).to_ne_bytes());
    push[20..24].copy_from_slice(&((coordinates.address >> 32) as u32).to_ne_bytes());

    let frame = frames.begin(device)?;
    let cmd = frame.cmd;
    let mut barriers = Barriers::new();
    // UNDEFINED -> TRANSFER_DST_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL; the
    // output starts as TRANSFER_DST for the 0xCCCCCCCC pre-fill.
    barriers.transition_image(&image, ResourceState::Common, ResourceState::CopyDest);
    barriers.transition_buffer(
        output.buffer,
        ResourceState::Common,
        ResourceState::CopyDest,
    );
    barriers.record(device, cmd);
    unsafe {
        device.cmd_copy_buffer(
            cmd,
            clear.buffer,
            output.buffer,
            &[vk::BufferCopy::default().size(OUTPUT_BYTES)],
        );
        device.cmd_copy_buffer_to_image(
            cmd,
            upload.buffer,
            image.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .mip_level(0)
                        .base_array_layer(0)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: SIZE,
                    height: SIZE,
                    depth: 1,
                })],
        );
    }
    barriers.transition_image(
        &image,
        ResourceState::CopyDest,
        ResourceState::NonPixelShaderResource,
    );
    barriers.transition_buffer(
        output.buffer,
        ResourceState::CopyDest,
        ResourceState::UnorderedAccess,
    );
    barriers.record(device, cmd);

    pipeline.bind_only(device, cmd, &push)?;
    heap.bind(&descriptor_buffer, cmd);
    heap.bind_set(
        &descriptor_buffer,
        cmd,
        vk::PipelineBindPoint::COMPUTE,
        pipeline.layout,
        0,
        0,
    )?;
    unsafe { device.cmd_dispatch(cmd, 1, 1, 1) };

    barriers.transition_buffer(
        output.buffer,
        ResourceState::UnorderedAccess,
        ResourceState::CopySource,
    );
    barriers.record(device, cmd);
    unsafe {
        device.cmd_copy_buffer(
            cmd,
            output.buffer,
            readback.buffer,
            &[vk::BufferCopy::default().size(OUTPUT_BYTES)],
        );
        // Execution ordering is not memory visibility for the host.
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&[barrier(
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::HOST_READ,
            )]),
        );
    }

    let value = frames.submit(device, context.queue, &[], &[])?;
    frames.timeline().wait(device, value)?;

    let bytes = unsafe { readback.allocation.read(OUTPUT_BYTES as usize) }
        .ok_or_else(|| anyhow!("readback buffer is not mapped"))?;
    let got: &[f32] = unsafe {
        std::slice::from_raw_parts(bytes.as_ptr() as *const f32, INVOCATIONS as usize * 32)
    };
    let (channels, bit_exact) = check_samples(got, true)?;
    let (partial_channels, partial_exact) = check_partial_dmask(
        context,
        &mut frames,
        &descriptor_buffer,
        &layout,
        &mut heap,
        &clear,
        &output,
        &readback,
        &push,
    )?;
    let (masked_active, masked_inactive) = check_masked_gather(
        context,
        &mut frames,
        &descriptor_buffer,
        &layout,
        &mut heap,
        &clear,
        &output,
        &readback,
        &push,
    )?;
    let (mip_near_r, mip_lin_r) = check_mipmap_modes(
        context,
        &allocator,
        &mut frames,
        &descriptor_buffer,
        &layout,
        &mut heap,
    )?;

    println!(
        "device: {} | texsample 4x4 RGBA8: {channels} channels exact ({bit_exact} bit-exact), clamp/repeat/mirror/border samplers, 16 texel centres + 32 outside invocations, sampler slots 1..{BORDER_SLOT} of {slots} | partial dmask (load 0x3 + sample 0x5): {partial_channels} channels exact ({partial_exact} bit-exact) | masked gather4_lz: {masked_active} active channels exact + {masked_inactive} inactive sentinels preserved | 2-mip Lod 0.25: mip_filter=Nearest R={mip_near_r:.3}, mip_filter=Linear R={mip_lin_r:.3} | {reduction_note} | timeline value {value}",
        context.name,
    );

    pipeline.destroy(device);
    heap.destroy(&allocator);
    layout.destroy(device);
    unsafe {
        for sampler in [
            border_sampler,
            mirror_sampler,
            repeat_sampler,
            bilinear_sampler,
            nearest_sampler,
        ] {
            device.destroy_sampler(sampler, None);
        }
    }
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(coordinates);
    allocator.destroy_buffer(clear);
    allocator.destroy_buffer(output);
    allocator.destroy_buffer(table);
    allocator.destroy_image(image);
    allocator.destroy_buffer(upload);
    frames.destroy(device);
    Ok(())
}

/// Dispatch `PARTIAL_DMASK_PROGRAM` against the 4x4 texture + nearest sampler
/// and check packed `image_load dmask:0x3` (R, G) and `image_sample dmask:0x5` (R, B).
#[allow(clippy::too_many_arguments)]
fn check_partial_dmask(
    context: &Context,
    frames: &mut Frames,
    descriptor_buffer: &DescriptorBuffer,
    layout: &gantry_host::pipeline::DescriptorLayout,
    heap: &mut Heap,
    clear: &gantry_host::resources::Buffer,
    output: &gantry_host::resources::Buffer,
    readback: &gantry_host::resources::Buffer,
    push: &[u8; PUSH_BYTES as usize],
) -> Result<(usize, usize)> {
    const PARTIAL_BYTES: u64 = INVOCATIONS as u64 * 16;
    let device = &context.device;
    let module = compile_program(&PARTIAL_DMASK_PROGRAM)?;
    let pipeline = ComputePipeline::new(
        context,
        Some(layout.layout),
        &module.words,
        PUSH_BYTES,
        context.limits.max_push_constants_size,
        module.required_subgroup_size,
        module.lds_array_bytes,
        true,
    )?;
    let run_res = (|| -> Result<(usize, usize)> {
        let frame = frames.begin(device)?;
        let cmd = frame.cmd;
        let mut barriers = Barriers::new();
        barriers.transition_buffer(
            output.buffer,
            ResourceState::CopySource,
            ResourceState::CopyDest,
        );
        barriers.record(device, cmd);
        unsafe {
            device.cmd_copy_buffer(
                cmd,
                clear.buffer,
                output.buffer,
                &[vk::BufferCopy::default().size(PARTIAL_BYTES)],
            );
        }
        barriers.transition_buffer(
            output.buffer,
            ResourceState::CopyDest,
            ResourceState::UnorderedAccess,
        );
        barriers.record(device, cmd);

        pipeline.bind_only(device, cmd, push)?;
        heap.bind(descriptor_buffer, cmd);
        heap.bind_set(
            descriptor_buffer,
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            pipeline.layout,
            0,
            0,
        )?;
        unsafe { device.cmd_dispatch(cmd, 1, 1, 1) };

        barriers.transition_buffer(
            output.buffer,
            ResourceState::UnorderedAccess,
            ResourceState::CopySource,
        );
        barriers.record(device, cmd);
        unsafe {
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&[barrier(
                    vk::PipelineStageFlags2::TRANSFER | vk::PipelineStageFlags2::HOST,
                    vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::HOST_READ,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                )]),
            );
            device.cmd_copy_buffer(
                cmd,
                output.buffer,
                readback.buffer,
                &[vk::BufferCopy::default().size(PARTIAL_BYTES)],
            );
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&[barrier(
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::HOST,
                    vk::AccessFlags2::HOST_READ,
                )]),
            );
        }
        let value = frames.submit(device, context.queue, &[], &[])?;
        frames.timeline().wait(device, value)?;

        let bytes = unsafe { readback.allocation.read(PARTIAL_BYTES as usize) }
            .ok_or_else(|| anyhow!("partial dmask readback buffer is not mapped"))?;
        let got: &[f32] = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr() as *const f32, INVOCATIONS as usize * 4)
        };
        let mut checked = 0;
        let mut bit_exact = 0;
        for tid in 0..INVOCATIONS as i32 {
            let x = (tid & 7) - 2;
            let y = (tid >> 3) - 1;
            let in_bounds = (0..SIZE as i32).contains(&x) && (0..SIZE as i32).contains(&y);
            let load_expected = if in_bounds {
                let texel = TEXELS[y as usize * SIZE as usize + x as usize];
                [texel[0], texel[1]]
            } else {
                [0, 0]
            };
            let clamped = clamp_texel(2 * y + 1) * SIZE as usize + clamp_texel(2 * x + 1);
            let sample_texel = TEXELS[clamped];
            let expected = [
                ("load R", load_expected[0], got[tid as usize * 4]),
                ("load G", load_expected[1], got[tid as usize * 4 + 1]),
                ("sample R", sample_texel[0], got[tid as usize * 4 + 2]),
                ("sample B", sample_texel[2], got[tid as usize * 4 + 3]),
            ];
            for (label, byte, value) in expected {
                if !in_bounds && label.starts_with("load") {
                    if value.to_bits() != 0 {
                        return Err(anyhow!(
                            "partial dmask invocation {tid} ({x}, {y}) {label} is {value}, expected 0.0"
                        ));
                    }
                    bit_exact += 1;
                    checked += 1;
                    continue;
                }
                let want = f32::from(byte) / 255.0;
                if byte == 0 || byte == 255 {
                    if value.to_bits() != want.to_bits() {
                        return Err(anyhow!(
                            "partial dmask invocation {tid} ({x}, {y}) {label} is {value}, expected exactly {want}"
                        ));
                    }
                    bit_exact += 1;
                }
                let round_trip = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
                if round_trip != byte {
                    return Err(anyhow!(
                        "partial dmask invocation {tid} ({x}, {y}) {label} reads {value} ({round_trip}), expected {byte}"
                    ));
                }
                checked += 1;
            }
        }
        Ok((checked, bit_exact))
    })();
    pipeline.destroy(device);
    run_res
}

/// Dispatch `MASKED_GATHER_LZ_PROGRAM` against the 4x4 texture + nearest-clamp
/// sampler under narrowed `EXEC` (`(tid & 1) == 0`), verifying active-lane R
/// gather corners and exact preservation of `0xDEAD_0008..=0xDEAD_000B` in
/// inactive odd lanes (which also hold `(qNaN, -5.0)` coordinates).
#[allow(clippy::too_many_arguments)]
fn check_masked_gather(
    context: &Context,
    frames: &mut Frames,
    descriptor_buffer: &DescriptorBuffer,
    layout: &gantry_host::pipeline::DescriptorLayout,
    heap: &mut Heap,
    clear: &gantry_host::resources::Buffer,
    output: &gantry_host::resources::Buffer,
    readback: &gantry_host::resources::Buffer,
    push: &[u8; PUSH_BYTES as usize],
) -> Result<(usize, usize)> {
    const MASKED_BYTES: u64 = INVOCATIONS as u64 * 16;
    let device = &context.device;
    let module = compile_program(&MASKED_GATHER_LZ_PROGRAM)?;
    ensure!(
        module.required_subgroup_size.is_none(),
        "masked gather4_lz unexpectedly required subgroup size {:?}",
        module.required_subgroup_size
    );
    let pipeline = ComputePipeline::new(
        context,
        Some(layout.layout),
        &module.words,
        PUSH_BYTES,
        context.limits.max_push_constants_size,
        module.required_subgroup_size,
        module.lds_array_bytes,
        true,
    )?;
    let run_res = (|| -> Result<(usize, usize)> {
        let frame = frames.begin(device)?;
        let cmd = frame.cmd;
        let mut barriers = Barriers::new();
        barriers.transition_buffer(
            output.buffer,
            ResourceState::CopySource,
            ResourceState::CopyDest,
        );
        barriers.record(device, cmd);
        unsafe {
            device.cmd_copy_buffer(
                cmd,
                clear.buffer,
                output.buffer,
                &[vk::BufferCopy::default().size(MASKED_BYTES)],
            );
        }
        barriers.transition_buffer(
            output.buffer,
            ResourceState::CopyDest,
            ResourceState::UnorderedAccess,
        );
        barriers.record(device, cmd);

        pipeline.bind_only(device, cmd, push)?;
        heap.bind(descriptor_buffer, cmd);
        heap.bind_set(
            descriptor_buffer,
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            pipeline.layout,
            0,
            0,
        )?;
        unsafe { device.cmd_dispatch(cmd, 1, 1, 1) };

        barriers.transition_buffer(
            output.buffer,
            ResourceState::UnorderedAccess,
            ResourceState::CopySource,
        );
        barriers.record(device, cmd);
        unsafe {
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&[barrier(
                    vk::PipelineStageFlags2::TRANSFER | vk::PipelineStageFlags2::HOST,
                    vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::HOST_READ,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                )]),
            );
            device.cmd_copy_buffer(
                cmd,
                output.buffer,
                readback.buffer,
                &[vk::BufferCopy::default().size(MASKED_BYTES)],
            );
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&[barrier(
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::HOST,
                    vk::AccessFlags2::HOST_READ,
                )]),
            );
        }
        let value = frames.submit(device, context.queue, &[], &[])?;
        frames.timeline().wait(device, value)?;

        let bytes = unsafe { readback.allocation.read(MASKED_BYTES as usize) }
            .ok_or_else(|| anyhow!("masked gather4_lz readback buffer is not mapped"))?;
        let got: &[u32] = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr() as *const u32, INVOCATIONS as usize * 4)
        };
        let mut active_channels = 0;
        let mut inactive_channels = 0;
        for tid in 0..INVOCATIONS as usize {
            if (tid & 1) == 0 {
                let i = ((tid >> 1) & 1) as usize;
                let j = ((tid >> 2) & 1) as usize;
                let want_bytes = [
                    TEXELS[(j + 1) * SIZE as usize + i][0],
                    TEXELS[(j + 1) * SIZE as usize + (i + 1)][0],
                    TEXELS[j * SIZE as usize + (i + 1)][0],
                    TEXELS[j * SIZE as usize + i][0],
                ];
                for (ch, &byte) in want_bytes.iter().enumerate() {
                    let f = f32::from_bits(got[tid * 4 + ch]);
                    let want = f32::from(byte) / 255.0;
                    if byte == 0 || byte == 255 {
                        ensure!(
                            f.to_bits() == want.to_bits(),
                            "masked gather4_lz tid={tid} ch={ch}: got {f}, expected exactly {want}"
                        );
                    }
                    let round_trip = (f.clamp(0.0, 1.0) * 255.0).round() as u8;
                    ensure!(
                        round_trip == byte,
                        "masked gather4_lz tid={tid} ch={ch}: got {f} ({round_trip}), expected {byte}"
                    );
                    active_channels += 1;
                }
            } else {
                for ch in 0..4 {
                    let want = 0xDEAD_0008 + ch as u32;
                    let bits = got[tid * 4 + ch];
                    ensure!(
                        bits == want,
                        "masked gather4_lz inactive tid={tid} ch={ch}: got 0x{bits:08X}, expected sentinel 0x{want:08X}"
                    );
                    inactive_channels += 1;
                }
            }
        }
        Ok((active_channels, inactive_channels))
    })();
    pipeline.destroy(device);
    run_res
}

/// Raw-Vulkan 2-mip `2x2` `R8G8B8A8_UNORM` readback at explicit `Lod = 0.25`:
/// mip 0 is `[0, 0, 0, 255]` (`R = 0.0`), mip 1 is `[255, 0, 0, 255]` (`R = 1.0`).
/// `VK_SAMPLER_MIPMAP_MODE_NEAREST` picks mip 0 (`0.0`), while
/// `VK_SAMPLER_MIPMAP_MODE_LINEAR` interpolates `0.75 * 0.0 + 0.25 * 1.0 = 0.25`.
fn check_mipmap_modes(
    context: &Context,
    allocator: &Allocator,
    frames: &mut Frames,
    descriptor_buffer: &DescriptorBuffer,
    layout: &gantry_host::pipeline::DescriptorLayout,
    heap: &mut Heap,
) -> Result<(f32, f32)> {
    let device = &context.device;
    let format = vk::Format::R8G8B8A8_UNORM;
    let image = unsafe {
        device.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D {
                    width: 2,
                    height: 2,
                    depth: 1,
                })
                .mip_levels(2)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED),
            None,
        )?
    };
    let requirements = unsafe { device.get_image_memory_requirements(image) };
    let allocation = match allocator.allocate(
        requirements,
        MemoryKind::Device,
        gantry_host::resources::Placement::Optimal,
    ) {
        Ok(alloc) => alloc,
        Err(err) => {
            unsafe { device.destroy_image(image, None) };
            return Err(err);
        }
    };
    if let Err(err) =
        unsafe { device.bind_image_memory(image, allocation.memory, allocation.offset) }
    {
        unsafe { device.destroy_image(image, None) };
        allocator.free(allocation);
        return Err(err.into());
    }
    let view = match unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .base_mip_level(0)
                        .level_count(2)
                        .base_array_layer(0)
                        .layer_count(1),
                ),
            None,
        )
    } {
        Ok(v) => v,
        Err(err) => {
            unsafe { device.destroy_image(image, None) };
            allocator.free(allocation);
            return Err(err.into());
        }
    };

    // Upload buffer: 4 texels for mip 0 (16 B) + 1 texel for mip 1 (4 B).
    let upload =
        allocator.create_buffer(20, vk::BufferUsageFlags::TRANSFER_SRC, MemoryKind::Upload)?;
    let mut texels = [0u8; 20];
    for px in 0..4 {
        texels[px * 4 + 3] = 255; // mip 0: [0, 0, 0, 255]
    }
    texels[16..20].copy_from_slice(&[255, 0, 0, 255]); // mip 1: [255, 0, 0, 255]
    unsafe { upload.allocation.write(&texels) }
        .ok_or_else(|| anyhow!("mip upload buffer is not mapped"))?;

    let output = allocator.create_buffer(
        32,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback =
        allocator.create_buffer(32, vk::BufferUsageFlags::TRANSFER_DST, MemoryKind::Readback)?;

    let make_sampler = |mipmap_mode: vk::SamplerMipmapMode| -> Result<vk::Sampler> {
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(mipmap_mode)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .min_lod(0.0)
            .max_lod(1.0);
        Ok(unsafe { device.create_sampler(&info, None) }?)
    };
    let mip_nearest = make_sampler(vk::SamplerMipmapMode::NEAREST)?;
    let mip_linear = make_sampler(vk::SamplerMipmapMode::LINEAR)?;

    let reflection = TextureReflection::image_and_sampler();
    heap.write_sampled_image(
        descriptor_buffer,
        0,
        reflection.image_binding,
        IMAGE_SLOT,
        view,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )?;
    heap.write_sampler(
        descriptor_buffer,
        0,
        reflection.sampler_binding,
        NEAREST_SLOT,
        mip_nearest,
    )?;
    heap.write_sampler(
        descriptor_buffer,
        0,
        reflection.sampler_binding,
        BILINEAR_SLOT,
        mip_linear,
    )?;

    let words = vkhost::spirv::compute_mip_probe(IMAGE_SLOT, NEAREST_SLOT, BILINEAR_SLOT);
    let pipeline = ComputePipeline::new(
        context,
        Some(layout.layout),
        &words,
        8,
        context.limits.max_push_constants_size,
        None,
        0,
        true,
    )?;

    let frame = frames.begin(device)?;
    let cmd = frame.cmd;
    let subresource_range = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .base_mip_level(0)
        .level_count(2)
        .base_array_layer(0)
        .layer_count(1);
    let to_dst = vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
        .src_access_mask(vk::AccessFlags2::NONE)
        .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .image(image)
        .subresource_range(subresource_range);
    unsafe {
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&[to_dst]),
        );
        device.cmd_copy_buffer_to_image(
            cmd,
            upload.buffer,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[
                vk::BufferImageCopy::default()
                    .buffer_offset(0)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .mip_level(0)
                            .base_array_layer(0)
                            .layer_count(1),
                    )
                    .image_extent(vk::Extent3D {
                        width: 2,
                        height: 2,
                        depth: 1,
                    }),
                vk::BufferImageCopy::default()
                    .buffer_offset(16)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .mip_level(1)
                            .base_array_layer(0)
                            .layer_count(1),
                    )
                    .image_extent(vk::Extent3D {
                        width: 1,
                        height: 1,
                        depth: 1,
                    }),
            ],
        );
        let to_read = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image(image)
            .subresource_range(subresource_range);
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&[to_read]),
        );
    }

    let push = output.address.to_ne_bytes();
    pipeline.bind_only(device, cmd, &push)?;
    heap.bind(descriptor_buffer, cmd);
    heap.bind_set(
        descriptor_buffer,
        cmd,
        vk::PipelineBindPoint::COMPUTE,
        pipeline.layout,
        0,
        0,
    )?;
    unsafe { device.cmd_dispatch(cmd, 1, 1, 1) };

    let mut barriers = Barriers::new();
    barriers.transition_buffer(
        output.buffer,
        ResourceState::UnorderedAccess,
        ResourceState::CopySource,
    );
    barriers.record(device, cmd);
    unsafe {
        device.cmd_copy_buffer(
            cmd,
            output.buffer,
            readback.buffer,
            &[vk::BufferCopy::default().size(32)],
        );
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&[barrier(
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::HOST_READ,
            )]),
        );
    }

    let value = frames.submit(device, context.queue, &[], &[])?;
    frames.timeline().wait(device, value)?;

    let bytes = unsafe { readback.allocation.read(32) }
        .ok_or_else(|| anyhow!("mip readback buffer is not mapped"))?;
    let got: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|w| f32::from_ne_bytes([w[0], w[1], w[2], w[3]]))
        .collect();

    pipeline.destroy(device);
    unsafe {
        device.destroy_sampler(mip_linear, None);
        device.destroy_sampler(mip_nearest, None);
        device.destroy_image_view(view, None);
        device.destroy_image(image, None);
    }
    allocator.free(allocation);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(output);
    allocator.destroy_buffer(upload);

    let (near_r, lin_r) = (got[0], got[4]);
    ensure!(
        near_r.to_bits() == 0.0f32.to_bits(),
        "2-mip Lod 0.25 with mip_filter=Nearest returned {got:?}, expected R == 0.0"
    );
    ensure!(
        (lin_r - 0.25).abs() <= 1.0 / 255.0,
        "2-mip Lod 0.25 with mip_filter=Linear returned {got:?}, expected R ~= 0.25"
    );
    ensure!(
        got[3] == 1.0 && got[7] == 1.0,
        "2-mip Lod 0.25 alpha mismatch: {got:?}"
    );
    Ok((near_r, lin_r))
}

/// `--vkhost` (#168): the same program, texture and samples through
/// `VkHost`, whose fixed set the dispatch binds and whose host-specific slot
/// methods fill it.
mod vkhost {
    use anyhow::{anyhow, ensure, Result};
    use gantry_host::context::{validation_errors, Context};
    use gantry_host::texture::{self, TranslatedImageDescriptor, FORMAT_RGBA8_UNORM};
    use gantry_host::vkhost::{A8Hook, VkHost};
    use gantry_host_api::command::{
        Barrier, BufferCopy, BufferRange, BufferTextureCopy, ColorAttachment, CommandListKind,
        DescriptorTable, DispatchArgs, DrawArgs, Extent3, Offset3, RenderPassDesc, RootConstants,
        RootDescriptor, ScissorRect, SubmitDesc, TextureSubresource, VertexBufferView, Viewport,
    };
    use gantry_host_api::descriptor::{
        AddressMode, BorderColor, BufferView, CompareOp, Descriptor, DescriptorHeapDesc,
        DescriptorKind, DescriptorRange, Filter, SamplerBorder, SamplerDesc, SamplerDescEx,
        SamplerReduction,
    };
    use gantry_host_api::device::A8Path;
    use gantry_host_api::pipeline::{
        ComputePipelineDesc, DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState,
        RenderTargetState, RootParameter, RootSignatureDesc, RootSignatureDescEx, ShaderCode,
        ShaderDesc, ShaderStage, StaticSampler, StaticSamplerEx, TableRange, VertexElement,
        VertexFormat,
    };
    use gantry_host_api::resource::{
        BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange,
        TextureAspect, TextureDesc, TextureUsage, TextureViewDesc, TextureViewDimension,
    };
    use gantry_host_api::{BufferId, GpuError, GpuResult, HostGpu};
    use gfx10_spv::io::{Input, Io};
    use gfx10_spv::ir::Reg;
    use gfx10_spv::spirv::{
        emit_compute_root, RootBlock, RootShape, SgprBinding, TextureReflection,
    };

    use super::{
        check_samples, coordinate_bytes, program_module, COORD_BYTES, INVOCATIONS, OUTPUT_BYTES,
        PUSH_BYTES, SIZE, TABLE_BYTES, TEXELS, TEXEL_BYTES,
    };

    /// Long enough to never race, short enough that a lost signal fails.
    const DEADLINE_NS: u64 = 10_000_000_000;

    /// Hand-written SPIR-V 1.5 for the draw: a vertex stage that passes
    /// location 0's position through, and a fragment stage that samples
    /// RFC 0005's set at the pixel centre. Both declare the `[Constants { 1
    /// }]` push block their signature names, and neither reads it.
    pub(super) mod spirv {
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

        /// The scalar types, `void`'s function type, and the push block
        /// `{ uint }` and its variable; returns `(void, function, uint,
        /// float)`.
        fn common(w: &mut Writer, block: u32, push: u32) -> (u32, u32, u32, u32) {
            let (void, function, uint, float) = (w.id(), w.id(), w.id(), w.id());
            w.op(19, &[void]);
            w.op(33, &[function, void]);
            w.op(21, &[uint, 32, 0]);
            w.op(22, &[float, 32]);
            w.op(30, &[block, uint]);
            let push_pointer = w.id();
            w.op(32, &[push_pointer, 9, block]);
            w.op(59, &[push_pointer, push, 9]);
            (void, function, uint, float)
        }

        /// `gl_Position = vec4(position, 1)`.
        pub fn vertex() -> Vec<u32> {
            let mut w = Writer::new();
            w.op(17, &[1]); // Shader
            w.op(14, &[0, 1]); // Logical GLSL450
            let (main, push, position, input, block) = (w.id(), w.id(), w.id(), w.id(), w.id());
            let mut entry = vec![0, main];
            entry.extend(MAIN);
            entry.extend([push, position, input]);
            w.op(15, &entry);
            w.op(71, &[block, 2]); // Block
            w.op(72, &[block, 0, 35, 0]); // Offset 0
            w.op(71, &[position, 11, 0]); // BuiltIn Position
            w.op(71, &[input, 30, 0]); // Location 0
            let (void, function, _, float) = common(&mut w, block, push);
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

        pub enum FragmentMode {
            /// `OpImageSampleExplicitLod` at LOD 0 with `uv = FragCoord.xy / 4 + uv_offset`.
            Sample { uv_offset: f32 },
            /// `OpImageSampleExplicitLod` at an explicit `lod` with the same coordinate:
            /// a positive LOD selects the sampler's minification filter and a
            /// non-positive one its magnification filter.
            SampleLod { uv_offset: f32, lod: f32 },
            /// `OpImageSampleDrefExplicitLod` at LOD 0 with `uv = FragCoord.xy / 4` and reference `dref`.
            Dref { dref: f32 },
        }

        /// Fragment shader sampling RFC 0005's fixed set at explicit LOD 0.
        pub fn fragment(image_slot: u32, sampler_slot: u32, mode: FragmentMode) -> Vec<u32> {
            let depth_flag = u32::from(matches!(mode, FragmentMode::Dref { .. }));
            let mut w = Writer::new();
            w.op(17, &[1]); // Shader
            w.op(17, &[5302]); // RuntimeDescriptorArray
            w.op(14, &[0, 1]);
            let (main, push, frag_coord, output, images, samplers, block) =
                (w.id(), w.id(), w.id(), w.id(), w.id(), w.id(), w.id());
            let mut entry = vec![4, main];
            entry.extend(MAIN);
            entry.extend([push, frag_coord, output, images, samplers]);
            w.op(15, &entry);
            w.op(16, &[main, 7]); // OriginUpperLeft
            w.op(71, &[block, 2]);
            w.op(72, &[block, 0, 35, 0]);
            w.op(71, &[frag_coord, 11, 15]); // BuiltIn FragCoord
            w.op(71, &[output, 30, 0]);
            w.op(71, &[images, 34, 0]); // DescriptorSet 0
            w.op(71, &[images, 33, 0]); // Binding 0
            w.op(71, &[samplers, 34, 0]);
            w.op(71, &[samplers, 33, 1]); // Binding 1
            let (void, function, uint, float) = common(&mut w, block, push);
            let (vec2, vec4, input_pointer, output_pointer) = (w.id(), w.id(), w.id(), w.id());
            w.op(23, &[vec2, float, 2]);
            w.op(23, &[vec4, float, 4]);
            w.op(32, &[input_pointer, 1, vec4]);
            w.op(59, &[input_pointer, frag_coord, 1]);
            w.op(32, &[output_pointer, 3, vec4]);
            w.op(59, &[output_pointer, output, 3]);
            let (image, image_array, image_array_pointer, image_pointer) =
                (w.id(), w.id(), w.id(), w.id());
            w.op(25, &[image, float, 1, depth_flag, 0, 0, 1, 0]); // 2D, sampled, Unknown
            w.op(29, &[image_array, image]);
            w.op(32, &[image_array_pointer, 0, image_array]);
            w.op(59, &[image_array_pointer, images, 0]);
            w.op(32, &[image_pointer, 0, image]);
            let (sampler, sampler_array, sampler_array_pointer, sampler_pointer) =
                (w.id(), w.id(), w.id(), w.id());
            w.op(26, &[sampler]);
            w.op(29, &[sampler_array, sampler]);
            w.op(32, &[sampler_array_pointer, 0, sampler_array]);
            w.op(59, &[sampler_array_pointer, samplers, 0]);
            w.op(32, &[sampler_pointer, 0, sampler]);
            let sampled = w.id();
            w.op(27, &[sampled, image]);
            let (image_index, sampler_index, quarter, zero, one, param) =
                (w.id(), w.id(), w.id(), w.id(), w.id(), w.id());
            w.op(43, &[uint, image_index, image_slot]);
            w.op(43, &[uint, sampler_index, sampler_slot]);
            w.op(43, &[float, quarter, 0.25f32.to_bits()]);
            w.op(43, &[float, zero, 0]);
            w.op(43, &[float, one, 1.0f32.to_bits()]);
            let param_bits = match mode {
                FragmentMode::Sample { uv_offset } | FragmentMode::SampleLod { uv_offset, .. } => {
                    uv_offset.to_bits()
                }
                FragmentMode::Dref { dref } => dref.to_bits(),
            };
            w.op(43, &[float, param, param_bits]);
            let lod = match mode {
                FragmentMode::SampleLod { lod, .. } => {
                    let lod_constant = w.id();
                    w.op(43, &[float, lod_constant, lod.to_bits()]);
                    lod_constant
                }
                _ => zero,
            };
            let offset_vec = w.id();
            w.op(44, &[vec2, offset_vec, param, param]);
            let label = w.id();
            w.op(54, &[void, main, 0, function]);
            w.op(248, &[label]);
            let (image_element, loaded_image) = (w.id(), w.id());
            w.op(65, &[image_pointer, image_element, images, image_index]);
            w.op(61, &[image, loaded_image, image_element]);
            let (sampler_element, loaded_sampler) = (w.id(), w.id());
            w.op(
                65,
                &[sampler_pointer, sampler_element, samplers, sampler_index],
            );
            w.op(61, &[sampler, loaded_sampler, sampler_element]);
            let combined = w.id();
            w.op(86, &[sampled, combined, loaded_image, loaded_sampler]);
            let (coord, xy, scaled) = (w.id(), w.id(), w.id());
            w.op(61, &[vec4, coord, frag_coord]);
            w.op(79, &[vec2, xy, coord, coord, 0, 1]);
            w.op(142, &[vec2, scaled, xy, quarter]);
            let colour = match mode {
                FragmentMode::Sample { .. } | FragmentMode::SampleLod { .. } => {
                    let (uv, colour) = (w.id(), w.id());
                    w.op(129, &[vec2, uv, scaled, offset_vec]);
                    w.op(88, &[vec4, colour, combined, uv, 2, lod]); // Lod
                    colour
                }
                FragmentMode::Dref { .. } => {
                    let (cmp, colour) = (w.id(), w.id());
                    w.op(90, &[float, cmp, combined, scaled, param, 2, zero]); // OpImageSampleDrefExplicitLod
                    w.op(80, &[vec4, colour, cmp, zero, zero, one]);
                    colour
                }
            };
            w.op(62, &[output, colour]);
            w.op(253, &[]);
            w.op(56, &[]);
            w.finish()
        }

        /// Compute shader sampling `images[image_slot]` at `(0.5, 0.5)` with
        /// explicit `Lod = 0.25` through `samplers[near_slot]` and
        /// `samplers[lin_slot]`, storing both `vec4` results to the `u64`
        /// address in push constants.
        pub fn compute_mip_probe(image_slot: u32, near_slot: u32, lin_slot: u32) -> Vec<u32> {
            let mut w = Writer::new();
            w.op(17, &[1]); // Shader
            w.op(17, &[11]); // Int64
            w.op(17, &[5347]); // PhysicalStorageBufferAddresses
            w.op(17, &[5302]); // RuntimeDescriptorArray
            let ext = b"SPV_KHR_physical_storage_buffer\0";
            let ext_words: Vec<u32> = ext
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            w.op(10, &ext_words);
            w.op(14, &[5348, 1]); // PhysicalStorageBuffer64, GLSL450
            let (main, push, images, samplers, push_block, out_block) =
                (w.id(), w.id(), w.id(), w.id(), w.id(), w.id());
            let mut entry = vec![5, main];
            entry.extend(MAIN);
            entry.extend([push, images, samplers]);
            w.op(15, &entry);
            w.op(16, &[main, 17, 1, 1, 1]); // LocalSize 1 1 1
            w.op(71, &[push_block, 2]); // Block
            w.op(72, &[push_block, 0, 35, 0]); // Offset 0
            w.op(71, &[out_block, 2]); // Block
            w.op(72, &[out_block, 0, 35, 0]); // Offset 0
            w.op(72, &[out_block, 1, 35, 16]); // Offset 16
            w.op(71, &[images, 34, 0]); // DescriptorSet 0
            w.op(71, &[images, 33, 0]); // Binding 0
            w.op(71, &[samplers, 34, 0]); // DescriptorSet 0
            w.op(71, &[samplers, 33, 1]); // Binding 1
            let (void, function, uint, ulong, float) = (w.id(), w.id(), w.id(), w.id(), w.id());
            w.op(19, &[void]);
            w.op(33, &[function, void]);
            w.op(21, &[uint, 32, 0]);
            w.op(21, &[ulong, 64, 0]);
            w.op(22, &[float, 32]);
            let (vec2, vec4) = (w.id(), w.id());
            w.op(23, &[vec2, float, 2]);
            w.op(23, &[vec4, float, 4]);
            w.op(30, &[push_block, ulong]);
            let (push_ptr, push_ulong_ptr) = (w.id(), w.id());
            w.op(32, &[push_ptr, 9, push_block]);
            w.op(59, &[push_ptr, push, 9]);
            w.op(32, &[push_ulong_ptr, 9, ulong]);
            w.op(30, &[out_block, vec4, vec4]);
            let (out_ptr, vec4_psb_ptr) = (w.id(), w.id());
            w.op(32, &[out_ptr, 5349, out_block]);
            w.op(32, &[vec4_psb_ptr, 5349, vec4]);
            let (image, image_array, image_array_pointer, image_pointer) =
                (w.id(), w.id(), w.id(), w.id());
            w.op(25, &[image, float, 1, 0, 0, 0, 1, 0]);
            w.op(29, &[image_array, image]);
            w.op(32, &[image_array_pointer, 0, image_array]);
            w.op(59, &[image_array_pointer, images, 0]);
            w.op(32, &[image_pointer, 0, image]);
            let (sampler, sampler_array, sampler_array_pointer, sampler_pointer) =
                (w.id(), w.id(), w.id(), w.id());
            w.op(26, &[sampler]);
            w.op(29, &[sampler_array, sampler]);
            w.op(32, &[sampler_array_pointer, 0, sampler_array]);
            w.op(59, &[sampler_array_pointer, samplers, 0]);
            w.op(32, &[sampler_pointer, 0, sampler]);
            let sampled = w.id();
            w.op(27, &[sampled, image]);
            let (c_img, c_s0, c_s1, c_0, c_1, c_half, c_lod, c_uv) = (
                w.id(),
                w.id(),
                w.id(),
                w.id(),
                w.id(),
                w.id(),
                w.id(),
                w.id(),
            );
            w.op(43, &[uint, c_img, image_slot]);
            w.op(43, &[uint, c_s0, near_slot]);
            w.op(43, &[uint, c_s1, lin_slot]);
            w.op(43, &[uint, c_0, 0]);
            w.op(43, &[uint, c_1, 1]);
            w.op(43, &[float, c_half, 0.5f32.to_bits()]);
            w.op(43, &[float, c_lod, 0.25f32.to_bits()]);
            w.op(44, &[vec2, c_uv, c_half, c_half]);
            let label = w.id();
            w.op(54, &[void, main, 0, function]);
            w.op(248, &[label]);
            let (addr_ptr, addr, out_base) = (w.id(), w.id(), w.id());
            w.op(65, &[push_ulong_ptr, addr_ptr, push, c_0]);
            w.op(61, &[ulong, addr, addr_ptr]);
            w.op(120, &[out_ptr, out_base, addr]);
            let (img_elem, loaded_img) = (w.id(), w.id());
            w.op(65, &[image_pointer, img_elem, images, c_img]);
            w.op(61, &[image, loaded_img, img_elem]);
            let (s0_elem, loaded_s0, comb0, res0) = (w.id(), w.id(), w.id(), w.id());
            w.op(65, &[sampler_pointer, s0_elem, samplers, c_s0]);
            w.op(61, &[sampler, loaded_s0, s0_elem]);
            w.op(86, &[sampled, comb0, loaded_img, loaded_s0]);
            w.op(88, &[vec4, res0, comb0, c_uv, 2, c_lod]);
            let (s1_elem, loaded_s1, comb1, res1) = (w.id(), w.id(), w.id(), w.id());
            w.op(65, &[sampler_pointer, s1_elem, samplers, c_s1]);
            w.op(61, &[sampler, loaded_s1, s1_elem]);
            w.op(86, &[sampled, comb1, loaded_img, loaded_s1]);
            w.op(88, &[vec4, res1, comb1, c_uv, 2, c_lod]);
            let (ptr0, ptr1) = (w.id(), w.id());
            w.op(65, &[vec4_psb_ptr, ptr0, out_base, c_0]);
            w.op(62, &[ptr0, res0, 2, 16]);
            w.op(65, &[vec4_psb_ptr, ptr1, out_base, c_1]);
            w.op(62, &[ptr1, res1, 2, 16]);
            w.op(253, &[]);
            w.op(56, &[]);
            w.finish()
        }
    }

    pub fn run(context: Context, validation: bool, device: Option<usize>) -> Result<()> {
        // RFC 0005 section 6: no fallback when a feature is missing.
        texture::check_features(&context)?;
        let name = context.name.clone();
        let host = VkHost::new(context)?;
        let line = check(&host)?;
        // The host owns the device; dropping it destroys the device, so
        // anything the layer reports there is counted below.
        drop(host);
        // (RFC 0012 section 14.3) The A8 border run opens a host on each
        // path of its own, after the first one is gone.
        let a8_border = verify_a8_border(validation, device)?;
        let errors = validation_errors();
        ensure!(errors == 0, "{errors} Vulkan validation error(s)");
        println!("device: {name} | {line} | {a8_border}");
        Ok(())
    }

    /// `result` must be exactly `expected`.
    fn refused<T>(what: &str, result: GpuResult<T>, expected: GpuError) -> Result<()> {
        match result {
            Err(error) if error == expected => Ok(()),
            Err(error) => Err(anyhow!("{what}: expected {expected:?}, got {error:?}")),
            Ok(_) => Err(anyhow!("{what}: expected {expected:?}, got success")),
        }
    }

    fn fill(host: &dyn HostGpu, buffer: BufferId, bytes: &[u8]) -> Result<()> {
        let mut window = host.map_buffer(buffer, 0, bytes.len() as u64)?;
        window.write(0, bytes)?;
        host.unmap_buffer(window);
        Ok(())
    }

    fn read(host: &dyn HostGpu, buffer: BufferId, len: u64) -> Result<Vec<u8>> {
        let mut bytes = vec![0u8; len as usize];
        let mut window = host.map_buffer(buffer, 0, len)?;
        window.read(0, &mut bytes)?;
        host.unmap_buffer(window);
        Ok(bytes)
    }

    fn buffer(
        host: &dyn HostGpu,
        size: u64,
        usage: BufferUsage,
        memory: MemoryClass,
    ) -> Result<BufferId> {
        Ok(host.create_buffer(&BufferDesc::new(size, usage).in_memory(memory))?)
    }

    /// One filter and one address mode on every axis.
    fn sampler(filter: Filter, mode: AddressMode) -> SamplerDesc {
        SamplerDesc {
            filter,
            address_u: mode,
            address_v: mode,
            address_w: mode,
            ..SamplerDesc::default()
        }
    }

    fn check(host: &VkHost) -> Result<String> {
        use ResourceState::{
            Common, CopyDest, CopySource, RenderTarget, ShaderResource, UnorderedAccess,
        };
        let gpu: &dyn HostGpu = host;
        let format = Format::R8G8B8A8Unorm;
        let colour = SubresourceRange::single(TextureAspect::Color);

        // Image slots: the decoy view takes slot 1 and the sampled view
        // slot 2; asking again answers the same slot.
        let texture = gpu.create_texture(&TextureDesc::texture_2d(
            SIZE,
            SIZE,
            format,
            TextureUsage::SAMPLED,
        ))?;
        let decoy = gpu.create_texture_view(&TextureViewDesc::level_zero(texture, format))?;
        let view = gpu.create_texture_view(&TextureViewDesc::level_zero(texture, format))?;
        let decoy_slot = host.image_slot(decoy)?;
        let image_slot = host.image_slot(view)?;
        ensure!(
            (decoy_slot, image_slot, host.image_slot(view)?) == (1, 2, 2),
            "image slots {decoy_slot}, {image_slot}, expected 1 and 2"
        );
        // The decoy's slot goes with it, once no submission can read it.
        gpu.destroy_texture_view(decoy);

        // Sampler slots: a static sampler takes slot 1, and an equal hold
        // shares it; when anisotropy is supported, a second static sampler
        // takes slot 2 and shares it with the fifth S#, otherwise the fifth
        // S# is the nearest sampler again.
        let max_aniso = if host.context().features.sampler_anisotropy {
            host.context().limits.max_sampler_anisotropy
        } else {
            1.0
        };
        let valid_aniso = if max_aniso.is_finite() && max_aniso >= 2.0 {
            Some((max_aniso.floor() as u32).min(4))
        } else {
            None
        };
        let over_aniso = if max_aniso.is_finite() && max_aniso >= 1024.0 {
            (max_aniso.floor() as u32).saturating_add(1)
        } else {
            1024
        };
        let nearest = sampler(Filter::Nearest, AddressMode::Clamp);
        let border_transparent = SamplerDesc {
            border_color: BorderColor::TransparentBlack,
            ..sampler(Filter::Nearest, AddressMode::Border)
        };
        let border_white_mixed = SamplerDesc {
            filter: Filter::Linear,
            mip_filter: Filter::Nearest,
            border_color: BorderColor::OpaqueWhite,
            ..sampler(Filter::Linear, AddressMode::Border)
        };
        let border_black_mixed = SamplerDesc {
            filter: Filter::Nearest,
            mip_filter: Filter::Linear,
            border_color: BorderColor::OpaqueBlack,
            ..sampler(Filter::Nearest, AddressMode::Border)
        };
        let compare_less = SamplerDesc {
            compare: Some(CompareOp::Less),
            ..nearest
        };
        let mut statics = vec![
            StaticSampler {
                shader_register: 0,
                register_space: 0,
                desc: nearest,
            },
            StaticSampler {
                shader_register: 1,
                register_space: 0,
                desc: border_white_mixed,
            },
            StaticSampler {
                shader_register: 2,
                register_space: 0,
                desc: compare_less,
            },
        ];
        if let Some(aniso) = valid_aniso {
            statics.push(StaticSampler {
                shader_register: 3,
                register_space: 0,
                desc: SamplerDesc {
                    max_anisotropy: aniso,
                    ..sampler(Filter::Linear, AddressMode::Clamp)
                },
            });
        }
        let sharing =
            gpu.create_root_signature(&RootSignatureDesc::new(&[]).with_static_samplers(&statics))?;
        let samplers = [
            nearest,
            sampler(Filter::Linear, AddressMode::Clamp),
            sampler(Filter::Nearest, AddressMode::Wrap),
            sampler(Filter::Nearest, AddressMode::Mirror),
            border_transparent,
        ];
        let sampler_slots = samplers
            .iter()
            .map(|desc| host.acquire_sampler_slot(desc))
            .collect::<GpuResult<Vec<u32>>>()?;
        let expected_slots = if valid_aniso.is_some() {
            [1, 5, 6, 7, 8]
        } else {
            [1, 4, 5, 6, 7]
        };
        ensure!(
            sampler_slots == expected_slots,
            "sampler slots {sampler_slots:?}, expected {expected_slots:?}"
        );
        // Static-sampler sharing + deduplication for OpaqueWhite (Linear +
        // Nearest mip), CompareOp::Less, and OpaqueBlack (Nearest + Linear mip).
        let white_slot = host.acquire_sampler_slot(&border_white_mixed)?;
        let compare_slot = host.acquire_sampler_slot(&compare_less)?;
        let black_slot = host.acquire_sampler_slot(&border_black_mixed)?;
        ensure!(
            (white_slot, compare_slot) == (2, 3),
            "expected shared static sampler slots (2, 3), got ({white_slot}, {compare_slot})"
        );
        ensure!(
            host.acquire_sampler_slot(&border_white_mixed)? == white_slot
                && host.acquire_sampler_slot(&border_black_mixed)? == black_slot
                && host.acquire_sampler_slot(&compare_less)? == compare_slot,
            "sampler slot deduplication failed for mip_filter/compare/border_color"
        );
        ensure!(
            white_slot != sampler_slots[4]
                && white_slot != black_slot
                && black_slot != compare_slot
                && compare_slot != sampler_slots[0],
            "distinct mip_filter/compare/border_color must not collide"
        );
        // Release the extra deduplication holds so each slot has 1 hold left.
        host.release_sampler_slot(white_slot);
        host.release_sampler_slot(black_slot);
        host.release_sampler_slot(compare_slot);
        // The static sampler's signature goes before the dispatch; the holds
        // keep slot 1's sampler.
        gpu.destroy_root_signature(sharing);

        // The named slot refusals, before anything is recorded.
        let layered = gpu.create_texture(
            &TextureDesc::texture_2d(SIZE, SIZE, format, TextureUsage::SAMPLED).with_mips(2),
        )?;
        let array = gpu.create_texture_view(&TextureViewDesc {
            mip_count: 2,
            ..TextureViewDesc::level_zero(layered, format)
        })?;
        let integer = gpu.create_texture(&TextureDesc::texture_2d(
            SIZE,
            SIZE,
            Format::D32FloatS8Uint,
            TextureUsage::SAMPLED,
        ))?;
        let integer_view = gpu.create_texture_view(&TextureViewDesc::level_zero(
            integer,
            Format::D32FloatS8Uint,
        ))?;
        let target = gpu.create_texture(&TextureDesc::texture_2d(
            SIZE,
            SIZE,
            format,
            TextureUsage::RENDER_TARGET,
        ))?;
        let target_view = gpu.create_texture_view(&TextureViewDesc::level_zero(target, format))?;
        let mut refusals = vec![
            (
                "a destroyed view",
                host.image_slot(decoy),
                GpuError::InvalidHandle,
            ),
            (
                "a combined depth/stencil view",
                host.image_slot(integer_view),
                GpuError::Unsupported("texture slot format"),
            ),
            (
                "a render-target view",
                host.image_slot(target_view),
                GpuError::InvalidArgument("texture slot needs a sampled view"),
            ),
            (
                "a zero-anisotropy sampler",
                host.acquire_sampler_slot(&SamplerDesc {
                    max_anisotropy: 0,
                    ..nearest
                }),
                GpuError::Unsupported("sampler anisotropy"),
            ),
            (
                "an over-limit anisotropic sampler",
                host.acquire_sampler_slot(&SamplerDesc {
                    max_anisotropy: over_aniso,
                    ..nearest
                }),
                GpuError::Unsupported("sampler anisotropy"),
            ),
        ];
        // (#274) The mirror-once row follows the device: refused by name
        // without `samplerMirrorClampToEdge`; with it the mode is accepted
        // and `verify_mirror_once` reads it back.
        if !host.features().sampler_mirror_once {
            refusals.push((
                "a mirror-once sampler",
                host.acquire_sampler_slot(&SamplerDesc {
                    address_v: AddressMode::MirrorOnce,
                    ..nearest
                }),
                GpuError::Unsupported("sampler mirror once"),
            ));
        }
        let refusal_count = refusals.len();
        for (what, result, expected) in refusals {
            refused(what, result, expected)?;
        }

        // The buffers: the texels, the sample points, the translated T# and
        // S#s, the 0xCC pre-fill, the output and its readback.
        let upload = buffer(
            gpu,
            TEXEL_BYTES,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
            MemoryClass::Upload,
        )?;
        let texels: Vec<u8> = TEXELS.iter().flatten().copied().collect();
        fill(gpu, upload, &texels)?;
        let shader_read = BufferUsage {
            shader_read: true,
            ..BufferUsage::NONE
        };
        let coordinates = buffer(gpu, COORD_BYTES, shader_read, MemoryClass::Upload)?;
        fill(gpu, coordinates, &coordinate_bytes())?;
        let table = buffer(gpu, TABLE_BYTES, shader_read, MemoryClass::Upload)?;
        let descriptor =
            TranslatedImageDescriptor::new(image_slot, FORMAT_RGBA8_UNORM, SIZE, SIZE)?;
        let mut table_words = descriptor.words().to_vec();
        for &slot in &sampler_slots {
            // A translated S#: word 0 the slot, words 1-3 as the title wrote
            // them (zero here).
            table_words.extend([slot, 0, 0, 0]);
        }
        let table_bytes: Vec<u8> = table_words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        fill(gpu, table, &table_bytes)?;
        let clear = buffer(
            gpu,
            OUTPUT_BYTES,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
            MemoryClass::Upload,
        )?;
        fill(gpu, clear, &vec![0xCC; OUTPUT_BYTES as usize])?;
        let output = buffer(
            gpu,
            OUTPUT_BYTES,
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
            OUTPUT_BYTES,
            BufferUsage::STAGING,
            MemoryClass::Readback,
        )?;

        // The emitted module on the signature its push block names.
        let module = program_module()?;
        let parameters = [RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: PUSH_BYTES / 4,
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

        let list = gpu.create_command_list(CommandListKind::Compute)?;
        gpu.begin_command_list(list)?;
        gpu.barriers(
            list,
            &[
                Barrier::texture(texture, colour, Common, CopyDest),
                Barrier::buffer(output, Common, CopyDest),
            ],
        )?;
        gpu.copy_buffer_to_texture(
            list,
            &BufferTextureCopy {
                buffer: upload,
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
        gpu.copy_buffer(
            list,
            &BufferCopy::new(BufferRange::new(clear, 0, OUTPUT_BYTES), output, 0),
        )?;
        // The view's slot is read in the `ShaderResource` layout.
        gpu.barriers(
            list,
            &[
                Barrier::texture(texture, colour, CopyDest, ShaderResource),
                Barrier::buffer(output, CopyDest, UnorderedAccess),
            ],
        )?;
        gpu.bind_compute_pipeline(list, pipeline)?;
        let mut push = Vec::new();
        for buffer in [table, output, coordinates] {
            let address = gpu.buffer_address(buffer)?;
            push.extend([address as u32, (address >> 32) as u32]);
        }
        gpu.set_root_constants(list, RootConstants::new(0, &push))?;
        // `v0` is the local invocation id, so one group covers every point.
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
            &BufferCopy::new(BufferRange::new(output, 0, OUTPUT_BYTES), readback, 0),
        )?;
        gpu.end_command_list(list)?;

        // Graphics draws: full-screen triangle over the 4x4 render target for
        // nearest (exact 4x4), border OpaqueWhite + Linear/Nearest mip, border
        // OpaqueBlack + Nearest/Linear mip, and CompareOp::Less (dref = 0.5).
        let draw_parameters = [RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        }];
        let draw_signature =
            gpu.create_root_signature(&RootSignatureDesc::new(&draw_parameters))?;
        let vertex_words = spirv::vertex();
        let vertices = [VertexElement::new(0, 0, 0, VertexFormat::Float32x3)];
        let targets = [RenderTargetState::new(format)];
        let corners: [[f32; 3]; 3] = [[-1.0, -1.0, 0.0], [3.0, -1.0, 0.0], [-1.0, 3.0, 0.0]];
        let corner_bytes: Vec<u8> = corners
            .iter()
            .flatten()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let corner_size = corner_bytes.len() as u64;
        let vertex_buffer = buffer(gpu, corner_size, BufferUsage::VERTEX, MemoryClass::Upload)?;
        fill(gpu, vertex_buffer, &corner_bytes)?;
        let drawn = buffer(
            gpu,
            TEXEL_BYTES,
            BufferUsage::STAGING,
            MemoryClass::Readback,
        )?;
        let fence = gpu.create_fence(0)?;

        let run_draw = |fragment_words: &[u32],
                        label: &str,
                        expected: &[[u8; 4]; 16],
                        fence_val: u64,
                        first_compute: Option<gantry_host_api::CommandListId>,
                        target_before: ResourceState,
                        drawn_before: ResourceState|
         -> Result<()> {
            let graphics = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
                root_signature: draw_signature,
                vertex: ShaderDesc::new(
                    ShaderStage::Vertex,
                    ShaderCode::Spirv(&vertex_words),
                    "main",
                ),
                fragment: ShaderDesc::new(
                    ShaderStage::Fragment,
                    ShaderCode::Spirv(fragment_words),
                    "main",
                ),
                vertices: &vertices,
                topology: PrimitiveTopology::TriangleList,
                render_targets: &targets,
                depth_format: None,
                depth: DepthState::disabled(),
                raster: RasterState::default(),
                sample_count: 1,
            })?;
            let draw_list = gpu.create_command_list(CommandListKind::Graphics)?;
            gpu.begin_command_list(draw_list)?;
            gpu.barriers(
                draw_list,
                &[Barrier::texture(
                    target,
                    colour,
                    target_before,
                    RenderTarget,
                )],
            )?;
            let attachments = [ColorAttachment::clear(target_view, [0.0; 4])];
            gpu.begin_render_pass(draw_list, &RenderPassDesc::color(&attachments))?;
            let side = SIZE as f32;
            gpu.set_viewports(draw_list, &[Viewport::new(0.0, 0.0, side, side)])?;
            gpu.set_scissors(draw_list, &[ScissorRect::new(0, 0, SIZE, SIZE)])?;
            gpu.bind_graphics_pipeline(draw_list, graphics)?;
            gpu.set_vertex_buffers(
                draw_list,
                0,
                &[VertexBufferView {
                    buffer: vertex_buffer,
                    offset: 0,
                    stride: 12,
                    size: corner_size,
                }],
            )?;
            gpu.draw(draw_list, DrawArgs::new(3))?;
            gpu.end_render_pass(draw_list)?;
            gpu.barriers(
                draw_list,
                &[
                    Barrier::texture(target, colour, RenderTarget, CopySource),
                    Barrier::buffer(drawn, drawn_before, CopyDest),
                ],
            )?;
            gpu.copy_texture_to_buffer(
                draw_list,
                &BufferTextureCopy {
                    buffer: drawn,
                    buffer_offset: 0,
                    row_pitch: 4 * SIZE,
                    slice_pitch: 0,
                    texture: TextureSubresource {
                        texture: target,
                        subresource: colour,
                        offset: Offset3::new(0, 0, 0),
                    },
                    extent: Extent3::texture_2d(SIZE, SIZE),
                },
            )?;
            gpu.end_command_list(draw_list)?;
            let mut lists = Vec::new();
            if let Some(compute_list) = first_compute {
                lists.push(compute_list);
            }
            lists.push(draw_list);
            gpu.submit(&SubmitDesc::new(&lists).signalling(fence, fence_val))?;
            gpu.wait_fence(fence, fence_val, Some(DEADLINE_NS))?;
            let pixels = read(gpu, drawn, TEXEL_BYTES)?;
            let want: Vec<u8> = expected.iter().flatten().copied().collect();
            if let Some(byte) = pixels.iter().zip(&want).position(|(a, b)| a != b) {
                gpu.destroy_command_list(draw_list);
                gpu.destroy_graphics_pipeline(graphics);
                return Err(anyhow!(
                    "{label}: drawn pixel {} is {:?}, expected {:?}",
                    byte / 4,
                    &pixels[byte / 4 * 4..byte / 4 * 4 + 4],
                    expected[byte / 4]
                ));
            }
            gpu.destroy_command_list(draw_list);
            gpu.destroy_graphics_pipeline(graphics);
            Ok(())
        };

        let nearest_frag = spirv::fragment(
            image_slot,
            sampler_slots[0],
            spirv::FragmentMode::Sample { uv_offset: 0.0 },
        );
        run_draw(
            &nearest_frag,
            "nearest",
            &TEXELS,
            1,
            Some(list),
            Common,
            Common,
        )?;

        let bytes = read(gpu, readback, OUTPUT_BYTES)?;
        let got: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|word| f32::from_ne_bytes([word[0], word[1], word[2], word[3]]))
            .collect();
        ensure!(got.len() == INVOCATIONS as usize * 32, "short readback");
        let (channels, bit_exact) = check_samples(&got, true)?;

        // Border draws: uv_offset = -0.5 leaves pixels with x < 2 or y < 2
        // out of bounds and maps pixels (2..4, 2..4) to texels (0..2, 0..2).
        let border_expected = |outside: [u8; 4]| -> [[u8; 4]; 16] {
            let mut out = [outside; 16];
            out[2 * 4 + 2] = TEXELS[0];
            out[2 * 4 + 3] = TEXELS[1];
            out[3 * 4 + 2] = TEXELS[4];
            out[3 * 4 + 3] = TEXELS[5];
            out
        };
        let white_frag = spirv::fragment(
            image_slot,
            white_slot,
            spirv::FragmentMode::Sample { uv_offset: -0.5 },
        );
        run_draw(
            &white_frag,
            "border OpaqueWhite + Linear/Nearest mip",
            &border_expected([255, 255, 255, 255]),
            2,
            None,
            CopySource,
            CopyDest,
        )?;
        let black_frag = spirv::fragment(
            image_slot,
            black_slot,
            spirv::FragmentMode::Sample { uv_offset: -0.5 },
        );
        run_draw(
            &black_frag,
            "border OpaqueBlack + Nearest/Linear mip",
            &border_expected([0, 0, 0, 255]),
            3,
            None,
            CopySource,
            CopyDest,
        )?;

        // Comparison sampler draw: CompareOp::Less with dref = 0.5 against
        // an R32Float image slot (passes when 0.5 < R). Query FormatProperties3
        // first so devices without SAMPLED_IMAGE_FILTER_LINEAR and
        // SAMPLED_IMAGE_DEPTH_COMPARISON on R32_SFLOAT never record an invalid
        // VUID-vkCmdDraw-None-06479 draw.
        let mut props3 = ash::vk::FormatProperties3::default();
        let mut props2 = ash::vk::FormatProperties2::default().push_next(&mut props3);
        unsafe {
            host.context()
                .instance
                .get_physical_device_format_properties2(
                    host.context().pd,
                    ash::vk::Format::R32_SFLOAT,
                    &mut props2,
                );
        }
        let dref_required = ash::vk::FormatFeatureFlags2::SAMPLED_IMAGE_FILTER_LINEAR
            | ash::vk::FormatFeatureFlags2::SAMPLED_IMAGE_DEPTH_COMPARISON;
        let dref_note = if props3.optimal_tiling_features.contains(dref_required) {
            let r32_tex = gpu.create_texture(&TextureDesc::texture_2d(
                SIZE,
                SIZE,
                Format::R32Float,
                TextureUsage::SAMPLED,
            ))?;
            let r32_view =
                gpu.create_texture_view(&TextureViewDesc::level_zero(r32_tex, Format::R32Float))?;
            let r32_slot = host.image_slot(r32_view)?;
            let r32_upload = buffer(
                gpu,
                TEXEL_BYTES,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::NONE
                },
                MemoryClass::Upload,
            )?;
            let r32_vals: Vec<u8> = TEXELS
                .iter()
                .flat_map(|t| (f32::from(t[0]) / 255.0).to_le_bytes())
                .collect();
            fill(gpu, r32_upload, &r32_vals)?;
            let r32_list = gpu.create_command_list(CommandListKind::Graphics)?;
            gpu.begin_command_list(r32_list)?;
            gpu.barriers(
                r32_list,
                &[Barrier::texture(r32_tex, colour, Common, CopyDest)],
            )?;
            gpu.copy_buffer_to_texture(
                r32_list,
                &BufferTextureCopy {
                    buffer: r32_upload,
                    buffer_offset: 0,
                    row_pitch: 4 * SIZE,
                    slice_pitch: 0,
                    texture: TextureSubresource {
                        texture: r32_tex,
                        subresource: colour,
                        offset: Offset3::new(0, 0, 0),
                    },
                    extent: Extent3::texture_2d(SIZE, SIZE),
                },
            )?;
            gpu.barriers(
                r32_list,
                &[Barrier::texture(r32_tex, colour, CopyDest, ShaderResource)],
            )?;
            gpu.end_command_list(r32_list)?;
            gpu.submit(&SubmitDesc::new(&[r32_list]).signalling(fence, 4))?;
            gpu.wait_fence(fence, 4, Some(DEADLINE_NS))?;

            let mut dref_expected = [[0, 0, 0, 255]; 16];
            for (idx, texel) in TEXELS.iter().enumerate() {
                if 0.5f32 < f32::from(texel[0]) / 255.0 {
                    dref_expected[idx][0] = 255;
                }
            }
            let dref_frag = spirv::fragment(
                r32_slot,
                compare_slot,
                spirv::FragmentMode::Dref { dref: 0.5 },
            );
            run_draw(
                &dref_frag,
                "CompareOp::Less (dref=0.5, R32Float)",
                &dref_expected,
                5,
                None,
                CopySource,
                CopyDest,
            )?;
            gpu.destroy_command_list(r32_list);
            gpu.destroy_buffer(r32_upload);
            gpu.destroy_texture_view(r32_view);
            gpu.destroy_texture(r32_tex);
            "CompareOp::Less 16 px exact".to_string()
        } else {
            println!(
                "SKIPPED: CompareOp::Less draw (R32_SFLOAT lacks SAMPLED_IMAGE_FILTER_LINEAR | SAMPLED_IMAGE_DEPTH_COMPARISON)"
            );
            "CompareOp::Less skipped (R32_SFLOAT lacks depth-comparison feature); sampler slot created/shared".to_string()
        };

        // Every submission has completed: the decoy's slot 1 is free again,
        // and a new view takes it.
        gpu.wait_idle()?;
        let again = gpu.create_texture_view(&TextureViewDesc::level_zero(texture, format))?;
        let reused = host.image_slot(again)?;
        ensure!(
            reused == 1,
            "a new view took image slot {reused}, expected the decoy's 1"
        );
        ensure!(
            host.image_slot(array)? != 0,
            "multi-mip sampled view slot must be non-zero"
        );
        // Every hold given back and the static sampler gone: once the device
        // is idle, slot 1 is free for another description.
        for &slot in &sampler_slots {
            host.release_sampler_slot(slot);
        }
        host.release_sampler_slot(white_slot);
        host.release_sampler_slot(black_slot);
        host.release_sampler_slot(compare_slot);
        // A slot the caller no longer holds is ignored.
        host.release_sampler_slot(sampler_slots[0]);
        gpu.wait_idle()?;
        let bilinear = host.acquire_sampler_slot(&samplers[1])?;
        ensure!(
            bilinear == 1,
            "a released set took sampler slot {bilinear}, expected 1"
        );
        host.release_sampler_slot(bilinear);

        gpu.destroy_command_list(list);
        gpu.destroy_fence(fence);
        gpu.destroy_compute_pipeline(pipeline);
        gpu.destroy_root_signature(draw_signature);
        gpu.destroy_root_signature(signature);
        for buffer in [
            drawn,
            vertex_buffer,
            readback,
            output,
            clear,
            table,
            coordinates,
            upload,
        ] {
            gpu.destroy_buffer(buffer);
        }
        for view in [again, view, array, integer_view, target_view] {
            gpu.destroy_texture_view(view);
        }
        for texture in [target, integer, layered, texture] {
            gpu.destroy_texture(texture);
        }
        let aniso_note = match valid_aniso {
            Some(aniso) => format!(", {aniso}x anisotropy"),
            None => String::new(),
        };
        let note_3d = verify_3d_sampled(host)?;
        let note_dims = verify_sampled_dimensions(host)?;
        let note_mirror = verify_mirror_once(host)?;
        let note_extended = verify_extended_samplers(host)?;
        let note_reduction = verify_sampler_reduction(host)?;
        let note_border = verify_custom_border(host)?;
        let note_int_stencil = super::intstencil::verify(host)?;
        let note_img_mods = verify_img_mods_sample(host)?;
        Ok(format!(
            "texsample --vkhost 4x4 RGBA8 through VkHost's fixed set: dispatch {channels} channels exact ({bit_exact} bit-exact), clamp/repeat/mirror/border(TransparentBlack){aniso_note} samplers, 16 texel centres + 32 outside invocations | draws: nearest 16 px exact, border OpaqueWhite/OpaqueBlack (1-mip mixed filter/mip_filter bound) 16 px exact each, {dref_note} | {note_3d} | {note_dims} | {note_mirror} | {note_extended} | {note_reduction} | {note_border} | {note_int_stencil} | {note_img_mods} | image slot {image_slot} (slot 1 reused after its view's destroy) | sampler slots {sampler_slots:?} (slot 1 shared with a static sampler destroyed before the dispatch, free after the last hold) | {refusal_count} slot refusals"
        ))
    }

    /// Texels per side of the mirror-once render target: sixteen pixels cover
    /// the normalized range `[-2, 2]` of the 4x4 image, one pixel per texel
    /// cell, so every sample lands on a texel centre.
    const MIRROR_SIDE: u32 = 16;

    /// The texel index along one axis for the address `mode` at the texel
    /// cell `n` (negative or past the edge when outside the image), for the
    /// modes the mirror-once draws compare. `MirrorOnce` is Vulkan's
    /// `MIRROR_CLAMP_TO_EDGE`: the negative side mirrors once about zero
    /// (`-1 -> 0`, `-2 -> 1`), and everything past the far edge, or past the
    /// mirrored image on the negative side, takes the last texel.
    fn axis_texel(mode: AddressMode, n: i32) -> usize {
        let size = SIZE as i32;
        let index = match mode {
            AddressMode::Wrap => n.rem_euclid(size),
            AddressMode::Clamp => n.clamp(0, size - 1),
            AddressMode::MirrorOnce => {
                let mirrored = if n < 0 { -(1 + n) } else { n };
                mirrored.min(size - 1)
            }
            other => unreachable!("{other:?} is not modelled"),
        };
        index as usize
    }

    /// The 16x16 image a draw with `(u, v)` address modes must produce: pixel
    /// `(x, y)` samples the texel cell `(x - 8, y - 8)` of the 4x4 image.
    fn mirror_expected(u: AddressMode, v: AddressMode) -> Vec<[u8; 4]> {
        let side = MIRROR_SIDE as i32;
        let mut out = Vec::with_capacity((side * side) as usize);
        for y in 0..side {
            for x in 0..side {
                let column = axis_texel(u, x - side / 2);
                let row = axis_texel(v, y - side / 2);
                out.push(TEXELS[row * SIZE as usize + column]);
            }
        }
        out
    }

    /// `AddressMode::MirrorOnce` on `VkHost` (#274): reads back the exact
    /// texels for coordinates in `[-2, 2]` on both axes, or, on a device
    /// without `samplerMirrorClampToEdge`, checks the refusal by name.
    ///
    /// A full-screen triangle over a 16x16 target samples the 4x4 image at
    /// `uv = FragCoord / 4 - 2`, so pixel `(x, y)` is the texel centre of cell
    /// `(x - 8, y - 8)`: the mirrored cells `-4..=-1` show the image reflected
    /// once, the cells `-8..=-5` and `4..=7` its edge texel, and `0..=3` the
    /// image itself. Three nearest samplers draw it: every axis mirror-once,
    /// U alone with V repeating, and V alone with U repeating, so an axis mixed
    /// up with another, or a mode confused with repeat, mirror or clamp, fails.
    fn verify_mirror_once(host: &VkHost) -> Result<String> {
        use ResourceState::{Common, CopyDest, CopySource, RenderTarget, ShaderResource};
        let gpu: &dyn HostGpu = host;
        let nearest = sampler(Filter::Nearest, AddressMode::Clamp);
        let on_axes = |u, v, w| SamplerDesc {
            address_u: u,
            address_v: v,
            address_w: w,
            ..nearest
        };
        let mirror = AddressMode::MirrorOnce;
        let cases = [
            ("U, V and W mirror-once", on_axes(mirror, mirror, mirror)),
            (
                "U mirror-once, V repeat",
                on_axes(mirror, AddressMode::Wrap, AddressMode::Clamp),
            ),
            (
                "U repeat, V mirror-once",
                on_axes(AddressMode::Wrap, mirror, AddressMode::Clamp),
            ),
        ];

        if !gpu.features().sampler_mirror_once {
            // The device lacks `samplerMirrorClampToEdge`: every entry point
            // refuses the mode by name, and a plain sampler still works.
            let refusal = GpuError::Unsupported("sampler mirror once");
            for (what, desc) in cases {
                refused(what, host.acquire_sampler_slot(&desc), refusal.clone())?;
                refused(
                    what,
                    gpu.create_root_signature(&RootSignatureDesc::new(&[]).with_static_samplers(
                        &[StaticSampler {
                            shader_register: 0,
                            register_space: 0,
                            desc,
                        }],
                    )),
                    refusal.clone(),
                )?;
            }
            let plain = host.acquire_sampler_slot(&nearest)?;
            host.release_sampler_slot(plain);
            return Ok(
                "samplerMirrorClampToEdge ABSENT (Features::sampler_mirror_once false): \
                 \"sampler mirror once\" refused by name for 3 sampler slots and 3 static samplers"
                    .to_string(),
            );
        }

        // The sampled image: the RFC 0005 section 8 texels.
        let format = Format::R8G8B8A8Unorm;
        let colour = SubresourceRange::single(TextureAspect::Color);
        let image = gpu.create_texture(&TextureDesc::texture_2d(
            SIZE,
            SIZE,
            format,
            TextureUsage::SAMPLED,
        ))?;
        let image_view = gpu.create_texture_view(&TextureViewDesc::level_zero(image, format))?;
        let image_slot = host.image_slot(image_view)?;
        let target = gpu.create_texture(&TextureDesc::texture_2d(
            MIRROR_SIDE,
            MIRROR_SIDE,
            format,
            TextureUsage::RENDER_TARGET,
        ))?;
        let target_view = gpu.create_texture_view(&TextureViewDesc::level_zero(target, format))?;
        let upload = buffer(
            gpu,
            TEXEL_BYTES,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
            MemoryClass::Upload,
        )?;
        let texels: Vec<u8> = TEXELS.iter().flatten().copied().collect();
        fill(gpu, upload, &texels)?;
        let target_bytes = u64::from(MIRROR_SIDE * MIRROR_SIDE * 4);
        let drawn = buffer(
            gpu,
            target_bytes,
            BufferUsage::STAGING,
            MemoryClass::Readback,
        )?;
        let corners: [[f32; 3]; 3] = [[-1.0, -1.0, 0.0], [3.0, -1.0, 0.0], [-1.0, 3.0, 0.0]];
        let corner_bytes: Vec<u8> = corners
            .iter()
            .flatten()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let corner_size = corner_bytes.len() as u64;
        let vertex_buffer = buffer(gpu, corner_size, BufferUsage::VERTEX, MemoryClass::Upload)?;
        fill(gpu, vertex_buffer, &corner_bytes)?;
        let signature =
            gpu.create_root_signature(&RootSignatureDesc::new(&[RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 1,
            }]))?;
        let vertex_words = spirv::vertex();
        let vertices = [VertexElement::new(0, 0, 0, VertexFormat::Float32x3)];
        let targets = [RenderTargetState::new(format)];
        let fence = gpu.create_fence(0)?;

        // The expected images differ from every other addressing of the same
        // cells, so a draw that fell back to repeat, mirror or clamp cannot
        // pass by coincidence.
        for (what, wanted) in [
            ("U, V mirror-once", mirror_expected(mirror, mirror)),
            ("U mirror-once", mirror_expected(mirror, AddressMode::Wrap)),
            ("V mirror-once", mirror_expected(AddressMode::Wrap, mirror)),
        ] {
            for other in [AddressMode::Wrap, AddressMode::Clamp] {
                ensure!(
                    wanted != mirror_expected(other, other),
                    "the {what} image is the same as {other:?} addressing"
                );
            }
        }
        // Mirror (reflect forever) differs from mirror-once at the cells past
        // the one mirror, which is what the range `[-2, 2]` reaches.
        let reflect = |n: i32| -> usize {
            let size = SIZE as i32;
            let quarter = n.rem_euclid(size);
            (if n.div_euclid(size).rem_euclid(2) == 0 {
                quarter
            } else {
                size - 1 - quarter
            }) as usize
        };
        ensure!(
            (-8..8).any(|n| reflect(n) != axis_texel(mirror, n)),
            "mirror-once is indistinguishable from mirror over the range"
        );

        let mut compared = 0usize;
        let mut step = 0u64;
        for (what, desc) in cases {
            let slot = host.acquire_sampler_slot(&desc)?;
            let wanted = mirror_expected(desc.address_u, desc.address_v);
            let fragment = spirv::fragment(
                image_slot,
                slot,
                spirv::FragmentMode::Sample { uv_offset: -2.0 },
            );
            let graphics = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
                root_signature: signature,
                vertex: ShaderDesc::new(
                    ShaderStage::Vertex,
                    ShaderCode::Spirv(&vertex_words),
                    "main",
                ),
                fragment: ShaderDesc::new(
                    ShaderStage::Fragment,
                    ShaderCode::Spirv(&fragment),
                    "main",
                ),
                vertices: &vertices,
                topology: PrimitiveTopology::TriangleList,
                render_targets: &targets,
                depth_format: None,
                depth: DepthState::disabled(),
                raster: RasterState::default(),
                sample_count: 1,
            })?;
            let list = gpu.create_command_list(CommandListKind::Graphics)?;
            gpu.begin_command_list(list)?;
            if step == 0 {
                gpu.barriers(list, &[Barrier::texture(image, colour, Common, CopyDest)])?;
                gpu.copy_buffer_to_texture(
                    list,
                    &BufferTextureCopy {
                        buffer: upload,
                        buffer_offset: 0,
                        row_pitch: 4 * SIZE,
                        slice_pitch: 0,
                        texture: TextureSubresource {
                            texture: image,
                            subresource: colour,
                            offset: Offset3::new(0, 0, 0),
                        },
                        extent: Extent3::texture_2d(SIZE, SIZE),
                    },
                )?;
                gpu.barriers(
                    list,
                    &[Barrier::texture(image, colour, CopyDest, ShaderResource)],
                )?;
            }
            let (target_before, drawn_before) = if step == 0 {
                (Common, Common)
            } else {
                (CopySource, CopyDest)
            };
            gpu.barriers(
                list,
                &[Barrier::texture(
                    target,
                    colour,
                    target_before,
                    RenderTarget,
                )],
            )?;
            let attachments = [ColorAttachment::clear(target_view, [0.0; 4])];
            gpu.begin_render_pass(list, &RenderPassDesc::color(&attachments))?;
            let side = MIRROR_SIDE as f32;
            gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, side, side)])?;
            gpu.set_scissors(list, &[ScissorRect::new(0, 0, MIRROR_SIDE, MIRROR_SIDE)])?;
            gpu.bind_graphics_pipeline(list, graphics)?;
            gpu.set_vertex_buffers(
                list,
                0,
                &[VertexBufferView {
                    buffer: vertex_buffer,
                    offset: 0,
                    stride: 12,
                    size: corner_size,
                }],
            )?;
            gpu.draw(list, DrawArgs::new(3))?;
            gpu.end_render_pass(list)?;
            gpu.barriers(
                list,
                &[
                    Barrier::texture(target, colour, RenderTarget, CopySource),
                    Barrier::buffer(drawn, drawn_before, CopyDest),
                ],
            )?;
            gpu.copy_texture_to_buffer(
                list,
                &BufferTextureCopy {
                    buffer: drawn,
                    buffer_offset: 0,
                    row_pitch: 4 * MIRROR_SIDE,
                    slice_pitch: 0,
                    texture: TextureSubresource {
                        texture: target,
                        subresource: colour,
                        offset: Offset3::new(0, 0, 0),
                    },
                    extent: Extent3::texture_2d(MIRROR_SIDE, MIRROR_SIDE),
                },
            )?;
            gpu.end_command_list(list)?;
            step += 1;
            gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, step))?;
            gpu.wait_fence(fence, step, Some(DEADLINE_NS))?;
            let pixels = read(gpu, drawn, target_bytes)?;
            for (index, (got, want)) in pixels.chunks_exact(4).zip(&wanted).enumerate() {
                ensure!(
                    got == want,
                    "{what}: pixel ({}, {}) (texel cell ({}, {})) is {got:?}, expected {want:?}",
                    index as u32 % MIRROR_SIDE,
                    index as u32 / MIRROR_SIDE,
                    (index as i32 % MIRROR_SIDE as i32) - 8,
                    (index as i32 / MIRROR_SIDE as i32) - 8
                );
                compared += 4;
            }
            gpu.destroy_command_list(list);
            gpu.destroy_graphics_pipeline(graphics);
            host.release_sampler_slot(slot);
        }

        // The static-sampler route takes the same mode, and the refusal rows
        // around it still apply.
        let static_signature =
            gpu.create_root_signature(&RootSignatureDesc::new(&[]).with_static_samplers(&[
                StaticSampler {
                    shader_register: 0,
                    register_space: 0,
                    desc: cases[0].1,
                },
            ]))?;
        gpu.destroy_root_signature(static_signature);
        refused(
            "a mirror-once sampler with a bad LOD range",
            host.acquire_sampler_slot(&SamplerDesc {
                min_lod: 2.0,
                max_lod: 1.0,
                ..cases[0].1
            }),
            GpuError::Unsupported("sampler lod range"),
        )?;

        gpu.wait_idle()?;
        gpu.destroy_fence(fence);
        gpu.destroy_root_signature(signature);
        for buffer in [vertex_buffer, drawn, upload] {
            gpu.destroy_buffer(buffer);
        }
        for view in [target_view, image_view] {
            gpu.destroy_texture_view(view);
        }
        for texture in [target, image] {
            gpu.destroy_texture(texture);
        }
        Ok(format!(
            "samplerMirrorClampToEdge present: mirror-once {} channels exact over u,v in [-2, 2] (16x16 texel cells, single mirror then edge clamp) on {} samplers, static sampler accepted",
            compared,
            cases.len()
        ))
    }

    /// The texel `(x, y)` of the 4x4 image the extended-sampler draws sample.
    fn ex_texel(x: i32, y: i32) -> [u8; 4] {
        let clamp = |n: i32| n.clamp(0, SIZE as i32 - 1) as usize;
        TEXELS[clamp(y) * SIZE as usize + clamp(x)]
    }

    /// What pixel `(x, y)` of the extended-sampler draws reads. The draw's
    /// coordinate is a quarter texel before the texel's centre (`uv = FragCoord / 4 -
    /// 1/16`, so texel space `t = x - 1/4`): a nearest filter takes texel
    /// `(x, y)`, a bilinear one blends it with `x - 1` and `y - 1` at weights 3/4
    /// and 1/4 per axis. Both are clamp-to-edge.
    fn ex_expected(linear: bool) -> Vec<[u8; 4]> {
        let side = EX_SIDE as i32;
        let mut out = Vec::with_capacity((side * side) as usize);
        for y in 0..side {
            for x in 0..side {
                if !linear {
                    out.push(ex_texel(x, y));
                    continue;
                }
                // Weights in sixteenths: (3/4)^2, 3/4 * 1/4 twice, (1/4)^2.
                let corners = [
                    (9u32, ex_texel(x, y)),
                    (3, ex_texel(x - 1, y)),
                    (3, ex_texel(x, y - 1)),
                    (1, ex_texel(x - 1, y - 1)),
                ];
                let mut texel = [0u8; 4];
                for (channel, out) in texel.iter_mut().enumerate() {
                    let sum: u32 = corners
                        .iter()
                        .map(|(weight, texel)| weight * u32::from(texel[channel]))
                        .sum();
                    *out = ((sum + 8) / 16) as u8;
                }
                out.push(texel);
            }
        }
        out
    }

    /// Target edge of the extended-sampler draws: one pixel per texel.
    const EX_SIDE: u32 = SIZE;

    /// Whether `got` is `want` within one 8-bit step per channel. Vulkan does
    /// not require a filtered result to be bit-exact, so the bilinear images
    /// are held to one step; every nearest image is compared exactly.
    fn within_one(got: &[u8], want: &[u8; 4]) -> bool {
        got.iter()
            .zip(want)
            .all(|(&got, &want)| got.abs_diff(want) <= 1)
    }

    /// RFC 0012 SX1 on `VkHost`: separate min and mag filters read back, one
    /// slot for a legacy sampler and its extended form, and the refusals of
    /// the capabilities SX2 (where the device lacks it) and SX3 name.
    ///
    /// A 4x4 image is drawn to a 4x4 target at `uv = FragCoord / 4 - 1/16`, a
    /// quarter texel before each texel centre, where a nearest and a bilinear
    /// filter differ. The sampler's filter follows the LOD (a positive LOD
    /// minifies, a non-positive one magnifies), so each sampler draws at LOD 0
    /// and at LOD 1 (the image has one level, so LOD 1 still reads level 0, now
    /// through the minification filter). The two extended samplers
    /// (nearest min / linear mag, and linear min / nearest mag) are compared
    /// with a CPU model of each filter, and with a legacy nearest and a legacy
    /// linear sampler drawn the same way.
    fn verify_extended_samplers(host: &VkHost) -> Result<String> {
        use ResourceState::{Common, CopyDest, CopySource, RenderTarget, ShaderResource};
        let gpu: &dyn HostGpu = host;
        ensure!(
            gpu.features().extended_samplers,
            "extended_samplers is false on a device with RFC 0005's set"
        );

        let legacy_nearest = sampler(Filter::Nearest, AddressMode::Clamp);
        let legacy_linear = sampler(Filter::Linear, AddressMode::Clamp);
        let nearest_min =
            SamplerDescEx::from_legacy(&legacy_linear).with_min_filter(Filter::Nearest);
        let nearest_mag =
            SamplerDescEx::from_legacy(&legacy_linear).with_mag_filter(Filter::Nearest);
        ensure!(
            nearest_min.to_legacy().is_none() && nearest_mag.to_legacy().is_none(),
            "a sampler with separate filters has no legacy form"
        );

        // One slot for a legacy sampler and its extended form, in every route:
        // a hold of either, a hold of the other, a signature's static sampler.
        let legacy_slot = host.acquire_sampler_slot(&legacy_nearest)?;
        let from_legacy =
            host.acquire_sampler_slot_ex(&SamplerDescEx::from_legacy(&legacy_nearest))?;
        ensure!(
            legacy_slot == from_legacy,
            "a legacy sampler took slot {legacy_slot} and its from_legacy form {from_legacy}"
        );
        let both_nearest = nearest_min.with_mag_filter(Filter::Nearest);
        let by_filters = host.acquire_sampler_slot_ex(&both_nearest)?;
        ensure!(
            by_filters == legacy_slot,
            "min and mag both nearest took slot {by_filters}, the legacy nearest's is {legacy_slot}"
        );
        let signature =
            gpu.create_root_signature_ex(&RootSignatureDescEx::new(&[]).with_static_samplers(&[
                StaticSamplerEx {
                    shader_register: 0,
                    register_space: 0,
                    desc: SamplerDescEx::from_legacy(&legacy_nearest),
                },
            ]))?;
        let near_lin_slot = host.acquire_sampler_slot_ex(&nearest_min)?;
        let lin_near_slot = host.acquire_sampler_slot_ex(&nearest_mag)?;
        let linear_slot = host.acquire_sampler_slot(&legacy_linear)?;
        ensure!(
            [near_lin_slot, lin_near_slot, linear_slot, legacy_slot]
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len()
                == 4,
            "four distinct samplers share slots: {near_lin_slot} {lin_near_slot} {linear_slot} {legacy_slot}"
        );
        ensure!(
            host.acquire_sampler_slot_ex(&nearest_min)? == near_lin_slot,
            "an equal extended sampler took another slot"
        );
        // A custom colour equal to a built-in one shares the built-in's slot
        // and counts no custom colour.
        let white = SamplerDesc {
            address_u: AddressMode::Border,
            border_color: BorderColor::OpaqueWhite,
            ..legacy_linear
        };
        let white_slot = host.acquire_sampler_slot(&white)?;
        let white_by_value = SamplerDescEx::from_legacy(&white)
            .with_border(SamplerBorder::custom_float([1.0, 1.0, 1.0, 1.0]));
        ensure!(
            host.acquire_sampler_slot_ex(&white_by_value)? == white_slot,
            "a custom colour equal to opaque white did not share its slot"
        );
        gpu.destroy_root_signature(signature);

        // The refusals, by name; the shared rows are invalid arguments and the
        // two unreported capabilities are unsupported.
        let mut compare = SamplerDescEx::default().with_reduction(SamplerReduction::Min);
        compare.compare = Some(CompareOp::Less);
        let custom = SamplerBorder::custom_float([0.25, 0.5, 0.75, 0.125]);
        // (SX2) Min and max are refused by name only where the device does not
        // prove them; where it does, `verify_sampler_reduction` reads them back.
        let reduction_rows = if gpu.features().sampler_reduction {
            Vec::new()
        } else {
            vec![
                (
                    "a min reduction",
                    SamplerDescEx::default().with_reduction(SamplerReduction::Min),
                    GpuError::Unsupported("sampler reduction"),
                ),
                (
                    "a max reduction",
                    SamplerDescEx::default().with_reduction(SamplerReduction::Max),
                    GpuError::Unsupported("sampler reduction"),
                ),
            ]
        };
        let mut rows = reduction_rows;
        // (SX3) A custom colour is refused by name only where the device does
        // not prove it; where it does, `verify_custom_border` reads it back.
        if !gpu.features().sampler_custom_border_colors {
            rows.push((
                "a custom border colour",
                SamplerDescEx::default().with_border(custom),
                GpuError::Unsupported("sampler custom border colour"),
            ));
        }
        rows.extend([
            (
                "a reduction with a comparison",
                compare,
                GpuError::InvalidArgument("sampler reduction with compare"),
            ),
            (
                "a NaN border colour",
                SamplerDescEx::default().with_border(SamplerBorder::custom_float([
                    f32::NAN,
                    0.0,
                    0.0,
                    1.0,
                ])),
                GpuError::InvalidArgument("sampler border colour"),
            ),
        ]);
        let refusal_count = rows.len();
        for (what, desc, expected) in rows {
            refused(what, host.acquire_sampler_slot_ex(&desc), expected.clone())?;
            refused(
                what,
                gpu.create_root_signature_ex(&RootSignatureDescEx::new(&[]).with_static_samplers(
                    &[StaticSamplerEx {
                        shader_register: 0,
                        register_space: 0,
                        desc,
                    }],
                )),
                expected,
            )?;
        }

        // The draws.
        let format = Format::R8G8B8A8Unorm;
        let colour = SubresourceRange::single(TextureAspect::Color);
        let image = gpu.create_texture(&TextureDesc::texture_2d(
            SIZE,
            SIZE,
            format,
            TextureUsage::SAMPLED,
        ))?;
        let image_view = gpu.create_texture_view(&TextureViewDesc::level_zero(image, format))?;
        let image_slot = host.image_slot(image_view)?;
        let target = gpu.create_texture(&TextureDesc::texture_2d(
            EX_SIDE,
            EX_SIDE,
            format,
            TextureUsage::RENDER_TARGET,
        ))?;
        let target_view = gpu.create_texture_view(&TextureViewDesc::level_zero(target, format))?;
        let upload = buffer(
            gpu,
            TEXEL_BYTES,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
            MemoryClass::Upload,
        )?;
        let texels: Vec<u8> = TEXELS.iter().flatten().copied().collect();
        fill(gpu, upload, &texels)?;
        let target_bytes = u64::from(EX_SIDE * EX_SIDE * 4);
        let drawn = buffer(
            gpu,
            target_bytes,
            BufferUsage::STAGING,
            MemoryClass::Readback,
        )?;
        let corners: [[f32; 3]; 3] = [[-1.0, -1.0, 0.0], [3.0, -1.0, 0.0], [-1.0, 3.0, 0.0]];
        let corner_bytes: Vec<u8> = corners
            .iter()
            .flatten()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let corner_size = corner_bytes.len() as u64;
        let vertex_buffer = buffer(gpu, corner_size, BufferUsage::VERTEX, MemoryClass::Upload)?;
        fill(gpu, vertex_buffer, &corner_bytes)?;
        let signature =
            gpu.create_root_signature(&RootSignatureDesc::new(&[RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 1,
            }]))?;
        let vertex_words = spirv::vertex();
        let vertices = [VertexElement::new(0, 0, 0, VertexFormat::Float32x3)];
        let targets = [RenderTargetState::new(format)];
        let fence = gpu.create_fence(0)?;

        let nearest_image = ex_expected(false);
        let linear_image = ex_expected(true);
        // The two filters read different images (a nearest result is a texel,
        // a bilinear one is a blend), so a draw that used the wrong filter
        // cannot pass.
        let differing = nearest_image
            .iter()
            .zip(&linear_image)
            .filter(|(nearest, linear)| !within_one(&nearest[..], linear))
            .count();
        ensure!(
            differing >= 8,
            "the nearest and bilinear images differ at only {differing} of 16 pixels"
        );

        let mut step = 0u64;
        let mut draw = |slot: u32, lod: f32| -> Result<Vec<u8>> {
            let fragment = spirv::fragment(
                image_slot,
                slot,
                spirv::FragmentMode::SampleLod {
                    uv_offset: -1.0 / 16.0,
                    lod,
                },
            );
            let graphics = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
                root_signature: signature,
                vertex: ShaderDesc::new(
                    ShaderStage::Vertex,
                    ShaderCode::Spirv(&vertex_words),
                    "main",
                ),
                fragment: ShaderDesc::new(
                    ShaderStage::Fragment,
                    ShaderCode::Spirv(&fragment),
                    "main",
                ),
                vertices: &vertices,
                topology: PrimitiveTopology::TriangleList,
                render_targets: &targets,
                depth_format: None,
                depth: DepthState::disabled(),
                raster: RasterState::default(),
                sample_count: 1,
            })?;
            let list = gpu.create_command_list(CommandListKind::Graphics)?;
            gpu.begin_command_list(list)?;
            if step == 0 {
                gpu.barriers(list, &[Barrier::texture(image, colour, Common, CopyDest)])?;
                gpu.copy_buffer_to_texture(
                    list,
                    &BufferTextureCopy {
                        buffer: upload,
                        buffer_offset: 0,
                        row_pitch: 4 * SIZE,
                        slice_pitch: 0,
                        texture: TextureSubresource {
                            texture: image,
                            subresource: colour,
                            offset: Offset3::new(0, 0, 0),
                        },
                        extent: Extent3::texture_2d(SIZE, SIZE),
                    },
                )?;
                gpu.barriers(
                    list,
                    &[Barrier::texture(image, colour, CopyDest, ShaderResource)],
                )?;
            }
            let (target_before, drawn_before) = if step == 0 {
                (Common, Common)
            } else {
                (CopySource, CopyDest)
            };
            gpu.barriers(
                list,
                &[Barrier::texture(
                    target,
                    colour,
                    target_before,
                    RenderTarget,
                )],
            )?;
            let attachments = [ColorAttachment::clear(target_view, [0.0; 4])];
            gpu.begin_render_pass(list, &RenderPassDesc::color(&attachments))?;
            let side = EX_SIDE as f32;
            gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, side, side)])?;
            gpu.set_scissors(list, &[ScissorRect::new(0, 0, EX_SIDE, EX_SIDE)])?;
            gpu.bind_graphics_pipeline(list, graphics)?;
            gpu.set_vertex_buffers(
                list,
                0,
                &[VertexBufferView {
                    buffer: vertex_buffer,
                    offset: 0,
                    stride: 12,
                    size: corner_size,
                }],
            )?;
            gpu.draw(list, DrawArgs::new(3))?;
            gpu.end_render_pass(list)?;
            gpu.barriers(
                list,
                &[
                    Barrier::texture(target, colour, RenderTarget, CopySource),
                    Barrier::buffer(drawn, drawn_before, CopyDest),
                ],
            )?;
            gpu.copy_texture_to_buffer(
                list,
                &BufferTextureCopy {
                    buffer: drawn,
                    buffer_offset: 0,
                    row_pitch: 4 * EX_SIDE,
                    slice_pitch: 0,
                    texture: TextureSubresource {
                        texture: target,
                        subresource: colour,
                        offset: Offset3::new(0, 0, 0),
                    },
                    extent: Extent3::texture_2d(EX_SIDE, EX_SIDE),
                },
            )?;
            gpu.end_command_list(list)?;
            step += 1;
            gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, step))?;
            gpu.wait_fence(fence, step, Some(DEADLINE_NS))?;
            let pixels = read(gpu, drawn, target_bytes)?;
            gpu.destroy_command_list(list);
            gpu.destroy_graphics_pipeline(graphics);
            Ok(pixels)
        };

        // (sampler, what, LOD, the image it must read). A positive LOD
        // minifies and a non-positive one magnifies, so the nearest-min,
        // linear-mag sampler reads the bilinear image at LOD 0 and the nearest
        // one at LOD 1, and the linear-min, nearest-mag sampler the reverse.
        let mut compared = 0usize;
        let mut bilinear_steps = 0usize;
        let mut worst = 0u8;
        for (slot, what, lod, linear) in [
            (legacy_slot, "legacy nearest", 0.0, false),
            (legacy_slot, "legacy nearest", 1.0, false),
            (linear_slot, "legacy linear", 0.0, true),
            (linear_slot, "legacy linear", 1.0, true),
            (near_lin_slot, "nearest min, linear mag", 0.0, true),
            (near_lin_slot, "nearest min, linear mag", 1.0, false),
            (lin_near_slot, "linear min, nearest mag", 0.0, false),
            (lin_near_slot, "linear min, nearest mag", 1.0, true),
        ] {
            let pixels = draw(slot, lod)?;
            let wanted = if linear {
                &linear_image
            } else {
                &nearest_image
            };
            for (index, (got, want)) in pixels.chunks_exact(4).zip(wanted).enumerate() {
                let (x, y) = (index as u32 % EX_SIDE, index as u32 / EX_SIDE);
                if linear {
                    ensure!(
                        within_one(got, want),
                        "{what} at LOD {lod}: pixel ({x}, {y}) is {got:?}, expected {want:?} within 1"
                    );
                    bilinear_steps += 1;
                    worst = worst.max(
                        got.iter()
                            .zip(want)
                            .map(|(&got, &want)| got.abs_diff(want))
                            .max()
                            .unwrap_or(0),
                    );
                } else {
                    ensure!(
                        got == want,
                        "{what} at LOD {lod}: pixel ({x}, {y}) is {got:?}, expected {want:?}"
                    );
                }
                compared += 4;
            }
        }

        gpu.wait_idle()?;
        gpu.destroy_fence(fence);
        gpu.destroy_root_signature(signature);
        for buffer in [vertex_buffer, drawn, upload] {
            gpu.destroy_buffer(buffer);
        }
        for view in [target_view, image_view] {
            gpu.destroy_texture_view(view);
        }
        for texture in [target, image] {
            gpu.destroy_texture(texture);
        }
        for slot in [
            legacy_slot,
            from_legacy,
            by_filters,
            near_lin_slot,
            lin_near_slot,
            near_lin_slot,
            linear_slot,
            white_slot,
            white_slot,
        ] {
            host.release_sampler_slot(slot);
        }
        Ok(format!(
            "extended samplers: min/mag filters split ({compared} channels over 8 draws at LOD 0 and 1, nearest exact, {} bilinear channels within 1 step of the CPU model, worst step {worst}; the nearest and bilinear images differ at {differing} of 16 pixels), legacy and from_legacy samplers share slot {legacy_slot}, min=mag=nearest and a white custom colour share their legacy slots, {refusal_count} refusals by name",
            bilinear_steps * 4
        ))
    }

    /// The four texels of the reduction image, one per quadrant (`(0,0)`,
    /// `(1,0)`, `(0,1)`, `(1,1)`). Every channel's four values are distinct and
    /// its smallest and largest sit in different texels, so the average, the
    /// minimum and the maximum are three different colours, and a swapped
    /// channel or a swapped texel is visible. The alpha sum is a multiple of
    /// four, so the average is exact.
    const RED_TEXELS: [[u8; 4]; 4] = [
        [10, 200, 90, 40],
        [250, 20, 60, 120],
        [70, 140, 220, 200],
        [130, 80, 10, 248],
    ];

    /// The CPU model of one centre sample of [`RED_TEXELS`]: bilinear at the
    /// centre weighs the four texels by a quarter each, and min and max take
    /// each channel's smallest and largest of the four.
    fn reduction_expected(reduction: SamplerReduction) -> [u8; 4] {
        let mut out = [0u8; 4];
        for (channel, value) in out.iter_mut().enumerate() {
            let column = RED_TEXELS.iter().map(|texel| texel[channel]);
            *value = match reduction {
                SamplerReduction::Min => column.min().unwrap(),
                SamplerReduction::Max => column.max().unwrap(),
                _ => (column.map(u32::from).sum::<u32>() / 4) as u8,
            };
        }
        out
    }

    /// Every neutral format, so the table below is the whole of what the API
    /// can express.
    const NEUTRAL_FORMATS: [Format; 62] = [
        Format::R8Unorm,
        Format::R8Snorm,
        Format::R8Uint,
        Format::R8Sint,
        Format::A8Unorm,
        Format::R8G8Unorm,
        Format::R8G8Snorm,
        Format::R8G8Uint,
        Format::R8G8Sint,
        Format::R8G8B8A8Unorm,
        Format::R8G8B8A8UnormSrgb,
        Format::R8G8B8A8Snorm,
        Format::R8G8B8A8Uint,
        Format::R8G8B8A8Sint,
        Format::B8G8R8A8Unorm,
        Format::B8G8R8A8UnormSrgb,
        Format::R16Unorm,
        Format::R16Snorm,
        Format::R16Float,
        Format::R16Uint,
        Format::R16Sint,
        Format::R16G16Unorm,
        Format::R16G16Snorm,
        Format::R16G16Float,
        Format::R16G16Uint,
        Format::R16G16Sint,
        Format::R16G16B16A16Unorm,
        Format::R16G16B16A16Snorm,
        Format::R16G16B16A16Float,
        Format::R16G16B16A16Uint,
        Format::R16G16B16A16Sint,
        Format::R10G10B10A2Unorm,
        Format::R10G10B10A2Uint,
        Format::R11G11B10Float,
        Format::R9G9B9E5Ufloat,
        Format::R32Float,
        Format::R32Uint,
        Format::R32Sint,
        Format::R32G32Float,
        Format::R32G32Uint,
        Format::R32G32Sint,
        Format::R32G32B32A32Float,
        Format::R32G32B32A32Uint,
        Format::R32G32B32A32Sint,
        Format::Bc1Unorm,
        Format::Bc1UnormSrgb,
        Format::Bc2Unorm,
        Format::Bc2UnormSrgb,
        Format::Bc3Unorm,
        Format::Bc3UnormSrgb,
        Format::Bc4Unorm,
        Format::Bc4Snorm,
        Format::Bc5Unorm,
        Format::Bc5Snorm,
        Format::Bc6hUfloat,
        Format::Bc6hSfloat,
        Format::Bc7Unorm,
        Format::Bc7UnormSrgb,
        Format::D16Unorm,
        Format::D24UnormS8Uint,
        Format::D32Float,
        Format::D32FloatS8Uint,
    ];

    /// RFC 0012 section 14.1 (P6): which neutral formats a reduction sampler
    /// may sample on this device, asked of `VkHost::view_supports_reduction`
    /// for a 4x4 sampled texture of each format. A format the host cannot
    /// create as a sampled texture is counted apart (it has no view to ask
    /// about). Returns the formats that lack the feature, the number that
    /// have it and the number uncreatable.
    fn reduction_format_table(host: &VkHost) -> Result<(Vec<Format>, usize, usize)> {
        let gpu: &dyn HostGpu = host;
        let (mut lacking, mut supported, mut uncreatable) = (Vec::new(), 0usize, 0usize);
        for format in NEUTRAL_FORMATS {
            let Ok(texture) = gpu.create_texture(&TextureDesc::texture_2d(
                SIZE,
                SIZE,
                format,
                TextureUsage::SAMPLED,
            )) else {
                uncreatable += 1;
                continue;
            };
            // A texture whose full-format view cannot be made has nothing to
            // ask about either.
            match gpu.create_texture_view(&TextureViewDesc::level_zero(texture, format)) {
                Ok(view) => {
                    if host.view_supports_reduction(view)? {
                        supported += 1;
                    } else {
                        lacking.push(format);
                    }
                    gpu.destroy_texture_view(view);
                }
                Err(_) => uncreatable += 1,
            }
            gpu.destroy_texture(texture);
        }
        Ok((lacking, supported, uncreatable))
    }

    /// RFC 0012 SX2 on `VkHost`: min and max sampler reduction read back, P1
    /// and P3 by name and the P6 format table.
    ///
    /// A 2x2 texture whose texels are distinct ([`RED_TEXELS`]) is drawn to a
    /// 4x4 target at `uv = FragCoord / 4 + 3/8`, so pixel (0, 0) samples the
    /// image's centre, where a bilinear footprint weighs the four texels by a
    /// quarter each. The same bilinear sampler runs with `WeightedAverage`,
    /// `Min` and `Max`, at LOD 0 (magnification) and LOD 1 (minification, the
    /// image has one level): the readback is the average within one 8-bit
    /// step, the smallest and the largest of the four exactly, per channel.
    /// A `compare` plus `Min` is `InvalidArgument("sampler reduction with
    /// compare")` (P1). Where the device does not report the capability, `Min`
    /// and `Max` are `Unsupported("sampler reduction")` (P3) in a slot, a
    /// static sampler and a heap, and the run says which half was missing.
    fn verify_sampler_reduction(host: &VkHost) -> Result<String> {
        use ResourceState::{Common, CopyDest, CopySource, RenderTarget, ShaderResource};
        let gpu: &dyn HostGpu = host;
        let reported = gpu.features().sampler_reduction;
        let device = &host.context().features;
        ensure!(
            reported == (gpu.features().extended_samplers && device.sampler_reduction()),
            "Features::sampler_reduction is {reported}, but the device has samplerFilterMinmax = {} and filterMinmaxImageComponentMapping = {}",
            device.sampler_filter_minmax,
            device.filter_minmax_image_component_mapping
        );
        let (lacking, supported, uncreatable) = reduction_format_table(host)?;
        let table = format!(
            "{supported} of {} creatable sampled formats support min/max ({uncreatable} not creatable as a sampled 4x4 texture), lacking {lacking:?}",
            NEUTRAL_FORMATS.len() - uncreatable
        );

        let mut average = SamplerDescEx::default()
            .with_min_filter(Filter::Linear)
            .with_mag_filter(Filter::Linear);
        average.mip_filter = Filter::Nearest;
        average.address_u = AddressMode::Clamp;
        average.address_v = AddressMode::Clamp;
        average.address_w = AddressMode::Clamp;
        let modes = [
            (SamplerReduction::WeightedAverage, "weighted average"),
            (SamplerReduction::Min, "min"),
            (SamplerReduction::Max, "max"),
        ];
        let mut compare = average.with_reduction(SamplerReduction::Min);
        compare.compare = Some(CompareOp::Less);
        let static_sampler = |desc| {
            gpu.create_root_signature_ex(&RootSignatureDescEx::new(&[]).with_static_samplers(&[
                StaticSamplerEx {
                    shader_register: 0,
                    register_space: 0,
                    desc,
                },
            ]))
        };
        // P1 is device-free and holds whatever the device reports.
        refused(
            "min with a comparison",
            host.acquire_sampler_slot_ex(&compare),
            GpuError::InvalidArgument("sampler reduction with compare"),
        )?;
        refused(
            "min with a comparison (static)",
            static_sampler(compare),
            GpuError::InvalidArgument("sampler reduction with compare"),
        )?;

        if !reported {
            // P3: every entry point refuses min and max by name.
            let unsupported = GpuError::Unsupported("sampler reduction");
            let samplers =
                gpu.create_descriptor_heap(&DescriptorHeapDesc::new(DescriptorKind::Sampler, 1))?;
            for (reduction, what) in &modes[1..] {
                let desc = average.with_reduction(*reduction);
                refused(
                    what,
                    host.acquire_sampler_slot_ex(&desc),
                    unsupported.clone(),
                )?;
                refused(what, static_sampler(desc), unsupported.clone())?;
                refused(
                    what,
                    gpu.write_descriptors(samplers, 0, &[Descriptor::SamplerEx(desc)]),
                    unsupported.clone(),
                )?;
            }
            gpu.destroy_descriptor_heap(samplers);
            // The weighted average is still a sampler.
            host.release_sampler_slot(host.acquire_sampler_slot_ex(&average)?);
            return Ok(format!(
                "sampler reduction ABSENT (Features::sampler_reduction false: samplerFilterMinmax {}, filterMinmaxImageComponentMapping {}): \"sampler reduction\" refused by name for 2 slots, 2 static samplers and 2 heap writes, \"sampler reduction with compare\" for 2 entry points; formats: {table}",
                device.sampler_filter_minmax, device.filter_minmax_image_component_mapping
            ));
        }

        // The device reports it: three slots, all distinct, each held once.
        let slots: Vec<u32> = modes
            .iter()
            .map(|(reduction, _)| host.acquire_sampler_slot_ex(&average.with_reduction(*reduction)))
            .collect::<GpuResult<_>>()?;
        ensure!(
            slots.iter().collect::<std::collections::HashSet<_>>().len() == 3,
            "average, min and max share sampler slots {slots:?}"
        );
        ensure!(
            slots[0]
                == host.acquire_sampler_slot(&SamplerDesc {
                    filter: Filter::Linear,
                    mip_filter: Filter::Nearest,
                    address_u: AddressMode::Clamp,
                    address_v: AddressMode::Clamp,
                    address_w: AddressMode::Clamp,
                    ..SamplerDesc::default()
                })?,
            "the weighted-average extended sampler does not share its legacy slot"
        );
        // A static sampler and a heap write take the same slots.
        let signature = static_sampler(average.with_reduction(SamplerReduction::Max))?;
        ensure!(
            host.acquire_sampler_slot_ex(&average.with_reduction(SamplerReduction::Max))?
                == slots[2],
            "a max static sampler took another slot than a max slot hold"
        );
        gpu.destroy_root_signature(signature);

        // The draws.
        // The target is always RGBA8. The sampled image is RGBA8 where that
        // format has the min/max feature; otherwise (RFC 0012 section 14.1 only
        // guarantees single-component formats) it is `R8Unorm` and only the red
        // channel is compared, so the run proves reduction on a device that
        // lacks it for RGBA8 instead of drawing an invalid pairing.
        let format = Format::R8G8B8A8Unorm;
        let colour = SubresourceRange::single(TextureAspect::Color);
        let (image_format, channels) = {
            let probe = gpu.create_texture(&TextureDesc::texture_2d(
                2,
                2,
                format,
                TextureUsage::SAMPLED,
            ))?;
            let probe_view =
                gpu.create_texture_view(&TextureViewDesc::level_zero(probe, format))?;
            let rgba8 = host.view_supports_reduction(probe_view)?;
            gpu.destroy_texture_view(probe_view);
            gpu.destroy_texture(probe);
            if rgba8 {
                (format, 4usize)
            } else {
                (Format::R8Unorm, 1usize)
            }
        };
        let image = gpu.create_texture(&TextureDesc::texture_2d(
            2,
            2,
            image_format,
            TextureUsage::SAMPLED,
        ))?;
        let image_view =
            gpu.create_texture_view(&TextureViewDesc::level_zero(image, image_format))?;
        ensure!(
            host.view_supports_reduction(image_view)?,
            "{image_format:?} lacks SAMPLED_IMAGE_FILTER_MINMAX on a device that reports reduction"
        );
        let image_slot = host.image_slot(image_view)?;
        let target = gpu.create_texture(&TextureDesc::texture_2d(
            EX_SIDE,
            EX_SIDE,
            format,
            TextureUsage::RENDER_TARGET,
        ))?;
        let target_view = gpu.create_texture_view(&TextureViewDesc::level_zero(target, format))?;
        let upload = buffer(
            gpu,
            16,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
            MemoryClass::Upload,
        )?;
        let texels: Vec<u8> = RED_TEXELS
            .iter()
            .flat_map(|texel| texel[..channels].iter().copied())
            .collect();
        fill(gpu, upload, &texels)?;
        let target_bytes = u64::from(EX_SIDE * EX_SIDE * 4);
        let drawn = buffer(
            gpu,
            target_bytes,
            BufferUsage::STAGING,
            MemoryClass::Readback,
        )?;
        let corners: [[f32; 3]; 3] = [[-1.0, -1.0, 0.0], [3.0, -1.0, 0.0], [-1.0, 3.0, 0.0]];
        let corner_bytes: Vec<u8> = corners
            .iter()
            .flatten()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let corner_size = corner_bytes.len() as u64;
        let vertex_buffer = buffer(gpu, corner_size, BufferUsage::VERTEX, MemoryClass::Upload)?;
        fill(gpu, vertex_buffer, &corner_bytes)?;
        let root =
            gpu.create_root_signature(&RootSignatureDesc::new(&[RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 1,
            }]))?;
        let vertex_words = spirv::vertex();
        let vertices = [VertexElement::new(0, 0, 0, VertexFormat::Float32x3)];
        let targets = [RenderTargetState::new(format)];
        let fence = gpu.create_fence(0)?;

        let mut step = 0u64;
        let mut draw = |slot: u32, lod: f32| -> Result<Vec<u8>> {
            // Pixel (0, 0): `FragCoord / 4 = 1/8`, plus 3/8 is the centre.
            let fragment = spirv::fragment(
                image_slot,
                slot,
                spirv::FragmentMode::SampleLod {
                    uv_offset: 3.0 / 8.0,
                    lod,
                },
            );
            let graphics = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
                root_signature: root,
                vertex: ShaderDesc::new(
                    ShaderStage::Vertex,
                    ShaderCode::Spirv(&vertex_words),
                    "main",
                ),
                fragment: ShaderDesc::new(
                    ShaderStage::Fragment,
                    ShaderCode::Spirv(&fragment),
                    "main",
                ),
                vertices: &vertices,
                topology: PrimitiveTopology::TriangleList,
                render_targets: &targets,
                depth_format: None,
                depth: DepthState::disabled(),
                raster: RasterState::default(),
                sample_count: 1,
            })?;
            let list = gpu.create_command_list(CommandListKind::Graphics)?;
            gpu.begin_command_list(list)?;
            if step == 0 {
                gpu.barriers(list, &[Barrier::texture(image, colour, Common, CopyDest)])?;
                gpu.copy_buffer_to_texture(
                    list,
                    &BufferTextureCopy {
                        buffer: upload,
                        buffer_offset: 0,
                        row_pitch: 2 * channels as u32,
                        slice_pitch: 0,
                        texture: TextureSubresource {
                            texture: image,
                            subresource: colour,
                            offset: Offset3::new(0, 0, 0),
                        },
                        extent: Extent3::texture_2d(2, 2),
                    },
                )?;
                gpu.barriers(
                    list,
                    &[Barrier::texture(image, colour, CopyDest, ShaderResource)],
                )?;
            }
            let (target_before, drawn_before) = if step == 0 {
                (Common, Common)
            } else {
                (CopySource, CopyDest)
            };
            gpu.barriers(
                list,
                &[Barrier::texture(
                    target,
                    colour,
                    target_before,
                    RenderTarget,
                )],
            )?;
            let attachments = [ColorAttachment::clear(target_view, [0.0; 4])];
            gpu.begin_render_pass(list, &RenderPassDesc::color(&attachments))?;
            let side = EX_SIDE as f32;
            gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, side, side)])?;
            gpu.set_scissors(list, &[ScissorRect::new(0, 0, EX_SIDE, EX_SIDE)])?;
            gpu.bind_graphics_pipeline(list, graphics)?;
            gpu.set_vertex_buffers(
                list,
                0,
                &[VertexBufferView {
                    buffer: vertex_buffer,
                    offset: 0,
                    stride: 12,
                    size: corner_size,
                }],
            )?;
            gpu.draw(list, DrawArgs::new(3))?;
            gpu.end_render_pass(list)?;
            gpu.barriers(
                list,
                &[
                    Barrier::texture(target, colour, RenderTarget, CopySource),
                    Barrier::buffer(drawn, drawn_before, CopyDest),
                ],
            )?;
            gpu.copy_texture_to_buffer(
                list,
                &BufferTextureCopy {
                    buffer: drawn,
                    buffer_offset: 0,
                    row_pitch: 4 * EX_SIDE,
                    slice_pitch: 0,
                    texture: TextureSubresource {
                        texture: target,
                        subresource: colour,
                        offset: Offset3::new(0, 0, 0),
                    },
                    extent: Extent3::texture_2d(EX_SIDE, EX_SIDE),
                },
            )?;
            gpu.end_command_list(list)?;
            step += 1;
            gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, step))?;
            gpu.wait_fence(fence, step, Some(DEADLINE_NS))?;
            let pixels = read(gpu, drawn, target_bytes)?;
            gpu.destroy_command_list(list);
            gpu.destroy_graphics_pipeline(graphics);
            Ok(pixels)
        };

        let mut readbacks = Vec::new();
        let mut worst = 0u8;
        for ((reduction, what), slot) in modes.iter().zip(&slots) {
            let want = reduction_expected(*reduction);
            for lod in [0.0, 1.0] {
                let pixels = draw(*slot, lod)?;
                // An R8 image reads `(r, 0, 0, 1)`: only red is compared.
                let (got, want) = (&pixels[..channels], &want[..channels]);
                let step_off = got
                    .iter()
                    .zip(want)
                    .map(|(&got, &want)| got.abs_diff(want))
                    .max()
                    .unwrap_or(0);
                if *reduction == SamplerReduction::WeightedAverage {
                    ensure!(
                        step_off <= 1,
                        "{what} at LOD {lod}: {got:?}, expected {want:?} within 1"
                    );
                    worst = worst.max(step_off);
                } else {
                    ensure!(
                        got == want,
                        "{what} at LOD {lod}: {got:?}, expected {want:?}"
                    );
                }
                if lod == 0.0 {
                    readbacks.push(format!("{what} {got:?}"));
                }
            }
        }
        // The three results are three different colours, so a draw that used
        // the wrong mode cannot pass.
        let (a, lo, hi) = (
            reduction_expected(SamplerReduction::WeightedAverage),
            reduction_expected(SamplerReduction::Min),
            reduction_expected(SamplerReduction::Max),
        );
        ensure!(
            a != lo && a != hi && lo != hi,
            "the average, min and max coincide: {a:?} {lo:?} {hi:?}"
        );

        gpu.wait_idle()?;
        gpu.destroy_fence(fence);
        gpu.destroy_root_signature(root);
        for buffer in [vertex_buffer, drawn, upload] {
            gpu.destroy_buffer(buffer);
        }
        for view in [target_view, image_view] {
            gpu.destroy_texture_view(view);
        }
        for texture in [target, image] {
            gpu.destroy_texture(texture);
        }
        for slot in slots.iter().chain([&slots[0], &slots[2]]) {
            host.release_sampler_slot(*slot);
        }
        Ok(format!(
            "sampler reduction: 2x2 {image_format:?} centre sample {} ({} draws at LOD 0 and 1, average within 1 step of the CPU model, worst step {worst}, min and max exact), P1 by name for a slot and a static sampler; formats: {table}",
            readbacks.join(", "),
            modes.len() * 2
        ))
    }

    /// The custom colour of the SX3 readbacks: four distinct components, each
    /// exactly representable in 32-bit float, so a swapped channel is visible
    /// and an exact comparison is meaningful.
    const BORDER_RGBA: [f32; 4] = [0.25, 0.5, 0.75, 0.125];

    /// The render target of a border readback: 32-bit float where the device
    /// can render to it (so a colour comes back bit for bit), else RGBA8 and
    /// the colour is compared after the same rounding the target applies.
    fn border_target_format(gpu: &dyn HostGpu) -> Format {
        match gpu.create_texture(&TextureDesc::texture_2d(
            EX_SIDE,
            EX_SIDE,
            Format::R32G32B32A32Float,
            TextureUsage::RENDER_TARGET,
        )) {
            Ok(texture) => {
                gpu.destroy_texture(texture);
                Format::R32G32B32A32Float
            }
            Err(_) => Format::R8G8B8A8Unorm,
        }
    }

    /// One draw of a 2x2 `image_format` texture (every texel `texel`, which
    /// is never the colour under test) through sampler `slot`, with
    /// coordinates two image widths past the far edge on both axes, so every
    /// address is out of range and the sample is the sampler's border colour.
    /// Returns the `EX_SIDE` x `EX_SIDE` target as RGBA floats, and whether the
    /// target was 32-bit float (exact) or RGBA8 (rounded to 8 bits).
    fn border_pixels(
        host: &VkHost,
        image_format: Format,
        texel: &[u8],
        slot: u32,
    ) -> Result<(Vec<[f32; 4]>, bool)> {
        use ResourceState::{Common, CopyDest, CopySource, RenderTarget, ShaderResource};
        let gpu: &dyn HostGpu = host;
        let colour = SubresourceRange::single(TextureAspect::Color);
        let target_format = border_target_format(gpu);
        let float_target = target_format == Format::R32G32B32A32Float;
        let texel_bytes: u32 = if float_target { 16 } else { 4 };
        let image = gpu.create_texture(&TextureDesc::texture_2d(
            2,
            2,
            image_format,
            TextureUsage::SAMPLED,
        ))?;
        let image_view =
            gpu.create_texture_view(&TextureViewDesc::level_zero(image, image_format))?;
        let image_slot = host.image_slot(image_view)?;
        let target = gpu.create_texture(&TextureDesc::texture_2d(
            EX_SIDE,
            EX_SIDE,
            target_format,
            TextureUsage::RENDER_TARGET,
        ))?;
        let target_view =
            gpu.create_texture_view(&TextureViewDesc::level_zero(target, target_format))?;
        let upload = buffer(
            gpu,
            texel.len() as u64 * 4,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
            MemoryClass::Upload,
        )?;
        let texels: Vec<u8> = texel
            .iter()
            .cycle()
            .take(texel.len() * 4)
            .copied()
            .collect();
        fill(gpu, upload, &texels)?;
        let target_bytes = u64::from(EX_SIDE * EX_SIDE * texel_bytes);
        let drawn = buffer(
            gpu,
            target_bytes,
            BufferUsage::STAGING,
            MemoryClass::Readback,
        )?;
        let corners: [[f32; 3]; 3] = [[-1.0, -1.0, 0.0], [3.0, -1.0, 0.0], [-1.0, 3.0, 0.0]];
        let corner_bytes: Vec<u8> = corners
            .iter()
            .flatten()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let corner_size = corner_bytes.len() as u64;
        let vertex_buffer = buffer(gpu, corner_size, BufferUsage::VERTEX, MemoryClass::Upload)?;
        fill(gpu, vertex_buffer, &corner_bytes)?;
        let root =
            gpu.create_root_signature(&RootSignatureDesc::new(&[RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 1,
            }]))?;
        let vertex_words = spirv::vertex();
        let fragment = spirv::fragment(
            image_slot,
            slot,
            spirv::FragmentMode::SampleLod {
                uv_offset: 2.0,
                lod: 0.0,
            },
        );
        let vertices = [VertexElement::new(0, 0, 0, VertexFormat::Float32x3)];
        let targets = [RenderTargetState::new(target_format)];
        let graphics = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: root,
            vertex: ShaderDesc::new(
                ShaderStage::Vertex,
                ShaderCode::Spirv(&vertex_words),
                "main",
            ),
            fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&fragment), "main"),
            vertices: &vertices,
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
        gpu.barriers(list, &[Barrier::texture(image, colour, Common, CopyDest)])?;
        gpu.copy_buffer_to_texture(
            list,
            &BufferTextureCopy {
                buffer: upload,
                buffer_offset: 0,
                row_pitch: 2 * texel.len() as u32,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: image,
                    subresource: colour,
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(2, 2),
            },
        )?;
        gpu.barriers(
            list,
            &[
                Barrier::texture(image, colour, CopyDest, ShaderResource),
                Barrier::texture(target, colour, Common, RenderTarget),
            ],
        )?;
        let attachments = [ColorAttachment::clear(target_view, [0.5; 4])];
        gpu.begin_render_pass(list, &RenderPassDesc::color(&attachments))?;
        let side = EX_SIDE as f32;
        gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, side, side)])?;
        gpu.set_scissors(list, &[ScissorRect::new(0, 0, EX_SIDE, EX_SIDE)])?;
        gpu.bind_graphics_pipeline(list, graphics)?;
        gpu.set_vertex_buffers(
            list,
            0,
            &[VertexBufferView {
                buffer: vertex_buffer,
                offset: 0,
                stride: 12,
                size: corner_size,
            }],
        )?;
        gpu.draw(list, DrawArgs::new(3))?;
        gpu.end_render_pass(list)?;
        gpu.barriers(
            list,
            &[
                Barrier::texture(target, colour, RenderTarget, CopySource),
                Barrier::buffer(drawn, Common, CopyDest),
            ],
        )?;
        gpu.copy_texture_to_buffer(
            list,
            &BufferTextureCopy {
                buffer: drawn,
                buffer_offset: 0,
                row_pitch: texel_bytes * EX_SIDE,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: target,
                    subresource: colour,
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(EX_SIDE, EX_SIDE),
            },
        )?;
        gpu.end_command_list(list)?;
        gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
        gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;
        let bytes = read(gpu, drawn, target_bytes)?;
        gpu.destroy_command_list(list);
        gpu.destroy_graphics_pipeline(graphics);
        gpu.wait_idle()?;
        gpu.destroy_fence(fence);
        gpu.destroy_root_signature(root);
        for buffer in [vertex_buffer, drawn, upload] {
            gpu.destroy_buffer(buffer);
        }
        for view in [target_view, image_view] {
            gpu.destroy_texture_view(view);
        }
        for texture in [target, image] {
            gpu.destroy_texture(texture);
        }
        let pixels = bytes
            .chunks_exact(texel_bytes as usize)
            .map(|pixel| {
                let mut rgba = [0f32; 4];
                for (channel, value) in rgba.iter_mut().enumerate() {
                    *value = if float_target {
                        let at = channel * 4;
                        f32::from_le_bytes(pixel[at..at + 4].try_into().unwrap())
                    } else {
                        f32::from(pixel[channel]) / 255.0
                    };
                }
                rgba
            })
            .collect();
        Ok((pixels, float_target))
    }

    /// The largest distance of any channel of any pixel from `want`.
    fn worst_deviation(pixels: &[[f32; 4]], want: [f32; 4]) -> f32 {
        pixels
            .iter()
            .flat_map(|got| got.iter().zip(&want).map(|(got, want)| (got - want).abs()))
            .fold(0.0, f32::max)
    }

    /// Half of one 8-bit step: how far a colour may sit from the one asked
    /// for after the device stores it with the precision of an 8-bit image
    /// (the RX 7900 XT rounds a custom colour to the sampled format; a
    /// software rasteriser may not), plus the same again when the target is
    /// itself 8-bit.
    fn unorm8_tolerance(float_target: bool) -> f32 {
        let half_step = 0.5 / 255.0 + 1e-6;
        if float_target {
            half_step
        } else {
            2.0 * half_step
        }
    }

    /// RFC 0012 SX3: custom border colours on the device that reports them,
    /// or the named refusal on one that does not.
    ///
    /// With the capability: a texture sampled outside `[0, 1]` with
    /// `AddressMode::Border` and `BORDER_RGBA` returns exactly that colour
    /// (through a slot hold, and through the same description as a signature's
    /// static sampler, which shares the slot); a custom colour equal to opaque
    /// white is the built-in sampler, shares its slot and takes no custom
    /// budget; distinct colours are distinct samplers and distinct slots and
    /// are counted until they are destroyed.
    fn verify_custom_border(host: &VkHost) -> Result<String> {
        let gpu: &dyn HostGpu = host;
        let reported = gpu.features().sampler_custom_border_colors;
        let limit = gpu.features().max_custom_border_colors;
        let device = &host.context().features;
        ensure!(
            reported == (gpu.features().extended_samplers && device.sampler_custom_border_colors()),
            "Features::sampler_custom_border_colors is {reported}, but the device has customBorderColors = {}, customBorderColorWithoutFormat = {} and maxCustomBorderColorSamplers = {}",
            device.custom_border_colors,
            device.custom_border_color_without_format,
            device.max_custom_border_color_samplers
        );
        // Section 13.2: the device's number, capped at the slot count.
        ensure!(
            if reported {
                (1..=device.max_custom_border_color_samplers).contains(&limit)
            } else {
                limit == 0
            },
            "Features::max_custom_border_colors is {limit} for a device limit of {}",
            device.max_custom_border_color_samplers
        );
        let mut base = SamplerDescEx::default();
        base.address_u = AddressMode::Border;
        base.address_v = AddressMode::Border;
        base.address_w = AddressMode::Border;
        base.mip_filter = Filter::Nearest;
        let custom = base.with_border(SamplerBorder::custom_float(BORDER_RGBA));

        if !reported {
            // P4: every entry point refuses the colour by name.
            let unsupported = GpuError::Unsupported("sampler custom border colour");
            refused(
                "a custom border colour",
                host.acquire_sampler_slot_ex(&custom),
                unsupported.clone(),
            )?;
            let samplers =
                gpu.create_descriptor_heap(&DescriptorHeapDesc::new(DescriptorKind::Sampler, 1))?;
            refused(
                "a custom border colour in a heap",
                gpu.write_descriptors(samplers, 0, &[Descriptor::SamplerEx(custom)]),
                unsupported,
            )?;
            gpu.destroy_descriptor_heap(samplers);
            // The built-in colours are still samplers, and a custom colour
            // equal to one is accepted without the capability.
            let white = base.with_border(SamplerBorder::custom_float([1.0; 4]));
            host.release_sampler_slot(host.acquire_sampler_slot_ex(&white)?);
            return Ok(format!(
                "custom border colours ABSENT (Features::sampler_custom_border_colors false: customBorderColors {}, customBorderColorWithoutFormat {}, maxCustomBorderColorSamplers {}): \"sampler custom border colour\" refused by name for a slot and a heap write, a colour equal to opaque white still accepted",
                device.custom_border_colors,
                device.custom_border_color_without_format,
                device.max_custom_border_color_samplers
            ));
        }

        ensure!(
            limit >= 1,
            "the device reports custom colours but a budget of {limit}"
        );
        ensure!(
            host.custom_border_samplers()? == 0,
            "custom samplers exist before any was asked for"
        );
        // A custom colour equal to a built-in one is that sampler: one slot
        // for opaque white, however it is named, and no custom budget.
        let white = base.with_border(SamplerBorder::OpaqueWhite);
        let white_by_value = base.with_border(SamplerBorder::custom_float([1.0; 4]));
        let white_slot = host.acquire_sampler_slot_ex(&white)?;
        ensure!(
            host.acquire_sampler_slot_ex(&white_by_value)? == white_slot,
            "a custom colour equal to opaque white did not share the built-in's slot"
        );
        ensure!(
            host.custom_border_samplers()? == 0,
            "a colour equal to opaque white took a custom border colour sampler"
        );

        // The colour itself, held and as a static sampler.
        let slot = host.acquire_sampler_slot_ex(&custom)?;
        ensure!(
            slot != white_slot && host.custom_border_samplers()? == 1,
            "the custom colour took slot {slot} (white {white_slot}) and counts {}",
            host.custom_border_samplers()?
        );
        let signature =
            gpu.create_root_signature_ex(&RootSignatureDescEx::new(&[]).with_static_samplers(&[
                StaticSamplerEx {
                    shader_register: 0,
                    register_space: 0,
                    desc: custom,
                },
            ]))?;
        ensure!(
            host.acquire_sampler_slot_ex(&custom)? == slot && host.custom_border_samplers()? == 1,
            "a static sampler and a hold of one custom colour did not share a sampler"
        );
        // Another colour is another sampler.
        let other = base.with_border(SamplerBorder::custom_float([0.5, 0.25, 0.125, 0.75]));
        let other_slot = host.acquire_sampler_slot_ex(&other)?;
        ensure!(
            other_slot != slot && host.custom_border_samplers()? == 2,
            "a second colour took slot {other_slot} and counts {}",
            host.custom_border_samplers()?
        );

        // The readbacks: every pixel is the colour, whatever the texels are.
        // A 32-bit float image returns it bit for bit (when the target is
        // float too); an RGBA8 image returns it as stored with 8 bits, within
        // half a step of the colour (the printed worst step is what the
        // device did: 0.5 on the RX 7900 XT, which rounds the colour to the
        // sampled format).
        let float_texel: Vec<u8> = [0.9f32, 0.8, 0.7, 0.6]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let rgba8_texel = [0x40u8, 0x80, 0xC0, 0xFF];
        let mut readbacks = Vec::new();
        let mut worst_unorm8 = 0.0f32;
        for (what, slot, want) in [
            ("custom", slot, BORDER_RGBA),
            ("second custom", other_slot, [0.5, 0.25, 0.125, 0.75]),
            ("opaque white by value", white_slot, [1.0; 4]),
        ] {
            let (pixels, float_target) =
                border_pixels(host, Format::R32G32B32A32Float, &float_texel, slot)?;
            let tolerance = if float_target {
                0.0
            } else {
                unorm8_tolerance(false) - unorm8_tolerance(true)
            };
            ensure!(
                worst_deviation(&pixels, want) <= tolerance,
                "{what} border on a float image: read {:?}, expected {want:?} at every pixel (float target {float_target})",
                &pixels[..2]
            );
            readbacks.push(format!("{what} {:?}", pixels[0]));
            let (pixels, float_target) =
                border_pixels(host, Format::R8G8B8A8Unorm, &rgba8_texel, slot)?;
            let worst = worst_deviation(&pixels, want);
            ensure!(
                worst <= unorm8_tolerance(float_target),
                "{what} border on an RGBA8 image: read {:?}, expected {want:?} within half an 8-bit step",
                &pixels[..2]
            );
            worst_unorm8 = worst_unorm8.max(worst * 255.0);
        }

        // Let the holds go: the samplers are destroyed once nothing can read
        // them, and the count follows.
        gpu.destroy_root_signature(signature);
        gpu.wait_idle()?;
        for slot in [slot, slot, other_slot, white_slot, white_slot] {
            host.release_sampler_slot(slot);
        }
        // A later request collects the retirements (section 14.2).
        host.release_sampler_slot(host.acquire_sampler_slot_ex(&base)?);
        ensure!(
            host.custom_border_samplers()? == 0,
            "{} custom samplers outlive their last hold and a completed submission",
            host.custom_border_samplers()?
        );
        Ok(format!(
            "custom border colours: budget {limit} (device limit {}), {} read back exactly at all 16 pixels of an out-of-range sample of a 32-bit float image (an RGBA8 image reads the colour within half an 8-bit step, worst {worst_unorm8:.2} steps), a colour equal to opaque white shares the built-in slot {white_slot} and takes no budget, a static sampler and a hold share slot {slot}, two colours count 2 and 0 after the last hold",
            device.max_custom_border_color_samplers,
            readbacks.join(", ")
        ))
    }

    /// RFC 0012 section 14.3 (P8): the border of an `A8Unorm` view on the
    /// native path and on the fallback path (`R8_UNORM` read through
    /// `(ZERO, ZERO, ZERO, R)`), sampled with a custom colour whose `r` and
    /// `a` differ. Native A8 samples `(0, 0, 0, Ba)` and the fallback view
    /// `(0, 0, 0, Br)` where the device enables `borderColorSwizzleFromImage`;
    /// without it the fallback result is undefined, so that half is named and
    /// not drawn. The difference between the two paths is the point, observed
    /// and not hidden.
    fn verify_a8_border(validation: bool, device: Option<usize>) -> Result<String> {
        let mut paths = Vec::new();
        let mut observed: Vec<(&str, [f32; 4])> = Vec::new();
        let (mut swizzle, mut from_image) = (false, false);
        for (hook, name) in [(A8Hook::Auto, "native"), (A8Hook::Fallback, "fallback")] {
            let native = name == "native";
            let context = Context::new(validation, device, None)?;
            let features = context.features;
            let host = VkHost::with_a8_hook(context, hook)?;
            let gpu: &dyn HostGpu = &host;
            if !gpu.features().sampler_custom_border_colors {
                return Ok(
                    "A8 border run SKIPPED: the device reports no custom border colours".into(),
                );
            }
            (swizzle, from_image) = (
                features.border_color_swizzle,
                features.border_color_swizzle_from_image,
            );
            let desc = TextureDesc::texture_2d(2, 2, Format::A8Unorm, TextureUsage::SAMPLED);
            let path = gpu.features().a8.path(&desc);
            match (native, path) {
                (true, Some(A8Path::Native)) | (false, Some(A8Path::Fallback)) => {}
                (true, _) => {
                    paths.push("native SKIPPED (the device has no native A8)".to_string());
                    continue;
                }
                (false, other) => {
                    return Err(anyhow!("the fallback host put an A8 texture on {other:?}"))
                }
            }
            // Without `borderColorSwizzleFromImage` the border of a swizzled
            // view is undefined (RFC 0012 section 14.3), so that pairing is
            // named and not drawn, as SX2 never draws an invalid reduction
            // pairing.
            if !native && !from_image {
                paths.push(
                    "fallback SKIPPED (borderColorSwizzleFromImage is off: the pairing is undefined, not drawn)"
                        .to_string(),
                );
                continue;
            }
            let mut base = SamplerDescEx::default();
            base.address_u = AddressMode::Border;
            base.address_v = AddressMode::Border;
            base.address_w = AddressMode::Border;
            base.mip_filter = Filter::Nearest;
            // `r != a` by bits: the colour of P8.
            let colour = SamplerBorder::custom_float(BORDER_RGBA);
            let slot = host.acquire_sampler_slot_ex(&base.with_border(colour))?;
            let (pixels, float_target) = border_pixels(&host, Format::A8Unorm, &[0x80], slot)?;
            host.release_sampler_slot(slot);
            let first = pixels[0];
            ensure!(
                pixels.iter().all(|pixel| *pixel == first),
                "the {name} A8 border differs between pixels: {pixels:?}"
            );
            let [r, g, b, a] = first;
            let (native_want, fallback_want) = (
                [0.0, 0.0, 0.0, BORDER_RGBA[3]],
                [0.0, 0.0, 0.0, BORDER_RGBA[0]],
            );
            let want = if native { native_want } else { fallback_want };
            // The colour is stored with the precision of the 8-bit image.
            ensure!(
                worst_deviation(&pixels, want) <= unorm8_tolerance(float_target),
                "{name} A8 border read ({r}, {g}, {b}, {a}), expected {want:?} within half an 8-bit step"
            );
            observed.push((name, first));
            paths.push(format!("{name} ({r}, {g}, {b}, {a})"));
        }
        // The two paths differ in alpha exactly as P8 says.
        if observed.len() == 2 {
            ensure!(
                observed[0].1[3] != observed[1].1[3],
                "the native and fallback A8 borders agree ({:?} and {:?}) for a colour with r != a",
                observed[0].1,
                observed[1].1
            );
        }
        Ok(format!(
            "A8 border (custom colour {BORDER_RGBA:?}, borderColorSwizzle {swizzle}, borderColorSwizzleFromImage {from_image}): {}",
            paths.join(", ")
        ))
    }

    /// Hand-encoded GFX10 compute program for `emit_compute_root`:
    /// - `s[0:3]` = root UAV V# (output buffer, 32 bytes per thread: vec4 2D + vec4 3D)
    /// - `s4`     = `TablePtr32` to SRV heap `[view_2d, view_3d, coord_buffer_V#]`
    /// - `s5`     = `SamplerTablePtr32` to linear-clamp static sampler S#
    /// - `v0`     = `ThreadIdInGroup(0)` (`0..8`)
    ///
    /// `spirv/tests/root.rs` duplicates these words in
    /// `texsample_3d_root_program_emits_and_runs`; change both together.
    const SAMPLED_3D_ROOT_PROGRAM: [u32; 24] = [
        0xBE86_0304, // s_mov_b32 s6, s4
        0xBE87_0380, // s_mov_b32 s7, 0
        0xF40C_0203, // s_load_dwordx8 s[8:15], s[6:7], null    ; slot 0: 2D SRV T#
        0xFA00_0000,
        0xF40C_0403, // s_load_dwordx8 s[16:23], s[6:7], 32     ; slot 1: 3D SRV T#
        0xFA00_0020,
        0xF408_0603, // s_load_dwordx4 s[24:27], s[6:7], 64     ; slot 2: coord buffer V#
        0xFA00_0040,
        0xBEA0_0305, // s_mov_b32 s32, s5
        0xBEA1_0380, // s_mov_b32 s33, 0
        0xF408_0710, // s_load_dwordx4 s[28:31], s[32:33], null ; static linear sampler S#
        0xFA00_0000,
        0xE038_2000, // buffer_load_dwordx4 v[4:7], v0, s[24:27], null idxen
        0x7D06_0400,
        0xF080_0F08, // image_sample v[8:11], v[4:5], s[8:15], s[28:31] dmask:0xf dim:2D
        0x00E2_0804,
        0xF080_0F10, // image_sample v[12:15], v[4:6], s[16:23], s[28:31] dmask:0xf dim:3D
        0x00E4_0C04,
        0x3402_0085, // v_lshlrev_b32 v1, 5, v0                 ; out_offset = tid * 32
        0xE078_1000, // buffer_store_dwordx4 v[8:11], v1, s[0:3], null offen
        0x7D00_0801,
        0xE078_1010, // buffer_store_dwordx4 v[12:15], v1, s[0:3], null offen offset:16
        0x7D00_0C01,
        0xBF81_0000, // s_endpgm
    ];

    /// End-to-end GPU proof for `TextureViewDimension::D3` sampled images:
    /// uploads a 4x4x4 RGBA8 volume texture with distinct per-slice and per-texel
    /// colors alongside a 4x4 2D RGBA8 texture, binds both via `Descriptor::Texture`
    /// in a single SRV descriptor heap, samples exact slices and linear Z
    /// midpoints in one GFX10 compute shader compiled by `emit_compute_root`, and
    /// verifies readback.
    fn verify_3d_sampled(host: &VkHost) -> Result<String> {
        use ResourceState::{Common, CopyDest, CopySource, ShaderResource, UnorderedAccess};
        const VOL_W: u32 = 4;
        const VOL_H: u32 = 4;
        const VOL_D: u32 = 4;
        const THREADS: u32 = 8;
        const VOL_BYTES: u64 = (VOL_W * VOL_H * VOL_D * 4) as u64;
        const OUT_STRIDE: usize = 8; // 8 f32s (vec4 2D + vec4 3D) per thread
        const OUT_BYTES: u64 = (THREADS as usize * OUT_STRIDE * 4) as u64;

        let gpu: &dyn HostGpu = host;
        let color = SubresourceRange::single(TextureAspect::Color);

        let code: Vec<u8> = SAMPLED_3D_ROOT_PROGRAM
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let program = gfx10_spv::ir::build(&code, false, 34)?;
        let thread = program
            .inputs
            .iter()
            .find(|(reg, _)| *reg == Reg::V(0))
            .map(|(_, value)| *value)
            .ok_or_else(|| anyhow!("3D root shader does not read v0"))?;
        let io = Io {
            inputs: vec![(thread, Input::ThreadIdInGroup(0))],
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let root_block = RootBlock::layout(&[RootShape::Descriptor, RootShape::Table(1)], true)?;
        let bindings = [
            (0, SgprBinding::Descriptor { field: 0, dword: 0 }),
            (1, SgprBinding::Descriptor { field: 0, dword: 1 }),
            (2, SgprBinding::Descriptor { field: 0, dword: 2 }),
            (3, SgprBinding::Descriptor { field: 0, dword: 3 }),
            (4, SgprBinding::TablePtr32 { field: 1, range: 0 }),
            (5, SgprBinding::SamplerTablePtr32),
        ];
        let module = emit_compute_root(&program, &io, &root_block, &bindings, [THREADS, 1, 1], 0)?;
        ensure!(
            module.texture == Some(TextureReflection::image_and_sampler()),
            "unexpected 3D sample texture reflection: {:?}",
            module.texture
        );

        let tex_2d = gpu.create_texture(&TextureDesc::texture_2d(
            SIZE,
            SIZE,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))?;
        let view_2d =
            gpu.create_texture_view(&TextureViewDesc::level_zero(tex_2d, Format::R8G8B8A8Unorm))?;

        let tex_3d = gpu.create_texture(&TextureDesc::texture_3d(
            VOL_W,
            VOL_H,
            VOL_D,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))?;
        let view_3d = gpu.create_texture_view(&TextureViewDesc {
            texture: tex_3d,
            dimension: TextureViewDimension::D3,
            format: Format::R8G8B8A8Unorm,
            aspect: TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        })?;

        let mut volume_bytes = Vec::with_capacity(VOL_BYTES as usize);
        for z in 0..VOL_D {
            for y in 0..VOL_H {
                for x in 0..VOL_W {
                    volume_bytes.extend_from_slice(&[
                        (z * 64) as u8,
                        (x * 64) as u8,
                        (y * 64) as u8,
                        255,
                    ]);
                }
            }
        }
        let texels_2d: Vec<u8> = TEXELS.iter().flatten().copied().collect();

        // 8 sample requests: 4 exact Z slices, 3 Z-interpolated midpoints, and 1 extra corner.
        let samples: [(u32, u32, f32, Option<u32>, [u8; 4]); THREADS as usize] = [
            (0, 0, 0.125, Some(0), [0, 0, 0, 255]),
            (1, 1, 0.375, Some(1), [64, 64, 64, 255]),
            (2, 2, 0.625, Some(2), [128, 128, 128, 255]),
            (3, 3, 0.875, Some(3), [192, 192, 192, 255]),
            (1, 2, 0.250, None, [32, 64, 128, 255]),
            (2, 1, 0.500, None, [96, 128, 64, 255]),
            (3, 0, 0.750, None, [160, 192, 0, 255]),
            (0, 3, 0.125, Some(0), [0, 0, 192, 255]),
        ];
        let coord_bytes: Vec<u8> = samples
            .iter()
            .flat_map(|&(x, y, w, _, _)| {
                let u = (x as f32 + 0.5) / VOL_W as f32;
                let v = (y as f32 + 0.5) / VOL_H as f32;
                [u, v, w, 0.0f32]
            })
            .flat_map(|f| f.to_le_bytes())
            .collect();

        let upload_usage = BufferUsage {
            copy_source: true,
            ..BufferUsage::NONE
        };
        let up_2d = buffer(gpu, TEXEL_BYTES, upload_usage, MemoryClass::Upload)?;
        fill(gpu, up_2d, &texels_2d)?;
        let up_3d = buffer(gpu, VOL_BYTES, upload_usage, MemoryClass::Upload)?;
        fill(gpu, up_3d, &volume_bytes)?;
        let coord_buf = buffer(
            gpu,
            coord_bytes.len() as u64,
            BufferUsage {
                shader_read: true,
                ..BufferUsage::NONE
            },
            MemoryClass::Upload,
        )?;
        fill(gpu, coord_buf, &coord_bytes)?;
        let out_buf = buffer(
            gpu,
            OUT_BYTES,
            BufferUsage {
                unordered_access: true,
                copy_source: true,
                ..BufferUsage::NONE
            },
            MemoryClass::Device,
        )?;
        let readback = buffer(gpu, OUT_BYTES, BufferUsage::STAGING, MemoryClass::Readback)?;

        let coord_addr = gpu.buffer_address(coord_buf)?;
        let out_addr = gpu.buffer_address(out_buf)?;

        let srv_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            3,
        ))?;
        gpu.write_descriptors(
            srv_heap,
            0,
            &[
                Descriptor::Texture(view_2d),
                Descriptor::Texture(view_3d),
                Descriptor::Buffer(BufferView::structured(
                    coord_addr,
                    coord_bytes.len() as u64,
                    16,
                )),
            ],
        )?;
        gpu.descriptors_written(DescriptorRange::new(srv_heap, 0, 3));

        let table_ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 3)];
        let static_samplers = [StaticSampler {
            shader_register: 0,
            register_space: 0,
            desc: sampler(Filter::Linear, AddressMode::Clamp),
        }];
        let params = [
            RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
            RootParameter::Table {
                shader_register: 0,
                register_space: 0,
                ranges: &table_ranges,
            },
        ];
        let sig = gpu.create_root_signature(
            &RootSignatureDesc::new(&params).with_static_samplers(&static_samplers),
        )?;
        let pipe = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
            sig,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&module.words),
                "main",
            ),
        ))?;

        let list = gpu.create_command_list(CommandListKind::Compute)?;
        gpu.begin_command_list(list)?;
        gpu.barriers(
            list,
            &[
                Barrier::texture(tex_2d, color, Common, CopyDest),
                Barrier::texture(tex_3d, color, Common, CopyDest),
                Barrier::buffer(out_buf, Common, UnorderedAccess),
                Barrier::buffer(readback, Common, CopyDest),
            ],
        )?;
        gpu.copy_buffer_to_texture(
            list,
            &BufferTextureCopy {
                buffer: up_2d,
                buffer_offset: 0,
                row_pitch: 4 * SIZE,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: tex_2d,
                    subresource: color,
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(SIZE, SIZE),
            },
        )?;
        gpu.copy_buffer_to_texture(
            list,
            &BufferTextureCopy {
                buffer: up_3d,
                buffer_offset: 0,
                row_pitch: 4 * VOL_W,
                slice_pitch: 4 * VOL_W * VOL_H,
                texture: TextureSubresource {
                    texture: tex_3d,
                    subresource: color,
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::new(VOL_W, VOL_H, VOL_D),
            },
        )?;
        gpu.barriers(
            list,
            &[
                Barrier::texture(tex_2d, color, CopyDest, ShaderResource),
                Barrier::texture(tex_3d, color, CopyDest, ShaderResource),
            ],
        )?;
        gpu.bind_compute_pipeline(list, pipe)?;
        gpu.set_root_descriptor(
            list,
            RootDescriptor {
                parameter: 0,
                address: out_addr,
                size: OUT_BYTES,
            },
        )?;
        gpu.set_descriptor_table(
            list,
            DescriptorTable::new(1, &[DescriptorRange::new(srv_heap, 0, 3)]),
        )?;
        gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;
        gpu.barriers(
            list,
            &[Barrier::buffer(out_buf, UnorderedAccess, CopySource)],
        )?;
        gpu.copy_buffer(
            list,
            &BufferCopy::new(BufferRange::new(out_buf, 0, OUT_BYTES), readback, 0),
        )?;
        gpu.end_command_list(list)?;

        let fence = gpu.create_fence(0)?;
        gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
        gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

        let raw = read(gpu, readback, OUT_BYTES)?;
        let got: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        for (tid, &(x, y, w, exact_z, want_3d)) in samples.iter().enumerate() {
            let base = tid * OUT_STRIDE;
            let want_2d = TEXELS[(y * SIZE + x) as usize];
            for ch in 0..4 {
                let got_2d = got[base + ch];
                let round_2d = (got_2d.clamp(0.0, 1.0) * 255.0).round() as u8;
                ensure!(
                    round_2d == want_2d[ch],
                    "3D-proof 2D sample tid={tid} ({x}, {y}) ch={ch}: got {got_2d} ({round_2d}), expected {}",
                    want_2d[ch]
                );

                let got_3d = got[base + 4 + ch];
                let want_f = f32::from(want_3d[ch]) / 255.0;
                if exact_z.is_some() {
                    let round_3d = (got_3d.clamp(0.0, 1.0) * 255.0).round() as u8;
                    ensure!(
                        round_3d == want_3d[ch],
                        "3D sample slice tid={tid} ({x}, {y}, w={w}) ch={ch}: got {got_3d} ({round_3d}), expected {}",
                        want_3d[ch]
                    );
                } else {
                    ensure!(
                        (got_3d - want_f).abs() <= 2.0 / 255.0,
                        "3D Z-interp tid={tid} ({x}, {y}, w={w}) ch={ch}: got {got_3d}, expected {want_f} (+/- 2/255)"
                    );
                }
            }
        }

        gpu.wait_idle()?;
        gpu.destroy_command_list(list);
        gpu.destroy_fence(fence);
        gpu.destroy_compute_pipeline(pipe);
        gpu.destroy_root_signature(sig);
        gpu.destroy_descriptor_heap(srv_heap);
        for buf in [readback, out_buf, coord_buf, up_3d, up_2d] {
            gpu.destroy_buffer(buf);
        }
        for view in [view_3d, view_2d] {
            gpu.destroy_texture_view(view);
        }
        for tex in [tex_3d, tex_2d] {
            gpu.destroy_texture(tex);
        }
        Ok("3D volume 4x4x4 RGBA8 + mixed 2D/3D SRV heap + emit_compute_root: 8/8 threads exact (4 Z slices + 3 Z-interp midpoints)".to_string())
    }

    /// Hand-encoded GFX10 compute program for `emit_compute_root`:
    /// - `s[0:3]` = root UAV V# (output buffer, 64 bytes/thread: vec4 1D + vec4 1DArray + vec4 2DArray)
    /// - `s4`     = `TablePtr32` to SRV heap `[1D_T#, 1DArray_T#, 2DArray_T#, coord_buffer_V#]`
    /// - `s5`     = `SamplerTablePtr32` to nearest-clamp static sampler S#
    /// - `v0`     = `ThreadIdInGroup(0)` (`0..6`)
    const SAMPLED_DIMS_ROOT_PROGRAM: [u32; 30] = [
        0xBE86_0304, // s_mov_b32 s6, s4
        0xBE87_0380, // s_mov_b32 s7, 0
        0xF40C_0203, // s_load_dwordx8 s[8:15], s[6:7], 0
        0xFA00_0000,
        0xF40C_0403, // s_load_dwordx8 s[16:23], s[6:7], 32
        0xFA00_0020,
        0xF40C_0603, // s_load_dwordx8 s[24:31], s[6:7], 64
        0xFA00_0040,
        0xF408_0803, // s_load_dwordx4 s[32:35], s[6:7], 96
        0xFA00_0060,
        0xBEA8_0305, // s_mov_b32 s40, s5
        0xBEA9_0380, // s_mov_b32 s41, 0
        0xF408_0914, // s_load_dwordx4 s[36:39], s[40:41], null
        0xFA00_0000,
        0xE038_2000, // buffer_load_dwordx4 v[4:7], v0, s[32:35], null idxen
        0x7D08_0400,
        0xF080_0F00, // image_sample v[8:11], v4, s[8:15], s[36:39] dmask:0xf dim:1D
        0x0122_0804,
        0xF080_0F20, // image_sample v[12:15], v[4:5], s[16:23], s[36:39] dmask:0xf dim:1D_ARRAY
        0x0124_0C04,
        0xF080_0F28, // image_sample v[16:19], v[4:6], s[24:31], s[36:39] dmask:0xf dim:2D_ARRAY
        0x0126_1004,
        0x3402_0086, // v_lshlrev_b32 v1, 6, v0
        0xE078_1000, // buffer_store_dwordx4 v[8:11], v1, s[0:3], null offen offset:0
        0x7D00_0801,
        0xE078_1010, // buffer_store_dwordx4 v[12:15], v1, s[0:3], null offen offset:16
        0x7D00_0C01,
        0xE078_1020, // buffer_store_dwordx4 v[16:19], v1, s[0:3], null offen offset:32
        0x7D00_1001,
        0xBF81_0000, // s_endpgm
    ];

    /// End-to-end GPU proof for `1D`, `1DArray`, and `2DArray` `image_sample`
    /// plus `Cube` / `CubeArray` sampled image slots on `VkHost`.
    fn verify_sampled_dimensions(host: &VkHost) -> Result<String> {
        use ResourceState::{Common, CopyDest, CopySource, ShaderResource, UnorderedAccess};
        const THREADS: u32 = 6;
        const OUT_STRIDE: usize = 16; // 64 bytes/thread (3 * vec4 + 1 padding vec4)
        const OUT_BYTES: u64 = (THREADS as usize * OUT_STRIDE * 4) as u64;

        let gpu: &dyn HostGpu = host;
        let code: Vec<u8> = SAMPLED_DIMS_ROOT_PROGRAM
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let program = gfx10_spv::ir::build(&code, false, 42)?;
        let thread = program
            .inputs
            .iter()
            .find(|(reg, _)| *reg == Reg::V(0))
            .map(|(_, value)| *value)
            .ok_or_else(|| anyhow!("sampled_dims shader does not read v0"))?;
        let io = Io {
            inputs: vec![(thread, Input::ThreadIdInGroup(0))],
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let root_block = RootBlock::layout(&[RootShape::Descriptor, RootShape::Table(1)], true)?;
        let bindings = [
            (0, SgprBinding::Descriptor { field: 0, dword: 0 }),
            (1, SgprBinding::Descriptor { field: 0, dword: 1 }),
            (2, SgprBinding::Descriptor { field: 0, dword: 2 }),
            (3, SgprBinding::Descriptor { field: 0, dword: 3 }),
            (4, SgprBinding::TablePtr32 { field: 1, range: 0 }),
            (5, SgprBinding::SamplerTablePtr32),
        ];
        let module = emit_compute_root(&program, &io, &root_block, &bindings, [THREADS, 1, 1], 0)?;
        ensure!(
            module.texture == Some(TextureReflection::image_and_sampler()),
            "unexpected 1D/array sample reflection: {:?}",
            module.texture
        );

        let tex_1d = gpu.create_texture(&TextureDesc::texture_1d(
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))?;
        let view_1d = gpu.create_texture_view(&TextureViewDesc {
            texture: tex_1d,
            dimension: TextureViewDimension::D1,
            format: Format::R8G8B8A8Unorm,
            aspect: TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        })?;
        let tex_1da = gpu.create_texture(
            &TextureDesc::texture_1d(4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED)
                .with_layers(3),
        )?;
        let view_1da = gpu.create_texture_view(&TextureViewDesc {
            texture: tex_1da,
            dimension: TextureViewDimension::D1Array,
            format: Format::R8G8B8A8Unorm,
            aspect: TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 3,
        })?;
        let tex_2da = gpu.create_texture(
            &TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED)
                .with_layers(2),
        )?;
        let view_2da =
            gpu.create_texture_view(&TextureViewDesc::array(tex_2da, Format::R8G8B8A8Unorm, 2))?;

        // Cube / CubeArray sampled image slot checks.
        let cube_tex = gpu.create_texture(
            &TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED)
                .with_layers(12),
        )?;
        let cube_view = gpu.create_texture_view(&TextureViewDesc {
            texture: cube_tex,
            dimension: TextureViewDimension::Cube,
            format: Format::R8G8B8A8Unorm,
            aspect: TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 6,
        })?;
        let cube_slot = host.image_slot(cube_view)?;
        ensure!(cube_slot != 0, "cube slot must be non-zero");
        let cube_array_desc = TextureViewDesc {
            texture: cube_tex,
            dimension: TextureViewDimension::CubeArray,
            format: Format::R8G8B8A8Unorm,
            aspect: TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 12,
        };
        let cube_array_view = if host.context().features.image_cube_array {
            let v = gpu.create_texture_view(&cube_array_desc)?;
            ensure!(host.image_slot(v)? != 0);
            Some(v)
        } else {
            ensure!(
                gpu.create_texture_view(&cube_array_desc)
                    == Err(GpuError::Unsupported("cube array views"))
            );
            None
        };

        let mk_texel = |tag: u8, x: u32, y: u32, z: u32| -> [u8; 4] {
            [tag, (x * 64) as u8, (y * 64) as u8, (z * 85) as u8]
        };
        let bytes_1d: Vec<u8> = (0..4).flat_map(|x| mk_texel(15, x, 0, 0)).collect();
        let bytes_1da: Vec<u8> = (0..3)
            .flat_map(|l| (0..4).flat_map(move |x| mk_texel(25, x, l, 0)))
            .collect();
        let bytes_2da: Vec<u8> = (0..2)
            .flat_map(|l| (0..4).flat_map(move |y| (0..4).flat_map(move |x| mk_texel(35, x, y, l))))
            .collect();

        let upload_usage = BufferUsage {
            copy_source: true,
            ..BufferUsage::NONE
        };
        let up_1d = buffer(
            gpu,
            bytes_1d.len() as u64,
            upload_usage,
            MemoryClass::Upload,
        )?;
        fill(gpu, up_1d, &bytes_1d)?;
        let up_1da = buffer(
            gpu,
            bytes_1da.len() as u64,
            upload_usage,
            MemoryClass::Upload,
        )?;
        fill(gpu, up_1da, &bytes_1da)?;
        let up_2da = buffer(
            gpu,
            bytes_2da.len() as u64,
            upload_usage,
            MemoryClass::Upload,
        )?;
        fill(gpu, up_2da, &bytes_2da)?;

        // (x, y_or_layer1da, layer2da): v4=u, v5=v_or_layer, v6=layer2da.
        // Wait: for 1DArray v4=u, v5=layer; for 2DArray v4=u, v5=v, v6=layer.
        // Use x==y for 2DArray so v5 works as both 1DArray layer and 2DArray v!
        let samples: [(u32, u32, u32); THREADS as usize] = [
            (0, 0, 0),
            (1, 1, 1),
            (2, 2, 0),
            (3, 2, 1),
            (1, 0, 1),
            (2, 1, 0),
        ];
        let coord_bytes: Vec<u8> = samples
            .iter()
            .flat_map(|&(x, l1, l2)| {
                let u = (x as f32 + 0.5) / 4.0;
                // Wait: for 1DArray v5 is float layer (0.0, 1.0, 2.0), while for
                // 2DArray v5 is v in [0, 1]! So put normalized v in (l1+0.5)/4 only
                // if we test 2DArray separately or map l1 in {0,1,2} -> check both!
                // Actually: v5 = l1 as f32: with clamp-to-edge on 2DArray,
                // l1=0.0 -> y=0, l1=1.0 -> clamped to y=3! That works for both!
                [u, l1 as f32, l2 as f32, 0.0f32]
            })
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let coord_buf = buffer(
            gpu,
            coord_bytes.len() as u64,
            BufferUsage {
                shader_read: true,
                ..BufferUsage::NONE
            },
            MemoryClass::Upload,
        )?;
        fill(gpu, coord_buf, &coord_bytes)?;
        let out_buf = buffer(
            gpu,
            OUT_BYTES,
            BufferUsage {
                unordered_access: true,
                copy_source: true,
                ..BufferUsage::NONE
            },
            MemoryClass::Device,
        )?;
        let readback = buffer(gpu, OUT_BYTES, BufferUsage::STAGING, MemoryClass::Readback)?;

        let srv_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            4,
        ))?;
        gpu.write_descriptors(
            srv_heap,
            0,
            &[
                Descriptor::Texture(view_1d),
                Descriptor::Texture(view_1da),
                Descriptor::Texture(view_2da),
                Descriptor::Buffer(BufferView::structured(
                    gpu.buffer_address(coord_buf)?,
                    coord_bytes.len() as u64,
                    16,
                )),
            ],
        )?;
        gpu.descriptors_written(DescriptorRange::new(srv_heap, 0, 4));

        let table_ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 4)];
        let static_samplers = [StaticSampler {
            shader_register: 0,
            register_space: 0,
            desc: sampler(Filter::Nearest, AddressMode::Clamp),
        }];
        let sig = gpu.create_root_signature(
            &RootSignatureDesc::new(&[
                RootParameter::Uav {
                    shader_register: 0,
                    register_space: 0,
                },
                RootParameter::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: &table_ranges,
                },
            ])
            .with_static_samplers(&static_samplers),
        )?;
        let pipe = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
            sig,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&module.words),
                "main",
            ),
        ))?;

        let list = gpu.create_command_list(CommandListKind::Compute)?;
        let all_1d = SubresourceRange::single(TextureAspect::Color);
        let all_1da = SubresourceRange::whole(TextureAspect::Color, 1, 3);
        let all_2da = SubresourceRange::whole(TextureAspect::Color, 1, 2);
        gpu.begin_command_list(list)?;
        gpu.barriers(
            list,
            &[
                Barrier::texture(tex_1d, all_1d, Common, CopyDest),
                Barrier::texture(tex_1da, all_1da, Common, CopyDest),
                Barrier::texture(tex_2da, all_2da, Common, CopyDest),
                Barrier::buffer(out_buf, Common, UnorderedAccess),
                Barrier::buffer(readback, Common, CopyDest),
            ],
        )?;
        for (buf, tex, slice, layers, ext) in [
            (up_1d, tex_1d, 0u32, 1, Extent3::new(4, 1, 1)),
            (up_1da, tex_1da, 16, 3, Extent3::new(4, 1, 1)),
            (up_2da, tex_2da, 64, 2, Extent3::new(4, 4, 1)),
        ] {
            for layer in 0..layers {
                gpu.copy_buffer_to_texture(
                    list,
                    &BufferTextureCopy {
                        buffer: buf,
                        buffer_offset: u64::from(layer) * u64::from(slice),
                        row_pitch: 16,
                        slice_pitch: 0,
                        texture: TextureSubresource {
                            texture: tex,
                            subresource: SubresourceRange {
                                aspect: TextureAspect::Color,
                                base_mip: 0,
                                mip_count: 1,
                                base_layer: layer,
                                layer_count: 1,
                            },
                            offset: Offset3::new(0, 0, 0),
                        },
                        extent: ext,
                    },
                )?;
            }
        }
        gpu.barriers(
            list,
            &[
                Barrier::texture(tex_1d, all_1d, CopyDest, ShaderResource),
                Barrier::texture(tex_1da, all_1da, CopyDest, ShaderResource),
                Barrier::texture(tex_2da, all_2da, CopyDest, ShaderResource),
            ],
        )?;
        gpu.bind_compute_pipeline(list, pipe)?;
        gpu.set_root_descriptor(
            list,
            RootDescriptor {
                parameter: 0,
                address: gpu.buffer_address(out_buf)?,
                size: OUT_BYTES,
            },
        )?;
        gpu.set_descriptor_table(
            list,
            DescriptorTable::new(1, &[DescriptorRange::new(srv_heap, 0, 4)]),
        )?;
        gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;
        gpu.barriers(
            list,
            &[Barrier::buffer(out_buf, UnorderedAccess, CopySource)],
        )?;
        gpu.copy_buffer(
            list,
            &BufferCopy::new(BufferRange::new(out_buf, 0, OUT_BYTES), readback, 0),
        )?;
        gpu.end_command_list(list)?;

        let fence = gpu.create_fence(0)?;
        gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
        gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

        let raw = read(gpu, readback, OUT_BYTES)?;
        let got: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        for (tid, &(x, l1, l2)) in samples.iter().enumerate() {
            let base = tid * OUT_STRIDE;
            let y_2da = if l1 == 0 { 0 } else { 3 };
            let wants = [
                (mk_texel(15, x, 0, 0), "1D"),
                (mk_texel(25, x, l1, 0), "1DArray"),
                (mk_texel(35, x, y_2da, l2), "2DArray"),
            ];
            for (slot_idx, (want, label)) in wants.into_iter().enumerate() {
                for ch in 0..4 {
                    let v = got[base + slot_idx * 4 + ch];
                    let r = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                    ensure!(
                        r == want[ch],
                        "{label} sample tid={tid} ({x},{l1},{l2}) ch={ch}: got {v} ({r}), expected {}",
                        want[ch]
                    );
                }
            }
        }

        gpu.wait_idle()?;
        let cube_summary = verify_cube_gather_compare(host, cube_tex, cube_view, cube_array_view)?;
        gpu.wait_idle()?;
        gpu.destroy_command_list(list);
        gpu.destroy_fence(fence);
        gpu.destroy_compute_pipeline(pipe);
        gpu.destroy_root_signature(sig);
        gpu.destroy_descriptor_heap(srv_heap);
        for buf in [readback, out_buf, coord_buf, up_2da, up_1da, up_1d] {
            gpu.destroy_buffer(buf);
        }
        for view in cube_array_view
            .into_iter()
            .chain([cube_view, view_2da, view_1da, view_1d])
        {
            gpu.destroy_texture_view(view);
        }
        for tex in [cube_tex, tex_2da, tex_1da, tex_1d] {
            gpu.destroy_texture(tex);
        }
        Ok(format!(
            "1D/1DArray/2DArray sampled + Cube/CubeArray slots: 6/6 threads exact | {cube_summary}"
        ))
    }

    fn verify_cube_gather_compare(
        host: &VkHost,
        cube_tex: gantry_host_api::TextureId,
        cube_view: gantry_host_api::TextureViewId,
        cube_array_view: Option<gantry_host_api::TextureViewId>,
    ) -> Result<String> {
        use ResourceState::{Common, CopyDest, CopySource, ShaderResource, UnorderedAccess};
        const THREADS: u32 = 6;
        const OUT_STRIDE: usize = 32; // 128 bytes/thread (5 * vec4 + padding)
        const OUT_BYTES: u64 = (THREADS as usize * OUT_STRIDE * 4) as u64;

        let gpu: &dyn HostGpu = host;
        let has_cube_array = cube_array_view.is_some();
        let mut props3 = ash::vk::FormatProperties3::default();
        let mut props2 = ash::vk::FormatProperties2::default().push_next(&mut props3);
        unsafe {
            host.context()
                .instance
                .get_physical_device_format_properties2(
                    host.context().pd,
                    ash::vk::Format::D32_SFLOAT,
                    &mut props2,
                );
        }
        let has_depth_cmp = props3
            .optimal_tiling_features
            .contains(ash::vk::FormatFeatureFlags2::SAMPLED_IMAGE_DEPTH_COMPARISON);

        let mimg =
            |op: u32, dmask: u32, dim: u32, vdata: u32, vaddr: u32, srsrc: u32, ssamp: u32| {
                [
                    0xF000_0000 | ((op & 0x7F) << 18) | (op >> 7) | (dmask << 8) | (dim << 3),
                    (vaddr & 0xFF)
                        | ((vdata & 0xFF) << 8)
                        | ((srsrc >> 2) << 16)
                        | ((ssamp >> 2) << 21),
                ]
            };
        let vop3 = |op: u32, vdst: u32, s0: u32, s1: u32, s2: u32| {
            [
                0xD400_0000 | (op << 16) | vdst,
                (256 + s0) | ((256 + s1) << 9) | ((256 + s2) << 18),
            ]
        };
        let sload_x8 = |sdata: u32, offset: u32| {
            [
                0xF40C_0000 | ((sdata & 0x7F) << 6) | (6 >> 1),
                0xFA00_0000 | offset,
            ]
        };
        let sload_x4 = |sdata: u32, base: u32, offset: u32| {
            [
                0xF408_0000 | ((sdata & 0x7F) << 6) | (base >> 1),
                0xFA00_0000 | offset,
            ]
        };

        let mut words = vec![
            0xBE86_0304, // s_mov_b32 s6, s4
            0xBE87_0380, // s_mov_b32 s7, 0
            0xBEB8_0305, // s_mov_b32 s56, s5
            0xBEB9_0380, // s_mov_b32 s57, 0
        ];
        words.extend_from_slice(&sload_x8(8, 0)); // cube_view
        words.extend_from_slice(&sload_x8(16, 32)); // cube_array_view
        words.extend_from_slice(&sload_x8(24, 64)); // gather_view
        words.extend_from_slice(&sload_x8(32, 96)); // cmp_view
        words.extend_from_slice(&sload_x4(40, 6, 128)); // dir_buf V#
        words.extend_from_slice(&sload_x4(44, 6, 160)); // uv_buf V#
        words.extend_from_slice(&sload_x4(48, 56, 0)); // nearest clamp S#
        words.extend_from_slice(&sload_x4(52, 56, 16)); // compare-less clamp S#
        words.extend_from_slice(&[
            0xE038_2000,
            0x7D0A_0400, // buffer_load_dwordx4 v[4:7], v0, s[40:43], null idxen (dx,dy,dz,slice)
            0xE038_2000,
            0x7D0B_0800, // buffer_load_dwordx4 v[8:11], v0, s[44:47], null idxen (ug,vg,uc,dref)
        ]);
        // Cube ALU: v12=sc, v13=tc, v14=id, v15=ma
        words.extend_from_slice(&vop3(0x145, 12, 4, 5, 6));
        words.extend_from_slice(&vop3(0x146, 13, 4, 5, 6));
        words.extend_from_slice(&vop3(0x144, 14, 4, 5, 6));
        words.extend_from_slice(&vop3(0x147, 15, 4, 5, 6));
        words.extend_from_slice(&[0xD5AA_010F, 256 + 15]); // v_rcp_f32_e64 v15, |v15|
        words.push(0x7E20_02FF); // v_mov_b32 v16, 1.5
        words.push(1.5f32.to_bits());
        words.extend_from_slice(&vop3(0x14B, 12, 12, 15, 16)); // s = sc * rcp(|ma|) + 1.5
        words.extend_from_slice(&vop3(0x14B, 13, 13, 15, 16)); // t = tc * rcp(|ma|) + 1.5
        words.push(0x7E1E_0280); // v_mov_b32 v15, 0.0 (lod)
        words.extend_from_slice(&mimg(0x024, 0xF, 3, 20, 12, 8, 48)); // image_sample_l Cube
        words.push(0x061C_0F0E); // v_add_f32 v14, v14, v7 (face + slice*8)
        words.extend_from_slice(&mimg(0x024, 0xF, 3, 24, 12, 16, 48)); // image_sample_l CubeArray
        words.extend_from_slice(&mimg(0x040, 0x2, 1, 28, 8, 24, 48)); // image_gather4 (G)
        words.extend_from_slice(&[
            0x7E20_030B, // v_mov_b32 v16, v11 (dref)
            0x7E22_030A, // v_mov_b32 v17, v10 (u_cmp)
            0x7E24_02FF, // v_mov_b32 v18, 0.125
            0.125f32.to_bits(),
        ]);
        if has_depth_cmp {
            words.extend_from_slice(&mimg(0x02F, 0x1, 1, 32, 16, 32, 52)); // image_sample_c_lz
        } else {
            words.push(0x7E40_0280); // v_mov_b32 v32, 0
        }
        words.extend_from_slice(&[
            0x7E42_0280, // v_mov_b32 v33, 0
            0x7E44_0280, // v_mov_b32 v34, 0
            0x7E46_0280, // v_mov_b32 v35, 0
            0x3602_0081, // v_and_b32 v1, 1, v0 (parity)
            0x7D84_0280, // v_cmp_eq_u32 vcc, 0, v1
            0x7E24_02FF, // v_mov_b32 v18, qNaN
            0x7FC0_0000,
            0x0224_1112, // v_cndmask_b32 v18, v18, v8, vcc
            0x7E26_02FF, // v_mov_b32 v19, -5.0
            0xC0A0_0000,
            0x0226_1313, // v_cndmask_b32 v19, v19, v9, vcc
        ]);
        for k in 0..4u32 {
            words.extend_from_slice(&[0x7E00_02FF | ((36 + k) << 17), 0xDEAD_0024 + k]);
        }
        words.extend_from_slice(&[
            0xBEBA_047E, // s_mov_b64 s[58:59], exec
            0x7DA4_0280, // v_cmpx_eq_u32 0, v1 (even lanes active)
        ]);
        words.extend_from_slice(&mimg(0x047, 0x2, 1, 36, 18, 24, 48)); // masked image_gather4_lz (G)
        words.extend_from_slice(&[
            0xBEFE_043A, // s_mov_b64 exec, s[58:59]
            0x3402_0087, // v_lshlrev_b32 v1, 7, v0
        ]);
        for (slot, vdata) in [20u32, 24, 28, 32, 36].into_iter().enumerate() {
            words.push(0xE078_1000 | (slot as u32 * 16));
            words.push(0x7D00_0001 | (vdata << 8));
        }
        words.push(0xBF81_0000); // s_endpgm

        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let program = gfx10_spv::ir::build(&code, false, 64)?;
        let thread = program
            .inputs
            .iter()
            .find(|(reg, _)| *reg == Reg::V(0))
            .map(|(_, value)| *value)
            .ok_or_else(|| anyhow!("cube_gather shader does not read v0"))?;
        let io = Io {
            inputs: vec![(thread, Input::ThreadIdInGroup(0))],
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let root_block = RootBlock::layout(&[RootShape::Descriptor, RootShape::Table(1)], true)?;
        let bindings = [
            (0, SgprBinding::Descriptor { field: 0, dword: 0 }),
            (1, SgprBinding::Descriptor { field: 0, dword: 1 }),
            (2, SgprBinding::Descriptor { field: 0, dword: 2 }),
            (3, SgprBinding::Descriptor { field: 0, dword: 3 }),
            (4, SgprBinding::TablePtr32 { field: 1, range: 0 }),
            (5, SgprBinding::SamplerTablePtr32),
        ];
        let module = emit_compute_root(&program, &io, &root_block, &bindings, [THREADS, 1, 1], 0)?;

        // Upload 12 layers (2 cubes) to `cube_tex` (4x4 per layer).
        let cube_texel = |slice: u32, face: u32, x: u32, y: u32| -> [u8; 4] {
            [
                (slice * 100 + face * 16 + 1) as u8,
                (x * 64 + 10) as u8,
                (y * 64 + 20) as u8,
                255,
            ]
        };
        let cube_bytes: Vec<u8> = (0..12u32)
            .flat_map(|layer| {
                let slice = layer / 6;
                let face = layer % 6;
                (0..4u32)
                    .flat_map(move |y| (0..4u32).flat_map(move |x| cube_texel(slice, face, x, y)))
            })
            .collect();
        let up_cube = buffer(
            gpu,
            cube_bytes.len() as u64,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
            MemoryClass::Upload,
        )?;
        fill(gpu, up_cube, &cube_bytes)?;

        // 2D 4x4 gather texture with unique green per texel: (x + y*4 + 1)*16 - 1.
        let tex_gather = gpu.create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))?;
        let view_gather = gpu.create_texture_view(&TextureViewDesc::level_zero(
            tex_gather,
            Format::R8G8B8A8Unorm,
        ))?;
        let gather_g = |x: u32, y: u32| -> u8 { ((x + y * 4 + 1) * 16 - 1) as u8 };
        let gather_bytes: Vec<u8> = (0..4u32)
            .flat_map(|y| (0..4u32).flat_map(move |x| [0, gather_g(x, y), 0, 255]))
            .collect();
        let up_gather = buffer(
            gpu,
            gather_bytes.len() as u64,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
            MemoryClass::Upload,
        )?;
        fill(gpu, up_gather, &gather_bytes)?;

        // 2D 4x4 D32Float depth-comparison texture: x<2 -> 0.25, x>=2 -> 0.75.
        let tex_cmp = gpu.create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::D32Float,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))?;
        let view_cmp =
            gpu.create_texture_view(&TextureViewDesc::level_zero(tex_cmp, Format::D32Float))?;
        let cmp_bytes: Vec<u8> = (0..4u32)
            .flat_map(|_| {
                (0..4u32).flat_map(|x| {
                    let v = if x < 2 { 0.25f32 } else { 0.75f32 };
                    v.to_le_bytes()
                })
            })
            .collect();
        let up_cmp = buffer(
            gpu,
            cmp_bytes.len() as u64,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
            MemoryClass::Upload,
        )?;
        fill(gpu, up_cmp, &cmp_bytes)?;

        // Direction vectors mapping to (sc=+0.25, tc=-0.75) -> texel (x=2, y=0) on all 6 faces,
        // with slice 1 stride-8 face_id offset (+8.0 per RDNA2 ISA cube-array packing).
        let dirs: [[f32; 4]; THREADS as usize] = [
            [1.0, 0.75, -0.25, 8.0],  // +X, slice 1
            [-1.0, 0.75, 0.25, 8.0],  // -X, slice 1
            [0.25, 1.0, -0.75, 8.0],  // +Y, slice 1
            [0.25, -1.0, 0.75, 8.0],  // -Y, slice 1
            [0.25, 0.75, 1.0, 8.0],   // +Z, slice 1
            [-0.25, 0.75, -1.0, 8.0], // -Z, slice 1
        ];
        let dir_bytes: Vec<u8> = dirs
            .iter()
            .flatten()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let dir_buf = buffer(
            gpu,
            dir_bytes.len() as u64,
            BufferUsage {
                shader_read: true,
                ..BufferUsage::NONE
            },
            MemoryClass::Upload,
        )?;
        fill(gpu, dir_buf, &dir_bytes)?;

        // (u_gather, v_gather, u_cmp, dref)
        let uvs: [[f32; 4]; THREADS as usize] = [
            [0.5, 0.5, 0.125, 0.5], // cmp: 0.5 < 0.25 -> 0.0
            [0.5, 0.5, 0.875, 0.5], // cmp: 0.5 < 0.75 -> 1.0
            [0.5, 0.5, 0.125, 0.1], // cmp: 0.1 < 0.25 -> 1.0
            [0.5, 0.5, 0.875, 0.9], // cmp: 0.9 < 0.75 -> 0.0
            [0.5, 0.5, 0.125, 0.5],
            [0.5, 0.5, 0.875, 0.5],
        ];
        let uv_bytes: Vec<u8> = uvs.iter().flatten().flat_map(|f| f.to_le_bytes()).collect();
        let uv_buf = buffer(
            gpu,
            uv_bytes.len() as u64,
            BufferUsage {
                shader_read: true,
                ..BufferUsage::NONE
            },
            MemoryClass::Upload,
        )?;
        fill(gpu, uv_buf, &uv_bytes)?;

        let out_buf = buffer(
            gpu,
            OUT_BYTES,
            BufferUsage {
                unordered_access: true,
                copy_source: true,
                ..BufferUsage::NONE
            },
            MemoryClass::Device,
        )?;
        let readback = buffer(gpu, OUT_BYTES, BufferUsage::STAGING, MemoryClass::Readback)?;

        let srv_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            6,
        ))?;
        let slot1_view = cube_array_view.unwrap_or(cube_view);
        gpu.write_descriptors(
            srv_heap,
            0,
            &[
                Descriptor::Texture(cube_view),
                Descriptor::Texture(slot1_view),
                Descriptor::Texture(view_gather),
                Descriptor::Texture(view_cmp),
                Descriptor::Buffer(BufferView::structured(
                    gpu.buffer_address(dir_buf)?,
                    dir_bytes.len() as u64,
                    16,
                )),
                Descriptor::Buffer(BufferView::structured(
                    gpu.buffer_address(uv_buf)?,
                    uv_bytes.len() as u64,
                    16,
                )),
            ],
        )?;
        gpu.descriptors_written(DescriptorRange::new(srv_heap, 0, 6));

        let table_ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 6)];
        let cmp_sampler = SamplerDesc {
            filter: Filter::Nearest,
            mip_filter: Filter::Nearest,
            address_u: AddressMode::Clamp,
            address_v: AddressMode::Clamp,
            address_w: AddressMode::Clamp,
            compare: Some(CompareOp::Less),
            ..SamplerDesc::default()
        };
        let static_samplers = [
            StaticSampler {
                shader_register: 0,
                register_space: 0,
                desc: sampler(Filter::Nearest, AddressMode::Clamp),
            },
            StaticSampler {
                shader_register: 1,
                register_space: 0,
                desc: cmp_sampler,
            },
        ];
        let sig = gpu.create_root_signature(
            &RootSignatureDesc::new(&[
                RootParameter::Uav {
                    shader_register: 0,
                    register_space: 0,
                },
                RootParameter::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: &table_ranges,
                },
            ])
            .with_static_samplers(&static_samplers),
        )?;
        let pipe = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
            sig,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&module.words),
                "main",
            ),
        ))?;

        let list = gpu.create_command_list(CommandListKind::Compute)?;
        let all_cube = SubresourceRange::whole(TextureAspect::Color, 1, 12);
        let single_color = SubresourceRange::single(TextureAspect::Color);
        let single_depth = SubresourceRange::single(TextureAspect::Depth);
        gpu.begin_command_list(list)?;
        gpu.barriers(
            list,
            &[
                Barrier::texture(cube_tex, all_cube, Common, CopyDest),
                Barrier::texture(tex_gather, single_color, Common, CopyDest),
                Barrier::texture(tex_cmp, single_depth, Common, CopyDest),
                Barrier::buffer(out_buf, Common, UnorderedAccess),
                Barrier::buffer(readback, Common, CopyDest),
            ],
        )?;
        for layer in 0..12u32 {
            gpu.copy_buffer_to_texture(
                list,
                &BufferTextureCopy {
                    buffer: up_cube,
                    buffer_offset: u64::from(layer) * 64,
                    row_pitch: 16,
                    slice_pitch: 0,
                    texture: TextureSubresource {
                        texture: cube_tex,
                        subresource: SubresourceRange {
                            aspect: TextureAspect::Color,
                            base_mip: 0,
                            mip_count: 1,
                            base_layer: layer,
                            layer_count: 1,
                        },
                        offset: Offset3::new(0, 0, 0),
                    },
                    extent: Extent3::texture_2d(4, 4),
                },
            )?;
        }
        gpu.copy_buffer_to_texture(
            list,
            &BufferTextureCopy {
                buffer: up_gather,
                buffer_offset: 0,
                row_pitch: 16,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: tex_gather,
                    subresource: single_color,
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(4, 4),
            },
        )?;
        gpu.copy_buffer_to_texture(
            list,
            &BufferTextureCopy {
                buffer: up_cmp,
                buffer_offset: 0,
                row_pitch: 16,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: tex_cmp,
                    subresource: single_depth,
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(4, 4),
            },
        )?;
        gpu.barriers(
            list,
            &[
                Barrier::texture(cube_tex, all_cube, CopyDest, ShaderResource),
                Barrier::texture(tex_gather, single_color, CopyDest, ShaderResource),
                Barrier::texture(tex_cmp, single_depth, CopyDest, ShaderResource),
            ],
        )?;
        gpu.bind_compute_pipeline(list, pipe)?;
        gpu.set_root_descriptor(
            list,
            RootDescriptor {
                parameter: 0,
                address: gpu.buffer_address(out_buf)?,
                size: OUT_BYTES,
            },
        )?;
        gpu.set_descriptor_table(
            list,
            DescriptorTable::new(1, &[DescriptorRange::new(srv_heap, 0, 6)]),
        )?;
        gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;
        gpu.barriers(
            list,
            &[Barrier::buffer(out_buf, UnorderedAccess, CopySource)],
        )?;
        gpu.copy_buffer(
            list,
            &BufferCopy::new(BufferRange::new(out_buf, 0, OUT_BYTES), readback, 0),
        )?;
        gpu.end_command_list(list)?;

        let fence = gpu.create_fence(0)?;
        gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
        gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

        let raw = read(gpu, readback, OUT_BYTES)?;
        let got: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        // Vulkan OpImageGather at (0.5, 0.5) returns (-,+), (+,+), (+,-), (-,-): (1,2),(2,2),(2,1),(1,1).
        let want_gather = [
            gather_g(1, 2),
            gather_g(2, 2),
            gather_g(2, 1),
            gather_g(1, 1),
        ];
        let want_cmp = [0.0f32, 1.0, 1.0, 0.0, 0.0, 1.0];
        for face in 0..THREADS as usize {
            let base = face * OUT_STRIDE;
            let want_cube = cube_texel(0, face as u32, 2, 0);
            for ch in 0..4 {
                let r = (got[base + ch].clamp(0.0, 1.0) * 255.0).round() as u8;
                ensure!(
                    r == want_cube[ch],
                    "Cube face={face} ch={ch}: got {r}, expected {}",
                    want_cube[ch]
                );
            }
            if has_cube_array {
                let want_arr = cube_texel(1, face as u32, 2, 0);
                for ch in 0..4 {
                    let r = (got[base + 4 + ch].clamp(0.0, 1.0) * 255.0).round() as u8;
                    ensure!(
                        r == want_arr[ch],
                        "CubeArray slice=1 face={face} ch={ch}: got {r}, expected {}",
                        want_arr[ch]
                    );
                }
            }
            for ch in 0..4 {
                let r = (got[base + 8 + ch].clamp(0.0, 1.0) * 255.0).round() as u8;
                ensure!(
                    r == want_gather[ch],
                    "gather4 face={face} corner={ch}: got {r}, expected {}",
                    want_gather[ch]
                );
            }
            if has_depth_cmp {
                let got_cmp = got[base + 12];
                ensure!(
                    (got_cmp - want_cmp[face]).abs() < 1e-4,
                    "sample_c_lz tid={face}: got {got_cmp}, expected {}",
                    want_cmp[face]
                );
            }
            for ch in 0..4 {
                let got_word = got[base + 16 + ch];
                if face % 2 == 0 {
                    let r = (got_word.clamp(0.0, 1.0) * 255.0).round() as u8;
                    ensure!(
                        r == want_gather[ch],
                        "masked gather4_lz face={face} corner={ch}: got {r}, expected {}",
                        want_gather[ch]
                    );
                } else {
                    let want = 0xDEAD_0024 + ch as u32;
                    ensure!(
                        got_word.to_bits() == want,
                        "masked gather4_lz inactive face={face} ch={ch}: got 0x{:08X}, expected 0x{want:08X}",
                        got_word.to_bits()
                    );
                }
            }
        }

        gpu.wait_idle()?;
        gpu.destroy_command_list(list);
        gpu.destroy_fence(fence);
        gpu.destroy_compute_pipeline(pipe);
        gpu.destroy_root_signature(sig);
        gpu.destroy_descriptor_heap(srv_heap);
        for buf in [
            readback, out_buf, uv_buf, dir_buf, up_cmp, up_gather, up_cube,
        ] {
            gpu.destroy_buffer(buf);
        }
        for view in [view_cmp, view_gather] {
            gpu.destroy_texture_view(view);
        }
        for tex in [tex_cmp, tex_gather] {
            gpu.destroy_texture(tex);
        }

        Ok(format!(
            "Cube ALU+sample_l (6/6 faces{}), gather4 (G 4/4 corners), masked gather4_lz (3 active + 3 inactive preserved){}",
            if has_cube_array {
                " + CubeArray slice 1"
            } else {
                ""
            },
            if has_depth_cmp {
                ", sample_c_lz (6/6 cmp)"
            } else {
                ""
            }
        ))
    }

    fn img_mods_sample_program(include_depth_cmp: bool) -> Vec<u32> {
        let mut w = vec![
            0xBE86_0304, // s_mov_b32 s6, s4
            0xBE87_0380, // s_mov_b32 s7, 0
            0xBEB8_0305, // s_mov_b32 s56, s5
            0xBEB9_0380, // s_mov_b32 s57, 0
        ];
        let sload_x8 = |w: &mut Vec<u32>, sdata: u32, offset: u32| {
            w.extend([
                0xF40C_0000 | ((sdata & 0x7F) << 6) | (6 >> 1),
                0xFA00_0000 | offset,
            ]);
        };
        let sload_x4 = |w: &mut Vec<u32>, sdata: u32, base: u32, offset: u32| {
            w.extend([
                0xF408_0000 | ((sdata & 0x7F) << 6) | (base >> 1),
                0xFA00_0000 | offset,
            ]);
        };
        let mov_lit = |w: &mut Vec<u32>, v: u32, lit: u32| {
            w.extend([0x7E00_02FF | (v << 17), lit]);
        };
        let pack16 = |lo: u16, hi: u16| u32::from(lo) | (u32::from(hi) << 16);
        let mimg = |w: &mut Vec<u32>,
                    op: u32,
                    dmask: u32,
                    dim: u32,
                    unorm: bool,
                    vdata: u32,
                    vaddr: u32,
                    srsrc: u32,
                    ssamp: u32,
                    a16: bool,
                    d16: bool| {
            w.extend([
                0xF000_0000
                    | ((op & 0x7F) << 18)
                    | (op >> 7)
                    | (dmask << 8)
                    | (dim << 3)
                    | if unorm { 1 << 12 } else { 0 },
                (vaddr & 0xFF)
                    | ((vdata & 0xFF) << 8)
                    | ((srsrc >> 2) << 16)
                    | ((ssamp >> 2) << 21)
                    | if a16 { 1 << 30 } else { 0 }
                    | if d16 { 1 << 31 } else { 0 },
            ]);
        };

        sload_x8(&mut w, 8, 0); // 2D 6x4
        sload_x8(&mut w, 16, 32); // 2DArray 5x3x3
        sload_x8(&mut w, 24, 64); // 3D 2x2x2
        sload_x8(&mut w, 32, 96); // Cube 2x2
        sload_x8(&mut w, 40, 128); // D32Float 2x2
        sload_x4(&mut w, 48, 56, 0); // nearest clamp S#
        sload_x4(&mut w, 52, 56, 16); // compare-less clamp S#

        // 1. d16 + a16 image_sample_lz 2D (0.25, 0.625) -> (1, 2) => v[20:21]
        mov_lit(&mut w, 0, pack16(0x3400, 0x3900));
        mimg(&mut w, 0x027, 0xF, 1, false, 20, 0, 8, 48, true, true);
        // 2. d16 + a16 image_sample_lz 2DArray (0.25, 0.5, slice=2.0) -> (1, 1, 2) => v[22:23]
        mov_lit(&mut w, 1, pack16(0x3400, 0x3800));
        mov_lit(&mut w, 2, pack16(0x4000, 0x0000));
        mimg(&mut w, 0x027, 0xF, 5, false, 22, 1, 16, 48, true, true);
        // 3. d16 + a16 image_sample_lz 3D (0.25, 0.75, 0.75) -> (0, 1, 1) => v[24:25]
        mov_lit(&mut w, 3, pack16(0x3400, 0x3A00));
        mov_lit(&mut w, 4, pack16(0x3A00, 0x0000));
        mimg(&mut w, 0x027, 0xF, 2, false, 24, 3, 24, 48, true, true);
        // 4. d16 + a16 image_sample_lz Cube (1.5, 1.5, face=2.0) => v[26:27]
        mov_lit(&mut w, 5, pack16(0x3E00, 0x3E00));
        mov_lit(&mut w, 6, pack16(0x4000, 0x0000));
        mimg(&mut w, 0x027, 0xF, 3, false, 26, 5, 32, 48, true, true);

        // 5. unorm=1 image_sample_lz 2D (4.5, 2.5) on 6x4 => v[28:29] (d16=1)
        mov_lit(&mut w, 7, 4.5f32.to_bits());
        mov_lit(&mut w, 8, 2.5f32.to_bits());
        mimg(&mut w, 0x027, 0xF, 1, true, 28, 7, 8, 48, false, true);
        // 6. unorm=1 image_sample_lz 2DArray (3.5, 1.5, slice=2.0) on 5x3x3 => v[30:31] (d16=1)
        mov_lit(&mut w, 9, 3.5f32.to_bits());
        mov_lit(&mut w, 10, 1.5f32.to_bits());
        mov_lit(&mut w, 11, 2.0f32.to_bits());
        mimg(&mut w, 0x027, 0xF, 5, true, 30, 9, 16, 48, false, true);
        // 7. unorm=1 image_sample_d 2D (ddx=(0.5,0.5), ddy=(0.5,0.5), (1.5, 2.5)) => v[32:33] (d16=1)
        mov_lit(&mut w, 12, 0.5f32.to_bits());
        mov_lit(&mut w, 13, 0.5f32.to_bits());
        mov_lit(&mut w, 14, 0.5f32.to_bits());
        mov_lit(&mut w, 15, 0.5f32.to_bits());
        mov_lit(&mut w, 16, 1.5f32.to_bits());
        mov_lit(&mut w, 17, 2.5f32.to_bits());
        mimg(&mut w, 0x022, 0xF, 1, true, 32, 12, 8, 48, false, true);

        // 8. gather4_l (lod=-0.0) vs gather4_lz on 2D (0.25, 0.75) => v[34:37] vs v[38:41]
        mov_lit(&mut w, 7, 0.25f32.to_bits());
        mov_lit(&mut w, 8, 0.75f32.to_bits());
        mov_lit(&mut w, 9, 0x8000_0000);
        mimg(&mut w, 0x044, 0x1, 1, false, 34, 7, 8, 48, false, false);
        mimg(&mut w, 0x047, 0x1, 1, false, 38, 7, 8, 48, false, false);

        // 9. gather4_c_l (lod=+0.0, a16=1, dref=0.5) vs gather4_c_lz on D32Float => v[42:45] vs v[46:49]
        if include_depth_cmp {
            mov_lit(&mut w, 10, 0.5f32.to_bits());
            mov_lit(&mut w, 11, pack16(0x3400, 0x3A00));
            mov_lit(&mut w, 12, pack16(0x0000, 0x0000));
            mimg(&mut w, 0x04C, 0x1, 1, false, 42, 10, 40, 52, true, false);
            mimg(&mut w, 0x04F, 0x1, 1, false, 46, 10, 40, 52, true, false);
        }

        // Store 14 dwords (v[20..34]) + 16 dwords (v[34..50])
        mov_lit(&mut w, 18, 0);
        for (idx, vreg) in (20..34u32).enumerate() {
            w.extend([
                0xE070_1000 | (idx as u32 * 4), // buffer_store_dword
                0x7D00_0012 | (vreg << 8),
            ]);
        }
        let gather_count = if include_depth_cmp { 16 } else { 8 };
        for idx in 0..gather_count {
            let vreg = 34 + idx;
            w.extend([0xE070_1000 | ((14 + idx) * 4), 0x7D00_0012 | (vreg << 8)]);
        }
        w.push(0xBF81_0000);
        w
    }

    fn verify_img_mods_sample(host: &VkHost) -> Result<String> {
        use ResourceState::{Common, CopyDest, CopySource, ShaderResource, UnorderedAccess};
        let gpu: &dyn HostGpu = host;

        let mut props3 = ash::vk::FormatProperties3::default();
        let mut props2 = ash::vk::FormatProperties2::default().push_next(&mut props3);
        unsafe {
            host.context()
                .instance
                .get_physical_device_format_properties2(
                    host.context().pd,
                    ash::vk::Format::D32_SFLOAT,
                    &mut props2,
                );
        }
        let has_depth_cmp = props3
            .optimal_tiling_features
            .contains(ash::vk::FormatFeatureFlags2::SAMPLED_IMAGE_DEPTH_COMPARISON);

        let words = img_mods_sample_program(has_depth_cmp);
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let program = gfx10_spv::ir::build(&code, false, 32)?;
        let root_block = RootBlock::layout(&[RootShape::Descriptor, RootShape::Table(1)], true)?;
        let bindings = [
            (0, SgprBinding::Descriptor { field: 0, dword: 0 }),
            (1, SgprBinding::Descriptor { field: 0, dword: 1 }),
            (2, SgprBinding::Descriptor { field: 0, dword: 2 }),
            (3, SgprBinding::Descriptor { field: 0, dword: 3 }),
            (4, SgprBinding::TablePtr32 { field: 1, range: 0 }),
            (5, SgprBinding::SamplerTablePtr32),
        ];
        let module = emit_compute_root(
            &program,
            &Io::default(),
            &root_block,
            &bindings,
            [1, 1, 1],
            0,
        )?;

        let f16_bits = |v: f32| -> u16 {
            let bits = v.to_bits();
            if bits == 0 {
                return 0;
            }
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = (((bits >> 23) & 0xFF) as i32 - 127 + 15) as u16;
            let mant = ((bits & 0x7F_FFFF) >> 13) as u16;
            sign | (exp << 10) | mant
        };
        let pack16 = |lo: u16, hi: u16| u32::from(lo) | (u32::from(hi) << 16);

        let usage = TextureUsage {
            sampled: true,
            copy_dest: true,
            ..TextureUsage::NONE
        };
        let tex_2d = gpu.create_texture(&TextureDesc::texture_2d(
            6,
            4,
            Format::R16G16B16A16Float,
            usage,
        ))?;
        let tex_2da = gpu.create_texture(
            &TextureDesc::texture_2d(5, 3, Format::R16G16B16A16Float, usage).with_layers(3),
        )?;
        let tex_3d = gpu.create_texture(&TextureDesc::texture_3d(
            2,
            2,
            2,
            Format::R16G16B16A16Float,
            usage,
        ))?;
        let tex_cube = gpu.create_texture(
            &TextureDesc::texture_2d(2, 2, Format::R16G16B16A16Float, usage).with_layers(6),
        )?;
        let tex_depth =
            gpu.create_texture(&TextureDesc::texture_2d(2, 2, Format::D32Float, usage))?;

        let view_2d = gpu.create_texture_view(&TextureViewDesc::level_zero(
            tex_2d,
            Format::R16G16B16A16Float,
        ))?;
        let view_2da = gpu.create_texture_view(&TextureViewDesc {
            texture: tex_2da,
            dimension: TextureViewDimension::D2Array,
            format: Format::R16G16B16A16Float,
            aspect: TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 3,
        })?;
        let view_3d = gpu.create_texture_view(&TextureViewDesc {
            texture: tex_3d,
            dimension: TextureViewDimension::D3,
            format: Format::R16G16B16A16Float,
            aspect: TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        })?;
        let view_cube = gpu.create_texture_view(&TextureViewDesc {
            texture: tex_cube,
            dimension: TextureViewDimension::Cube,
            format: Format::R16G16B16A16Float,
            aspect: TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 6,
        })?;
        let view_depth = gpu.create_texture_view(&TextureViewDesc {
            texture: tex_depth,
            dimension: TextureViewDimension::D2,
            format: Format::D32Float,
            aspect: TextureAspect::Depth,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        })?;

        let mut d2d = Vec::new();
        for y in 0..4u32 {
            for x in 0..6u32 {
                d2d.extend_from_slice(&[
                    f16_bits((x + 1) as f32),
                    f16_bits((y + 1) as f32),
                    f16_bits(0.5),
                    f16_bits(1.0),
                ]);
            }
        }
        let mut d2da = Vec::new();
        for s in 0..3u32 {
            for y in 0..3u32 {
                for x in 0..5u32 {
                    d2da.extend_from_slice(&[
                        f16_bits((s * 10 + x + 1) as f32),
                        f16_bits((y + 1) as f32),
                        f16_bits(0.25),
                        f16_bits(1.0),
                    ]);
                }
            }
        }
        let mut d3d = Vec::new();
        for z in 0..2u32 {
            for y in 0..2u32 {
                for x in 0..2u32 {
                    d3d.extend_from_slice(&[
                        f16_bits((z * 4 + y * 2 + x + 1) as f32),
                        f16_bits(2.0),
                        f16_bits(0.5),
                        f16_bits(1.0),
                    ]);
                }
            }
        }
        let mut dcube = Vec::new();
        for f in 0..6u32 {
            for _ in 0..4u32 {
                dcube.extend_from_slice(&[
                    f16_bits((f + 10) as f32),
                    f16_bits(0.5),
                    f16_bits(0.25),
                    f16_bits(1.0),
                ]);
            }
        }
        let ddepth: [f32; 4] = [0.25, 0.75, 0.8, 0.1];

        let upload_u16 = |data: &[u16]| -> Result<BufferId> {
            let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b = buffer(
                gpu,
                bytes.len() as u64,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::NONE
                },
                MemoryClass::Upload,
            )?;
            fill(gpu, b, &bytes)?;
            Ok(b)
        };
        let up_2d = upload_u16(&d2d)?;
        let up_2da = upload_u16(&d2da)?;
        let up_3d = upload_u16(&d3d)?;
        let up_cube = upload_u16(&dcube)?;
        let depth_bytes: Vec<u8> = ddepth.iter().flat_map(|v| v.to_le_bytes()).collect();
        let up_depth = buffer(
            gpu,
            depth_bytes.len() as u64,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
            MemoryClass::Upload,
        )?;
        fill(gpu, up_depth, &depth_bytes)?;

        let out_dwords = if has_depth_cmp { 30usize } else { 22usize };
        let out_bytes = (out_dwords * 4) as u64;
        let out_buf = buffer(
            gpu,
            out_bytes,
            BufferUsage {
                unordered_access: true,
                copy_source: true,
                ..BufferUsage::NONE
            },
            MemoryClass::Device,
        )?;
        let readback = buffer(gpu, out_bytes, BufferUsage::STAGING, MemoryClass::Readback)?;

        let srv_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            5,
        ))?;
        gpu.write_descriptors(
            srv_heap,
            0,
            &[
                Descriptor::Texture(view_2d),
                Descriptor::Texture(view_2da),
                Descriptor::Texture(view_3d),
                Descriptor::Texture(view_cube),
                Descriptor::Texture(view_depth),
            ],
        )?;
        gpu.descriptors_written(DescriptorRange::new(srv_heap, 0, 5));

        let cmp_sampler = SamplerDesc {
            filter: Filter::Nearest,
            mip_filter: Filter::Nearest,
            address_u: AddressMode::Clamp,
            address_v: AddressMode::Clamp,
            address_w: AddressMode::Clamp,
            compare: Some(CompareOp::Less),
            ..SamplerDesc::default()
        };
        let static_samplers = [
            StaticSampler {
                shader_register: 0,
                register_space: 0,
                desc: sampler(Filter::Nearest, AddressMode::Clamp),
            },
            StaticSampler {
                shader_register: 1,
                register_space: 0,
                desc: cmp_sampler,
            },
        ];
        let sig = gpu.create_root_signature(
            &RootSignatureDesc::new(&[
                RootParameter::Uav {
                    shader_register: 0,
                    register_space: 0,
                },
                RootParameter::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: &[TableRange::new(DescriptorKind::ShaderResourceView, 5)],
                },
            ])
            .with_static_samplers(&static_samplers),
        )?;
        let pipe = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
            sig,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&module.words),
                "main",
            ),
        ))?;

        let c_single = SubresourceRange::single(TextureAspect::Color);
        let c_2da = SubresourceRange::whole(TextureAspect::Color, 1, 3);
        let c_cube = SubresourceRange::whole(TextureAspect::Color, 1, 6);
        let d_single = SubresourceRange::single(TextureAspect::Depth);
        let list = gpu.create_command_list(CommandListKind::Compute)?;
        gpu.begin_command_list(list)?;
        gpu.barriers(
            list,
            &[
                Barrier::texture(tex_2d, c_single, Common, CopyDest),
                Barrier::texture(tex_2da, c_2da, Common, CopyDest),
                Barrier::texture(tex_3d, c_single, Common, CopyDest),
                Barrier::texture(tex_cube, c_cube, Common, CopyDest),
                Barrier::texture(tex_depth, d_single, Common, CopyDest),
                Barrier::buffer(out_buf, Common, UnorderedAccess),
                Barrier::buffer(readback, Common, CopyDest),
            ],
        )?;
        gpu.copy_buffer_to_texture(
            list,
            &BufferTextureCopy {
                buffer: up_2d,
                buffer_offset: 0,
                row_pitch: 6 * 8,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: tex_2d,
                    subresource: c_single,
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(6, 4),
            },
        )?;
        for s in 0..3u32 {
            gpu.copy_buffer_to_texture(
                list,
                &BufferTextureCopy {
                    buffer: up_2da,
                    buffer_offset: u64::from(s) * (5 * 3 * 8),
                    row_pitch: 5 * 8,
                    slice_pitch: 0,
                    texture: TextureSubresource {
                        texture: tex_2da,
                        subresource: SubresourceRange {
                            aspect: TextureAspect::Color,
                            base_mip: 0,
                            mip_count: 1,
                            base_layer: s,
                            layer_count: 1,
                        },
                        offset: Offset3::new(0, 0, 0),
                    },
                    extent: Extent3::texture_2d(5, 3),
                },
            )?;
        }
        gpu.copy_buffer_to_texture(
            list,
            &BufferTextureCopy {
                buffer: up_3d,
                buffer_offset: 0,
                row_pitch: 2 * 8,
                slice_pitch: 2 * 2 * 8,
                texture: TextureSubresource {
                    texture: tex_3d,
                    subresource: c_single,
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::new(2, 2, 2),
            },
        )?;
        for f in 0..6u32 {
            gpu.copy_buffer_to_texture(
                list,
                &BufferTextureCopy {
                    buffer: up_cube,
                    buffer_offset: u64::from(f) * (2 * 2 * 8),
                    row_pitch: 2 * 8,
                    slice_pitch: 0,
                    texture: TextureSubresource {
                        texture: tex_cube,
                        subresource: SubresourceRange {
                            aspect: TextureAspect::Color,
                            base_mip: 0,
                            mip_count: 1,
                            base_layer: f,
                            layer_count: 1,
                        },
                        offset: Offset3::new(0, 0, 0),
                    },
                    extent: Extent3::texture_2d(2, 2),
                },
            )?;
        }
        gpu.copy_buffer_to_texture(
            list,
            &BufferTextureCopy {
                buffer: up_depth,
                buffer_offset: 0,
                row_pitch: 2 * 4,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: tex_depth,
                    subresource: d_single,
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(2, 2),
            },
        )?;
        gpu.barriers(
            list,
            &[
                Barrier::texture(tex_2d, c_single, CopyDest, ShaderResource),
                Barrier::texture(tex_2da, c_2da, CopyDest, ShaderResource),
                Barrier::texture(tex_3d, c_single, CopyDest, ShaderResource),
                Barrier::texture(tex_cube, c_cube, CopyDest, ShaderResource),
                Barrier::texture(tex_depth, d_single, CopyDest, ShaderResource),
            ],
        )?;
        gpu.bind_compute_pipeline(list, pipe)?;
        gpu.set_root_descriptor(
            list,
            RootDescriptor {
                parameter: 0,
                address: gpu.buffer_address(out_buf)?,
                size: out_bytes,
            },
        )?;
        gpu.set_descriptor_table(
            list,
            DescriptorTable::new(1, &[DescriptorRange::new(srv_heap, 0, 5)]),
        )?;
        gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;
        gpu.barriers(
            list,
            &[Barrier::buffer(out_buf, UnorderedAccess, CopySource)],
        )?;
        gpu.copy_buffer(
            list,
            &BufferCopy::new(BufferRange::new(out_buf, 0, out_bytes), readback, 0),
        )?;
        gpu.end_command_list(list)?;

        let fence = gpu.create_fence(0)?;
        gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
        gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

        let raw = read(gpu, readback, out_bytes)?;
        let out: Vec<u32> = raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        // 1. 2D (1, 2) -> [2.0, 3.0, 0.5, 1.0]
        ensure!(
            out[0] == pack16(f16_bits(2.0), f16_bits(3.0))
                && out[1] == pack16(f16_bits(0.5), f16_bits(1.0)),
            "d16+a16 2D sample_lz mismatch: [{:#X}, {:#X}]",
            out[0],
            out[1]
        );
        // 2. 2DArray (1, 1, slice=2) -> [22.0, 2.0, 0.25, 1.0]
        ensure!(
            out[2] == pack16(f16_bits(22.0), f16_bits(2.0))
                && out[3] == pack16(f16_bits(0.25), f16_bits(1.0)),
            "d16+a16 2DArray sample_lz mismatch: [{:#X}, {:#X}]",
            out[2],
            out[3]
        );
        // 3. 3D (0, 1, 1) -> [7.0, 2.0, 0.5, 1.0]
        ensure!(
            out[4] == pack16(f16_bits(7.0), f16_bits(2.0))
                && out[5] == pack16(f16_bits(0.5), f16_bits(1.0)),
            "d16+a16 3D sample_lz mismatch: [{:#X}, {:#X}]",
            out[4],
            out[5]
        );
        // 4. Cube face 2 -> [12.0, 0.5, 0.25, 1.0]
        ensure!(
            out[6] == pack16(f16_bits(12.0), f16_bits(0.5))
                && out[7] == pack16(f16_bits(0.25), f16_bits(1.0)),
            "d16+a16 Cube sample_lz mismatch: [{:#X}, {:#X}]",
            out[6],
            out[7]
        );
        // 5. unorm 2D (4.5, 2.5) on 6x4 -> (4, 2) = [5.0, 3.0, 0.5, 1.0]
        ensure!(
            out[8] == pack16(f16_bits(5.0), f16_bits(3.0))
                && out[9] == pack16(f16_bits(0.5), f16_bits(1.0)),
            "unorm 2D sample_lz mismatch: [{:#X}, {:#X}]",
            out[8],
            out[9]
        );
        // 6. unorm 2DArray (3.5, 1.5, slice=2.0) on 5x3x3 -> (3, 1, 2) = [24.0, 2.0, 0.25, 1.0]
        ensure!(
            out[10] == pack16(f16_bits(24.0), f16_bits(2.0))
                && out[11] == pack16(f16_bits(0.25), f16_bits(1.0)),
            "unorm 2DArray sample_lz mismatch: [{:#X}, {:#X}]",
            out[10],
            out[11]
        );
        // 7. unorm 2D sample_d (1.5, 2.5) -> (1, 2) = [2.0, 3.0, 0.5, 1.0]
        ensure!(
            out[12] == pack16(f16_bits(2.0), f16_bits(3.0))
                && out[13] == pack16(f16_bits(0.5), f16_bits(1.0)),
            "unorm 2D sample_d mismatch: [{:#X}, {:#X}]",
            out[12],
            out[13]
        );
        // 8. gather4_l (lod=-0.0) == gather4_lz
        ensure!(
            out[14..18] == out[18..22],
            "const-0 gather4_l {:?} != gather4_lz {:?}",
            &out[14..18],
            &out[18..22]
        );
        if has_depth_cmp {
            ensure!(
                out[22..26] == out[26..30],
                "const-0 gather4_c_l {:?} != gather4_c_lz {:?}",
                &out[22..26],
                &out[26..30]
            );
        }

        gpu.wait_idle()?;
        gpu.destroy_command_list(list);
        gpu.destroy_fence(fence);
        gpu.destroy_compute_pipeline(pipe);
        gpu.destroy_root_signature(sig);
        gpu.destroy_descriptor_heap(srv_heap);
        for buf in [readback, out_buf, up_depth, up_cube, up_3d, up_2da, up_2d] {
            gpu.destroy_buffer(buf);
        }
        for view in [view_depth, view_cube, view_3d, view_2da, view_2d] {
            gpu.destroy_texture_view(view);
        }
        for tex in [tex_depth, tex_cube, tex_3d, tex_2da, tex_2d] {
            gpu.destroy_texture(tex);
        }

        Ok(format!(
            "d16+a16 sample_lz (2D/2DArray/3D/Cube) + unorm sample_lz/_d (6x4 2D + 5x3x3 2DArray slice unscaled) + const-0 gather4_l{} exact",
            if has_depth_cmp { "/_c_l" } else { "" }
        ))
    }
}
