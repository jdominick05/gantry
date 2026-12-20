//! TV3 (RFC 0012): `mubuf --tbuffer --vkhost`.
//!
//! Exercises `VkHost`'s typed buffer views end to end through `Box<dyn HostGpu>`:
//! - writes all 39 buffer-capable `Format` variants of RFC 0012 section 7.4
//!   through `HostGpu::write_descriptors` into a shader-visible UAV heap;
//! - runs a `gfx10-spv` (`emit_compute_root`) shader reading each V# from a
//!   descriptor table (`TableLo`/`TableHi`), executing in-range and out-of-range
//!   `buffer_store_format_xyzw` and `buffer_load_format_xyzw`;
//! - verifies the raw stored bytes (including untouched `0xA5` neighbours after
//!   OOB stores) and loaded components (including in-range `W = 1` and OOB
//!   `SEL_1` on alpha-less formats) against an independent CPU reference;
//! - runs 64 lanes of `buffer_atomic_add` into a single `R32Uint` texel through
//!   a host-encoded typed V# and verifies readback `== 64` (plus an OOB atomic
//!   drop);
//! - asserts every RFC 0012 section 8 refusal by exact name on `VkHost`.

use anyhow::{anyhow, ensure, Result};
use gantry_host::context::{validation_errors, Context};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferRange, CommandListKind, DescriptorTable, DispatchArgs,
    RootDescriptor, SubmitDesc,
};
use gantry_host_api::descriptor::{
    BufferView, Descriptor, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
    TableRange,
};
use gantry_host_api::resource::{BufferDesc, BufferUsage, Format, MemoryClass, ResourceState};
use gantry_host_api::{GpuError, GpuResult, HostGpu};
use gfx10_spv::io::Io;
use gfx10_spv::spirv::{emit_compute_root, RootBlock, RootShape, SgprBinding};

use super::{f16_toward_zero, mask, sign_extend, v_mov_literal, within_one_ulp, Class, FILL};

const SLOT_STRIDE: usize = 32;
const DEADLINE_NS: u64 = 60_000_000_000;

struct FormatCase {
    format: Format,
    name: &'static str,
    class: Class,
    widths: [u32; 4],
    comps: usize,
    has_alpha: bool,
    source: [u32; 4],
    addr_offset: usize,
}

const fn case(
    format: Format,
    name: &'static str,
    class: Class,
    widths: [u32; 4],
    comps: usize,
    has_alpha: bool,
    source: [u32; 4],
) -> FormatCase {
    FormatCase {
        format,
        name,
        class,
        widths,
        comps,
        has_alpha,
        source,
        addr_offset: 0,
    }
}

fn subword_aligned_cases() -> Vec<FormatCase> {
    vec![
        FormatCase {
            addr_offset: 1,
            ..case(
                Format::R8Uint,
                "R8Uint+1",
                Class::Uint,
                [8, 0, 0, 0],
                1,
                false,
                [0x5A, 0, 0, 0],
            )
        },
        FormatCase {
            addr_offset: 2,
            ..case(
                Format::R16Uint,
                "R16Uint+2",
                Class::Uint,
                [16, 0, 0, 0],
                1,
                false,
                [0xBEEF, 0, 0, 0],
            )
        },
        FormatCase {
            addr_offset: 3,
            ..case(
                Format::R8Uint,
                "R8Uint+3",
                Class::Uint,
                [8, 0, 0, 0],
                1,
                false,
                [0xC3, 0, 0, 0],
            )
        },
        FormatCase {
            addr_offset: 2,
            ..case(
                Format::R8G8Uint,
                "R8G8Uint+2",
                Class::Uint,
                [8, 8, 0, 0],
                2,
                false,
                [0x12, 0x34, 0, 0],
            )
        },
    ]
}

fn format_cases() -> Vec<FormatCase> {
    use Class::*;
    let f = f32::to_bits;
    vec![
        // 1-byte formats
        case(
            Format::R8Unorm,
            "R8Unorm",
            Unorm,
            [8, 0, 0, 0],
            1,
            false,
            [f(0.5), 0, 0, 0],
        ),
        case(
            Format::R8Snorm,
            "R8Snorm",
            Snorm,
            [8, 0, 0, 0],
            1,
            false,
            [f(-0.5), 0, 0, 0],
        ),
        case(
            Format::R8Uint,
            "R8Uint",
            Uint,
            [8, 0, 0, 0],
            1,
            false,
            [42, 0, 0, 0],
        ),
        case(
            Format::R8Sint,
            "R8Sint",
            Sint,
            [8, 0, 0, 0],
            1,
            false,
            [(-42i32) as u32, 0, 0, 0],
        ),
        // 2-byte single-channel formats
        case(
            Format::R16Unorm,
            "R16Unorm",
            Unorm,
            [16, 0, 0, 0],
            1,
            false,
            [f(3.0 / 131_070.0), 0, 0, 0],
        ),
        case(
            Format::R16Snorm,
            "R16Snorm",
            Snorm,
            [16, 0, 0, 0],
            1,
            false,
            [f(-0.5), 0, 0, 0],
        ),
        case(
            Format::R16Uint,
            "R16Uint",
            Uint,
            [16, 0, 0, 0],
            1,
            false,
            [5000, 0, 0, 0],
        ),
        case(
            Format::R16Sint,
            "R16Sint",
            Sint,
            [16, 0, 0, 0],
            1,
            false,
            [(-1234i32) as u32, 0, 0, 0],
        ),
        case(
            Format::R16Float,
            "R16Float",
            Float,
            [16, 0, 0, 0],
            1,
            false,
            [0x3F80_1001, 0, 0, 0],
        ),
        // 2-byte dual-channel formats
        case(
            Format::R8G8Unorm,
            "R8G8Unorm",
            Unorm,
            [8, 8, 0, 0],
            2,
            false,
            [f(0.25), f(0.75), 0, 0],
        ),
        case(
            Format::R8G8Snorm,
            "R8G8Snorm",
            Snorm,
            [8, 8, 0, 0],
            2,
            false,
            [f(0.5), f(-1.5), 0, 0],
        ),
        case(
            Format::R8G8Uint,
            "R8G8Uint",
            Uint,
            [8, 8, 0, 0],
            2,
            false,
            [300, 7, 0, 0],
        ),
        case(
            Format::R8G8Sint,
            "R8G8Sint",
            Sint,
            [8, 8, 0, 0],
            2,
            false,
            [(-200i32) as u32, 200, 0, 0],
        ),
        // 4-byte single-channel formats
        case(
            Format::R32Uint,
            "R32Uint",
            Uint,
            [32, 0, 0, 0],
            1,
            false,
            [0xDEAD_BEEF, 0, 0, 0],
        ),
        case(
            Format::R32Sint,
            "R32Sint",
            Sint,
            [32, 0, 0, 0],
            1,
            false,
            [(-0x1234_5678i32) as u32, 0, 0, 0],
        ),
        case(
            Format::R32Float,
            "R32Float",
            Float,
            [32, 0, 0, 0],
            1,
            false,
            [0x4049_0FDB, 0, 0, 0],
        ),
        // 4-byte dual-channel formats
        case(
            Format::R16G16Unorm,
            "R16G16Unorm",
            Unorm,
            [16, 16, 0, 0],
            2,
            false,
            [f(0.25), f(0.75), 0, 0],
        ),
        case(
            Format::R16G16Snorm,
            "R16G16Snorm",
            Snorm,
            [16, 16, 0, 0],
            2,
            false,
            [f(-2.0), 0x7FC0_0000, 0, 0],
        ),
        case(
            Format::R16G16Uint,
            "R16G16Uint",
            Uint,
            [16, 16, 0, 0],
            2,
            false,
            [70_000, 1234, 0, 0],
        ),
        case(
            Format::R16G16Sint,
            "R16G16Sint",
            Sint,
            [16, 16, 0, 0],
            2,
            false,
            [(-40_000i32) as u32, 40_000, 0, 0],
        ),
        case(
            Format::R16G16Float,
            "R16G16Float",
            Float,
            [16, 16, 0, 0],
            2,
            false,
            [0x477F_F000, 0x4049_0FDB, 0, 0],
        ),
        // 4-byte packed formats
        case(
            Format::R11G11B10Float,
            "R11G11B10Float",
            Float,
            [11, 11, 10, 0],
            3,
            false,
            [f(1.5), f(0.25), f(4.0), 0],
        ),
        case(
            Format::R10G10B10A2Unorm,
            "R10G10B10A2Unorm",
            Unorm,
            [10, 10, 10, 2],
            4,
            true,
            [f(1.0), f(0.5), f(0.25), f(1.0)],
        ),
        case(
            Format::R10G10B10A2Uint,
            "R10G10B10A2Uint",
            Uint,
            [10, 10, 10, 2],
            4,
            true,
            [1023, 512, 256, 3],
        ),
        // 4-byte quad-channel formats
        case(
            Format::R8G8B8A8Unorm,
            "R8G8B8A8Unorm",
            Unorm,
            [8, 8, 8, 8],
            4,
            true,
            [f(1.0), f(0.5), f(0.25), f(0.0)],
        ),
        case(
            Format::R8G8B8A8Snorm,
            "R8G8B8A8Snorm",
            Snorm,
            [8, 8, 8, 8],
            4,
            true,
            [f(-0.5), f(0.25), f(-1.0), f(1.0)],
        ),
        case(
            Format::R8G8B8A8Uint,
            "R8G8B8A8Uint",
            Uint,
            [8, 8, 8, 8],
            4,
            true,
            [10, 20, 300, 255],
        ),
        case(
            Format::R8G8B8A8Sint,
            "R8G8B8A8Sint",
            Sint,
            [8, 8, 8, 8],
            4,
            true,
            [(-10i32) as u32, 50, (-128i32) as u32, 127],
        ),
        // 8-byte dual-channel formats
        case(
            Format::R32G32Uint,
            "R32G32Uint",
            Uint,
            [32, 32, 0, 0],
            2,
            false,
            [0x1234_5678, 0x9ABC_DEF0, 0, 0],
        ),
        case(
            Format::R32G32Sint,
            "R32G32Sint",
            Sint,
            [32, 32, 0, 0],
            2,
            false,
            [i32::MIN as u32, i32::MAX as u32, 0, 0],
        ),
        case(
            Format::R32G32Float,
            "R32G32Float",
            Float,
            [32, 32, 0, 0],
            2,
            false,
            [f(-0.5), f(2.5), 0, 0],
        ),
        // 8-byte quad-channel formats
        case(
            Format::R16G16B16A16Unorm,
            "R16G16B16A16Unorm",
            Unorm,
            [16, 16, 16, 16],
            4,
            true,
            [f(0.0), f(0.5), f(1.0), f(0.25)],
        ),
        case(
            Format::R16G16B16A16Snorm,
            "R16G16B16A16Snorm",
            Snorm,
            [16, 16, 16, 16],
            4,
            true,
            [f(-1.0), f(-0.25), f(0.5), f(1.0)],
        ),
        case(
            Format::R16G16B16A16Uint,
            "R16G16B16A16Uint",
            Uint,
            [16, 16, 16, 16],
            4,
            true,
            [1, 2, 65535, 100_000],
        ),
        case(
            Format::R16G16B16A16Sint,
            "R16G16B16A16Sint",
            Sint,
            [16, 16, 16, 16],
            4,
            true,
            [(-32768i32) as u32, (-5i32) as u32, 100, 32767],
        ),
        case(
            Format::R16G16B16A16Float,
            "R16G16B16A16Float",
            Float,
            [16, 16, 16, 16],
            4,
            true,
            [f(-2.0), f(0.5), f(1.0), f(4.0)],
        ),
        // 16-byte quad-channel formats
        case(
            Format::R32G32B32A32Uint,
            "R32G32B32A32Uint",
            Uint,
            [32, 32, 32, 32],
            4,
            true,
            [1, 0xFFFF_FFFF, 0x8000_0000, 0x1234_5678],
        ),
        case(
            Format::R32G32B32A32Sint,
            "R32G32B32A32Sint",
            Sint,
            [32, 32, 32, 32],
            4,
            true,
            [(-1i32) as u32, 0, 42, i32::MIN as u32],
        ),
        case(
            Format::R32G32B32A32Float,
            "R32G32B32A32Float",
            Float,
            [32, 32, 32, 32],
            4,
            true,
            [f(1.0), f(-3.25), f(0.125), f(42.0)],
        ),
    ]
}

fn small_ufloat_value(field: u32, mant_bits: u32) -> f64 {
    let exponent = (field >> mant_bits) & 31;
    let fraction = field & ((1 << mant_bits) - 1);
    let scale = 1u32 << mant_bits;
    if exponent == 0 {
        f64::from(fraction) / f64::from(scale) * 2f64.powi(-14)
    } else {
        (1.0 + f64::from(fraction) / f64::from(scale)) * 2f64.powi(exponent as i32 - 15)
    }
}

fn small_ufloat_toward_zero(source: u32, mant_bits: u32) -> u32 {
    let x = f32::from_bits(source);
    if x.is_nan() {
        return (0x1F << mant_bits) | (1 << (mant_bits - 1));
    }
    if (source >> 31) != 0 || x <= 0.0 {
        return 0;
    }
    if x.is_infinite() {
        return 0x1F << mant_bits;
    }
    let val = f64::from(x);
    let (mut low, mut high) = (0u32, (0x1Eu32 << mant_bits) | ((1 << mant_bits) - 1));
    while low < high {
        let mid = (low + high).div_ceil(2);
        if small_ufloat_value(mid, mant_bits) <= val {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    low
}

fn small_ufloat_to_f32(field: u32, mant_bits: u32) -> u32 {
    let exponent = (field >> mant_bits) & 31;
    let fraction = field & ((1 << mant_bits) - 1);
    if exponent == 31 {
        if fraction == 0 {
            0x7F80_0000
        } else {
            0x7FC0_0000
        }
    } else {
        (small_ufloat_value(field, mant_bits) as f32).to_bits()
    }
}

fn ref_store(class: Class, bits: u32, source: u32) -> u32 {
    match (class, bits) {
        (Class::Float, 32) => source,
        (Class::Float, 16) => f16_toward_zero(source),
        (Class::Float, 11) => small_ufloat_toward_zero(source, 6),
        (Class::Float, 10) => small_ufloat_toward_zero(source, 5),
        _ => super::reference_store(class, bits, source),
    }
}

fn ref_load(class: Class, bits: u32, field: u32) -> u32 {
    match (class, bits) {
        (Class::Float, 32) => field,
        (Class::Float, 16) => super::reference_load(Class::Float, 16, field),
        (Class::Float, 11) => small_ufloat_to_f32(field, 6),
        (Class::Float, 10) => small_ufloat_to_f32(field, 5),
        _ => {
            let _ = sign_extend(field, bits);
            super::reference_load(class, bits, field)
        }
    }
}

fn pack_fields(widths: &[u32], fields: &[u32]) -> Vec<u8> {
    let total_bits: u32 = widths.iter().sum();
    let mut bytes = vec![0u8; (total_bits as usize).div_ceil(8)];
    let mut bit_pos = 0u32;
    for (&w, &field) in widths.iter().zip(fields) {
        let masked = field & mask(w);
        for b in 0..w {
            if (masked >> b) & 1 != 0 {
                let at = bit_pos + b;
                bytes[(at / 8) as usize] |= 1 << (at % 8);
            }
        }
        bit_pos += w;
    }
    bytes
}

struct ExpectedCase {
    fields: [u32; 4],
    slot_bytes: [u8; SLOT_STRIDE],
    in_range: [u32; 4],
    oob: [u32; 4],
}

fn expected_for_case(case: &FormatCase) -> ExpectedCase {
    let mut fields = [0u32; 4];
    for i in 0..case.comps {
        fields[i] = ref_store(case.class, case.widths[i], case.source[i]);
    }
    let packed = pack_fields(&case.widths[..case.comps], &fields[..case.comps]);
    let texel = case.format.buffer_texel_bytes().unwrap() as usize;
    assert_eq!(packed.len(), texel, "{}", case.name);
    let mut slot_bytes = [FILL; SLOT_STRIDE];
    slot_bytes[case.addr_offset..case.addr_offset + texel].copy_from_slice(&packed);

    let one = match case.class {
        Class::Uint | Class::Sint => 1u32,
        _ => 0x3F80_0000u32,
    };
    let mut in_range = [0u32; 4];
    for i in 0..case.comps {
        in_range[i] = ref_load(case.class, case.widths[i], fields[i]);
    }
    if !case.has_alpha {
        in_range[3] = one;
    }
    let oob = if case.has_alpha {
        [0, 0, 0, 0]
    } else {
        [0, 0, 0, one]
    };
    ExpectedCase {
        fields,
        slot_bytes,
        in_range,
        oob,
    }
}

fn s_load_x4_offset(dst: u32, sbase: u32, offset: u32) -> [u32; 2] {
    [0xF408_0000 | (dst << 6) | (sbase / 2), 0xFA00_0000 | offset]
}

fn mubuf_format_idxen(op: u32, vdata: u32, vaddr: u32, base: u32) -> [u32; 2] {
    [
        0xE000_0000 | (op << 18) | (1 << 13),
        (u32::from(gfx10_spv::gfx10::NULL) << 24) | ((base / 4) << 16) | (vdata << 8) | vaddr,
    ]
}

fn buffer_store_dword_offen(vdata: u32, vaddr: u32, base: u32) -> [u32; 2] {
    [
        0xE000_0000 | (0x01C << 18) | (1 << 12),
        (u32::from(gfx10_spv::gfx10::NULL) << 24) | ((base / 4) << 16) | (vdata << 8) | vaddr,
    ]
}

fn formats_program(cases: &[FormatCase]) -> Vec<u32> {
    let mut words = Vec::new();
    for (i, case) in cases.iter().enumerate() {
        // s[0:1] = UAV descriptor table base; load slot i's typed V# into s[8:11].
        words.extend(s_load_x4_offset(8, 0, (i * SLOT_STRIDE) as u32));
        words.push(0x7E02_0280); // v_mov_b32 v1, 0 (in-range texel 0)
        words.push(0x7E04_0281); // v_mov_b32 v2, 1 (OOB texel 1)
        for c in 0..4u32 {
            words.extend(v_mov_literal(12 + c, case.source[c as usize]));
            words.extend(v_mov_literal(16 + c, 0xDEAD_BEEF));
        }
        // buffer_store_format_xyzw v[12:15], v1, s[8:11], null idxen (in-range)
        words.extend(mubuf_format_idxen(0x007, 12, 1, 8));
        // buffer_store_format_xyzw v[16:19], v2, s[8:11], null idxen (OOB -> dropped)
        words.extend(mubuf_format_idxen(0x007, 16, 2, 8));
        // buffer_load_format_xyzw v[20:23], v1, s[8:11], null idxen (in-range)
        words.extend(mubuf_format_idxen(0x003, 20, 1, 8));
        // buffer_load_format_xyzw v[24:27], v2, s[8:11], null idxen (OOB -> SEL_1 / 0)
        words.extend(mubuf_format_idxen(0x003, 24, 2, 8));

        let base_out = (i * 32) as u32;
        for j in 0..4u32 {
            words.extend(v_mov_literal(0, base_out + 4 * j));
            words.extend(buffer_store_dword_offen(20 + j, 0, 4));
        }
        for j in 0..4u32 {
            words.extend(v_mov_literal(0, base_out + 16 + 4 * j));
            words.extend(buffer_store_dword_offen(24 + j, 0, 4));
        }
    }
    words.push(0xBF81_0000); // s_endpgm
    words
}

fn atomic_program(atomic_slot: usize) -> Vec<u32> {
    let mut words = Vec::new();
    // s[0:1] = UAV descriptor table base; load R32Uint typed V# at slot `atomic_slot`.
    words.extend(s_load_x4_offset(8, 0, (atomic_slot * SLOT_STRIDE) as u32));
    words.push(0x7E02_0281); // v_mov_b32 v1, 1 (addend)
    words.push(0x7E04_0280); // v_mov_b32 v2, 0 (texel 0)
    words.extend(mubuf_format_idxen(0x032, 1, 2, 8)); // buffer_atomic_add idxen
    words.push(0x7E06_0281); // v_mov_b32 v3, 1
    words.push(0x7E08_0281); // v_mov_b32 v4, 1 (OOB texel 1 -> dropped)
    words.extend(mubuf_format_idxen(0x032, 3, 4, 8));
    words.push(0xBF81_0000); // s_endpgm
    words
}

fn refused<T: std::fmt::Debug>(what: &str, res: GpuResult<T>, expected: GpuError) -> Result<()> {
    match res {
        Err(err) if err == expected => Ok(()),
        Err(err) => Err(anyhow!("{what}: expected {expected:?}, got {err:?}")),
        Ok(_) => Err(anyhow!("{what}: expected {expected:?}, got success")),
    }
}

fn check_section_8_refusals(host: &dyn HostGpu, aligned_addr: u64) -> Result<()> {
    let aligned_addr = aligned_addr.next_multiple_of(16);
    ensure!(
        host.features().typed_buffer_views,
        "VkHost must report Features::typed_buffer_views = true"
    );
    let cbv = host.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ConstantBufferView,
        2,
    ))?;
    let srv = host.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        3,
    ))?;
    let uav = host.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::UnorderedAccessView,
        3,
    ))?;

    let check = || -> Result<()> {
        // Row 1: structured buffer view cannot have a format
        refused(
            "row 1 structured+format",
            host.write_descriptors(
                srv,
                0,
                &[Descriptor::Buffer(BufferView {
                    format: Some(Format::R32Float),
                    ..BufferView::structured(aligned_addr, 64, 16)
                })],
            ),
            GpuError::InvalidArgument("structured buffer view cannot have a format"),
        )?;
        // Row 2: structured buffer view size
        refused(
            "row 2 structured size",
            host.write_descriptors(
                srv,
                0,
                &[Descriptor::Buffer(BufferView::structured(
                    aligned_addr,
                    65,
                    16,
                ))],
            ),
            GpuError::InvalidArgument("structured buffer view size"),
        )?;
        // Row 3: buffer view alignment (4-byte floor for untyped views)
        refused(
            "row 3 raw alignment",
            host.write_descriptors(
                srv,
                0,
                &[Descriptor::Buffer(BufferView::raw(aligned_addr + 2, 64))],
            ),
            GpuError::InvalidArgument("buffer view alignment"),
        )?;
        refused(
            "row 3 structured alignment",
            host.write_descriptors(
                srv,
                0,
                &[Descriptor::Buffer(BufferView::structured(
                    aligned_addr + 2,
                    64,
                    16,
                ))],
            ),
            GpuError::InvalidArgument("buffer view alignment"),
        )?;
        // Positive element-aligned sub-4-byte typed views (#546)
        let sub4_ok = [
            Descriptor::Buffer(BufferView {
                format: Some(Format::R8Uint),
                ..BufferView::raw(aligned_addr + 1, 1)
            }),
            Descriptor::Buffer(BufferView {
                format: Some(Format::R16Uint),
                ..BufferView::raw(aligned_addr + 2, 2)
            }),
            Descriptor::Buffer(BufferView {
                format: Some(Format::R8G8Uint),
                ..BufferView::raw(aligned_addr + 2, 2)
            }),
        ];
        host.write_descriptors(srv, 0, &sub4_ok)?;
        host.write_descriptors(uav, 0, &sub4_ok)?;
        // Row 5: typed constant buffer view
        refused(
            "row 5 typed CBV",
            host.write_descriptors(
                cbv,
                0,
                &[Descriptor::Buffer(BufferView {
                    format: Some(Format::Bc1Unorm),
                    ..BufferView::raw(aligned_addr, 64)
                })],
            ),
            GpuError::InvalidArgument("typed constant buffer view"),
        )?;
        // Row 6: typed buffer view format (all 25 refused formats)
        let refused_formats = [
            Format::R8G8B8A8UnormSrgb,
            Format::B8G8R8A8Unorm,
            Format::B8G8R8A8UnormSrgb,
            Format::A8Unorm,
            Format::R9G9B9E5Ufloat,
            Format::B5G6R5Unorm,
            Format::B5G5R5A1Unorm,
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
        for fmt in refused_formats {
            refused(
                &format!("row 6 refused format {fmt:?}"),
                host.write_descriptors(
                    srv,
                    0,
                    &[Descriptor::Buffer(BufferView {
                        format: Some(fmt),
                        ..BufferView::raw(aligned_addr, 64)
                    })],
                ),
                GpuError::Unsupported("typed buffer view format"),
            )?;
        }
        // Row 7: typed buffer view size
        refused(
            "row 7 typed size",
            host.write_descriptors(
                uav,
                0,
                &[Descriptor::Buffer(BufferView {
                    format: Some(Format::R32G32Float),
                    ..BufferView::raw(aligned_addr + 4, 12)
                })],
            ),
            GpuError::InvalidArgument("typed buffer view size"),
        )?;
        // Row 8: typed buffer view alignment (2-, 4-, 8-, and 16-byte texels)
        refused(
            "row 8 typed alignment 2B (+1)",
            host.write_descriptors(
                srv,
                0,
                &[Descriptor::Buffer(BufferView {
                    format: Some(Format::R16Uint),
                    ..BufferView::raw(aligned_addr + 1, 2)
                })],
            ),
            GpuError::InvalidArgument("typed buffer view alignment"),
        )?;
        refused(
            "row 8 typed alignment 2B (+3)",
            host.write_descriptors(
                srv,
                0,
                &[Descriptor::Buffer(BufferView {
                    format: Some(Format::R16Uint),
                    ..BufferView::raw(aligned_addr + 3, 2)
                })],
            ),
            GpuError::InvalidArgument("typed buffer view alignment"),
        )?;
        refused(
            "row 8 typed alignment R8G8Uint (+1)",
            host.write_descriptors(
                srv,
                0,
                &[Descriptor::Buffer(BufferView {
                    format: Some(Format::R8G8Uint),
                    ..BufferView::raw(aligned_addr + 1, 2)
                })],
            ),
            GpuError::InvalidArgument("typed buffer view alignment"),
        )?;
        refused(
            "row 8 typed alignment 4B",
            host.write_descriptors(
                srv,
                0,
                &[Descriptor::Buffer(BufferView {
                    format: Some(Format::R32Float),
                    ..BufferView::raw(aligned_addr + 2, 64)
                })],
            ),
            GpuError::InvalidArgument("typed buffer view alignment"),
        )?;
        refused(
            "row 8 typed alignment 8B",
            host.write_descriptors(
                srv,
                0,
                &[Descriptor::Buffer(BufferView {
                    format: Some(Format::R32G32Float),
                    ..BufferView::raw(aligned_addr + 4, 16)
                })],
            ),
            GpuError::InvalidArgument("typed buffer view alignment"),
        )?;
        refused(
            "row 8 typed alignment 16B",
            host.write_descriptors(
                uav,
                0,
                &[Descriptor::Buffer(BufferView {
                    format: Some(Format::R32G32B32A32Float),
                    ..BufferView::raw(aligned_addr + 8, 16)
                })],
            ),
            GpuError::InvalidArgument("typed buffer view alignment"),
        )?;
        // Row 9a: buffer view size (> u32::MAX texels)
        refused(
            "row 9a buffer view size",
            host.write_descriptors(
                srv,
                0,
                &[Descriptor::Buffer(BufferView {
                    format: Some(Format::R32Uint),
                    ..BufferView::raw(1u64 << 48, (u64::from(u32::MAX) + 1) * 4)
                })],
            ),
            GpuError::Unsupported("buffer view size"),
        )?;
        // Row 9b: buffer address above 48 bits
        refused(
            "row 9b 48-bit address",
            host.write_descriptors(
                srv,
                0,
                &[Descriptor::Buffer(BufferView {
                    format: Some(Format::R32Uint),
                    ..BufferView::raw(1u64 << 48, 16)
                })],
            ),
            GpuError::Unsupported("buffer address above 48 bits"),
        )?;
        Ok(())
    }();

    host.destroy_descriptor_heap(uav);
    host.destroy_descriptor_heap(srv);
    host.destroy_descriptor_heap(cbv);
    check
}

pub(crate) fn run(context: Context) -> Result<()> {
    let software = unsafe { context.instance.get_physical_device_properties(context.pd) }
        .device_type
        == ash::vk::PhysicalDeviceType::CPU;
    let host = VkHost::new(context)?;
    let name = host.adapter_info().name.clone();
    let result = run_on_host(&host, software);
    drop(host);
    let summary = result?;
    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    println!("device: {name} | {summary}");
    Ok(())
}

fn run_on_host(host: &dyn HostGpu, software: bool) -> Result<String> {
    let mut cases = format_cases();
    let format_count = cases.len();
    ensure!(
        format_count == 39,
        "expected 39 formats, got {}",
        format_count
    );
    let subword_cases = subword_aligned_cases();
    let subword_count = subword_cases.len();
    cases.extend(subword_cases);
    let expected: Vec<ExpectedCase> = cases.iter().map(expected_for_case).collect();

    let table_bytes = cases.len() * SLOT_STRIDE;
    let out_bytes = cases.len() * 8 * 4; // 4 in-range + 4 OOB dwords per format
    let atomic_bytes = 8usize; // dword 0: 64-lane add; dword 1: OOB guard (0xA5A5_A5A5)
    let upload_bytes = table_bytes + atomic_bytes;
    let readback_bytes = table_bytes + out_bytes + atomic_bytes;

    let dev_usage = BufferUsage {
        shader_read: true,
        unordered_access: true,
        copy_source: true,
        copy_dest: true,
        ..BufferUsage::NONE
    };
    let table_buf = host.create_buffer(&BufferDesc::new(table_bytes as u64, dev_usage))?;
    let output_buf = host.create_buffer(&BufferDesc::new(out_bytes as u64, dev_usage))?;
    let atomic_buf = host.create_buffer(&BufferDesc::new(atomic_bytes as u64, dev_usage))?;
    let upload_buf = host.create_buffer(
        &BufferDesc::new(upload_bytes as u64, BufferUsage::STAGING).in_memory(MemoryClass::Upload),
    )?;
    let readback_buf = host.create_buffer(
        &BufferDesc::new(readback_bytes as u64, BufferUsage::STAGING)
            .in_memory(MemoryClass::Readback),
    )?;

    let table_addr = host.buffer_address(table_buf)?;
    let output_addr = host.buffer_address(output_buf)?;
    let atomic_addr = host.buffer_address(atomic_buf)?;

    // Check every section 8 refusal by exact name on VkHost.
    check_section_8_refusals(host, table_addr)?;

    // Seed upload buffer: table filled with 0xA5, atomic [0, 0xA5A5_A5A5].
    {
        let mut init = vec![FILL; upload_bytes];
        init[table_bytes..table_bytes + 4].copy_from_slice(&0u32.to_le_bytes());
        let mut map = host.map_buffer(upload_buf, 0, upload_bytes as u64)?;
        map.write(0, &init)?;
        host.unmap_buffer(map);
    }

    // Write all 39 typed BufferViews + 3 subword-aligned views + 1 R32Uint atomic BufferView into a UAV heap.
    let heap_slots = (cases.len() + 1) as u32;
    let uav_heap = host.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::UnorderedAccessView,
        heap_slots,
    ))?;
    let mut descriptors = Vec::with_capacity(cases.len() + 1);
    for (i, c) in cases.iter().enumerate() {
        let texel = c.format.buffer_texel_bytes().unwrap();
        descriptors.push(Descriptor::Buffer(BufferView {
            format: Some(c.format),
            ..BufferView::raw(
                table_addr + (i * SLOT_STRIDE + c.addr_offset) as u64,
                u64::from(texel),
            )
        }));
    }
    descriptors.push(Descriptor::Buffer(BufferView {
        format: Some(Format::R32Uint),
        ..BufferView::raw(atomic_addr, 4)
    }));
    host.write_descriptors(uav_heap, 0, &descriptors)?;
    host.descriptors_written(DescriptorRange::new(uav_heap, 0, heap_slots));

    // Compile both shaders with emit_compute_root.
    let root_block = RootBlock::layout(&[RootShape::Table(1), RootShape::Descriptor], false)?;
    let bindings = [
        (0u8, SgprBinding::TableLo { field: 0, range: 0 }),
        (1u8, SgprBinding::TableHi { field: 0, range: 0 }),
        (4u8, SgprBinding::Descriptor { field: 1, dword: 0 }),
        (5u8, SgprBinding::Descriptor { field: 1, dword: 1 }),
        (6u8, SgprBinding::Descriptor { field: 1, dword: 2 }),
        (7u8, SgprBinding::Descriptor { field: 1, dword: 3 }),
    ];
    let empty_io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };

    let fmt_words = formats_program(&cases);
    let fmt_code: Vec<u8> = fmt_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let fmt_prog = gfx10_spv::ir::build(&fmt_code, false, 8)?;
    let fmt_spv = emit_compute_root(&fmt_prog, &empty_io, &root_block, &bindings, [1, 1, 1], 0)?;

    let atom_words = atomic_program(cases.len());
    let atom_code: Vec<u8> = atom_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let atom_prog = gfx10_spv::ir::build(&atom_code, false, 8)?;
    let atom_spv = emit_compute_root(&atom_prog, &empty_io, &root_block, &bindings, [64, 1, 1], 0)?;

    let ranges = [TableRange::new(
        DescriptorKind::UnorderedAccessView,
        heap_slots,
    )];
    let params = [
        RootParameter::Table {
            shader_register: 0,
            register_space: 0,
            ranges: &ranges,
        },
        RootParameter::Uav {
            shader_register: 0,
            register_space: 1,
        },
    ];
    let signature = host.create_root_signature(&RootSignatureDesc::new(&params))?;
    let fmt_pipe = host.create_compute_pipeline(&ComputePipelineDesc::new(
        signature,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&fmt_spv.words),
            "main",
        ),
    ))?;
    let atom_pipe = host.create_compute_pipeline(&ComputePipelineDesc::new(
        signature,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&atom_spv.words),
            "main",
        ),
    ))?;

    let list = host.create_command_list(CommandListKind::Compute)?;
    let fence = host.create_fence(0)?;
    let table_arg = [DescriptorRange::new(uav_heap, 0, heap_slots)];

    host.begin_command_list(list)?;
    host.barriers(
        list,
        &[
            Barrier::buffer(upload_buf, ResourceState::Common, ResourceState::CopySource),
            Barrier::buffer(table_buf, ResourceState::Common, ResourceState::CopyDest),
            Barrier::buffer(atomic_buf, ResourceState::Common, ResourceState::CopyDest),
        ],
    )?;
    host.copy_buffer(
        list,
        &BufferCopy::new(
            BufferRange::new(upload_buf, 0, table_bytes as u64),
            table_buf,
            0,
        ),
    )?;
    host.copy_buffer(
        list,
        &BufferCopy::new(
            BufferRange::new(upload_buf, table_bytes as u64, atomic_bytes as u64),
            atomic_buf,
            0,
        ),
    )?;
    host.barriers(
        list,
        &[
            Barrier::buffer(
                table_buf,
                ResourceState::CopyDest,
                ResourceState::UnorderedAccess,
            ),
            Barrier::buffer(
                atomic_buf,
                ResourceState::CopyDest,
                ResourceState::UnorderedAccess,
            ),
            Barrier::buffer(
                output_buf,
                ResourceState::Common,
                ResourceState::UnorderedAccess,
            ),
        ],
    )?;
    host.bind_compute_pipeline(list, fmt_pipe)?;
    host.set_descriptor_table(list, DescriptorTable::new(0, &table_arg))?;
    host.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 1,
            address: output_addr,
            size: out_bytes as u64,
        },
    )?;
    host.dispatch(list, DispatchArgs::new(1, 1, 1))?;

    host.bind_compute_pipeline(list, atom_pipe)?;
    host.dispatch(list, DispatchArgs::new(1, 1, 1))?;

    host.barriers(
        list,
        &[
            Barrier::buffer(
                table_buf,
                ResourceState::UnorderedAccess,
                ResourceState::CopySource,
            ),
            Barrier::buffer(
                output_buf,
                ResourceState::UnorderedAccess,
                ResourceState::CopySource,
            ),
            Barrier::buffer(
                atomic_buf,
                ResourceState::UnorderedAccess,
                ResourceState::CopySource,
            ),
            Barrier::buffer(readback_buf, ResourceState::Common, ResourceState::CopyDest),
        ],
    )?;
    host.copy_buffer(
        list,
        &BufferCopy::new(
            BufferRange::new(table_buf, 0, table_bytes as u64),
            readback_buf,
            0,
        ),
    )?;
    host.copy_buffer(
        list,
        &BufferCopy::new(
            BufferRange::new(output_buf, 0, out_bytes as u64),
            readback_buf,
            table_bytes as u64,
        ),
    )?;
    host.copy_buffer(
        list,
        &BufferCopy::new(
            BufferRange::new(atomic_buf, 0, atomic_bytes as u64),
            readback_buf,
            (table_bytes + out_bytes) as u64,
        ),
    )?;
    host.end_command_list(list)?;

    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    host.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let mut raw = vec![0u8; readback_bytes];
    {
        let mut map = host.map_buffer(readback_buf, 0, readback_bytes as u64)?;
        map.read(0, &mut raw)?;
        host.unmap_buffer(map);
    }

    let tbl = &raw[..table_bytes];
    let out_words: Vec<u32> = raw[table_bytes..table_bytes + out_bytes]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let atom_words_got: Vec<u32> = raw[table_bytes + out_bytes..]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let mut tolerated_details = Vec::new();
    let mut formats_with_tolerance = 0usize;
    for (i, (c, exp)) in cases.iter().zip(&expected).enumerate() {
        let got_slot = &tbl[i * SLOT_STRIDE..(i + 1) * SLOT_STRIDE];
        ensure!(
            got_slot == exp.slot_bytes,
            "format {} ({}) stored {:02x?}, expected {:02x?}",
            i,
            c.name,
            got_slot,
            exp.slot_bytes
        );

        let mut format_tolerated = false;
        let got_in = &out_words[i * 8..i * 8 + 4];
        for comp in 0..4 {
            let got = got_in[comp];
            let want = exp.in_range[comp];
            if got != want {
                let normalised = matches!(c.class, Class::Unorm | Class::Snorm);
                let in_format = comp < c.comps;
                let round_trips =
                    in_format && ref_store(c.class, c.widths[comp], got) == exp.fields[comp];
                if normalised
                    && in_format
                    && (software || (c.format == Format::R10G10B10A2Unorm && c.widths[comp] == 2))
                    && within_one_ulp(got, want)
                    && round_trips
                {
                    format_tolerated = true;
                    tolerated_details.push(format!(
                        "{}[{comp}] got {got:#010x} vs {want:#010x}",
                        c.name
                    ));
                } else {
                    return Err(anyhow!(
                        "format {} ({}) in-range load[{}] = {got:#010x}, want {want:#010x}",
                        i,
                        c.name,
                        comp
                    ));
                }
            }
        }
        if format_tolerated && i < format_count {
            formats_with_tolerance += 1;
        }

        let got_oob = &out_words[i * 8 + 4..i * 8 + 8];
        ensure!(
            got_oob == exp.oob,
            "format {} ({}) OOB load = {:08x?}, want {:08x?}",
            i,
            c.name,
            got_oob,
            exp.oob
        );
    }

    ensure!(
        atom_words_got[0] == 64,
        "R32Uint 64-lane buffer_atomic_add = {}, expected 64",
        atom_words_got[0]
    );
    ensure!(
        atom_words_got[1] == 0xA5A5_A5A5,
        "R32Uint OOB buffer_atomic_add modified guard word: {:#010x}",
        atom_words_got[1]
    );

    host.destroy_fence(fence);
    host.destroy_command_list(list);
    host.destroy_compute_pipeline(atom_pipe);
    host.destroy_compute_pipeline(fmt_pipe);
    host.destroy_root_signature(signature);
    host.destroy_descriptor_heap(uav_heap);
    host.destroy_buffer(readback_buf);
    host.destroy_buffer(upload_buf);
    host.destroy_buffer(atomic_buf);
    host.destroy_buffer(output_buf);
    host.destroy_buffer(table_buf);

    let exact_formats = format_count - formats_with_tolerance;
    let format_summary = if tolerated_details.is_empty() {
        format!("{format_count}/{format_count} formats bit-exact")
    } else {
        format!(
            "{exact_formats}/{format_count} formats bit-exact, {} within 1 OpFDiv ulp ({})",
            tolerated_details.len(),
            tolerated_details.join("; ")
        )
    };
    Ok(format!(
        "mubuf --tbuffer --vkhost: {format_summary}, {subword_count}/{subword_count} subword-aligned (+1/+2/+3) exact, OOB SEL_1 exact, 64-lane R32Uint atomic=64, 15 section-8 refusals (rows 1-3, 5-9) PASS"
    ))
}
