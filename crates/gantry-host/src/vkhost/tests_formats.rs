//! Device-free checks of RFC 0011 (F1) on `VkHost`: the integer clear
//! conversion, and the fragment-output rows for the new formats. The device
//! proof is `formats --vkhost`.

use gantry_host_api::device::A8Support;
use gantry_host_api::pipeline::RenderTargetState;
use gantry_host_api::resource::{Format, TextureUsage};
use gantry_host_api::{GpuError, GpuResult};

use super::draws::{clear_color, integer_clear, signed_integer_clear};
use super::shaders::{Module, Output, OutputClass};
use super::textures::{a8_support, check_texture_desc, check_texture_desc_with_portability};

/// D3D11.1's table for an integer clear, the eight values RFC 0011 section
/// 10.1 clears an `R8Uint` target with (and F3 compares on the D3D12 path):
/// round toward zero, NaN to 0, clamp to the format's range.
const R8_CLEARS: [(f32, u32); 8] = [
    (0.0, 0),
    (7.0, 7),
    (255.0, 255),
    (256.0, 255),
    (3.7, 3),
    (-2.0, 0),
    (f32::NAN, 0),
    (f32::INFINITY, 255),
];

#[test]
fn an_r8uint_clear_follows_the_d3d_table() {
    for (value, byte) in R8_CLEARS {
        // Every component converts alike; component 0 is the one stored.
        assert_eq!(
            integer_clear(Format::R8Uint, [value, 1.0, 2.0, 3.0]),
            Some([byte, 1, 2, 3]),
            "{value}"
        );
        assert_eq!(
            integer_clear(Format::R8Uint, [value; 4]),
            Some([byte; 4]),
            "{value}"
        );
    }
    // The edges the table's values do not reach.
    for (value, byte) in [
        (254.999, 254),
        (255.5, 255),
        (0.999, 0),
        (-0.0, 0),
        (-0.999, 0),
        (f32::NEG_INFINITY, 0),
        (f32::MAX, 255),
        (f32::MIN, 0),
        (f32::MIN_POSITIVE, 0),
    ] {
        assert_eq!(
            integer_clear(Format::R8Uint, [value, 0.0, 0.0, 0.0]).map(|c| c[0]),
            Some(byte),
            "{value}"
        );
    }
}

#[test]
fn an_r16uint_clear_follows_the_d3d_table() {
    for (value, expected) in [
        (0.0, 0),
        (0.9, 0),
        (42.7, 42),
        (65535.0, 65535),
        (70000.0, 65535),
        (-1.0, 0),
        (f32::NAN, 0),
        (f32::INFINITY, 65535),
        (f32::NEG_INFINITY, 0),
        (65534.5, 65534),
        (65535.5, 65535),
        (-0.0, 0),
        (-0.999, 0),
        (f32::MAX, 65535),
        (f32::MIN, 0),
        (f32::MIN_POSITIVE, 0),
    ] {
        assert_eq!(
            integer_clear(Format::R16Uint, [value, 1.0, 2.0, 3.0]),
            Some([expected, 1, 2, 3]),
            "{value}"
        );
        assert_eq!(
            integer_clear(Format::R16Uint, [value; 4]),
            Some([expected; 4]),
            "{value}"
        );
    }
}

#[test]
fn an_r32uint_clear_clamps_to_the_whole_u32_range() {
    for (value, expected) in [
        (0.0, 0),
        (7.0, 7),
        (255.0, 255),
        (256.0, 256),
        (3.7, 3),
        (-2.0, 0),
        (f32::NAN, 0),
        (f32::INFINITY, u32::MAX),
        (f32::NEG_INFINITY, 0),
        // 2^24 is the last integer every f32 below it has; 2^32 is one past
        // `u32::MAX`, and `f32` cannot hold `u32::MAX` itself.
        (16_777_216.0, 16_777_216),
        (4_294_967_296.0, u32::MAX),
        (f32::MAX, u32::MAX),
    ] {
        assert_eq!(
            integer_clear(Format::R32Uint, [value, 0.0, 0.0, 0.0]).map(|c| c[0]),
            Some(expected),
            "{value}"
        );
    }
}

/// The conversion is for integer formats only (`Uint` -> `uint32`,
/// `Sint` -> `int32`), and agrees with the neutral `Format::is_integer`: every
/// other format clears floats unchanged.
#[test]
fn only_integer_formats_convert_and_the_rest_keep_their_floats() {
    let formats = [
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
        Format::B5G6R5Unorm,
        Format::B5G5R5A1Unorm,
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
    let color = [0.25, -1.5, 3.7, f32::NAN];
    for format in formats {
        let uint = integer_clear(format, color);
        let sint = signed_integer_clear(format, color);
        assert_eq!(uint.is_some(), format.is_unsigned_integer(), "{format:?}");
        assert_eq!(sint.is_some(), format.is_signed_integer(), "{format:?}");
        assert_eq!(
            uint.is_some() || sint.is_some(),
            format.is_integer(),
            "{format:?}"
        );
        // `clear_color` picks the Vulkan member by the same rule.
        let value = clear_color(format, color);
        match (uint, sint) {
            (Some(u), None) => assert_eq!(unsafe { value.uint32 }, u, "{format:?}"),
            (None, Some(i)) => assert_eq!(unsafe { value.int32 }, i, "{format:?}"),
            (None, None) => {
                let float = unsafe { value.float32 };
                for (got, want) in float.iter().zip(color) {
                    assert_eq!(got.to_bits(), want.to_bits(), "{format:?}");
                }
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn signed_and_packed_integer_clears_saturate_and_clamp() {
    assert_eq!(
        integer_clear(Format::R10G10B10A2Uint, [2000.9, -3.0, 500.7, 99.0]),
        Some([1023, 0, 500, 3])
    );
    assert_eq!(
        signed_integer_clear(Format::R8Sint, [-200.0, 200.0, -3.9, f32::NAN]),
        Some([-128, 127, -3, 0])
    );
    assert_eq!(
        signed_integer_clear(
            Format::R16Sint,
            [f32::NEG_INFINITY, f32::INFINITY, -32768.0, 32767.9]
        ),
        Some([-32768, 32767, -32768, 32767])
    );
    assert_eq!(
        signed_integer_clear(
            Format::R32Sint,
            [f32::NEG_INFINITY, f32::INFINITY, -7.8, 42.2]
        ),
        Some([i32::MIN, i32::MAX, -7, 42])
    );
}

// ── the A8 rule (F2a) ────────────────────────────────────────────────────────

/// The full native rule, with every feature present.
const ALL_A8: A8Support = A8Support {
    native: TextureUsage {
        sampled: true,
        render_target: true,
        depth_stencil: false,
        unordered_access: true,
        copy_source: true,
        copy_dest: true,
    },
    fallback: false,
};

#[test]
fn the_a8_rule_is_exactly_the_feature_bits() {
    use ash::vk::FormatFeatureFlags as F;
    let all = F::SAMPLED_IMAGE
        | F::SAMPLED_IMAGE_FILTER_LINEAR
        | F::COLOR_ATTACHMENT
        | F::STORAGE_IMAGE
        | F::TRANSFER_SRC
        | F::TRANSFER_DST;
    assert_eq!(a8_support(true, all), ALL_A8);
    // (F2b) Without `maintenance5` nothing is native, and the fallback is the
    // path of every texture within `FALLBACK_USAGE`.
    assert_eq!(
        a8_support(false, all),
        A8Support {
            native: TextureUsage::NONE,
            fallback: true,
        }
    );

    // Each missing feature removes exactly its usage; `sampled` needs both of
    // its features. (F2b) The fallback is set exactly when what is left does
    // not cover `FALLBACK_USAGE`: storage is not in it, so a device without
    // native storage still has no use for the fallback.
    for (feature, usage) in [
        (F::SAMPLED_IMAGE, "sampled"),
        (F::SAMPLED_IMAGE_FILTER_LINEAR, "sampled"),
        (F::COLOR_ATTACHMENT, "render_target"),
        (F::STORAGE_IMAGE, "unordered_access"),
        (F::TRANSFER_SRC, "copy_source"),
        (F::TRANSFER_DST, "copy_dest"),
    ] {
        let rule = a8_support(true, all & !feature);
        let (mut expected, native) = (ALL_A8, rule.native);
        match usage {
            "sampled" => expected.native.sampled = false,
            "render_target" => expected.native.render_target = false,
            "unordered_access" => expected.native.unordered_access = false,
            "copy_source" => expected.native.copy_source = false,
            "copy_dest" => expected.native.copy_dest = false,
            _ => unreachable!(),
        }
        expected.fallback = usage != "unordered_access";
        assert_eq!(rule, expected, "without {feature:?}");
        assert!(!native.depth_stencil);
    }
}

#[test]
fn an_a8_texture_description_takes_the_reported_path() {
    use gantry_host_api::device::Features as HostFeatures;
    use gantry_host_api::resource::{TextureDesc, TextureUsage};

    let mut features = HostFeatures::minimal();
    features.a8 = ALL_A8;
    let desc = |usage| TextureDesc::texture_2d(8, 8, Format::A8Unorm, usage);
    assert_eq!(
        check_texture_desc(&desc(TextureUsage::SAMPLED), &features),
        Ok(ash::vk::Format::A8_UNORM_KHR)
    );
    assert_eq!(
        check_texture_desc(&desc(TextureUsage::RENDER_TARGET), &features),
        Ok(ash::vk::Format::A8_UNORM_KHR)
    );

    // No rule: the first usage neither path carries names the refusal.
    let mut nothing = HostFeatures::minimal();
    nothing.a8 = A8Support::NONE;
    assert_eq!(
        check_texture_desc(&desc(TextureUsage::SAMPLED), &nothing),
        Err(GpuError::Unsupported(
            "texture format usage: A8Unorm sampled"
        ))
    );

    // (F2b) A rule that names the fallback maps a texture it gives that path
    // to `R8_UNORM`, whose byte is the alpha: the one place `R8_UNORM`
    // stands in for A8.
    let mut fallback = HostFeatures::minimal();
    fallback.a8 = A8Support {
        native: TextureUsage::NONE,
        fallback: true,
    };
    assert_eq!(
        check_texture_desc(&desc(TextureUsage::SAMPLED), &fallback),
        Ok(ash::vk::Format::R8_UNORM)
    );
    assert_eq!(
        check_texture_desc(&desc(TextureUsage::RENDER_TARGET), &fallback),
        Ok(ash::vk::Format::R8_UNORM)
    );
    // A multisampled texture only the fallback would otherwise carry is
    // `a8 multisampling`, not a usage name; the native path takes every
    // sample count and leaves the device's limit to answer later.
    let multisampled = TextureDesc {
        sample_count: 4,
        ..desc(TextureUsage::SAMPLED)
    };
    assert_eq!(
        check_texture_desc(&multisampled, &fallback),
        Err(GpuError::Unsupported("a8 multisampling"))
    );
    assert_eq!(
        check_texture_desc(&multisampled, &features),
        Ok(ash::vk::Format::A8_UNORM_KHR)
    );
}

/// (#12) `VK_KHR_portability_subset::multisampleArrayImage`: a multisampled
/// array image is refused by name only when the advertised extension lacks
/// the feature; single-layer/single-sample textures and non-portability
/// devices are unaffected.
#[test]
fn multisample_array_images_follow_the_portability_subset() {
    use crate::context::PortabilitySubset;
    use gantry_host_api::device::Features as HostFeatures;
    use gantry_host_api::resource::{TextureDesc, TextureUsage};

    let mut features = HostFeatures::minimal();
    features.max_array_layers = 8;
    let base = TextureDesc::texture_2d(8, 8, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
    let array_multisample = TextureDesc {
        sample_count: 4,
        ..base.with_layers(2)
    };
    let single_layer = TextureDesc {
        sample_count: 4,
        ..base
    };
    let single_sample = base.with_layers(2);
    let format = ash::vk::Format::R8G8B8A8_UNORM;
    let check = |desc: &TextureDesc, portability: &PortabilitySubset| {
        check_texture_desc_with_portability(desc, &features, portability)
    };

    // Without the extension there is no portability restriction.
    let plain = PortabilitySubset::default();
    assert_eq!(check(&array_multisample, &plain), Ok(format));

    let restricted = PortabilitySubset {
        extension: true,
        ..PortabilitySubset::default()
    };
    assert_eq!(
        check(&array_multisample, &restricted),
        Err(GpuError::Unsupported("multisample array image"))
    );
    assert_eq!(check(&single_layer, &restricted), Ok(format));
    assert_eq!(check(&single_sample, &restricted), Ok(format));

    let allowed = PortabilitySubset {
        multisample_array_image: true,
        ..restricted
    };
    assert_eq!(check(&array_multisample, &allowed), Ok(format));
    // The permissive helper keeps its old no-portability behaviour.
    assert_eq!(
        check_texture_desc(&array_multisample, &features),
        Ok(format)
    );
    // An extension-less value ignores the raw bit.
    assert_eq!(check(&array_multisample, &plain), Ok(format));
}

/// What a hand-built fragment output declares at a location.
#[derive(Clone, Copy)]
struct Out {
    location: u32,
    ty: Kind,
    /// Wrap the type in an array of two, which the scan does not classify.
    array: bool,
    /// Decorate the variable with `Component 1`.
    component: bool,
}

#[derive(Clone, Copy)]
enum Kind {
    Float(u32),
    Uint(u32),
    Sint(u32),
}

fn out(location: u32, ty: Kind) -> Out {
    Out {
        location,
        ty,
        array: false,
        component: false,
    }
}

/// A fragment module that declares exactly `outputs` and returns.
fn fragment(outputs: &[Out]) -> Vec<u32> {
    fragments(&[("main", outputs)])
}

/// The words of a null-terminated entry point name.
fn name_words(name: &str) -> Vec<u32> {
    let mut bytes = name.as_bytes().to_vec();
    bytes.push(0);
    bytes.resize(bytes.len().div_ceil(4) * 4, 0);
    bytes
        .chunks(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

/// A module of fragment entry points, each listing exactly its own `Output`
/// variables as its interface, in order.
fn fragments(entries: &[(&str, &[Out])]) -> Vec<u32> {
    let mut words = vec![0x0723_0203, 0x0001_0500, 0, 0, 0];
    let mut next = 1;
    let mut id = || {
        next += 1;
        next - 1
    };
    let op = |words: &mut Vec<u32>, opcode: u32, operands: &[u32]| {
        words.push(((operands.len() as u32 + 1) << 16) | opcode);
        words.extend_from_slice(operands);
    };
    op(&mut words, 17, &[1]);
    // Every entry point's id, then its variables, so the ids are the order
    // the declarations come in: mains first, then each entry's outputs.
    let mains: Vec<u32> = entries.iter().map(|_| id()).collect();
    let mut declared: Vec<(Out, u32)> = Vec::new();
    for ((name, outputs), &main) in entries.iter().zip(&mains) {
        let variables: Vec<u32> = outputs.iter().map(|_| id()).collect();
        let mut entry = vec![4, main];
        entry.extend(name_words(name));
        entry.extend(&variables);
        op(&mut words, 15, &entry);
        declared.extend(outputs.iter().copied().zip(variables));
    }
    for &(output, variable) in &declared {
        op(&mut words, 71, &[variable, 30, output.location]);
        if output.component {
            op(&mut words, 71, &[variable, 31, 1]);
        }
    }
    let (float, uint, sint) = (id(), id(), id());
    op(&mut words, 22, &[float, 32]);
    op(&mut words, 21, &[uint, 32, 0]);
    op(&mut words, 21, &[sint, 32, 1]);
    for &(output, variable) in &declared {
        let (scalar, count) = match output.ty {
            Kind::Float(count) => (float, count),
            Kind::Uint(count) => (uint, count),
            Kind::Sint(count) => (sint, count),
        };
        let mut value = scalar;
        if count > 1 {
            value = id();
            op(&mut words, 23, &[value, scalar, count]);
        }
        if output.array {
            let length = id();
            op(&mut words, 43, &[uint, length, 2]);
            let array = id();
            op(&mut words, 28, &[array, value, length]);
            value = array;
        }
        let pointer = id();
        op(&mut words, 32, &[pointer, 3, value]);
        op(&mut words, 59, &[pointer, variable, 3]);
    }
    words[3] = next;
    words
}
fn outputs_of(module: &[Out]) -> Vec<Output> {
    Module::scan(&fragment(module)).unwrap().outputs
}

fn check(format: Format, outputs: &[Out]) -> GpuResult<()> {
    let module = Module::scan(&fragment(outputs)).unwrap();
    module.check_outputs("main", &[RenderTargetState::new(format)])
}

const REFUSED: GpuError = GpuError::Unsupported("render target output");

/// RFC 0011 section 6.5: `Module::scan` reads each `Output` variable's
/// location, numeric class and component count.
#[test]
fn the_scan_reads_each_output_s_location_class_and_components() {
    assert_eq!(
        outputs_of(&[
            out(0, Kind::Float(4)),
            out(2, Kind::Uint(1)),
            out(1, Kind::Sint(3)),
            out(3, Kind::Float(1)),
        ]),
        vec![
            Output {
                variable: 2,
                location: 0,
                class: OutputClass::Float,
                components: 4
            },
            Output {
                variable: 3,
                location: 2,
                class: OutputClass::Uint,
                components: 1
            },
            Output {
                variable: 4,
                location: 1,
                class: OutputClass::Sint,
                components: 3
            },
            Output {
                variable: 5,
                location: 3,
                class: OutputClass::Float,
                components: 1
            },
        ]
    );
    // An array, and a variable placed at a `Component`, are not classified.
    let array = Out {
        array: true,
        ..out(0, Kind::Float(4))
    };
    let component = Out {
        component: true,
        ..out(1, Kind::Float(2))
    };
    assert_eq!(outputs_of(&[array, component]), vec![]);
    // No output at all, and the other stages' variables, are not outputs.
    assert_eq!(outputs_of(&[]), vec![]);
}

/// A float output at `R8Uint`, an integer output at a float format, and fewer
/// components than the format writes, are `"render target output"`.
#[test]
fn an_output_the_format_cannot_take_is_refused() {
    // R8Uint and R16Uint take one unsigned component, or more.
    for format in [Format::R8Uint, Format::R16Uint] {
        assert_eq!(check(format, &[out(0, Kind::Uint(1))]), Ok(()));
        assert_eq!(check(format, &[out(0, Kind::Uint(4))]), Ok(()));
        assert_eq!(check(format, &[out(0, Kind::Float(4))]), Err(REFUSED));
        assert_eq!(check(format, &[out(0, Kind::Float(1))]), Err(REFUSED));
        // A signed integer is not the unsigned class either.
        assert_eq!(check(format, &[out(0, Kind::Sint(1))]), Err(REFUSED));
    }
    assert_eq!(
        check(Format::R32Uint, &[out(0, Kind::Float(4))]),
        Err(REFUSED)
    );
    assert_eq!(check(Format::R32Uint, &[out(0, Kind::Uint(1))]), Ok(()));

    // Two components for the two-channel formats.
    for format in [Format::R32G32Float, Format::R16G16Unorm] {
        assert_eq!(check(format, &[out(0, Kind::Float(1))]), Err(REFUSED));
        assert_eq!(check(format, &[out(0, Kind::Float(2))]), Ok(()));
        assert_eq!(check(format, &[out(0, Kind::Float(4))]), Ok(()));
        assert_eq!(check(format, &[out(0, Kind::Uint(2))]), Err(REFUSED));
        assert_eq!(check(format, &[out(0, Kind::Sint(4))]), Err(REFUSED));
    }
    // Three components for `B5G6R5Unorm` (R, G, B).
    for components in 1..3 {
        assert_eq!(
            check(Format::B5G6R5Unorm, &[out(0, Kind::Float(components))]),
            Err(REFUSED),
            "B5G6R5Unorm {components}"
        );
    }
    assert_eq!(
        check(Format::B5G6R5Unorm, &[out(0, Kind::Float(3))]),
        Ok(())
    );
    assert_eq!(
        check(Format::B5G6R5Unorm, &[out(0, Kind::Float(4))]),
        Ok(())
    );
    assert_eq!(
        check(Format::B5G6R5Unorm, &[out(0, Kind::Uint(4))]),
        Err(REFUSED)
    );
    // Four components for `A8Unorm` and `B5G5R5A1Unorm`, whose stored alpha is component 3.
    for format in [Format::A8Unorm, Format::B5G5R5A1Unorm] {
        for components in 1..4 {
            assert_eq!(
                check(format, &[out(0, Kind::Float(components))]),
                Err(REFUSED),
                "{format:?} {components}"
            );
        }
        assert_eq!(check(format, &[out(0, Kind::Float(4))]), Ok(()));
        assert_eq!(check(format, &[out(0, Kind::Uint(4))]), Err(REFUSED));
    }

    // An integer output at a float format that has no count row.
    assert_eq!(
        check(Format::R8G8B8A8Unorm, &[out(0, Kind::Uint(4))]),
        Err(REFUSED)
    );
    assert_eq!(
        check(Format::R8G8B8A8Unorm, &[out(0, Kind::Float(4))]),
        Ok(())
    );
    // The component count of an existing format is not newly checked.
    assert_eq!(
        check(Format::R8G8B8A8Unorm, &[out(0, Kind::Float(1))]),
        Ok(())
    );
}

/// Each target reads the output at its own location; a target with no output
/// keeps today's behaviour, and so does one the scan could not classify.
#[test]
fn each_target_reads_the_output_at_its_own_location() {
    let module = Module::scan(&fragment(&[
        out(0, Kind::Float(4)),
        out(1, Kind::Uint(1)),
        out(2, Kind::Float(1)),
    ]))
    .unwrap();
    let targets = |formats: &[Format]| {
        formats
            .iter()
            .map(|&format| RenderTargetState::new(format))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        module.check_outputs(
            "main",
            &targets(&[Format::R8G8B8A8Unorm, Format::R8Uint, Format::R32Float])
        ),
        Ok(())
    );
    // Swapped: target 1 is float but its output is unsigned, and so on.
    assert_eq!(
        module.check_outputs("main", &targets(&[Format::R8Uint, Format::R8Uint])),
        Err(REFUSED)
    );
    assert_eq!(
        module.check_outputs(
            "main",
            &targets(&[Format::R8G8B8A8Unorm, Format::R8G8B8A8Unorm])
        ),
        Err(REFUSED)
    );
    // The third target writes two components from a one-component output.
    assert_eq!(
        module.check_outputs(
            "main",
            &targets(&[Format::R8G8B8A8Unorm, Format::R8Uint, Format::R32G32Float])
        ),
        Err(REFUSED)
    );
    // A target past the module's outputs has none, and no target at all.
    assert_eq!(
        module.check_outputs(
            "main",
            &targets(&[
                Format::R8G8B8A8Unorm,
                Format::R8Uint,
                Format::R32Float,
                Format::R8Uint
            ])
        ),
        Ok(())
    );
    assert_eq!(module.check_outputs("main", &[]), Ok(()));
    let array = Out {
        array: true,
        ..out(0, Kind::Float(4))
    };
    assert_eq!(check(Format::R8Uint, &[array]), Ok(()));
    // A module with no output variable at all.
    assert_eq!(check(Format::R32G32Float, &[]), Ok(()));
}

/// Review of #194: a module with several entry points checks only the
/// interface of the entry point the pipeline selects. Two fragment entry
/// points write `Location 0` with different classes; each is accepted by its
/// own class of target and refused by the other's, in either order.
#[test]
fn only_the_selected_entry_point_s_outputs_are_checked() {
    let float = [out(0, Kind::Float(4))];
    let uint = [out(0, Kind::Uint(4))];
    for entries in [
        [("float_main", &float[..]), ("uint_main", &uint[..])],
        [("uint_main", &uint[..]), ("float_main", &float[..])],
    ] {
        let module = Module::scan(&fragments(&entries)).unwrap();
        // Both outputs are collected, and each belongs to its entry point.
        assert_eq!(module.outputs.len(), 2);
        let on = |name: &str, format| module.check_outputs(name, &[RenderTargetState::new(format)]);
        for format in [Format::R8G8B8A8Unorm, Format::R32G32Float] {
            assert_eq!(on("float_main", format), Ok(()), "{format:?}");
            assert_eq!(on("uint_main", format), Err(REFUSED), "{format:?}");
        }
        for format in [Format::R8Uint, Format::R16Uint, Format::R32Uint] {
            assert_eq!(on("uint_main", format), Ok(()), "{format:?}");
            assert_eq!(on("float_main", format), Err(REFUSED), "{format:?}");
        }
        // An entry point the module does not have, and a vertex name.
        assert_eq!(
            on("missing", Format::R8Uint),
            Err(GpuError::InvalidArgument("shader entry point"))
        );
    }
    // An entry point that lists no output is not checked against another's,
    // and the entry's name length (word padding) does not shift its interface.
    let none: [Out; 0] = [];
    let module = Module::scan(&fragments(&[
        ("quiet", &none[..]),
        ("a_longer_entry_point_name", &uint[..]),
    ]))
    .unwrap();
    let on = |name: &str, format| module.check_outputs(name, &[RenderTargetState::new(format)]);
    assert_eq!(on("quiet", Format::R8G8B8A8Unorm), Ok(()));
    assert_eq!(on("quiet", Format::R8Uint), Ok(()));
    assert_eq!(on("a_longer_entry_point_name", Format::R8Uint), Ok(()));
    assert_eq!(
        on("a_longer_entry_point_name", Format::R8G8B8A8Unorm),
        Err(REFUSED)
    );
}

#[test]
fn signed_and_unsigned_integer_shader_outputs_match_their_formats() {
    let sint = [out(0, Kind::Sint(4))];
    let uint = [out(0, Kind::Uint(4))];
    let float = [out(0, Kind::Float(4))];
    let module = Module::scan(&fragments(&[
        ("sint_main", &sint[..]),
        ("uint_main", &uint[..]),
        ("float_main", &float[..]),
    ]))
    .unwrap();
    let on = |name: &str, format| module.check_outputs(name, &[RenderTargetState::new(format)]);

    for format in [
        Format::R8Sint,
        Format::R16G16Sint,
        Format::R32Sint,
        Format::R32G32B32A32Sint,
    ] {
        assert_eq!(on("sint_main", format), Ok(()), "{format:?}");
        assert_eq!(on("uint_main", format), Err(REFUSED), "{format:?}");
        assert_eq!(on("float_main", format), Err(REFUSED), "{format:?}");
    }
    for format in [
        Format::R10G10B10A2Uint,
        Format::R8G8Uint,
        Format::R32G32Uint,
    ] {
        assert_eq!(on("uint_main", format), Ok(()), "{format:?}");
        assert_eq!(on("sint_main", format), Err(REFUSED), "{format:?}");
        assert_eq!(on("float_main", format), Err(REFUSED), "{format:?}");
    }
    for format in [
        Format::R8Snorm,
        Format::R16Unorm,
        Format::R10G10B10A2Unorm,
        Format::R16G16B16A16Unorm,
    ] {
        assert_eq!(on("float_main", format), Ok(()), "{format:?}");
        assert_eq!(on("sint_main", format), Err(REFUSED), "{format:?}");
        assert_eq!(on("uint_main", format), Err(REFUSED), "{format:?}");
    }
}
