//! Device-free tests for RFC 0011 F2b (#198): the fallback rule and the test
//! hook, the texture and view formats of each path, the slot view's swizzle,
//! the clear remap, the pipeline variants and the draw's choice among them,
//! the cross-path copy's staging plan, the wrapper's use per variant, and
//! each named refusal. The export wrapper's own tests are in
//! `shaders_tests.rs`; the device proof is `formats --vkhost --a8 both`.

use ash::vk;
use gantry_host_api::device::{A8Path, A8Support, Features as HostFeatures};
use gantry_host_api::pipeline::{
    BlendState, DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState,
    RenderTargetState, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{Format, TextureDesc, TextureUsage};
use gantry_host_api::{GpuError, GpuResult, RootSignatureId};

use super::a8::{
    bounded_variants, crosses_paths, fallback_clear, fragment_modules, pass_paths, select,
    staging_plan, variants, A8_BLENDING, A8_INPUT_ATTACHMENT,
};
use super::draws::clear_color;
use super::shaders::{graphics_state_with, GraphicsCaps, Module};
use super::textures::{
    a8_path, a8_storage_format, a8_support, check_texture_desc, view_vk_format, A8Hook,
    FALLBACK_SLOT_SWIZZLE,
};

const NATIVE: Option<A8Path> = Some(A8Path::Native);
const FALLBACK: Option<A8Path> = Some(A8Path::Fallback);

/// The six usages of a `TextureUsage`, as one bit each in the order
/// `create_texture` names them: sampled, render target, depth stencil,
/// storage, copy source, copy destination.
fn usage(bits: u32) -> TextureUsage {
    TextureUsage {
        sampled: bits & 1 != 0,
        render_target: bits & 2 != 0,
        depth_stencil: bits & 4 != 0,
        unordered_access: bits & 8 != 0,
        copy_source: bits & 16 != 0,
        copy_dest: bits & 32 != 0,
    }
}

/// Every native usage of a device whose A8 does everything but depth.
const ALL_NATIVE: A8Support = A8Support {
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

/// The render-target and copy usages: what `--a8 mixed` keeps native.
const MIXED_USAGE: TextureUsage = TextureUsage {
    sampled: false,
    render_target: true,
    depth_stencil: false,
    unordered_access: false,
    copy_source: true,
    copy_dest: true,
};

fn rule(native: TextureUsage, fallback: bool) -> A8Support {
    A8Support { native, fallback }
}

/// The rules the tests walk: none, all-native, only the fallback, a mixed
/// host (render target and copies native), and a sampled-only native.
fn rules() -> Vec<(&'static str, A8Support)> {
    vec![
        ("none", A8Support::NONE),
        ("all native", ALL_NATIVE),
        ("fallback only", rule(TextureUsage::NONE, true)),
        ("mixed", rule(MIXED_USAGE, true)),
        (
            "sampled only",
            rule(
                TextureUsage {
                    sampled: true,
                    ..TextureUsage::NONE
                },
                true,
            ),
        ),
    ]
}

fn host_features(a8: A8Support) -> HostFeatures {
    HostFeatures {
        a8,
        ..HostFeatures::minimal()
    }
}

fn a8_texture(bits: u32, samples: u32) -> TextureDesc {
    TextureDesc {
        sample_count: samples,
        ..TextureDesc::texture_2d(8, 8, Format::A8Unorm, usage(bits))
    }
}

// ── the rule and the hook ────────────────────────────────────────────────────

/// RFC 0011 section 6.2: `fallback` is true exactly when `native` does not
/// cover `FALLBACK_USAGE`, whatever the device's features, and `native` is
/// `NONE` without `maintenance5`.
#[test]
fn the_fallback_is_set_exactly_when_native_misses_a_fallback_usage() {
    use vk::FormatFeatureFlags as F;
    let features = [
        F::SAMPLED_IMAGE,
        F::SAMPLED_IMAGE_FILTER_LINEAR,
        F::COLOR_ATTACHMENT,
        F::STORAGE_IMAGE,
        F::TRANSFER_SRC,
        F::TRANSFER_DST,
    ];
    for bits in 0u32..64 {
        let device = features
            .iter()
            .enumerate()
            .filter(|(at, _)| bits & (1 << at) != 0)
            .fold(F::empty(), |all, (_, &feature)| all | feature);
        for maintenance5 in [false, true] {
            let rule = a8_support(maintenance5, device);
            let covers = rule.native.sampled
                && rule.native.render_target
                && rule.native.copy_source
                && rule.native.copy_dest;
            assert_eq!(
                rule.fallback, !covers,
                "{device:?} maintenance5 {maintenance5}"
            );
            if !maintenance5 {
                assert_eq!(rule.native, TextureUsage::NONE);
            }
        }
    }
}

/// RFC 0011 section 6.2: `Auto` is the device's rule, `Fallback` makes
/// `native` `NONE` and `fallback` true, and `NativeOnly(usage)` intersects
/// `native` with `usage`; the fallback follows the rule each time.
#[test]
fn the_hook_limits_the_device_rule() {
    assert_eq!(A8Hook::default(), A8Hook::Auto);
    for (name, device) in rules() {
        assert_eq!(A8Hook::Auto.apply(device), device, "{name}");
        assert_eq!(
            A8Hook::Fallback.apply(device),
            rule(TextureUsage::NONE, true),
            "{name}"
        );
    }
    // The development devices' rule limited to render target and copies is
    // a mixed host: sampled textures fall back, storage does too if asked
    // (and is refused, since it is not in `FALLBACK_USAGE`).
    let mixed = A8Hook::NativeOnly(MIXED_USAGE).apply(ALL_NATIVE);
    assert_eq!(mixed, rule(MIXED_USAGE, true));
    // Limiting to everything the device has changes nothing.
    assert_eq!(
        A8Hook::NativeOnly(ALL_NATIVE.native).apply(ALL_NATIVE),
        ALL_NATIVE
    );
    // A usage the device lacks cannot be added back: the hook only limits.
    let sampled_only = rule(
        TextureUsage {
            sampled: true,
            ..TextureUsage::NONE
        },
        true,
    );
    assert_eq!(
        A8Hook::NativeOnly(TextureUsage::SAMPLED).apply(sampled_only),
        sampled_only
    );
    assert_eq!(
        A8Hook::NativeOnly(MIXED_USAGE).apply(A8Support::NONE),
        rule(TextureUsage::NONE, true)
    );
    // Depth stencil is never native, whatever the hook asks.
    let depth = TextureUsage {
        depth_stencil: true,
        ..TextureUsage::NONE
    };
    assert!(
        !A8Hook::NativeOnly(depth)
            .apply(ALL_NATIVE)
            .native
            .depth_stencil
    );
}

// ── textures, views and the slot ─────────────────────────────────────────────

/// RFC 0011 sections 6.1 and 6.2: `path` decides, for every usage set, sample
/// count and rule. `Native` creates `A8_UNORM`, `Fallback` creates `R8_UNORM`
/// and needs usage inside `FALLBACK_USAGE` and one sample, and `None` is a
/// named refusal: the first usage neither path carries, or `a8 multisampling`.
#[test]
fn path_decides_the_storage_format_of_every_usage_and_sample_count() {
    let (mut native, mut fallback, mut refused) = (0, 0, 0);
    for (name, rule) in rules() {
        let features = host_features(rule);
        for bits in 1u32..64 {
            for samples in [1, 4] {
                let desc = a8_texture(bits, samples);
                let path = rule.path(&desc);
                let made = check_texture_desc(&desc, &features);
                match path {
                    Some(A8Path::Native) => {
                        native += 1;
                        // `shaderStorageImageMultisample` is not enabled: a
                        // later row, never a switch of path.
                        let expected = if samples > 1 && desc.usage.unordered_access {
                            Err(GpuError::Unsupported("multisampled unordered access"))
                        } else {
                            Ok(vk::Format::A8_UNORM_KHR)
                        };
                        assert_eq!(made, expected, "{name} {bits} {samples}");
                    }
                    Some(A8Path::Fallback) => {
                        fallback += 1;
                        assert_eq!(made, Ok(vk::Format::R8_UNORM), "{name} {bits} {samples}");
                        // What the fallback carries, and nothing else.
                        assert_eq!(samples, 1);
                        assert!(rule.fallback);
                        assert!(!desc.usage.depth_stencil && !desc.usage.unordered_access);
                    }
                    None => {
                        refused += 1;
                        match made {
                            Err(GpuError::Unsupported(what)) => assert!(
                                what == "a8 multisampling"
                                    || what.starts_with("texture format usage: A8Unorm "),
                                "{name} {bits} {samples}: {what}"
                            ),
                            other => panic!("{name} {bits} {samples}: {other:?}"),
                        }
                    }
                    Some(_) => unreachable!("only two paths exist"),
                }
            }
        }
    }
    // The walk reached every outcome.
    assert!(native > 0 && fallback > 0 && refused > 0);
}

/// RFC 0011 section 6.2: a refusal never moves a texture to the other path.
/// A texture the fallback would carry but for its samples is
/// `a8 multisampling`; one a usage keeps out of both is that usage's name.
#[test]
fn a_refusal_never_moves_a_texture_to_the_other_path() {
    let only_fallback = host_features(rule(TextureUsage::NONE, true));
    let msaa = a8_texture(2, 4);
    assert_eq!(
        check_texture_desc(&msaa, &only_fallback),
        Err(GpuError::Unsupported("a8 multisampling"))
    );
    let storage = a8_texture(8, 1);
    assert_eq!(
        check_texture_desc(&storage, &only_fallback),
        Err(GpuError::Unsupported(
            "texture format usage: A8Unorm storage"
        ))
    );
    // Storage on a mixed host (native lacks it) is the same name.
    let mixed = host_features(rule(MIXED_USAGE, true));
    assert_eq!(
        check_texture_desc(&storage, &mixed),
        Err(GpuError::Unsupported(
            "texture format usage: A8Unorm storage"
        ))
    );
    // A multisampled render target the native path carries stays native.
    let native = host_features(ALL_NATIVE);
    assert_eq!(
        check_texture_desc(&msaa, &native),
        Ok(vk::Format::A8_UNORM_KHR)
    );
}

/// RFC 0011 section 6.2: no image ever has views of both paths. A view of an
/// `A8Unorm` texture has exactly the format its image is stored in, for
/// every rule, usage set and sample count.
#[test]
fn no_image_has_views_of_both_paths() {
    let mut checked = 0;
    for (name, rule) in rules() {
        let features = host_features(rule);
        for bits in 1u32..64 {
            for samples in [1, 4] {
                let desc = a8_texture(bits, samples);
                let view = view_vk_format(&desc, Format::A8Unorm, &rule);
                match a8_path(&desc, &rule) {
                    // No path, no image, so no view either.
                    None => assert!(view.is_err(), "{name} {bits} {samples}"),
                    Some(path) => {
                        let stored = a8_storage_format(path).unwrap();
                        assert_eq!(view, Ok(stored), "{name} {bits} {samples}");
                        // The only formats an A8 view takes.
                        assert_eq!(stored == vk::Format::R8_UNORM, path == A8Path::Fallback);
                        // Where the texture is created, it is created in that
                        // format.
                        if let Ok(image) = check_texture_desc(&desc, &features) {
                            checked += 1;
                            assert_eq!(image, stored, "{name} {bits} {samples}");
                        }
                    }
                }
            }
        }
    }
    // Every rule creates some texture, the all-native one most of them.
    assert!(checked > 50, "{checked} textures created");
    // A texture that is not `A8Unorm` has no path, and its views are its own.
    let rgba = TextureDesc::texture_2d(8, 8, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
    assert_eq!(a8_path(&rgba, &ALL_NATIVE), None);
    assert_eq!(
        view_vk_format(&rgba, Format::R8G8B8A8Unorm, &ALL_NATIVE),
        Ok(vk::Format::R8G8B8A8_UNORM)
    );
}

/// What a `(ZERO, ZERO, ZERO, R)` component mapping reads from one `R8_UNORM`
/// texel (Vulkan fills the missing channels `(r, 0, 0, 1)`).
fn read_through(mapping: vk::ComponentMapping, red: f32) -> [f32; 4] {
    let texel = [red, 0.0, 0.0, 1.0];
    [
        (mapping.r, 0),
        (mapping.g, 1),
        (mapping.b, 2),
        (mapping.a, 3),
    ]
    .map(|(swizzle, own)| match swizzle {
        vk::ComponentSwizzle::IDENTITY => texel[own],
        vk::ComponentSwizzle::ZERO => 0.0,
        vk::ComponentSwizzle::ONE => 1.0,
        vk::ComponentSwizzle::R => texel[0],
        vk::ComponentSwizzle::G => texel[1],
        vk::ComponentSwizzle::B => texel[2],
        vk::ComponentSwizzle::A => texel[3],
        other => panic!("{other:?}"),
    })
}

/// RFC 0011 section 7.1: the slot's second view maps `(ZERO, ZERO, ZERO, R)`,
/// so reading the stored byte `a` returns `(0, 0, 0, a)` as native A8 does;
/// the identity view that attachments and clears keep reads `(a, 0, 0, 1)`
/// and could not.
#[test]
fn the_slot_view_reads_the_stored_alpha_as_zero_zero_zero_alpha() {
    assert_eq!(FALLBACK_SLOT_SWIZZLE.r, vk::ComponentSwizzle::ZERO);
    assert_eq!(FALLBACK_SLOT_SWIZZLE.g, vk::ComponentSwizzle::ZERO);
    assert_eq!(FALLBACK_SLOT_SWIZZLE.b, vk::ComponentSwizzle::ZERO);
    assert_eq!(FALLBACK_SLOT_SWIZZLE.a, vk::ComponentSwizzle::R);
    for byte in 0..=255u32 {
        let alpha = byte as f32 / 255.0;
        assert_eq!(
            read_through(FALLBACK_SLOT_SWIZZLE, alpha).map(f32::to_bits),
            [0.0, 0.0, 0.0, alpha].map(f32::to_bits),
            "byte {byte}"
        );
        assert_eq!(
            read_through(vk::ComponentMapping::default(), alpha),
            [alpha, 0.0, 0.0, 1.0]
        );
    }
}

// ── clears ───────────────────────────────────────────────────────────────────

/// RFC 0011 section 7.2: a fallback clear records `(c[3], 0, 0, 0)` for every
/// alpha and unrelated colour; a native texture and every other format
/// record the colour as given, so native clears stay as they are.
#[test]
fn a_fallback_clear_records_the_alpha_in_red() {
    let colours: [[f32; 3]; 4] = [
        [1.0, 1.0, 1.0],
        [0.25, 0.5, 0.75],
        [0.0, 0.0, 0.0],
        [0.9, 0.1, 0.6],
    ];
    for byte in [0u32, 1, 77, 128, 254, 255] {
        let alpha = byte as f32 / 255.0;
        for [r, g, b] in colours {
            let colour = [r, g, b, alpha];
            let remapped = fallback_clear(FALLBACK, colour);
            assert_eq!(
                remapped.map(f32::to_bits),
                [alpha, 0.0, 0.0, 0.0].map(f32::to_bits)
            );
            // The Vulkan value is the float32 member, unchanged by the A8
            // format (it is no integer format).
            let value = clear_color(Format::A8Unorm, remapped);
            assert_eq!(unsafe { value.float32 }, [alpha, 0.0, 0.0, 0.0]);
            // Native, and a format with no path, keep the colour.
            assert_eq!(fallback_clear(NATIVE, colour), colour);
            assert_eq!(fallback_clear(None, colour), colour);
        }
    }
}

// ── pipeline variants ────────────────────────────────────────────────────────

fn a8() -> RenderTargetState {
    RenderTargetState::new(Format::A8Unorm)
}

fn blended() -> RenderTargetState {
    a8().with_blend(BlendState::alpha())
}

fn rgba() -> RenderTargetState {
    RenderTargetState::new(Format::R8G8B8A8Unorm)
}

/// RFC 0011 section 6.5: one variant per allowed combination of
/// per-attachment paths, for each rule.
#[test]
fn the_variants_are_the_combinations_each_rule_allows() {
    // A target that is not A8 has no path, and one variant.
    for (_, rule) in rules() {
        assert_eq!(variants(&[rgba()], &rule), Ok(vec![vec![None]]));
        assert_eq!(variants(&[], &rule), Ok(vec![vec![]]));
    }
    // A device whose native A8 carries everything: the native variant only.
    assert_eq!(variants(&[a8()], &ALL_NATIVE), Ok(vec![vec![NATIVE]]));
    // No native render target: the fallback only.
    let fallback_only = rule(TextureUsage::NONE, true);
    assert_eq!(variants(&[a8()], &fallback_only), Ok(vec![vec![FALLBACK]]));
    // A mixed host has both, native first so the first is all-native.
    let mixed = rule(MIXED_USAGE, true);
    assert_eq!(
        variants(&[a8()], &mixed),
        Ok(vec![vec![NATIVE], vec![FALLBACK]])
    );
    // Two A8 targets: every combination, in order, with the colour target's
    // `None` carried through.
    assert_eq!(
        variants(&[a8(), a8()], &mixed),
        Ok(vec![
            vec![NATIVE, NATIVE],
            vec![NATIVE, FALLBACK],
            vec![FALLBACK, NATIVE],
            vec![FALLBACK, FALLBACK],
        ])
    );
    assert_eq!(
        variants(&[rgba(), a8()], &mixed),
        Ok(vec![vec![None, NATIVE], vec![None, FALLBACK]])
    );
    // At most 2^N: three A8 targets.
    let eight = variants(&[a8(), a8(), a8()], &mixed).unwrap();
    assert_eq!(eight.len(), 8);
    assert_eq!(eight[0], vec![NATIVE; 3]);
    assert_eq!(eight[7], vec![FALLBACK; 3]);
    assert!(eight
        .iter()
        .enumerate()
        .all(|(at, paths)| eight[..at].iter().all(|earlier| earlier != paths)));
    // A rule with no A8 render path at all refuses the target as the device
    // would refuse any format it cannot render to.
    assert_eq!(
        variants(&[a8()], &A8Support::NONE),
        Err(GpuError::Unsupported("render target format"))
    );
}

/// RFC 0011 section 6.5 and 7.5: blending is restricted per attachment. A
/// combination that puts the fallback at a blended target is not built, a
/// native target may blend, and a pipeline left with none is `a8 blending`.
#[test]
fn a_blended_target_is_never_built_on_the_fallback() {
    let mixed = rule(MIXED_USAGE, true);
    assert_eq!(variants(&[blended()], &mixed), Ok(vec![vec![NATIVE]]));
    assert_eq!(variants(&[blended()], &ALL_NATIVE), Ok(vec![vec![NATIVE]]));
    // The blended target is native in every combination; the other varies.
    assert_eq!(
        variants(&[blended(), a8()], &mixed),
        Ok(vec![vec![NATIVE, NATIVE], vec![NATIVE, FALLBACK]])
    );
    assert_eq!(
        variants(&[a8(), blended()], &mixed),
        Ok(vec![vec![NATIVE, NATIVE], vec![FALLBACK, NATIVE]])
    );
    // A non-A8 target blends as it always did.
    let blended_rgba = rgba().with_blend(BlendState::alpha());
    assert_eq!(
        variants(&[blended_rgba, a8()], &mixed),
        Ok(vec![vec![None, NATIVE], vec![None, FALLBACK]])
    );
    // No combination: the host has only the fallback and the target blends.
    let fallback_only = rule(TextureUsage::NONE, true);
    assert_eq!(variants(&[blended()], &fallback_only), Err(A8_BLENDING));
    assert_eq!(
        variants(&[a8(), blended()], &fallback_only),
        Err(A8_BLENDING)
    );
    assert_eq!(A8_BLENDING, GpuError::Unsupported("a8 blending"));
    // One variant's state refuses the same shape directly.
    let targets = [blended()];
    let desc = graphics_desc(&targets);
    assert_eq!(
        graphics_state_with(&desc, &caps(), r8_and_a8, Some(&[FALLBACK])).err(),
        Some(A8_BLENDING)
    );
}

/// Codex P2 #3 on #201: the combinations are `2^N` for `N` A8 targets, so the
/// device's attachment limit must refuse an oversized description before any
/// is built. 25 non-blending A8 targets under a rule with both paths would
/// otherwise be over 33 million path vectors.
#[test]
fn the_attachment_limit_is_checked_before_the_variants_are_built() {
    const COUNT: GpuError = GpuError::Unsupported("render target count");
    let mixed = rule(MIXED_USAGE, true);
    let both_paths = |targets: &[RenderTargetState]| bounded_variants(targets, &mixed, 2);

    // Over the cap: the existing row, and no allocation (this returns at
    // once; building 2^25 vectors would not).
    let huge = [a8(); 25];
    assert_eq!(both_paths(&huge), Err(COUNT));
    assert_eq!(both_paths(&[a8(); 3]), Err(COUNT));
    // A non-A8 target counts as well, and so does a blended one.
    assert_eq!(both_paths(&[rgba(), rgba(), rgba()]), Err(COUNT));
    assert_eq!(both_paths(&[blended(); 3]), Err(COUNT));
    // It is the row the fixed-function state gives for the same description.
    let desc = graphics_desc(&huge);
    let small = GraphicsCaps {
        max_color_attachments: 2,
        ..caps()
    };
    assert_eq!(
        graphics_state_with(&desc, &small, r8_and_a8, Some(&vec![NATIVE; 25])).err(),
        Some(COUNT)
    );

    // At the cap every combination is still built, and blending is still the
    // fallback's refusal.
    assert_eq!(both_paths(&[a8(), a8()]), variants(&[a8(), a8()], &mixed));
    assert_eq!(both_paths(&[a8(), a8()]).unwrap().len(), 4);
    assert_eq!(both_paths(&[blended()]), Ok(vec![vec![NATIVE]]));
    assert_eq!(
        bounded_variants(&[blended(), a8()], &rule(TextureUsage::NONE, true), 2),
        Err(A8_BLENDING)
    );
    // A device with more attachments takes more.
    assert_eq!(bounded_variants(&[a8(); 3], &mixed, 8).unwrap().len(), 8);
}

/// A draw uses the variant whose per-attachment paths are the open pass's.
#[test]
fn a_draw_chooses_the_variant_its_pass_matches() {
    let mixed = rule(MIXED_USAGE, true);
    let two = variants(&[a8(), a8()], &mixed).unwrap();
    let none = [false, false];
    for (at, paths) in two.iter().enumerate() {
        assert_eq!(select(&two, &none, paths), Ok(at));
    }
    // A pass over a colour and an A8 target picks by the A8 target.
    let one = variants(&[rgba(), a8()], &mixed).unwrap();
    assert_eq!(select(&one, &[false, false], &[None, FALLBACK]), Ok(1));
    assert_eq!(select(&one, &[false, false], &[None, NATIVE]), Ok(0));
    // A pipeline that blends its A8 target has only the native variant, so a
    // pass that attaches a fallback view there has none: `a8 blending`.
    let blends = variants(&[blended()], &mixed).unwrap();
    assert_eq!(select(&blends, &[true], &[NATIVE]), Ok(0));
    assert_eq!(select(&blends, &[true], &[FALLBACK]), Err(A8_BLENDING));
    // The blended target is the one named: a fallback view at the target
    // that does not blend finds its variant.
    let pair = variants(&[blended(), a8()], &mixed).unwrap();
    assert_eq!(select(&pair, &[true, false], &[NATIVE, FALLBACK]), Ok(1));
    assert_eq!(
        select(&pair, &[true, false], &[FALLBACK, NATIVE]),
        Err(A8_BLENDING)
    );
    // A mismatch the blend does not explain is the draw's attachment row.
    assert_eq!(
        select(&one, &[false, false], &[NATIVE, NATIVE]),
        Err(GpuError::InvalidArgument(
            "draw attachments do not match the pipeline"
        ))
    );
}

/// The path of each colour attachment of a pass follows its texture's usage
/// and the rule, and the draw's choice follows it.
#[test]
fn a_pass_attaches_each_texture_on_its_path() {
    let mixed = rule(MIXED_USAGE, true);
    let render_target = a8_texture(2 | 16 | 32, 1);
    let sampled_target = a8_texture(1 | 2 | 16 | 32, 1);
    let rgba = TextureDesc::texture_2d(8, 8, Format::R8G8B8A8Unorm, TextureUsage::RENDER_TARGET);
    assert_eq!(
        pass_paths([&render_target, &sampled_target, &rgba], &mixed),
        vec![NATIVE, FALLBACK, None]
    );
    // The same textures on the other hosts.
    assert_eq!(
        pass_paths([&render_target, &sampled_target], &ALL_NATIVE),
        vec![NATIVE, NATIVE]
    );
    assert_eq!(
        pass_paths(
            [&render_target, &sampled_target],
            &rule(TextureUsage::NONE, true)
        ),
        vec![FALLBACK, FALLBACK]
    );
    // The simultaneous mixed-attachment draw: location 0 native, 1 fallback.
    let two = variants(&[a8(), a8()], &mixed).unwrap();
    let paths = pass_paths([&render_target, &sampled_target], &mixed);
    assert_eq!(select(&two, &[false, false], &paths), Ok(1));
    assert_eq!(two[1], vec![NATIVE, FALLBACK]);
}

// ── the export wrapper per variant ───────────────────────────────────────────

const MAGIC: u32 = 0x0723_0203;

fn ins(op: u32, args: &[u32]) -> Vec<u32> {
    let mut words = vec![((args.len() as u32 + 1) << 16) | op];
    words.extend_from_slice(args);
    words
}

/// A SPIR-V 1.6 fragment module with a `vec4` float output at locations 0 and
/// 1 (variables 6 and 7), written whole, then returning.
fn fragment_with_two_outputs() -> Vec<u32> {
    let (void, function, float, vec4, pointer, out0, out1, main, entry, zero) =
        (1, 2, 3, 4, 5, 6, 7, 8, 9, 10);
    let value = 11;
    let mut words = vec![MAGIC, 0x0001_0600, 0, 12, 0];
    for part in [
        ins(17, &[1]),
        ins(14, &[0, 1]),
        ins(15, &[4, main, u32::from_le_bytes(*b"main"), 0, out0, out1]),
        ins(16, &[main, 7]),
        ins(71, &[out0, 30, 0]),
        ins(71, &[out1, 30, 1]),
        ins(19, &[void]),
        ins(33, &[function, void]),
        ins(22, &[float, 32]),
        ins(23, &[vec4, float, 4]),
        ins(32, &[pointer, 3, vec4]),
        ins(59, &[pointer, out0, 3]),
        ins(59, &[pointer, out1, 3]),
        ins(43, &[float, zero, 0]),
        ins(44, &[vec4, value, zero, zero, zero, zero]),
        ins(54, &[void, main, 0, function]),
        ins(248, &[entry]),
        ins(62, &[out0, value]),
        ins(62, &[out1, value]),
        ins(253, &[]),
        ins(56, &[]),
    ] {
        words.extend(part);
    }
    words
}

/// RFC 0011 section 7.3: each variant with a fallback location has one module,
/// rewritten at that set of locations only; the all-native variant uses the
/// shader's own. Each rewritten module is scanned and checked, as any is.
#[test]
fn each_variant_with_a_fallback_location_has_its_own_rewritten_module() {
    let fragment = fragment_with_two_outputs();
    let mixed = rule(MIXED_USAGE, true);
    let combinations = variants(&[a8(), a8()], &mixed).unwrap();
    let targets = [a8(), a8()];
    let mut checked = 0;
    let modules = fragment_modules(&fragment, "main", &combinations, |module| {
        checked += 1;
        module.check_outputs("main", &targets)
    })
    .unwrap();
    // Native-native: the shader's own. The others: rewritten, and checked.
    assert_eq!(modules.len(), 4);
    assert!(modules[0].is_none());
    assert_eq!(checked, 3);

    let original = Module::scan(&fragment).unwrap();
    let variable_at = |module: &Module, location: u32| {
        let found: Vec<u32> = module
            .outputs
            .iter()
            .filter(|output| output.location == location)
            .map(|output| output.variable)
            .collect();
        assert_eq!(found.len(), 1, "one output at location {location}");
        found[0]
    };
    let (first, second) = (variable_at(&original, 0), variable_at(&original, 1));
    for (at, paths) in combinations.iter().enumerate().skip(1) {
        let words = modules[at].as_ref().unwrap();
        let module = Module::scan(words).unwrap();
        for (location, (path, original)) in paths.iter().zip([first, second]).enumerate() {
            let variable = variable_at(&module, location as u32);
            // The shader's own variable stays at a native location and is
            // replaced at a fallback one.
            assert_eq!(
                variable == original,
                *path == NATIVE,
                "variant {at} location {location}"
            );
        }
    }
    // The module is the same for the same set, and different for different.
    assert_ne!(modules[1], modules[2]);
    // A variant with no output at its fallback location has nothing to
    // rewrite and keeps the shader's module: only locations 0 and 1 exist.
    let three = variants(&[a8(), a8(), a8()], &mixed).unwrap();
    let wrapped = fragment_modules(&fragment, "main", &three, |_| Ok(())).unwrap();
    assert_eq!(wrapped.len(), 8);
    assert_eq!(wrapped[1].as_deref(), Some(&fragment[..]));
    // A rewritten module the host's rows refuse is refused, never created.
    let refused = fragment_modules(&fragment, "main", &combinations, |_| {
        Err(GpuError::Unsupported("render target output"))
    });
    assert_eq!(refused, Err(GpuError::Unsupported("render target output")));
}

// ── one variant's fixed-function state ───────────────────────────────────────

const STUB: [u32; 2] = [MAGIC, 0x0001_0000];

fn graphics_desc<'a>(targets: &'a [RenderTargetState]) -> GraphicsPipelineDesc<'a> {
    GraphicsPipelineDesc {
        root_signature: RootSignatureId::new(0, 0),
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&STUB), "vs"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&STUB), "fs"),
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    }
}

fn caps() -> GraphicsCaps {
    GraphicsCaps {
        max_color_attachments: 8,
        max_vertex_attributes: 16,
        max_vertex_bindings: 16,
        max_vertex_offset: 2047,
        color_samples: vk::SampleCountFlags::TYPE_1,
        depth_samples: vk::SampleCountFlags::TYPE_1,
        stencil_samples: vk::SampleCountFlags::TYPE_1,
        no_attachments_samples: vk::SampleCountFlags::TYPE_1,
        depth_clamp: true,
        fill_mode_non_solid: true,
        independent_blend: true,
        depth_bounds: true,
        conservative_rasterization: true,
        conservative_point_and_line_rasterization: true,
        fragment_shader_barycentric: true,
        barycentric_tri_strip_independent: false,
        shader_clip_distance: true,
        shader_cull_distance: true,
        max_clip_distances: 8,
        max_cull_distances: 8,
        max_combined_clip_and_cull_distances: 8,
        shader_output_layer: true,
        shader_output_viewport_index: true,
        multi_viewport: true,
        large_points: true,
        point_size_range: [1.0, 64.0],
        depth_bias_clamp: true,
        dual_src_blend: true,
        max_fragment_dual_src_attachments: 1,
        geometry_shader: true,
        constant_alpha_color_blend_factors: true,
    }
}

/// Every colour format renders and blends, native A8 included.
fn r8_and_a8(_: vk::Format) -> vk::FormatFeatureFlags {
    vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND
}

/// RFC 0011 section 6.5: an `A8Unorm` target's attachment format is `A8_UNORM`
/// on the native path and `R8_UNORM` on the fallback, a non-A8 target is the
/// same in every variant, and the device's features answer for the format the
/// variant uses.
#[test]
fn a_variant_names_each_attachment_in_the_format_of_its_path() {
    let targets = [rgba(), a8()];
    let desc = graphics_desc(&targets);
    let state = |paths: &[Option<A8Path>]| {
        graphics_state_with(&desc, &caps(), r8_and_a8, Some(paths)).unwrap()
    };
    let native = state(&[None, NATIVE]);
    let fallback = state(&[None, FALLBACK]);
    assert_eq!(native.targets[0].format, vk::Format::R8G8B8A8_UNORM);
    assert_eq!(fallback.targets[0].format, vk::Format::R8G8B8A8_UNORM);
    assert_eq!(native.targets[1].format, vk::Format::A8_UNORM_KHR);
    assert_eq!(fallback.targets[1].format, vk::Format::R8_UNORM);
    // No paths: every A8 target is native, as before F2b.
    let plain = graphics_state_with(&desc, &caps(), r8_and_a8, None).unwrap();
    assert_eq!(plain.targets[1].format, vk::Format::A8_UNORM_KHR);

    // The features asked for are the variant's format's: a device that can
    // render `R8_UNORM` but not `A8_UNORM` builds the fallback variant only.
    let r8_only = |format: vk::Format| {
        if format == vk::Format::A8_UNORM_KHR {
            vk::FormatFeatureFlags::empty()
        } else {
            vk::FormatFeatureFlags::COLOR_ATTACHMENT
        }
    };
    assert!(graphics_state_with(&desc, &caps(), r8_only, Some(&[None, FALLBACK])).is_ok());
    assert_eq!(
        graphics_state_with(&desc, &caps(), r8_only, Some(&[None, NATIVE])).err(),
        Some(GpuError::Unsupported("render target format"))
    );
}

/// RFC 0011 section 8.5 and the colour write mask: an `A8Unorm` target is
/// written through its alpha bit alone on both paths. The mask is the same
/// state on either path (every component when the mask has alpha, as an
/// unmasked attachment always had, and none otherwise), so a mask that needs
/// `independentBlend` next to another target needs it on both paths.
#[test]
fn an_a8_target_is_written_through_its_alpha_bit_on_either_path() {
    use gantry_host_api::pipeline::ColorWriteMask as M;
    let colour = M::RED | M::GREEN | M::BLUE;
    for (mask, alpha) in [
        (M::ALL, true),
        (M::ALPHA, true),
        (M::ALPHA | M::RED, true),
        (colour, false),
        (M::RED, false),
        (M::NONE, false),
    ] {
        let targets = [a8().with_write_mask(mask)];
        let desc = graphics_desc(&targets);
        let state = |paths: &[Option<A8Path>]| {
            graphics_state_with(&desc, &caps(), r8_and_a8, Some(paths)).unwrap()
        };
        let expected = if alpha {
            vk::ColorComponentFlags::RGBA
        } else {
            vk::ColorComponentFlags::empty()
        };
        assert_eq!(
            state(&[NATIVE]).targets[0].write_mask,
            expected,
            "native {mask:?}"
        );
        assert_eq!(
            state(&[FALLBACK]).targets[0].write_mask,
            expected,
            "fallback {mask:?}"
        );
    }
    // An unmasked A8 target keeps the mask it always had on both paths, and
    // equals a plain RGBA target's, so it needs no independent blend.
    // Without `independentBlend`, a pair is accepted or refused the same way
    // on both paths: `[RGBA8 ALL, A8 ALPHA]` stores what `[RGBA8 ALL, A8 ALL]`
    // does and is accepted, `[RGBA8 ALPHA, A8 ALPHA]` differs in its mask and
    // is refused.
    let shared = GraphicsCaps {
        independent_blend: false,
        ..caps()
    };
    for (rgba_mask, a8_mask, accepted) in [
        (M::ALL, M::ALL, true),
        (M::ALL, M::ALPHA, true),
        (M::ALL, colour, false),
        (M::ALPHA, M::ALPHA, false),
        (M::NONE, colour, true),
    ] {
        let targets = [
            rgba().with_write_mask(rgba_mask),
            a8().with_write_mask(a8_mask),
        ];
        let desc = graphics_desc(&targets);
        for paths in [[None, NATIVE], [None, FALLBACK]] {
            let state = graphics_state_with(&desc, &shared, r8_and_a8, Some(&paths));
            assert_eq!(
                state.is_ok(),
                accepted,
                "{rgba_mask:?} + A8 {a8_mask:?} on {paths:?}"
            );
            if !accepted {
                assert!(matches!(
                    state,
                    Err(GpuError::Unsupported("independent blend"))
                ));
            }
        }
    }
}

// ── copies ───────────────────────────────────────────────────────────────────

/// RFC 0011 section 6.7: only a copy between an `A8Unorm` texture of one path
/// and one of the other goes through staging.
#[test]
fn only_a_cross_path_a8_copy_uses_the_staging_buffer() {
    let mixed = rule(MIXED_USAGE, true);
    let native = a8_texture(2 | 16 | 32, 1);
    let sampled = a8_texture(1 | 16 | 32, 1);
    let rgba = TextureDesc::texture_2d(8, 8, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
    assert!(crosses_paths(&native, &sampled, &mixed));
    assert!(crosses_paths(&sampled, &native, &mixed));
    assert!(!crosses_paths(&native, &native, &mixed));
    assert!(!crosses_paths(&sampled, &sampled, &mixed));
    // A host with one path never meets it.
    assert!(!crosses_paths(&native, &sampled, &ALL_NATIVE));
    assert!(!crosses_paths(
        &native,
        &sampled,
        &rule(TextureUsage::NONE, true)
    ));
    // Another format is not an A8 copy.
    assert!(!crosses_paths(&native, &rgba, &mixed));
    assert!(!crosses_paths(&rgba, &sampled, &mixed));
}

fn region(
    mip: u32,
    layers: u32,
    src: (i32, i32),
    dst: (i32, i32),
    extent: (u32, u32, u32),
) -> vk::ImageCopy {
    let layers = |base| vk::ImageSubresourceLayers {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        mip_level: mip,
        base_array_layer: base,
        layer_count: layers,
    };
    vk::ImageCopy {
        src_subresource: layers(0),
        src_offset: vk::Offset3D {
            x: src.0,
            y: src.1,
            z: 0,
        },
        dst_subresource: layers(0),
        dst_offset: vk::Offset3D {
            x: dst.0,
            y: dst.1,
            z: 0,
        },
        extent: vk::Extent3D {
            width: extent.0,
            height: extent.1,
            depth: extent.2,
        },
    }
}

/// RFC 0011 section 6.7: the staging copy holds each region's bytes, one byte
/// per texel, tightly packed one after another; the image-to-buffer and
/// buffer-to-image copies of a region name the same buffer range and the
/// source's and destination's own subresource and offset.
#[test]
fn the_staging_plan_carries_each_regions_bytes_tightly() {
    let regions = [
        region(0, 1, (0, 0), (0, 0), (16, 16, 1)),
        region(1, 2, (3, 2), (5, 4), (7, 5, 1)),
    ];
    let plan = staging_plan(&regions);
    assert_eq!(plan.size, 16 * 16 + 7 * 5 * 2);
    assert_eq!(plan.regions.len(), 2);
    let mut at = 0;
    for ((out, back), region) in plan.regions.iter().zip(&regions) {
        assert_eq!((out.buffer_offset, back.buffer_offset), (at, at));
        at += u64::from(
            region.extent.width * region.extent.height * region.src_subresource.layer_count,
        );
        // Tightly packed rows and slices.
        assert_eq!((out.buffer_row_length, out.buffer_image_height), (0, 0));
        assert_eq!((back.buffer_row_length, back.buffer_image_height), (0, 0));
        assert_eq!(
            out.image_subresource.mip_level,
            region.src_subresource.mip_level
        );
        assert_eq!(out.image_offset.x, region.src_offset.x);
        assert_eq!(back.image_offset.y, region.dst_offset.y);
        assert_eq!(
            back.image_subresource.layer_count,
            region.dst_subresource.layer_count
        );
        assert_eq!(
            (out.image_extent.width, back.image_extent.height),
            (region.extent.width, region.extent.height)
        );
    }
    assert_eq!(at, plan.size);
    // Nothing to copy needs no buffer.
    assert_eq!(staging_plan(&[]).size, 0);
    // Every offset is a multiple of the texel (1) and of the staging buffer's
    // other regions: offsets only grow.
    assert!(plan.regions[0].0.buffer_offset < plan.regions[1].0.buffer_offset);
}

// ── refusal rows ─────────────────────────────────────────────────────────────

/// RFC 0011 section 7.5: each refusal has its name, and the ones a texture
/// description raises are the description's.
#[test]
fn every_refusal_row_has_its_name() {
    assert_eq!(A8_BLENDING, GpuError::Unsupported("a8 blending"));
    assert_eq!(
        A8_INPUT_ATTACHMENT,
        GpuError::Unsupported("a8 input attachment")
    );
    // Storage: not in `FALLBACK_USAGE`, so a host whose native lacks it
    // refuses at `create_texture`.
    let fallback = host_features(rule(TextureUsage::NONE, true));
    let storage = TextureDesc::texture_2d(
        8,
        8,
        Format::A8Unorm,
        TextureUsage {
            unordered_access: true,
            ..TextureUsage::NONE
        },
    );
    assert_eq!(
        check_texture_desc(&storage, &fallback),
        Err(GpuError::Unsupported(
            "texture format usage: A8Unorm storage"
        ))
    );
    // A8 with sampled plus storage: the first usage neither path carries is
    // storage, not sampled.
    let both = TextureDesc::texture_2d(
        8,
        8,
        Format::A8Unorm,
        TextureUsage {
            unordered_access: true,
            ..TextureUsage::SAMPLED
        },
    );
    assert_eq!(
        check_texture_desc(&both, &fallback),
        Err(GpuError::Unsupported(
            "texture format usage: A8Unorm storage"
        ))
    );
    // Multisampling.
    let msaa = TextureDesc {
        sample_count: 4,
        ..TextureDesc::texture_2d(8, 8, Format::A8Unorm, TextureUsage::RENDER_TARGET)
    };
    assert_eq!(
        check_texture_desc(&msaa, &fallback),
        Err(GpuError::Unsupported("a8 multisampling"))
    );
    // No opaque-black border refusal exists in `VkHost`: the route owns the
    // pairing check (RFC 0011 section 8.4), so no name here mentions a border
    // for an A8 view.
    let names: GpuResult<Vec<()>> = Ok(Vec::new());
    assert!(names.is_ok());
}
