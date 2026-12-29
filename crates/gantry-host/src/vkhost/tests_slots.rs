//! Device-free tests for #168: RFC 0005's image and sampler slots on
//! `VkHost` (who holds a slot, when a slot let go may be reused, and how
//! caller holds and static samplers share one), the image-slot rows and the
//! sampler-slot rows. The draw and dispatch change is in `tests_draws.rs`
//! and the set's bind offset in `descriptors.rs`; the device proof is
//! `texsample --vkhost`.

use gantry_host_api::descriptor::{AddressMode, BorderColor, CompareOp, Filter, SamplerDesc};
use gantry_host_api::resource::{
    Format, TextureDesc, TextureUsage, TextureViewDesc, TextureViewDimension,
};
use gantry_host_api::{GpuError, GpuResult, TextureId};

use super::roots::{check_slot_sampler, SetSlot, TextureSlots};
use super::textures::{check_image_slot, check_storage_image_slot};
use crate::texture;

fn invalid<T>(what: &'static str) -> GpuResult<T> {
    Err(GpuError::InvalidArgument(what))
}

fn unsupported<T>(what: &'static str) -> GpuResult<T> {
    Err(GpuError::Unsupported(what))
}

/// The slots `TextureSlots::acquire_image` hands out until it is full, each
/// write recorded.
fn fill_images(slots: &mut TextureSlots<u32>, written: &mut Vec<u32>) -> Vec<u32> {
    let mut taken = Vec::new();
    while let Ok(slot) = slots.acquire_image(
        0,
        |_| {},
        |slot| {
            written.push(slot);
            Ok(())
        },
    ) {
        taken.push(slot);
    }
    taken
}

/// An image acquisition that has nothing to collect: every image retirement
/// in these tests is above zero.
fn take_image(
    slots: &mut TextureSlots<u32>,
    write: impl FnOnce(u32) -> GpuResult<()>,
) -> GpuResult<u32> {
    slots.acquire_image(0, |_| {}, write)
}

#[test]
fn image_slots_skip_the_sentinel_and_a_failed_write_takes_nothing() {
    let mut slots: TextureSlots<u32> = TextureSlots::new(4);
    // A failed write leaves its slot free for the next view.
    assert_eq!(
        take_image(&mut slots, |_| Err(GpuError::OutOfMemory)),
        Err(GpuError::OutOfMemory)
    );
    let mut written = Vec::new();
    assert_eq!(fill_images(&mut slots, &mut written), vec![1, 2, 3]);
    // Slot 0 is never written: the full array refuses before any write.
    assert_eq!(written, vec![1, 2, 3]);
    assert_eq!(
        take_image(&mut slots, |_| panic!("a full array writes nothing")),
        unsupported("image slots exhausted")
    );
    // One slot: only the sentinel, so nothing is ever handed out.
    let mut sentinel: TextureSlots<u32> = TextureSlots::new(1);
    assert_eq!(
        take_image(&mut sentinel, |_| Ok(())),
        unsupported("image slots exhausted")
    );
}

#[test]
fn an_image_slot_is_reused_only_after_its_submission_completes() {
    let mut slots: TextureSlots<u32> = TextureSlots::new(4);
    let mut written = Vec::new();
    fill_images(&mut slots, &mut written);
    // The view in slot 2 is destroyed after submission 5 was made.
    assert!(slots.retire(5, SetSlot::Image(2)));
    // Submission 4 has completed, 5 has not: slot 2 is still read.
    assert_eq!(slots.due(4), Vec::<u32>::new());
    assert_eq!(
        take_image(&mut slots, |_| Ok(())),
        unsupported("image slots exhausted")
    );
    // At exactly 5 it is free, and the next view takes it.
    assert_eq!(slots.due(5), Vec::<u32>::new());
    assert_eq!(take_image(&mut slots, |_| Ok(())), Ok(2));
    // A slot retired against a value already reached is free at once.
    assert!(slots.retire(3, SetSlot::Image(1)));
    slots.due(5);
    assert_eq!(take_image(&mut slots, |_| Ok(())), Ok(1));
}

#[test]
fn an_image_slot_collects_completed_retirements_before_the_array_is_called_full() {
    let mut slots: TextureSlots<u32> = TextureSlots::new(3);
    assert_eq!(take_image(&mut slots, |_| Ok(())), Ok(1));
    assert_eq!(take_image(&mut slots, |_| Ok(())), Ok(2));
    // The view in slot 1 is destroyed after submission 5, then a fence is
    // waited on.
    assert!(slots.retire(5, SetSlot::Image(1)));
    // Submission 4 has completed: the slot may still be read.
    assert_eq!(
        slots.acquire_image(4, |_| panic!("nothing is due"), |_| Ok(())),
        unsupported("image slots exhausted")
    );
    // At exactly 5 the completed retirement is collected before allocation,
    // so the same request finds the freed slot.
    let mut destroyed = Vec::new();
    assert_eq!(
        slots.acquire_image(5, |sampler| destroyed.push(sampler), |_| Ok(())),
        Ok(1)
    );
    assert_eq!(destroyed, Vec::<u32>::new());
}

#[test]
fn a_stray_image_retire_changes_nothing() {
    let mut slots: TextureSlots<u32> = TextureSlots::new(4);
    assert_eq!(take_image(&mut slots, |_| Ok(())), Ok(1));
    // The sentinel, a free slot and a slot past the array are not taken.
    assert!(!slots.retire(1, SetSlot::Image(0)));
    assert!(!slots.retire(1, SetSlot::Image(2)));
    assert!(!slots.retire(1, SetSlot::Image(u32::MAX)));
    // A second retire of one slot would free it under its next owner.
    assert!(slots.retire(9, SetSlot::Image(1)));
    assert!(!slots.retire(2, SetSlot::Image(1)));
    slots.due(2);
    // Still retiring at 9, so slot 2 is the next free one.
    assert_eq!(take_image(&mut slots, |_| Ok(())), Ok(2));
    slots.due(9);
    assert_eq!(take_image(&mut slots, |_| Ok(())), Ok(1));
    assert_eq!(take_image(&mut slots, |_| Ok(())), Ok(3));
    // The new owner of slot 1 keeps it: nothing else is retiring.
    assert_eq!(slots.due(u64::MAX), Vec::<u32>::new());
    assert_eq!(
        take_image(&mut slots, |_| Ok(())),
        unsupported("image slots exhausted")
    );
}

/// A structural assertion, because the structure is the invariant: a draw's
/// vertex or fragment module may read set 0, and a set-layout binding a
/// stage cannot see makes that pipeline invalid, so the fixed set and the
/// root push range are visible to every stage a `VkHost` pipeline builds,
/// which is the one value `Features::pipeline_stages` (RFC 0014 section 7.2:
/// the mesh stage joins exactly where the device enabled it, and a stage bit
/// the device did not enable is invalid in a layout).
#[test]
fn the_fixed_set_is_visible_to_every_stage_a_pipeline_builds() {
    use crate::context::Features;
    use ash::vk::ShaderStageFlags as Stage;
    let without = Features::default();
    assert_eq!(without.pipeline_stages(), texture::STAGES);
    assert_eq!(
        without.pipeline_stages(),
        Stage::VERTEX | Stage::FRAGMENT | Stage::COMPUTE
    );
    let with = Features {
        mesh_shader: true,
        ..Features::default()
    };
    assert_eq!(with.pipeline_stages(), texture::STAGES | Stage::MESH_EXT);
    // Only the enabled feature adds the bit: a device that reports the
    // extension and the limits but did not enable it does not get it.
    let reported = Features {
        mesh: crate::context::MeshLimits {
            extension: true,
            mesh_shader: true,
            ..Default::default()
        },
        ..Features::default()
    };
    assert_eq!(reported.pipeline_stages(), texture::STAGES);
}

fn nearest_clamp() -> SamplerDesc {
    SamplerDesc {
        filter: Filter::Nearest,
        address_u: AddressMode::Clamp,
        address_v: AddressMode::Clamp,
        address_w: AddressMode::Clamp,
        ..SamplerDesc::default()
    }
}

/// A static sampler acquisition that has nothing to collect, for these
/// tests' retirements (all above zero).
fn take_sampler(
    slots: &mut TextureSlots<u32>,
    desc: &SamplerDesc,
    create: impl FnOnce(u32) -> GpuResult<u32>,
) -> GpuResult<u32> {
    slots.acquire_sampler(desc, 0, |_| {}, create)
}

/// A hold that has nothing to collect: every retirement in these tests is
/// above the value, so `due(0)` frees none.
fn hold(
    slots: &mut TextureSlots<u32>,
    desc: &SamplerDesc,
    create: impl FnOnce(u32) -> GpuResult<u32>,
) -> GpuResult<u32> {
    slots.hold_sampler(desc, 0, |_| {}, create)
}

#[test]
fn caller_holds_share_a_static_samplers_slot_and_sampler() {
    let mut slots: TextureSlots<u32> = TextureSlots::new(4);
    let (linear, nearest) = (SamplerDesc::linear_wrap(), nearest_clamp());
    let mut made = Vec::new();
    let mut make = |slot: u32| {
        made.push(slot);
        Ok(100 + slot)
    };
    // A signature's static sampler, then a caller's hold on an equal one.
    assert_eq!(take_sampler(&mut slots, &linear, &mut make), Ok(1));
    assert_eq!(hold(&mut slots, &linear, &mut make), Ok(1));
    assert_eq!(hold(&mut slots, &nearest, &mut make), Ok(2));
    assert_eq!(hold(&mut slots, &nearest, &mut make), Ok(2));
    // One sampler per distinct description, whoever asked first.
    assert_eq!(made, vec![1, 2]);
    // The signature goes first: the caller's hold keeps the sampler.
    assert_eq!(slots.release_sampler(1), None);
    // The caller's release waits for submission 6.
    assert!(slots.retire(6, SetSlot::Sampler(1)));
    assert_eq!(slots.due(5), Vec::<u32>::new());
    // Slot 1 still holds the linear sampler: an equal hold shares it.
    assert_eq!(hold(&mut slots, &linear, |_| Ok(999)), Ok(1));
    assert!(slots.retire(7, SetSlot::Sampler(1)));
    // At 6 one hold is gone; the hold taken since keeps it until 7.
    assert_eq!(slots.due(6), Vec::<u32>::new());
    assert_eq!(slots.due(7), vec![101]);
    // Free now, so another description takes it with a new sampler.
    let clamp = SamplerDesc {
        address_u: AddressMode::Clamp,
        ..linear
    };
    assert_eq!(hold(&mut slots, &clamp, |slot| Ok(200 + slot)), Ok(1));
    // Two holds on slot 2, each given back once.
    assert!(slots.retire(8, SetSlot::Sampler(2)));
    assert!(slots.retire(8, SetSlot::Sampler(2)));
    assert!(!slots.retire(8, SetSlot::Sampler(2)));
    assert_eq!(slots.due(8), vec![102]);
    // Teardown destroys what is still held, retired or not.
    assert!(slots.retire(9, SetSlot::Sampler(1)));
    assert_eq!(slots.drain(), vec![201]);
}

#[test]
fn a_hold_reclaims_completed_retirements_before_the_array_is_called_full() {
    let mut slots: TextureSlots<u32> = TextureSlots::new(3);
    let linear = SamplerDesc::linear_wrap();
    let nearest = nearest_clamp();
    let mirror = SamplerDesc {
        address_u: AddressMode::Mirror,
        ..linear
    };
    let mut made = 0;
    let mut make = |slot: u32| {
        made += 1;
        Ok(1000 + made + slot)
    };
    // Slots 1 and 2 are the whole array; slot 0 is the sentinel.
    assert_eq!(hold(&mut slots, &linear, &mut make), Ok(1));
    assert_eq!(hold(&mut slots, &nearest, &mut make), Ok(2));
    // The caller gives slot 1 back after submission 5, then waits a fence.
    assert!(slots.retire(5, SetSlot::Sampler(1)));
    // Submission 4 has completed: the slot may still be read, so a hold on
    // a third description must still find the array full.
    assert_eq!(
        slots.hold_sampler(&mirror, 4, |_| panic!("nothing is due"), &mut make),
        unsupported("sampler slots exhausted")
    );
    // At exactly 5 the completed retirement is collected and destroyed
    // before the allocation, so the same hold finds the freed slot.
    let mut destroyed = Vec::new();
    assert_eq!(
        slots.hold_sampler(&mirror, 5, |sampler| destroyed.push(sampler), &mut make),
        Ok(1)
    );
    assert_eq!(destroyed, vec![1002]);
    assert_eq!(made, 3);
    // If the replacement creation fails, the reclaimed handles are still
    // destroyed: the `?` below must not drop them.
    assert!(slots.retire(6, SetSlot::Sampler(1)));
    let mut destroyed = Vec::new();
    assert_eq!(
        slots.hold_sampler(
            &mirror,
            6,
            |sampler| destroyed.push(sampler),
            |_| Err(GpuError::OutOfMemory)
        ),
        Err(GpuError::OutOfMemory)
    );
    assert_eq!(destroyed, vec![1004]);
}

#[test]
fn a_static_sampler_reclaims_completed_retirements_before_allocation() {
    let mut slots: TextureSlots<u32> = TextureSlots::new(3);
    let linear = SamplerDesc::linear_wrap();
    let nearest = nearest_clamp();
    let mirror = SamplerDesc {
        address_u: AddressMode::Mirror,
        ..linear
    };
    let mut made = 0;
    let mut make = |slot: u32| {
        made += 1;
        Ok(1000 + made + slot)
    };
    // Two caller holds fill the array; slot 0 is the sentinel.
    assert_eq!(hold(&mut slots, &linear, &mut make), Ok(1));
    assert_eq!(hold(&mut slots, &nearest, &mut make), Ok(2));
    assert!(slots.retire(5, SetSlot::Sampler(1)));
    // A signature created after submission 4 still finds the array full.
    assert_eq!(
        slots.acquire_sampler(&mirror, 4, |_| panic!("nothing is due"), &mut make),
        unsupported("sampler slots exhausted")
    );
    // After 5 the completed retirement is collected and destroyed first.
    let mut destroyed = Vec::new();
    assert_eq!(
        slots.acquire_sampler(&mirror, 5, |sampler| destroyed.push(sampler), &mut make),
        Ok(1)
    );
    assert_eq!(destroyed, vec![1002]);
    assert_eq!(made, 3);
}

#[test]
fn a_stray_sampler_release_never_takes_a_static_samplers_slot() {
    let mut slots: TextureSlots<u32> = TextureSlots::new(3);
    let linear = SamplerDesc::linear_wrap();
    assert_eq!(
        take_sampler(&mut slots, &linear, |slot| Ok(100 + slot)),
        Ok(1)
    );
    // The caller holds nothing on slot 1, nor on slots 0, 2 and past the
    // array: each release is ignored.
    for slot in [1, 0, 2, u32::MAX] {
        assert!(!slots.retire(1, SetSlot::Sampler(slot)));
    }
    assert_eq!(slots.due(u64::MAX), Vec::<u32>::new());
    // The static sampler's slot and sampler are untouched.
    assert_eq!(hold(&mut slots, &linear, |_| Ok(999)), Ok(1));
    assert_eq!(slots.release_sampler(1), None);
    // Slot 2 is the last one; slot 0 is the sentinel.
    let nearest = nearest_clamp();
    let mirror = SamplerDesc {
        address_u: AddressMode::Mirror,
        ..linear
    };
    assert_eq!(hold(&mut slots, &nearest, |slot| Ok(100 + slot)), Ok(2));
    assert_eq!(
        hold(&mut slots, &mirror, |_| Ok(0)),
        unsupported("sampler slots exhausted")
    );
    // A failed create takes no slot and no hold.
    assert!(slots.retire(1, SetSlot::Sampler(2)));
    assert_eq!(slots.due(1), vec![102]);
    assert_eq!(
        hold(&mut slots, &mirror, |_| Err(GpuError::OutOfMemory)),
        Err(GpuError::OutOfMemory)
    );
    assert!(!slots.retire(1, SetSlot::Sampler(2)));
}

fn texture() -> TextureId {
    TextureId::new(0, 0)
}

fn sampled(format: Format) -> TextureDesc {
    TextureDesc::texture_2d(4, 4, format, TextureUsage::SAMPLED)
}

#[test]
fn an_image_slot_holds_one_sampled_float_surface() {
    let desc = sampled(Format::R8G8B8A8Unorm);
    let view = TextureViewDesc::level_zero(texture(), Format::R8G8B8A8Unorm);
    assert_eq!(check_image_slot(&view, &desc, true, true), Ok(()));
    let view_3d = TextureViewDesc {
        texture: texture(),
        dimension: TextureViewDimension::D3,
        format: Format::R8G8B8A8Unorm,
        aspect: gantry_host_api::resource::TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    };
    let desc_3d = TextureDesc::texture_3d(4, 4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
    assert_eq!(check_image_slot(&view_3d, &desc_3d, true, true), Ok(()));
    // The usage row comes first, before any shape, and before the filter row.
    let array = TextureViewDesc::array(texture(), Format::R8G8B8A8Unorm, 2);
    assert_eq!(
        check_image_slot(&array, &desc, false, false),
        invalid("texture slot needs a sampled view")
    );
    // One layer of an array texture, an sRGB view and a float format.
    let layered = desc.with_layers(3);
    let one_layer = TextureViewDesc {
        base_layer: 2,
        ..view
    };
    assert_eq!(check_image_slot(&one_layer, &layered, true, true), Ok(()));
    // The float-class formats, RFC 0011's two among them.
    for format in [
        Format::R8G8B8A8UnormSrgb,
        Format::R16G16B16A16Float,
        Format::R8Unorm,
        Format::R32G32Float,
        Format::R16G16Unorm,
        Format::B5G6R5Unorm,
        Format::B5G5R5A1Unorm,
    ] {
        let view = TextureViewDesc::level_zero(texture(), format);
        assert_eq!(
            check_image_slot(&view, &sampled(format), true, true),
            Ok(())
        );
    }
    // D1, D1Array, D2Array, Cube, CubeArray (on cube-compatible D2) are
    // accepted by check_image_slot; multi-mip, multi-layer non-array, invalid
    // cube layer counts, non-square cube, and MSAA are refused.
    let d1_desc = TextureDesc::texture_1d(4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
    let d1_view = TextureViewDesc {
        dimension: TextureViewDimension::D1,
        ..view
    };
    let d1_array_view = TextureViewDesc {
        dimension: TextureViewDimension::D1Array,
        layer_count: 3,
        ..view
    };
    assert_eq!(check_image_slot(&d1_view, &d1_desc, true, true), Ok(()));
    assert_eq!(
        check_image_slot(&d1_array_view, &d1_desc.with_layers(3), true, true),
        Ok(())
    );
    assert_eq!(check_image_slot(&array, &layered, true, true), Ok(()));
    let cube = TextureViewDesc {
        dimension: TextureViewDimension::Cube,
        layer_count: 6,
        ..view
    };
    assert_eq!(
        check_image_slot(&cube, &desc.with_layers(6), true, true),
        Ok(())
    );
    let cube_array = TextureViewDesc {
        dimension: TextureViewDimension::CubeArray,
        layer_count: 12,
        ..view
    };
    assert_eq!(
        check_image_slot(&cube_array, &desc.with_layers(12), true, true),
        Ok(())
    );

    let mipped = TextureViewDesc {
        mip_count: 2,
        ..view
    };
    assert_eq!(
        check_image_slot(&mipped, &desc.with_mips(2), true, true),
        Ok(())
    );
    let two_layers = TextureViewDesc {
        layer_count: 2,
        ..view
    };
    let bad_cube_layers = TextureViewDesc {
        dimension: TextureViewDimension::CubeArray,
        layer_count: 8,
        ..view
    };
    let rect_cube = TextureViewDesc {
        dimension: TextureViewDimension::Cube,
        layer_count: 6,
        ..view
    };
    let mut msaa = desc;
    msaa.sample_count = 4;
    for (view, desc) in [
        (two_layers, layered),
        (bad_cube_layers, desc.with_layers(8)),
        (
            rect_cube,
            TextureDesc::texture_2d(8, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED)
                .with_layers(6),
        ),
        (view, msaa),
    ] {
        assert_eq!(
            check_image_slot(&view, &desc, true, true),
            unsupported("texture slot view")
        );
    }
    // Integer and combined depth/stencil formats are refused; depth-only views
    // (`D32Float`, `D16Unorm`) are accepted for shadow comparison sampling when
    // linear-filterable and refused as `"texture slot filter"` otherwise.
    let d32_depth_view = TextureViewDesc::level_zero(texture(), Format::D32Float);
    assert_eq!(
        check_image_slot(&d32_depth_view, &sampled(Format::D32Float), true, true),
        Ok(())
    );
    assert_eq!(
        check_image_slot(&d32_depth_view, &sampled(Format::D32Float), true, false),
        unsupported("texture slot filter")
    );
    // Integer and stencil-only views are accepted without requiring linear
    // filtering; combined depth/stencil views remain refused as `"texture slot
    // format"`, and depth-only views require linear filtering.
    for format in [
        Format::R32Uint,
        Format::R16Uint,
        Format::R8Uint,
        Format::R32Sint,
        Format::R16Sint,
        Format::R8Sint,
    ] {
        let view = TextureViewDesc::level_zero(texture(), format);
        for filterable in [true, false] {
            assert_eq!(
                check_image_slot(&view, &sampled(format), true, filterable),
                Ok(()),
                "{format:?}"
            );
        }
    }
    for format in [Format::D24UnormS8Uint, Format::D32FloatS8Uint] {
        let combined = TextureViewDesc::level_zero(texture(), format);
        let stencil = TextureViewDesc {
            aspect: gantry_host_api::resource::TextureAspect::Stencil,
            ..combined
        };
        let depth = TextureViewDesc {
            aspect: gantry_host_api::resource::TextureAspect::Depth,
            ..combined
        };
        for filterable in [true, false] {
            assert_eq!(
                check_image_slot(&combined, &sampled(format), true, filterable),
                unsupported("texture slot format"),
                "{format:?} combined"
            );
            assert_eq!(
                check_image_slot(&stencil, &sampled(format), true, filterable),
                Ok(()),
                "{format:?} stencil"
            );
        }
        assert_eq!(
            check_image_slot(&depth, &sampled(format), true, true),
            Ok(())
        );
        assert_eq!(
            check_image_slot(&depth, &sampled(format), true, false),
            unsupported("texture slot filter")
        );
    }
}

/// RFC 0011 section 6.4 (decision 12.5): a shader picks its sampler at run
/// time, so a float-class view whose format lacks
/// `SAMPLED_IMAGE_FILTER_LINEAR` is refused, and a filterable one is not.
#[test]
fn an_image_slot_refuses_a_view_the_device_cannot_filter() {
    for format in [
        Format::R8G8B8A8Unorm,
        Format::R8Unorm,
        Format::R32G32Float,
        Format::R16G16Unorm,
        Format::B5G6R5Unorm,
        Format::B5G5R5A1Unorm,
        Format::R32Float,
        Format::D32Float,
        Format::D16Unorm,
    ] {
        let view = TextureViewDesc::level_zero(texture(), format);
        let desc = sampled(format);
        assert_eq!(check_image_slot(&view, &desc, true, true), Ok(()));
        assert_eq!(
            check_image_slot(&view, &desc, true, false),
            unsupported("texture slot filter"),
            "{format:?}"
        );
    }
    // The shape rows come before the filter row, so a mismatch is named for
    // the shape the caller can fix first.
    let two_layers = TextureViewDesc {
        layer_count: 2,
        ..TextureViewDesc::level_zero(texture(), Format::R32G32Float)
    };
    assert_eq!(
        check_image_slot(&two_layers, &sampled(Format::R32G32Float), true, false),
        unsupported("texture slot view")
    );
}

#[test]
fn a_3d_image_slot_accepts_float_unorm_and_refuses_invalid_shapes() {
    let view_3d = |format: Format| TextureViewDesc {
        texture: texture(),
        dimension: TextureViewDimension::D3,
        format,
        aspect: gantry_host_api::resource::TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    };
    let desc_3d = |format: Format| TextureDesc::texture_3d(4, 4, 4, format, TextureUsage::SAMPLED);

    for format in [
        Format::R8G8B8A8Unorm,
        Format::R8G8B8A8UnormSrgb,
        Format::R16G16B16A16Float,
        Format::R8Unorm,
        Format::A8Unorm,
    ] {
        assert_eq!(
            check_image_slot(&view_3d(format), &desc_3d(format), true, true),
            Ok(()),
            "{format:?}"
        );
    }

    // Usage row comes first.
    assert_eq!(
        check_image_slot(
            &view_3d(Format::R8G8B8A8Unorm),
            &desc_3d(Format::R8G8B8A8Unorm),
            false,
            false
        ),
        invalid("texture slot needs a sampled view")
    );

    // Multi-mip 3D sampled views are accepted; multi-layer 3D views are refused by shape.
    let mipped_3d = TextureViewDesc {
        mip_count: 2,
        ..view_3d(Format::R8G8B8A8Unorm)
    };
    let two_layers_3d = TextureViewDesc {
        layer_count: 2,
        ..view_3d(Format::R8G8B8A8Unorm)
    };
    assert_eq!(
        check_image_slot(
            &mipped_3d,
            &desc_3d(Format::R8G8B8A8Unorm).with_mips(2),
            true,
            true
        ),
        Ok(())
    );
    assert_eq!(
        check_image_slot(&two_layers_3d, &desc_3d(Format::R8G8B8A8Unorm), true, true),
        unsupported("texture slot view")
    );

    // Integer 3D views are accepted without requiring linear filtering;
    // depth/stencil 3D views remain refused by format.
    for format in [
        Format::R32Uint,
        Format::R16Uint,
        Format::R8Uint,
        Format::R32Sint,
    ] {
        for filterable in [true, false] {
            assert_eq!(
                check_image_slot(&view_3d(format), &desc_3d(format), true, filterable),
                Ok(()),
                "{format:?}"
            );
        }
    }
    for format in [Format::D32Float, Format::D24UnormS8Uint] {
        for filterable in [true, false] {
            assert_eq!(
                check_image_slot(&view_3d(format), &desc_3d(format), true, filterable),
                unsupported("texture slot format"),
                "{format:?}"
            );
        }
    }
    let stencil_3d = TextureViewDesc {
        aspect: gantry_host_api::resource::TextureAspect::Stencil,
        ..view_3d(Format::D32FloatS8Uint)
    };
    assert_eq!(
        check_image_slot(&stencil_3d, &desc_3d(Format::D32FloatS8Uint), true, false),
        unsupported("texture slot format")
    );

    // Unfilterable 3D float/unorm view is refused by filter.
    assert_eq!(
        check_image_slot(
            &view_3d(Format::R32Float),
            &desc_3d(Format::R32Float),
            true,
            false
        ),
        unsupported("texture slot filter")
    );
}

#[test]
fn a_sampler_slot_takes_the_static_sampler_rows() {
    let bias = 15.99;
    let aniso = 16.0;
    assert_eq!(
        check_slot_sampler(&nearest_clamp(), bias, 1.0, false, false, false),
        Ok(())
    );
    assert_eq!(
        check_slot_sampler(&nearest_clamp(), bias, aniso, false, false, false),
        Ok(())
    );
    assert_eq!(
        check_slot_sampler(
            &SamplerDesc::linear_wrap(),
            bias,
            aniso,
            false,
            false,
            false
        ),
        Ok(())
    );
    assert_eq!(
        check_slot_sampler(
            &SamplerDesc {
                max_anisotropy: 4,
                ..nearest_clamp()
            },
            bias,
            aniso,
            false,
            false,
            false
        ),
        Ok(())
    );
    // Mixed filter / mip_filter.
    for (filter, mip_filter) in [
        (Filter::Linear, Filter::Nearest),
        (Filter::Nearest, Filter::Linear),
    ] {
        assert_eq!(
            check_slot_sampler(
                &SamplerDesc {
                    filter,
                    mip_filter,
                    ..nearest_clamp()
                },
                bias,
                aniso,
                false,
                false,
                false
            ),
            Ok(())
        );
    }
    // Border on any axis with every built-in border colour.
    for border_color in [
        BorderColor::TransparentBlack,
        BorderColor::OpaqueBlack,
        BorderColor::OpaqueWhite,
    ] {
        for axis in 0..3 {
            let mut desc = SamplerDesc {
                border_color,
                ..nearest_clamp()
            };
            match axis {
                0 => desc.address_u = AddressMode::Border,
                1 => desc.address_v = AddressMode::Border,
                _ => desc.address_w = AddressMode::Border,
            }
            assert_eq!(
                check_slot_sampler(&desc, bias, aniso, false, false, false),
                Ok(())
            );
        }
    }
    // All CompareOp variants.
    for op in [
        CompareOp::Never,
        CompareOp::Less,
        CompareOp::Equal,
        CompareOp::LessEqual,
        CompareOp::Greater,
        CompareOp::NotEqual,
        CompareOp::GreaterEqual,
        CompareOp::Always,
    ] {
        assert_eq!(
            check_slot_sampler(
                &SamplerDesc {
                    compare: Some(op),
                    ..nearest_clamp()
                },
                bias,
                aniso,
                false,
                false,
                false
            ),
            Ok(())
        );
    }
    let rows = [
        (
            SamplerDesc {
                max_anisotropy: 0,
                ..nearest_clamp()
            },
            aniso,
            "sampler anisotropy",
        ),
        (
            SamplerDesc {
                max_anisotropy: 17,
                ..nearest_clamp()
            },
            aniso,
            "sampler anisotropy",
        ),
        (
            SamplerDesc {
                max_anisotropy: 2,
                ..nearest_clamp()
            },
            1.0,
            "sampler anisotropy",
        ),
        (
            SamplerDesc {
                max_anisotropy: 2,
                ..nearest_clamp()
            },
            f32::NAN,
            "sampler anisotropy",
        ),
        (
            SamplerDesc {
                address_v: AddressMode::MirrorOnce,
                ..nearest_clamp()
            },
            aniso,
            "sampler mirror once",
        ),
        (
            SamplerDesc {
                mip_lod_bias: 16.0,
                ..nearest_clamp()
            },
            aniso,
            "sampler lod bias",
        ),
        (
            SamplerDesc {
                min_lod: 2.0,
                max_lod: 1.0,
                ..nearest_clamp()
            },
            aniso,
            "sampler lod range",
        ),
    ];
    for (desc, limit, what) in rows {
        assert_eq!(
            check_slot_sampler(&desc, bias, limit, false, false, false),
            unsupported(what)
        );
    }
    // (#274) The mirror-once row follows the device's feature: accepted when
    // `samplerMirrorClampToEdge` is on, on any axis, and the slot rows around
    // it are unchanged.
    for desc in [
        SamplerDesc {
            address_u: AddressMode::MirrorOnce,
            ..nearest_clamp()
        },
        SamplerDesc {
            address_v: AddressMode::MirrorOnce,
            ..nearest_clamp()
        },
        SamplerDesc {
            address_w: AddressMode::MirrorOnce,
            ..nearest_clamp()
        },
    ] {
        assert_eq!(
            check_slot_sampler(&desc, bias, aniso, true, false, false),
            Ok(())
        );
        assert_eq!(
            check_slot_sampler(&desc, bias, aniso, false, false, false),
            unsupported("sampler mirror once")
        );
        assert_eq!(
            check_slot_sampler(
                &SamplerDesc {
                    mip_lod_bias: 16.0,
                    ..desc
                },
                bias,
                aniso,
                true,
                false,
                false
            ),
            unsupported("sampler lod bias")
        );
    }
}

#[test]
fn texture_slots_deduplicate_on_mip_filter_compare_and_border_color() {
    let mut slots: TextureSlots<u32> = TextureSlots::new(6);
    let base = nearest_clamp();
    let mip_nearest = SamplerDesc {
        mip_filter: Filter::Nearest,
        ..base
    };
    let compare = SamplerDesc {
        compare: Some(CompareOp::LessEqual),
        ..base
    };
    let border_black = SamplerDesc {
        address_u: AddressMode::Border,
        border_color: BorderColor::OpaqueBlack,
        ..base
    };
    let border_white = SamplerDesc {
        address_u: AddressMode::Border,
        border_color: BorderColor::OpaqueWhite,
        ..base
    };
    let mut make = |slot: u32| Ok(200 + slot);
    assert_eq!(hold(&mut slots, &base, &mut make), Ok(1));
    assert_eq!(hold(&mut slots, &mip_nearest, &mut make), Ok(2));
    assert_eq!(hold(&mut slots, &compare, &mut make), Ok(3));
    assert_eq!(hold(&mut slots, &border_black, &mut make), Ok(4));
    assert_eq!(hold(&mut slots, &border_white, &mut make), Ok(5));
    // Equal holds reuse the same slots.
    assert_eq!(take_sampler(&mut slots, &mip_nearest, &mut make), Ok(2));
    assert_eq!(take_sampler(&mut slots, &compare, &mut make), Ok(3));
    assert_eq!(hold(&mut slots, &border_white, &mut make), Ok(5));
}

fn fill_storage_images(slots: &mut TextureSlots<u32>, written: &mut Vec<u32>) -> Vec<u32> {
    let mut taken = Vec::new();
    while let Ok(slot) = slots.acquire_storage_image(
        0,
        |_| {},
        |slot| {
            written.push(slot);
            Ok(())
        },
    ) {
        taken.push(slot);
    }
    taken
}

fn take_storage_image(
    slots: &mut TextureSlots<u32>,
    write: impl FnOnce(u32) -> GpuResult<()>,
) -> GpuResult<u32> {
    slots.acquire_storage_image(0, |_| {}, write)
}

#[test]
fn storage_image_slots_skip_the_sentinel_and_reuse_after_retirement() {
    let mut slots: TextureSlots<u32> = TextureSlots::new(4);
    assert_eq!(
        take_storage_image(&mut slots, |_| Err(GpuError::OutOfMemory)),
        Err(GpuError::OutOfMemory)
    );
    let mut written = Vec::new();
    assert_eq!(fill_storage_images(&mut slots, &mut written), vec![1, 2, 3]);
    assert_eq!(written, vec![1, 2, 3]);
    assert_eq!(
        take_storage_image(&mut slots, |_| panic!("a full array writes nothing")),
        unsupported("storage slots exhausted")
    );
    // Sentinel-only array never hands out slot 0.
    let mut sentinel: TextureSlots<u32> = TextureSlots::new(1);
    assert_eq!(
        take_storage_image(&mut sentinel, |_| Ok(())),
        unsupported("storage slots exhausted")
    );
    // Stray retirements change nothing.
    assert!(!slots.retire(1, SetSlot::StorageImage(0)));
    assert!(!slots.retire(1, SetSlot::StorageImage(u32::MAX)));
    assert!(slots.retire(5, SetSlot::StorageImage(2)));
    assert!(!slots.retire(2, SetSlot::StorageImage(2)));
    // Submission 4 has completed, 5 has not: slot 2 is still retiring.
    assert_eq!(
        slots.acquire_storage_image(4, |_| {}, |_| Ok(())),
        unsupported("storage slots exhausted")
    );
    // At 5, completed retirement is collected before allocation, freeing slot 2.
    assert_eq!(slots.acquire_storage_image(5, |_| {}, |_| Ok(())), Ok(2));
}

#[test]
fn storage_and_sampled_slots_are_allocated_and_retired_independently() {
    let mut slots: TextureSlots<u32> = TextureSlots::new(3);
    assert_eq!(take_image(&mut slots, |_| Ok(())), Ok(1));
    // Storage slot allocation starts at 1 even though sampled slot 1 is taken.
    assert_eq!(take_storage_image(&mut slots, |_| Ok(())), Ok(1));
    assert_eq!(take_storage_image(&mut slots, |_| Ok(())), Ok(2));
    // Retiring storage slot 1 leaves sampled slot 1 taken.
    assert!(slots.retire(4, SetSlot::StorageImage(1)));
    assert_eq!(slots.acquire_storage_image(4, |_| {}, |_| Ok(())), Ok(1));
    assert_eq!(take_image(&mut slots, |_| Ok(())), Ok(2));
    assert_eq!(
        take_image(&mut slots, |_| Ok(())),
        unsupported("image slots exhausted")
    );
}

fn storage(format: Format) -> TextureDesc {
    TextureDesc::texture_2d(
        4,
        4,
        format,
        TextureUsage {
            unordered_access: true,
            ..TextureUsage::NONE
        },
    )
}

#[test]
fn a_storage_image_slot_accepts_2d_and_3d_float_unorm_views() {
    let uav_usage = TextureUsage {
        unordered_access: true,
        ..TextureUsage::NONE
    };
    let desc_2d = storage(Format::R8G8B8A8Unorm);
    let view_2d = TextureViewDesc::level_zero(texture(), Format::R8G8B8A8Unorm);
    assert_eq!(
        check_storage_image_slot(&view_2d, &desc_2d, true, true),
        Ok(())
    );

    let desc_3d = TextureDesc::texture_3d(4, 4, 3, Format::R16G16B16A16Float, uav_usage);
    let view_3d = TextureViewDesc {
        texture: texture(),
        dimension: TextureViewDimension::D3,
        format: Format::R16G16B16A16Float,
        aspect: gantry_host_api::resource::TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    };
    assert_eq!(
        check_storage_image_slot(&view_3d, &desc_3d, true, true),
        Ok(())
    );

    // Missing storage usage is refused first (before shape/format/feature).
    let array = TextureViewDesc::array(texture(), Format::R8G8B8A8Unorm, 2);
    assert_eq!(
        check_storage_image_slot(&array, &desc_2d, false, false),
        invalid("storage slot needs a storage view")
    );

    // Float/unorm/snorm storage formats work without requiring filterability.
    for format in [
        Format::R8Unorm,
        Format::R8G8B8A8Unorm,
        Format::B8G8R8A8Unorm,
        Format::R16Float,
        Format::R16G16Float,
        Format::R16G16B16A16Float,
        Format::R11G11B10Float,
        Format::R32Float,
        Format::R32G32Float,
        Format::R32G32B32A32Float,
        Format::R16G16Unorm,
        Format::B5G6R5Unorm,
        Format::B5G5R5A1Unorm,
        Format::A8Unorm,
        Format::R32Uint,
    ] {
        let view = TextureViewDesc::level_zero(texture(), format);
        assert_eq!(
            check_storage_image_slot(&view, &storage(format), true, true),
            Ok(()),
            "{format:?}"
        );
    }

    // D1, D1Array, and D2Array storage views are accepted; cubes, multi-mip,
    // multi-layer non-array, and MSAA are refused.
    let d1_desc = TextureDesc::texture_1d(4, Format::R8G8B8A8Unorm, uav_usage);
    let d1_view = TextureViewDesc {
        dimension: TextureViewDimension::D1,
        ..view_2d
    };
    let d1_array_view = TextureViewDesc {
        dimension: TextureViewDimension::D1Array,
        layer_count: 3,
        ..view_2d
    };
    assert_eq!(
        check_storage_image_slot(&d1_view, &d1_desc, true, true),
        Ok(())
    );
    assert_eq!(
        check_storage_image_slot(&d1_array_view, &d1_desc.with_layers(3), true, true),
        Ok(())
    );
    let layered = desc_2d.with_layers(3);
    assert_eq!(
        check_storage_image_slot(&array, &layered, true, true),
        Ok(())
    );
    let mipped = TextureViewDesc {
        mip_count: 2,
        ..view_2d
    };
    let two_layers = TextureViewDesc {
        layer_count: 2,
        ..view_2d
    };
    let cube = TextureViewDesc {
        dimension: TextureViewDimension::Cube,
        layer_count: 6,
        ..view_2d
    };
    let mut msaa = desc_2d;
    msaa.sample_count = 4;
    for (view, desc) in [
        (mipped, desc_2d.with_mips(2)),
        (two_layers, layered),
        (cube, desc_2d.with_layers(6)),
        (view_2d, msaa),
    ] {
        assert_eq!(
            check_storage_image_slot(&view, &desc, true, true),
            unsupported("storage slot view")
        );
    }

    // Non-`R32Uint` integer formats require `write_without_format`; depth/stencil formats are refused.
    for format in [
        Format::R16Uint,
        Format::R8Uint,
        Format::R8G8B8A8Uint,
        Format::R32Sint,
        Format::R16Sint,
    ] {
        let view = TextureViewDesc::level_zero(texture(), format);
        assert_eq!(
            check_storage_image_slot(&view, &storage(format), true, true),
            Ok(()),
            "{format:?}"
        );
        assert_eq!(
            check_storage_image_slot(&view, &storage(format), true, false),
            unsupported("storage slot write without format"),
            "{format:?}"
        );
    }
    for format in [
        Format::D16Unorm,
        Format::D32Float,
        Format::D24UnormS8Uint,
        Format::D32FloatS8Uint,
    ] {
        let view = TextureViewDesc::level_zero(texture(), format);
        for write_without_format in [true, false] {
            assert_eq!(
                check_storage_image_slot(&view, &storage(format), true, write_without_format),
                unsupported("storage slot format"),
                "{format:?}"
            );
        }
    }
}

#[test]
fn a_storage_image_slot_refuses_a_format_without_storage_write_without_format() {
    for format in [
        Format::R8G8B8A8Unorm,
        Format::B8G8R8A8Unorm,
        Format::R8Unorm,
        Format::R16G16Unorm,
        Format::R11G11B10Float,
        Format::R16G16B16A16Float,
        Format::B5G6R5Unorm,
        Format::B5G5R5A1Unorm,
        Format::A8Unorm,
    ] {
        let view = TextureViewDesc::level_zero(texture(), format);
        let desc = storage(format);
        assert_eq!(check_storage_image_slot(&view, &desc, true, true), Ok(()));
        assert_eq!(
            check_storage_image_slot(&view, &desc, true, false),
            unsupported("storage slot write without format"),
            "{format:?}"
        );
    }
    // Shape rows come before the write-without-format row.
    let two_layers = TextureViewDesc {
        layer_count: 2,
        ..TextureViewDesc::level_zero(texture(), Format::R8G8B8A8Unorm)
    };
    assert_eq!(
        check_storage_image_slot(&two_layers, &storage(Format::R8G8B8A8Unorm), true, false),
        unsupported("storage slot view")
    );
}

/// (RFC 0013 section 8.3) The three arrays have their own budgets: each is
/// exhausted by its own count, under its own refusal name, and slot 0 of
/// each is the sentinel.
#[test]
fn the_three_arrays_have_separate_budgets() {
    let mut slots: TextureSlots<u32> = TextureSlots::with_counts(5, 3, 2);
    let mut taken = Vec::new();
    while let Ok(slot) = slots.acquire_image(0, |_| {}, |_| Ok(())) {
        taken.push(slot);
    }
    assert_eq!(taken, vec![1, 2, 3, 4]);
    // Storage images: one usable slot of two.
    assert_eq!(slots.acquire_storage_image(0, |_| {}, |_| Ok(())), Ok(1));
    assert_eq!(
        slots.acquire_storage_image(0, |_| {}, |_| Ok(())),
        unsupported("storage slots exhausted")
    );
    // Samplers: two usable slots of three, each description its own.
    let sampler = |bias: f32| SamplerDesc {
        mip_lod_bias: bias,
        ..SamplerDesc::default()
    };
    assert_eq!(slots.acquire_sampler(&sampler(0.0), 0, |_| {}, Ok), Ok(1));
    assert_eq!(slots.acquire_sampler(&sampler(1.0), 0, |_| {}, Ok), Ok(2));
    assert_eq!(
        slots.acquire_sampler(&sampler(2.0), 0, |_| {}, Ok),
        unsupported("sampler slots exhausted")
    );
}

/// (RFC 0013 section 8.4) `take_freed` reports exactly the image and
/// storage-image slots `due` gave back, once, so every one is scrubbed; a slot
/// still waiting for its submission, a sampler and a repeat are not reported.
#[test]
fn released_image_slots_are_reported_once_for_the_scrub() {
    let mut slots: TextureSlots<u32> = TextureSlots::new(6);
    for _ in 0..3 {
        take_image(&mut slots, |_| Ok(())).unwrap();
    }
    slots.acquire_storage_image(0, |_| {}, |_| Ok(())).unwrap();
    assert!(slots.retire(5, SetSlot::Image(2)));
    assert!(slots.retire(7, SetSlot::Image(3)));
    assert!(slots.retire(5, SetSlot::StorageImage(1)));
    slots.due(4);
    assert_eq!(slots.take_freed(), Vec::new(), "submission 5 is not done");
    slots.due(5);
    assert_eq!(
        slots.take_freed(),
        vec![SetSlot::Image(2), SetSlot::StorageImage(1)]
    );
    assert_eq!(slots.take_freed(), Vec::new(), "reported once");
    slots.due(9);
    assert_eq!(slots.take_freed(), vec![SetSlot::Image(3)]);
}

#[test]
fn unified_retire_scrubs_heap_before_views_and_images_at_same_gate() {
    use gantry_host_api::handle::DescriptorHeapTag;
    use gantry_host_api::handle::Id;

    use super::scrub::{HeapMemory, Scrub};
    use super::textures::TextureTable;

    let mut table: TextureTable<&'static str, u32> = TextureTable::new();
    let mut slots: TextureSlots<u32> = TextureSlots::new(8);
    let mut scrub = Scrub::default();
    let heap: Id<DescriptorHeapTag> = Id::new(0, 0);
    let mut heap_bytes = vec![0xAAu8; 64];
    // SAFETY: `heap_bytes` outlives `scrub` and is only accessed here.
    let mem = unsafe { HeapMemory::new(heap_bytes.as_mut_ptr(), heap_bytes.len() as u64, 32) };

    let desc = TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
    let tex = table.insert(desc, "img", 0);
    let slot = take_image(&mut slots, |_| Ok(())).unwrap();
    let _view = table.insert_view(
        TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm),
        slot,
    );
    scrub.set(heap, 0, Some(SetSlot::Image(slot)), Some(mem));

    // Retire image, views, and slot at ONE timeline value (last = 10).
    let (gate, views) = table.retire_at(tex, 10, |_| {}).unwrap();
    assert_eq!(gate, 10);
    let mut views_retired: Vec<(u64, u32)> = views.into_iter().map(|v| (gate, v)).collect();
    assert!(slots.retire(gate, SetSlot::Image(slot)));

    // Before timeline 10 completes, nothing is scrubbed, views and image stay live.
    slots.due(9);
    assert_eq!(scrub.scrub(slots.take_freed()), 0);
    assert_eq!(&heap_bytes[..32], &[0xAAu8; 32]);
    assert!(table.due(9).is_empty());

    // At timeline 10, scrub runs FIRST while due views and image are still intact,
    // then views and image are collected at the exact same gate.
    let mut order = Vec::new();
    slots.due(10);
    if scrub.scrub(slots.take_freed()) > 0 {
        order.push("scrub");
    }
    assert_eq!(
        &heap_bytes[..32],
        &[0u8; 32],
        "heap record must be zeroed before views are destroyed"
    );
    assert_eq!(scrub.slot_of(heap, 0), None);
    let (due_views, keep_views): (Vec<_>, Vec<_>) =
        views_retired.drain(..).partition(|&(value, _)| value <= 10);
    views_retired = keep_views;
    if !due_views.is_empty() {
        order.push("views");
    }
    let due_images = table.due(10);
    if !due_images.is_empty() {
        order.push("images");
    }
    assert!(views_retired.is_empty());
    assert_eq!(order, vec!["scrub", "views", "images"]);
}
