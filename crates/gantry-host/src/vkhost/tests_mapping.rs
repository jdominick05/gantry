//! Texture views with a component mapping: what they may be used as. The
//! device test needs a Vulkan device with the validation layer:
//!
//! ```text
//! GANTRY_VKHOST_CONFORMANCE=1 \
//!     cargo test -p gantry-host --lib -- tests_mapping --nocapture --test-threads=1
//! ```

use ash::vk;
use gantry_host_api::descriptor::{Descriptor, DescriptorHeapDesc, DescriptorKind};
use gantry_host_api::resource::{
    ComponentMapping, ComponentSelect, Format, TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::{GpuError, HostGpu, TextureId};

use super::textures::{check_storage_image_slot, mapped_view_usage};
use super::VkHost;
use crate::context::{validation_errors, Context};

const RED: ComponentMapping = ComponentMapping {
    r: ComponentSelect::Red,
    g: ComponentSelect::Red,
    b: ComponentSelect::Red,
    a: ComponentSelect::One,
};

fn written_and_sampled() -> TextureDesc {
    TextureDesc::texture_2d(
        4,
        4,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            sampled: true,
            unordered_access: true,
            ..TextureUsage::NONE
        },
    )
}

#[test]
fn a_mapped_view_is_refused_as_a_storage_image_by_name() {
    let kept = mapped_view_usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE);
    assert_eq!(kept, vk::ImageUsageFlags::SAMPLED);
    let view = TextureViewDesc::level_zero(TextureId::new(1, 0), Format::R8G8B8A8Unorm);
    assert_eq!(
        check_storage_image_slot(
            &view,
            &written_and_sampled(),
            kept.contains(vk::ImageUsageFlags::STORAGE),
            true,
        ),
        Err(GpuError::InvalidArgument(
            "storage slot needs a storage view"
        ))
    );
}

#[test]
fn a_mapped_view_is_sampled_only_on_the_device() {
    if std::env::var("GANTRY_VKHOST_CONFORMANCE").as_deref() != Ok("1") {
        eprintln!("mapped views: SKIPPED: GANTRY_VKHOST_CONFORMANCE is not 1");
        return;
    }
    let errors = validation_errors();
    {
        let context = Context::new(true, Some(0), None).expect("a headless Vulkan device");
        let host = VkHost::new(context).expect("a VkHost");
        assert!(host.features().view_component_mapping);
        let texture = host.create_texture(&written_and_sampled()).unwrap();
        let desc = TextureViewDesc::level_zero(texture, Format::R8G8B8A8Unorm);
        let view = host.create_texture_view_mapped(&desc, RED).unwrap();
        let sampled = host
            .create_descriptor_heap(&DescriptorHeapDesc::new(
                DescriptorKind::ShaderResourceView,
                1,
            ))
            .unwrap();
        host.write_descriptors(sampled, 0, &[Descriptor::Texture(view)])
            .unwrap();
        let written = host
            .create_descriptor_heap(&DescriptorHeapDesc::new(
                DescriptorKind::UnorderedAccessView,
                1,
            ))
            .unwrap();
        assert_eq!(
            host.write_descriptors(written, 0, &[Descriptor::StorageTexture(view)]),
            Err(GpuError::InvalidArgument(
                "storage slot needs a storage view"
            ))
        );
        host.destroy_descriptor_heap(sampled);
        host.destroy_descriptor_heap(written);
        host.destroy_texture_view(view);
        host.destroy_texture(texture);
    }
    assert_eq!(validation_errors(), errors, "validation errors");
}
