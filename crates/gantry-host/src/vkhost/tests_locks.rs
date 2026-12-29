//! (#62) The lock split, on a device: the fence registry and the swapchain
//! registry are separate from the submission lock, so a thread parked behind
//! one of them (an acquire waits in the driver under the swapchain registry's
//! write lock) never holds up the others.
//!
//! These tests hold a lock themselves, which only this module can reach, and
//! show that the calls that must not take it finish anyway. They need a
//! device, so like the conformance suite they run only with
//! `GANTRY_VKHOST_CONFORMANCE=1` (and `GANTRY_VKHOST_DEVICE=N`).

use std::sync::mpsc;
use std::sync::{Arc, Barrier, Mutex, MutexGuard};
use std::time::Duration;

use ash::vk;
use gantry_host_api::command::{CommandListKind, SubmitDesc};
use gantry_host_api::descriptor::{BufferView, Descriptor, DescriptorHeapDesc, DescriptorKind};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, TextureDesc, TextureUsage,
    TextureViewDesc,
};
use gantry_host_api::{GpuError, HostGpu};

use super::heaps::buffer_record;
use super::tables::write_set;
use super::{A8Hook, VkHost, VkTexture};
use crate::context::{validation_errors, Context};
use crate::resources::MemoryKind;

/// One test on the device at a time.
static DEVICE_LOCK: Mutex<()> = Mutex::new(());

/// A host over a fresh headless context with validation on, or `None` when
/// the device tests are not enabled.
fn host() -> Option<(Arc<VkHost>, MutexGuard<'static, ()>)> {
    if std::env::var("GANTRY_VKHOST_CONFORMANCE").as_deref() != Ok("1") {
        println!("SKIPPED: GANTRY_VKHOST_CONFORMANCE is not 1; the lock tests did not run");
        return None;
    }
    let device = std::env::var("GANTRY_VKHOST_DEVICE")
        .ok()
        .map(|index| index.parse().expect("GANTRY_VKHOST_DEVICE is an index"))
        .or(Some(0));
    let guard = DEVICE_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let context = Context::new(true, device, None).expect("a headless Vulkan device");
    Some((Arc::new(VkHost::new(context).expect("a VkHost")), guard))
}

/// Run `work` on its own thread and fail unless it finishes: a call that
/// waits for a lock the test holds would never return.
fn finishes<T: Send + 'static>(what: &str, work: impl FnOnce() -> T + Send + 'static) -> T {
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = sender.send(work());
    });
    receiver
        .recv_timeout(Duration::from_secs(30))
        .unwrap_or_else(|_| panic!("{what} waited for a lock it must not take"))
}

#[test]
fn fence_calls_do_not_wait_for_the_submission_lock() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    let fence = host.create_fence(0).unwrap();
    host.submit(&SubmitDesc::new(&[]).signalling(fence, 1))
        .unwrap();
    host.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();

    // A submit, a present or an acquire's bookkeeping holds this lock.
    let held = host.submission();
    let other = Arc::clone(&host);
    let (first, second, waited, second_fence) = finishes("a fence query or wait", move || {
        let second_fence = other.create_fence(7).unwrap();
        (
            other.fence_value(fence).unwrap(),
            other.fence_value(second_fence).unwrap(),
            other.wait_fence(fence, 1, Some(1_000_000_000)),
            second_fence,
        )
    });
    assert_eq!((first, second), (1, 7));
    assert_eq!(waited, Ok(()));
    drop(held);

    host.destroy_fence(second_fence);
    host.destroy_fence(fence);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn submission_and_textures_do_not_wait_for_the_swapchain_registry() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    let fence = host.create_fence(0).unwrap();

    // An acquire holds this write lock for as long as the driver waits.
    let held = host.swapchains_write();
    let other = Arc::clone(&host);
    let (value, texture) = finishes("a submit, a texture or an idle wait", move || {
        let desc = TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
        let texture = other.create_texture(&desc).unwrap();
        other
            .submit(&SubmitDesc::new(&[]).signalling(fence, 1))
            .unwrap();
        other.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();
        other.wait_idle().unwrap();
        (other.fence_value(fence).unwrap(), texture)
    });
    assert_eq!(value, 1);
    drop(held);

    host.destroy_texture(texture);
    host.destroy_fence(fence);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn fence_wait_and_value_racing_destroy_is_sound() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();

    // Case 1: `last_use <= completed` while another thread is blocked inside
    // `vkWaitSemaphores`. Without `Arc` pinning, `destroy_fence` would call
    // `vkDestroySemaphore` immediately while the waiter is still in flight.
    {
        let fence = host.create_fence(0).unwrap();
        let (entered_tx, entered_rx) = mpsc::channel();
        let other = Arc::clone(&host);
        let waiter = std::thread::spawn(move || {
            let _ = entered_tx.send(());
            other.wait_fence(fence, 1, Some(150_000_000))
        });
        entered_rx.recv().unwrap();
        std::thread::sleep(Duration::from_millis(20));
        host.destroy_fence(fence);
        assert_eq!(host.fence_value(fence), Err(GpuError::InvalidHandle));
        assert_eq!(waiter.join().unwrap(), Err(GpuError::Timeout));
    }

    // Case 2: `last_use > completed` (retired against an in-flight submission)
    // while another thread is blocked inside `wait_fence`.
    {
        let gate = host.create_fence(0).unwrap();
        let target = host.create_fence(0).unwrap();
        let gate_sem = host.fences_read().fence(gate).unwrap();
        host.fences_write().schedule_for_test(gate, 1);
        host.submit(
            &SubmitDesc::new(&[])
                .waiting_on(gate, 1)
                .signalling(target, 1),
        )
        .unwrap();

        let (entered_tx, entered_rx) = mpsc::channel();
        let other = Arc::clone(&host);
        let waiter = std::thread::spawn(move || {
            let _ = entered_tx.send(());
            other.wait_fence(target, 1, Some(5_000_000_000))
        });
        entered_rx.recv().unwrap();
        std::thread::sleep(Duration::from_millis(20));
        host.destroy_fence(target);

        let signal_info = vk::SemaphoreSignalInfo::default()
            .semaphore(gate_sem.raw())
            .value(1);
        unsafe { host.context.device.signal_semaphore(&signal_info) }.unwrap();
        drop(gate_sem);
        assert_eq!(waiter.join().unwrap(), Ok(()));
        host.wait_idle().unwrap();
        host.destroy_fence(gate);
    }

    // Case 3: Tight concurrent race between `fence_value` / `wait_fence` and
    // `destroy_fence` across multiple threads.
    for _ in 0..100 {
        let fence = host.create_fence(5).unwrap();
        let barrier = Arc::new(Barrier::new(3));

        let h1 = Arc::clone(&host);
        let b1 = Arc::clone(&barrier);
        let t_val = std::thread::spawn(move || {
            b1.wait();
            for _ in 0..8 {
                match h1.fence_value(fence) {
                    Ok(5) | Err(GpuError::InvalidHandle) => {}
                    other => panic!("unexpected fence_value result: {other:?}"),
                }
            }
        });

        let h2 = Arc::clone(&host);
        let b2 = Arc::clone(&barrier);
        let t_wait = std::thread::spawn(move || {
            b2.wait();
            for _ in 0..8 {
                match h2.wait_fence(fence, 5, Some(0)) {
                    Ok(()) | Err(GpuError::InvalidHandle) => {}
                    other => panic!("unexpected wait_fence result: {other:?}"),
                }
            }
        });

        barrier.wait();
        host.destroy_fence(fence);
        t_val.join().unwrap();
        t_wait.join().unwrap();
    }

    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn destroying_texture_and_view_with_inflight_submission_is_validation_clean() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();

    let usage = TextureUsage {
        sampled: true,
        render_target: true,
        ..TextureUsage::NONE
    };
    let desc = TextureDesc {
        initial_state: ResourceState::RenderTarget,
        ..TextureDesc::texture_2d(8, 8, Format::R8G8B8A8Unorm, usage)
    };
    let tex1 = host.create_texture(&desc).unwrap();
    let view1 = host
        .create_texture_view(&TextureViewDesc::level_zero(tex1, Format::R8G8B8A8Unorm))
        .unwrap();
    let tex2 = host.create_texture(&desc).unwrap();
    let view2 = host
        .create_texture_view(&TextureViewDesc::level_zero(tex2, Format::R8G8B8A8Unorm))
        .unwrap();
    if host.texture_set.is_some() {
        let _ = host.image_slot(view1).unwrap();
        let _ = host.image_slot(view2).unwrap();
    }

    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(list).unwrap();
    // Reference `view1` directly in a dynamic-rendering clear so destroying its
    // `VkImageView` synchronously while this submission is incomplete triggers
    // `VUID-vkDestroyImageView-imageView-01026`.
    host.clear_render_target(list, view1, [0.25, 0.5, 0.75, 1.0])
        .unwrap();
    host.end_command_list(list).unwrap();

    // Hold the submission in flight behind a host-signalled timeline semaphore.
    let gate = host.create_fence(0).unwrap();
    let done = host.create_fence(0).unwrap();
    let gate_sem = host.fences_read().fence(gate).unwrap();
    host.fences_write().schedule_for_test(gate, 1);

    host.submit(
        &SubmitDesc::new(&[list])
            .waiting_on(gate, 1)
            .signalling(done, 1),
    )
    .unwrap();

    // Destroy `view1` (keeping `tex1` alive for the in-flight clear) and
    // `tex2` (destroying `view2` alongside its texture) while `list` is still
    // in flight. Both `VkImageView` sets must be deferred, not destroyed now.
    host.destroy_texture_view(view1);
    host.destroy_texture(tex2);
    assert_eq!(
        host.submission().views_retired.len(),
        2,
        "both destroyed views must be queued in views_retired while submission is in flight"
    );
    assert_eq!(validation_errors() - before, 0);

    // Unblock the submission and verify `wait_idle` drains every retired view.
    let signal_info = vk::SemaphoreSignalInfo::default()
        .semaphore(gate_sem.raw())
        .value(1);
    unsafe { host.context.device.signal_semaphore(&signal_info) }.unwrap();
    drop(gate_sem);
    host.wait_fence(done, 1, Some(10_000_000_000)).unwrap();
    host.wait_idle().unwrap();
    assert!(
        host.submission().views_retired.is_empty(),
        "retired views must drain once the submission completes"
    );

    host.destroy_texture(tex1);
    host.destroy_command_list(list);
    host.destroy_fence(done);
    host.destroy_fence(gate);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn destroying_texture_after_transition_with_post_transition_inflight_submission_is_validation_clean(
) {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();

    let usage = TextureUsage {
        sampled: true,
        render_target: true,
        ..TextureUsage::NONE
    };
    let desc = TextureDesc {
        initial_state: ResourceState::RenderTarget,
        ..TextureDesc::texture_2d(8, 8, Format::R8G8B8A8Unorm, usage)
    };
    let tex = host.create_texture(&desc).unwrap();
    let view = host
        .create_texture_view(&TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm))
        .unwrap();
    if host.texture_set.is_some() {
        let _ = host.image_slot(view).unwrap();
    }

    // Complete the initial layout transition first so `entry.ready <= completed`
    // before the post-transition submission is even submitted.
    host.wait_idle().unwrap();
    let ready = host.textures_read().get(tex).unwrap().ready;
    assert!(
        ready <= host.poll_timeline_completed(),
        "initial transition must already be complete before post-transition submit"
    );

    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(list).unwrap();
    // Reference `tex` via `view` in a post-transition submission. Destroying
    // the `VkImage` synchronously while this submission is in flight would
    // violate `VUID-vkDestroyImage-image-01000`.
    host.clear_render_target(list, view, [0.1, 0.2, 0.3, 1.0])
        .unwrap();
    host.end_command_list(list).unwrap();

    let gate = host.create_fence(0).unwrap();
    let done = host.create_fence(0).unwrap();
    let gate_sem = host.fences_read().fence(gate).unwrap();
    host.fences_write().schedule_for_test(gate, 1);

    host.submit(
        &SubmitDesc::new(&[list])
            .waiting_on(gate, 1)
            .signalling(done, 1),
    )
    .unwrap();

    // `ready <= completed < last`: destroying the texture must defer BOTH its
    // `VkImage` and its `VkImageView` until `last` completes.
    host.destroy_texture(tex);
    assert_eq!(
        host.submission().views_retired.len(),
        1,
        "destroyed texture view must stay queued while post-transition submission is in flight"
    );
    assert!(
        host.textures_read().has_retired(),
        "destroyed texture VkImage must stay queued while post-transition submission is in flight"
    );
    assert_eq!(validation_errors() - before, 0);

    // Unblock the submission and confirm both view and image drain cleanly.
    let signal_info = vk::SemaphoreSignalInfo::default()
        .semaphore(gate_sem.raw())
        .value(1);
    unsafe { host.context.device.signal_semaphore(&signal_info) }.unwrap();
    drop(gate_sem);
    host.wait_fence(done, 1, Some(10_000_000_000)).unwrap();
    host.wait_idle().unwrap();
    assert!(
        host.submission().views_retired.is_empty(),
        "retired views must drain once post-transition submission completes"
    );
    assert!(
        !host.textures_read().has_retired(),
        "retired VkImage must drain once post-transition submission completes"
    );

    host.destroy_command_list(list);
    host.destroy_fence(done);
    host.destroy_fence(gate);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn swapchain_release_images_destroys_auxiliary_views_and_returns_slots_to_baseline() {
    if std::env::var("GANTRY_VKHOST_CONFORMANCE").as_deref() != Ok("1") {
        println!("SKIPPED: GANTRY_VKHOST_CONFORMANCE is not 1; the lock tests did not run");
        return;
    }
    let device = std::env::var("GANTRY_VKHOST_DEVICE")
        .ok()
        .map(|index| index.parse().expect("GANTRY_VKHOST_DEVICE is an index"))
        .or(Some(0));
    let _guard = DEVICE_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let before = validation_errors();
    let context = Context::new(true, device, None).expect("a headless Vulkan device");
    let host = Arc::new(
        VkHost::with_a8_hook(context, A8Hook::Fallback).expect("a VkHost with A8 fallback"),
    );
    let Some(set_mutex) = host.texture_set.as_ref() else {
        drop(host);
        assert_eq!(validation_errors() - before, 0);
        return;
    };

    let baseline = write_set(set_mutex).used_slots();
    let mut swap_ids = Vec::new();
    let mut owned_images = Vec::new();

    // 1. Swapchain image with a fallback `A8Unorm` view that creates an
    //    auxiliary `slot_view` and occupies a binding-0 image slot.
    let a8_backing = host
        .allocator
        .create_image(
            vk::Extent3D {
                width: 4,
                height: 4,
                depth: 1,
            },
            vk::Format::R8_UNORM,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT,
            MemoryKind::Device,
        )
        .unwrap();
    let a8_desc = TextureDesc::texture_2d(
        4,
        4,
        Format::A8Unorm,
        TextureUsage {
            sampled: true,
            render_target: true,
            ..TextureUsage::NONE
        },
    );
    let a8_tex = host.textures_write().insert_swapchain_image(
        a8_desc,
        VkTexture {
            sparse: None,
            image: a8_backing.image,
            allocation: None,
            placed_heap: None,
            req_size: None,
        },
    );
    swap_ids.push(a8_tex);
    owned_images.push(a8_backing);

    let a8_view = host
        .create_texture_view(&TextureViewDesc::level_zero(a8_tex, Format::A8Unorm))
        .unwrap();
    let srv_heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            4,
        ))
        .unwrap();
    host.write_descriptors(srv_heap, 0, &[Descriptor::Texture(a8_view)])
        .unwrap();
    assert!(
        host.textures_read()
            .view(a8_view)
            .unwrap()
            .1
            .slot_view
            .is_some(),
        "A8 fallback swapchain view must own an auxiliary slot_view"
    );
    let mut expected_images = baseline.0 + 1;
    let mut expected_storage = baseline.1;

    // 2. When the device supports 64-bit storage atomics, also verify an
    //    `r64_view` + `storage_slot` + `storage_slot_r64` auxiliary pair.
    let mut r64_cleanup: Option<(vk::Image, crate::resources::Allocation)> = None;
    let mut uav_heap = None;
    if host.r64_storage_atomic_supported() {
        let r64_desc = TextureDesc::texture_2d(
            4,
            4,
            Format::R32G32Uint,
            TextureUsage {
                unordered_access: true,
                ..TextureUsage::NONE
            },
        );
        let spec = host
            .prepare_image_spec(&r64_desc, vk::ImageCreateFlags::empty())
            .unwrap();
        let mut create_list = super::textures::image_format_list(spec.view_formats.as_ref());
        let mut info = vk::ImageCreateInfo::default()
            .flags(spec.flags)
            .image_type(spec.ty)
            .format(spec.format)
            .extent(vk::Extent3D {
                width: 4,
                height: 4,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(spec.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if spec.view_formats.is_some() {
            info = info.push_next(&mut create_list);
        }
        let img = unsafe { host.context.device.create_image(&info, None) }.unwrap();
        let reqs = unsafe { host.context.device.get_image_memory_requirements(img) };
        let alloc = host
            .allocator
            .allocate(
                reqs,
                MemoryKind::Device,
                crate::resources::Placement::Optimal,
            )
            .unwrap();
        unsafe {
            host.context
                .device
                .bind_image_memory(img, alloc.memory, alloc.offset)
        }
        .unwrap();
        let r64_tex = host.textures_write().insert_swapchain_image(
            r64_desc,
            VkTexture {
                sparse: None,
                image: img,
                allocation: None,
                placed_heap: None,
                req_size: None,
            },
        );
        swap_ids.push(r64_tex);
        r64_cleanup = Some((img, alloc));

        let r64_view = host
            .create_texture_view(&TextureViewDesc::level_zero(r64_tex, Format::R32G32Uint))
            .unwrap();
        let heap = host
            .create_descriptor_heap(&DescriptorHeapDesc::new(
                DescriptorKind::UnorderedAccessView,
                4,
            ))
            .unwrap();
        host.write_descriptors(heap, 0, &[Descriptor::StorageTexture(r64_view)])
            .unwrap();
        let payload = *host.textures_read().view(r64_view).unwrap().1;
        assert!(payload.r64_view.is_some());
        assert!(payload.storage_slot.is_some());
        assert!(payload.storage_slot_r64.is_some());
        uav_heap = Some(heap);
        expected_storage += 2;
    }

    assert_eq!(
        write_set(set_mutex).used_slots(),
        (expected_images, expected_storage)
    );
    let _ = &mut expected_images;

    // Simulate swapchain resize / destroy releasing the old images while idle.
    host.wait_idle().unwrap();
    host.release_images(&swap_ids);

    assert_eq!(
        write_set(set_mutex).used_slots(),
        baseline,
        "release_images must return image and storage slot counts to baseline"
    );
    assert_eq!(
        write_set(set_mutex).record_slot(srv_heap, 0),
        None,
        "releasing swapchain image slots must scrub T# records naming them"
    );
    assert_eq!(host.texture_desc(a8_tex), Err(GpuError::InvalidHandle));

    host.destroy_descriptor_heap(srv_heap);
    if let Some(heap) = uav_heap {
        host.destroy_descriptor_heap(heap);
    }
    for img in owned_images {
        host.allocator.destroy_image(img);
    }
    if let Some((img, alloc)) = r64_cleanup {
        unsafe { host.context.device.destroy_image(img, None) };
        host.allocator.free(alloc);
    }
    drop(host);
    // Validation catches any leaked `slot_view` / `r64_view` on device teardown.
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn pure_buffer_overwrite_of_t_sharp_racing_slot_release_preserves_v_sharp() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    if host.texture_set.is_none() {
        drop(host);
        assert_eq!(validation_errors() - before, 0);
        return;
    }

    let heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            8,
        ))
        .unwrap();
    let buf = host
        .create_buffer(&BufferDesc::new(256, BufferUsage::STAGING).in_memory(MemoryClass::Device))
        .unwrap();
    let addr = host.buffer_address(buf).unwrap();
    let view = BufferView::raw(addr, 64);
    let v_desc = Descriptor::Buffer(view);
    let expected_record = buffer_record(&view, DescriptorKind::ShaderResourceView).unwrap();
    let expected_bytes: Vec<u8> = expected_record
        .words
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    assert!(
        expected_bytes.iter().any(|&b| b != 0),
        "expected V# bytes must be non-zero"
    );

    let tex_desc = TextureDesc {
        initial_state: ResourceState::Undefined,
        ..TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED)
    };

    for iter in 0..200 {
        let tex = host.create_texture(&tex_desc).unwrap();
        let tex_view = host
            .create_texture_view(&TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm))
            .unwrap();
        let t_descs = [Descriptor::Texture(tex_view); 4];
        host.write_descriptors(heap, 0, &t_descs).unwrap();

        let barrier = Arc::new(Barrier::new(2));
        let h_write = Arc::clone(&host);
        let b_write = Arc::clone(&barrier);
        let writer = std::thread::spawn(move || {
            b_write.wait();
            h_write
                .write_descriptors(heap, 0, &[v_desc, v_desc, v_desc, v_desc])
                .unwrap();
        });

        barrier.wait();
        // `initial_state = Undefined` means `completed == last`, so
        // `destroy_texture` immediately triggers `retire_slots` -> `Scrub::scrub`.
        host.destroy_texture(tex);
        writer.join().unwrap();

        // Read back the actual mapped heap memory and verify every overwritten
        // slot retains the V# bytes intact (never zeroed by a racing scrub).
        let heaps = host.heaps_read();
        let entry = heaps.get(heap).unwrap();
        let mapped = entry
            .memory
            .as_ref()
            .and_then(|b| b.mapped())
            .expect("shader-visible heap has mapped memory");
        for slot in 0..4usize {
            let actual = unsafe { std::slice::from_raw_parts(mapped.add(slot * 32), 32) };
            assert_eq!(
                actual,
                expected_bytes.as_slice(),
                "iter {iter} slot {slot}: V# record was corrupted/zeroed by racing Scrub::scrub"
            );
        }
        drop(heaps);
        let set = write_set(host.texture_set.as_ref().unwrap());
        for slot in 0..4u32 {
            assert_eq!(set.record_slot(heap, slot), None);
        }
    }

    host.destroy_buffer(buf);
    host.destroy_descriptor_heap(heap);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn signal_fence_releases_wait_fence_and_later_submission_cleanly() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();

    let fence = host.create_fence(0).unwrap();
    let done = host.create_fence(0).unwrap();

    // Before the CPU signals 5, a submission waiting on 5 is refused.
    assert_eq!(
        host.submit(
            &SubmitDesc::new(&[])
                .waiting_on(fence, 5)
                .signalling(done, 1)
        ),
        Err(GpuError::InvalidArgument(
            "submission waits on a value that was never signalled",
        ))
    );

    // Spawn a thread blocked in `wait_fence(fence, 5, ...)`.
    let (entered_tx, entered_rx) = mpsc::channel();
    let other = Arc::clone(&host);
    let waiter = std::thread::spawn(move || {
        let _ = entered_tx.send(());
        other.wait_fence(fence, 5, Some(5_000_000_000))
    });
    entered_rx.recv().unwrap();
    std::thread::sleep(Duration::from_millis(20));

    // CPU `signal_fence` advances the timeline semaphore and wakes `wait_fence`.
    host.signal_fence(fence, 5).unwrap();
    assert_eq!(waiter.join().unwrap(), Ok(()));
    assert_eq!(host.fence_value(fence), Ok(5));

    // A later GPU submission waiting on `fence` at 5 now succeeds and completes.
    host.submit(
        &SubmitDesc::new(&[])
            .waiting_on(fence, 5)
            .signalling(done, 1),
    )
    .unwrap();
    host.wait_fence(done, 1, Some(10_000_000_000)).unwrap();
    assert_eq!(host.fence_value(done), Ok(1));

    // Non-advancing signals (`<= scheduled`) are no-ops with zero validation errors.
    host.signal_fence(fence, 5).unwrap();
    host.signal_fence(fence, 3).unwrap();
    host.signal_fence(fence, 0).unwrap();
    assert_eq!(host.fence_value(fence), Ok(5));

    // If the device's real `max_fence_step` leaves room inside `u64`, verify
    // `> max_fence_step` directly on this host.
    if let Some(too_far) = 5u64
        .checked_add(host.max_fence_step)
        .and_then(|v| v.checked_add(1))
    {
        assert_eq!(
            host.signal_fence(fence, too_far),
            Err(GpuError::InvalidArgument(
                "fence signal is too far ahead of the fence",
            ))
        );
        assert_eq!(host.fence_value(fence), Ok(5));
    }

    // Stale/destroyed fence returns `InvalidHandle`.
    host.destroy_fence(done);
    host.destroy_fence(fence);
    assert_eq!(host.signal_fence(fence, 6), Err(GpuError::InvalidHandle));
    drop(host);

    // Also verify the `> max_fence_step` guard unconditionally on a fresh
    // `VkHost` with a bounded step limit, even on drivers whose hardware limit
    // is `u64::MAX`.
    let device = std::env::var("GANTRY_VKHOST_DEVICE")
        .ok()
        .map(|index| index.parse().expect("GANTRY_VKHOST_DEVICE is an index"))
        .or(Some(0));
    let context = Context::new(true, device, None).expect("a headless Vulkan device");
    let mut bounded = VkHost::new(context).expect("a VkHost");
    bounded.max_fence_step = 10;
    let bounded_fence = bounded.create_fence(2).unwrap();
    assert_eq!(
        bounded.signal_fence(bounded_fence, 13),
        Err(GpuError::InvalidArgument(
            "fence signal is too far ahead of the fence",
        ))
    );
    assert_eq!(bounded.fence_value(bounded_fence), Ok(2));
    bounded.signal_fence(bounded_fence, 12).unwrap();
    assert_eq!(bounded.fence_value(bounded_fence), Ok(12));
    bounded.destroy_fence(bounded_fence);
    drop(bounded);

    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn signal_fence_with_pending_gpu_signal_is_validation_clean() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();

    let gate = host.create_fence(0).unwrap();
    let fence = host.create_fence(0).unwrap();
    let gate_sem = host.fences_read().fence(gate).unwrap();
    host.fences_write().schedule_for_test(gate, 1);

    // Enqueue a pending GPU signal `fence = 1` gated behind `gate = 1`.
    host.submit(
        &SubmitDesc::new(&[])
            .waiting_on(gate, 1)
            .signalling(fence, 1),
    )
    .unwrap();
    assert_eq!(host.fence_value(fence), Ok(0));

    // While `fence = 1` is still pending on the queue, CPU calls
    // `signal_fence(fence, 2)` and `signal_fence(fence, 3)`. Must route
    // through a signal-only queue submission (avoiding
    // `VUID-VkSemaphoreSignalInfo-value-03259`) without blocking the CPU.
    host.signal_fence(fence, 2).unwrap();
    host.signal_fence(fence, 3).unwrap();
    // Non-advancing signal while still pending stays a no-op.
    host.signal_fence(fence, 2).unwrap();

    // Unblock `gate = 1`; the queue executes `fence = 1 -> 2 -> 3` in FIFO order.
    let signal_info = vk::SemaphoreSignalInfo::default()
        .semaphore(gate_sem.raw())
        .value(1);
    unsafe { host.context.device.signal_semaphore(&signal_info) }.unwrap();
    drop(gate_sem);

    host.wait_fence(fence, 3, Some(10_000_000_000)).unwrap();
    assert_eq!(host.fence_value(fence), Ok(3));

    host.wait_idle().unwrap();
    host.destroy_fence(fence);
    host.destroy_fence(gate);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn memory_stats_return_to_baseline_after_create_destroy_and_failed_creations() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    let baseline = host.memory_stats().expect("VkHost reports memory_stats");

    // Failed creations must leave every counter unchanged.
    assert!(host
        .create_buffer(&BufferDesc::new(0, BufferUsage::STAGING))
        .is_err());
    assert!(host
        .create_texture(&TextureDesc::texture_2d(
            0,
            0,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))
        .is_err());
    assert!(host
        .create_heap(&gantry_host_api::MemoryHeapDesc::new(
            0,
            MemoryClass::Device
        ))
        .is_err());
    assert_eq!(host.memory_stats(), Some(baseline));

    // Create suballocated Device + Upload + Readback buffers, a texture + view,
    // and an explicit placed heap with a placed buffer.
    let dev_buf = host
        .create_buffer(&BufferDesc::new(4096, BufferUsage::STAGING).in_memory(MemoryClass::Device))
        .unwrap();
    let up_buf = host
        .create_buffer(&BufferDesc::new(2048, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let rb_buf = host
        .create_buffer(
            &BufferDesc::new(1024, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
        )
        .unwrap();
    let tex = host
        .create_texture(&TextureDesc::texture_2d(
            64,
            64,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let view = host
        .create_texture_view(&TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm))
        .unwrap();
    let heap_size = 256 * 1024;
    let heap = host
        .create_heap(&gantry_host_api::MemoryHeapDesc::new(
            heap_size,
            MemoryClass::Device,
        ))
        .unwrap();
    let placed_buf = host
        .create_placed_buffer(
            heap,
            0,
            &BufferDesc::new(4096, BufferUsage::STAGING).in_memory(MemoryClass::Device),
        )
        .unwrap();
    // Failed placed creation (out of range) must leave counters unchanged.
    let mid = host.memory_stats().unwrap();
    assert!(host
        .create_placed_buffer(
            heap,
            heap_size,
            &BufferDesc::new(4096, BufferUsage::STAGING).in_memory(MemoryClass::Device),
        )
        .is_err());
    assert_eq!(host.memory_stats(), Some(mid));

    assert!(mid.device.live_allocations > baseline.device.live_allocations);
    assert!(mid.device.bytes_requested <= mid.device.used_bytes);
    assert!(mid.device.used_bytes <= mid.device.block_bytes);
    assert!(mid.upload.live_allocations > baseline.upload.live_allocations);
    assert!(mid.readback.live_allocations > baseline.readback.live_allocations);
    assert_eq!(mid.live_image_count, baseline.live_image_count + 1);
    assert!(mid.live_image_requirements_bytes > baseline.live_image_requirements_bytes);
    assert_eq!(mid.live_buffer_count, baseline.live_buffer_count + 4);
    assert!(mid.live_buffer_requirements_bytes > baseline.live_buffer_requirements_bytes);
    assert!(mid.staging_and_upload_buffer_bytes > baseline.staging_and_upload_buffer_bytes);
    assert!(mid.staging_and_upload_buffer_bytes <= mid.live_buffer_requirements_bytes);
    assert_eq!(
        mid.dedicated_or_placed_heap_count,
        baseline.dedicated_or_placed_heap_count + 1
    );
    assert_eq!(
        mid.dedicated_or_placed_heap_bytes,
        baseline.dedicated_or_placed_heap_bytes + heap_size
    );
    assert_eq!(mid.live_image_views, baseline.live_image_views + 1);

    // Destroying the heap handle while `placed_buf` is still bound must keep
    // the heap bytes counted until `placed_buf` is destroyed.
    host.destroy_heap(heap);
    assert_eq!(
        host.memory_stats().unwrap().dedicated_or_placed_heap_bytes,
        baseline.dedicated_or_placed_heap_bytes + heap_size
    );

    host.destroy_buffer(placed_buf);
    host.destroy_texture_view(view);
    host.destroy_texture(tex);
    host.destroy_buffer(rb_buf);
    host.destroy_buffer(up_buf);
    host.destroy_buffer(dev_buf);
    host.wait_idle().unwrap();

    // Trigger retirement collection for the destroyed texture/view.
    let fence = host.create_fence(0).unwrap();
    host.submit(&SubmitDesc::new(&[]).signalling(fence, 1))
        .unwrap();
    host.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();
    host.destroy_fence(fence);

    assert_eq!(host.memory_stats(), Some(baseline));
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn texture_view_slots_are_the_indexes_in_the_heap_records() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    let texture = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                unordered_access: true,
                ..TextureUsage::default()
            },
        ))
        .unwrap();
    let view = host
        .create_texture_view(&TextureViewDesc::level_zero(texture, Format::R8G8B8A8Unorm))
        .unwrap();
    if host.texture_set.is_none() {
        println!("SKIPPED: the device has no fixed texture set");
        assert!(matches!(
            host.texture_view_slots(view),
            Err(GpuError::Unsupported(_))
        ));
        return;
    }
    // The query takes nothing.
    assert_eq!(host.texture_view_slots(view), Ok(Default::default()));
    assert_eq!(host.texture_view_slots(view), Ok(Default::default()));

    let heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            2,
        ))
        .unwrap();
    host.write_descriptors(heap, 0, &[Descriptor::Texture(view)])
        .unwrap();
    host.write_descriptors(heap, 1, &[Descriptor::StorageTexture(view)])
        .unwrap();
    let slots = host.texture_view_slots(view).unwrap();
    assert_eq!(slots.sampled, Some(host.image_slot(view).unwrap()));
    assert_eq!(slots.storage, Some(host.storage_image_slot(view).unwrap()));
    assert_eq!(slots.storage_atomic64, None);

    let heaps = host.heaps_read();
    let entry = heaps.get(heap).unwrap();
    assert_eq!(entry.record(0).map(|record| record.words[0]), slots.sampled);
    assert_eq!(entry.record(1).map(|record| record.words[0]), slots.storage);
    drop(heaps);

    // An `R32G32Uint` storage view takes a second slot where the device has
    // 64-bit image atomics, and its record names it in word 7.
    let pairs = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R32G32Uint,
            TextureUsage {
                unordered_access: true,
                ..TextureUsage::default()
            },
        ))
        .unwrap();
    let pair_view = host
        .create_texture_view(&TextureViewDesc::level_zero(pairs, Format::R32G32Uint))
        .unwrap();
    host.write_descriptors(heap, 0, &[Descriptor::StorageTexture(pair_view)])
        .unwrap();
    let pair_slots = host.texture_view_slots(pair_view).unwrap();
    let heaps = host.heaps_read();
    let record = heaps.get(heap).unwrap().record(0).unwrap();
    assert_eq!(pair_slots.storage, Some(record.words[0]));
    if host.r64_storage_atomic_supported() {
        assert_ne!(record.words[7], 0);
        assert_eq!(pair_slots.storage_atomic64, Some(record.words[7]));
        assert_ne!(pair_slots.storage_atomic64, pair_slots.storage);
    } else {
        println!("the device has no 64-bit image atomics: no second slot");
        assert_eq!((record.words[7], pair_slots.storage_atomic64), (0, None));
    }
    drop(heaps);
    host.destroy_texture(pairs);

    host.destroy_texture_view(view);
    assert_eq!(host.texture_view_slots(view), Err(GpuError::InvalidHandle));
    host.destroy_descriptor_heap(heap);
    host.destroy_texture(texture);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}
