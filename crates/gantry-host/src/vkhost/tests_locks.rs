//! (#62) The lock split, on a device: the fence registry and the swapchain
//! registry are separate from the submission lock, so a thread parked behind
//! one of them (an acquire waits in the driver under the swapchain registry's
//! write lock) never holds up the others.
//!
//! These tests hold a lock themselves, which only this module can reach, and
//! show that the calls that must not take it finish anyway. They need a
//! device, so like the conformance suite they run only with
//! `GANTRY_VKHOST_CONFORMANCE=1` (and `GANTRY_VKHOST_DEVICE=N`).

use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::sync::{Arc, Barrier, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use ash::vk;
use gantry_host_api::command::{BufferCopy, BufferRange, CommandListKind, SubmitDesc};
use gantry_host_api::descriptor::{
    BufferView, Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, TextureDesc, TextureUsage,
    TextureViewDesc,
};
use gantry_host_api::{CommandListId, GpuError, HostGpu, HostMemoryStats};

use super::heaps::buffer_record;
use super::pool_cache::{PoolCacheLimits, CMD_BASE_BYTES, POOL_DRAIN_BYTES};
use super::tables::{lock_list, write_set};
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
            cached_address: None,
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
                cached_address: None,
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

    // Finished command pools are kept for the next list and their totals only
    // grow, so they are checked by themselves: without a list, every live pool
    // is kept or waits for the GPU.
    // Before trimming retained empty allocator blocks, live allocations,
    // requested bytes, and used bytes must already be back at baseline.
    let before_trim = host.memory_stats().unwrap();
    for (name, end_kind, base_kind) in [
        ("device", before_trim.device, baseline.device),
        ("upload", before_trim.upload, baseline.upload),
        ("readback", before_trim.readback, baseline.readback),
        (
            "device_host_coherent",
            before_trim.device_host_coherent,
            baseline.device_host_coherent,
        ),
    ] {
        assert_eq!(
            end_kind.live_allocations, base_kind.live_allocations,
            "{name} live_allocations"
        );
        assert_eq!(
            end_kind.bytes_requested, base_kind.bytes_requested,
            "{name} bytes_requested"
        );
        assert_eq!(
            end_kind.used_bytes, base_kind.used_bytes,
            "{name} used_bytes"
        );
    }
    // Trim retained empty blocks so block counts and reserved block bytes must
    // return to exact baseline (no hardcoded per-device memory-type cap).
    host.allocator.free_empty_blocks();
    let end = host.memory_stats().unwrap();
    assert_eq!(end.command_pools_held, 0);
    assert_pools_add_up(&end);
    let end = HostMemoryStats {
        live_command_pools: baseline.live_command_pools,
        command_pools_held: baseline.command_pools_held,
        command_pools_in_flight: baseline.command_pools_in_flight,
        command_pools_cached: baseline.command_pools_cached,
        command_pools_created: baseline.command_pools_created,
        command_pools_reused: baseline.command_pools_reused,
        command_pools_peak: baseline.command_pools_peak,
        command_buffers_live: baseline.command_buffers_live,
        command_buffers_peak: baseline.command_buffers_peak,
        command_lists_recording_peak: baseline.command_lists_recording_peak,
        ..end
    };
    assert_eq!(end, baseline);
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

fn raw_pool_of(host: &VkHost, list: CommandListId) -> vk::CommandPool {
    let entry_arc = host.list_entry(list).expect("live command list");
    let entry = lock_list(&entry_arc);
    entry.list.payload.pool
}

/// Wait for the device, so that the host has seen every earlier submission
/// complete and has taken back what waited for it.
fn catch_up(host: &VkHost) {
    host.wait_idle().unwrap();
}

#[test]
fn a_pool_is_shared_once_a_list_ends_and_its_buffers_wait_for_the_gpu() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    let start = host.memory_stats().unwrap();

    let src = host
        .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let dst = host
        .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Readback))
        .unwrap();
    let pattern: [u8; 16] = [
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
        0x01,
    ];
    let mut map = host.map_buffer(src, 0, 16).unwrap();
    map.write(0, &pattern).unwrap();
    host.unmap_buffer(map);
    let copy = BufferCopy::new(BufferRange::new(src, 0, 16), dst, 0);

    // Submit `first` behind `gate`, then destroy it while it is still pending.
    let gate = host.create_fence(0).unwrap();
    let done = host.create_fence(0).unwrap();
    let gate_sem = host.fences_read().fence(gate).unwrap();
    host.fences_write().schedule_for_test(gate, 1);
    let first = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(first).unwrap();
    let pool = raw_pool_of(&host, first);
    host.copy_buffer(first, &copy).unwrap();
    host.end_command_list(first).unwrap();
    host.submit(
        &SubmitDesc::new(&[first])
            .waiting_on(gate, 1)
            .signalling(done, 1),
    )
    .unwrap();
    host.destroy_command_list(first);

    // The next list records into the same pool while that buffer is pending.
    let second = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(second).unwrap();
    assert_eq!(raw_pool_of(&host, second), pool);
    host.copy_buffer(second, &copy).unwrap();
    host.end_command_list(second).unwrap();
    assert_eq!(validation_errors() - before, 0);
    let stats = host.memory_stats().unwrap();
    assert_eq!(stats.command_pools_created - start.command_pools_created, 1);
    assert_eq!(stats.command_buffers_live - start.command_buffers_live, 2);

    let signal_info = vk::SemaphoreSignalInfo::default()
        .semaphore(gate_sem.raw())
        .value(1);
    unsafe { host.context.device.signal_semaphore(&signal_info) }.unwrap();
    drop(gate_sem);
    host.submit(&SubmitDesc::new(&[second]).signalling(done, 2))
        .unwrap();
    host.wait_fence(done, 2, Some(10_000_000_000)).unwrap();
    catch_up(&host);

    // Both buffers have completed: the pool resets and reuses one of them,
    // keeping the other as a spare.
    host.begin_command_list(second).unwrap();
    assert_eq!(raw_pool_of(&host, second), pool);
    let stats = host.memory_stats().unwrap();
    assert_eq!(stats.command_buffers_live - start.command_buffers_live, 2);

    // Another kind, and a list recording at the same time, have their own.
    let graphics = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(graphics).unwrap();
    assert_ne!(raw_pool_of(&host, graphics), pool);
    let other = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(other).unwrap();
    assert_ne!(raw_pool_of(&host, other), pool);

    host.copy_buffer(second, &copy).unwrap();
    host.end_command_list(second).unwrap();
    host.submit(&SubmitDesc::new(&[second]).signalling(done, 3))
        .unwrap();
    host.wait_fence(done, 3, Some(10_000_000_000)).unwrap();
    let mut readback = [0u8; 16];
    let mut map = host.map_buffer(dst, 0, 16).unwrap();
    map.read(0, &mut readback).unwrap();
    host.unmap_buffer(map);
    assert_eq!(readback, pattern);

    host.destroy_command_list(other);
    host.destroy_command_list(graphics);
    host.destroy_command_list(second);
    let stats = host.memory_stats().unwrap();
    assert_eq!(stats.command_pools_held, 0);
    assert_pools_add_up(&stats);
    host.destroy_fence(done);
    host.destroy_fence(gate);
    host.destroy_buffer(dst);
    host.destroy_buffer(src);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn a_pool_empties_in_a_loop_that_submits_and_waits() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    let start = host.memory_stats().unwrap();
    let list = host.create_command_list(CommandListKind::Copy).unwrap();
    let done = host.create_fence(0).unwrap();
    let gate = host.create_fence(0).unwrap();
    let gate_sem = host.fences_read().fence(gate).unwrap();
    host.fences_write().schedule_for_test(gate, 1);
    host.begin_command_list(list).unwrap();
    host.end_command_list(list).unwrap();
    // Held back until `submit` has returned, so it cannot have seen it run.
    host.submit(
        &SubmitDesc::new(&[list])
            .waiting_on(gate, 1)
            .signalling(done, 1),
    )
    .unwrap();
    let signal_info = vk::SemaphoreSignalInfo::default()
        .semaphore(gate_sem.raw())
        .value(1);
    unsafe { host.context.device.signal_semaphore(&signal_info) }.unwrap();
    drop(gate_sem);
    host.wait_fence(done, 1, Some(10_000_000_000)).unwrap();
    // The host's own timeline is signalled by the same submission, not
    // necessarily first. Wait for it without moving what the host has cached.
    let submitted = host.last_submitted.load(Ordering::Acquire);
    let wait = vk::SemaphoreWaitInfo::default()
        .semaphores(std::slice::from_ref(&host.timeline_semaphore))
        .values(std::slice::from_ref(&submitted));
    unsafe { host.context.device.wait_semaphores(&wait, 10_000_000_000) }.unwrap();
    assert!(host.last_completed.load(Ordering::Acquire) < submitted);

    // The wait was for the caller's fence only; `begin` still sees that the
    // GPU is done, so the pool resets and reuses the buffer (live count stays 1).
    host.begin_command_list(list).unwrap();
    let stats = host.memory_stats().unwrap();
    assert_eq!(stats.command_buffers_live - start.command_buffers_live, 1);
    assert_eq!(stats.command_pools_created - start.command_pools_created, 1);
    host.destroy_command_list(list);
    host.destroy_fence(done);
    host.destroy_fence(gate);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn a_long_lists_pool_goes_when_it_is_destroyed_or_reset_after_a_fence_wait() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    host.command_pools.set_limits(PoolCacheLimits {
        discard_bytes: 16 * CMD_BASE_BYTES,
        ..host.command_pools.limits()
    });
    let src = host
        .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let dst = host
        .create_buffer(&BufferDesc::new(256, BufferUsage::STAGING).in_memory(MemoryClass::Device))
        .unwrap();
    let done = host.create_fence(0).unwrap();
    let gate = host.create_fence(0).unwrap();
    let gate_sem = host.fences_read().fence(gate).unwrap();
    let list = host.create_command_list(CommandListKind::Copy).unwrap();
    for round in 1..=2u64 {
        host.fences_write().schedule_for_test(gate, round);
        host.begin_command_list(list).unwrap();
        for index in 0..20 {
            let copy = BufferCopy::new(BufferRange::new(src, 0, 8), dst, index * 8);
            host.copy_buffer(list, &copy).unwrap();
        }
        host.end_command_list(list).unwrap();
        // Held back until `submit` has returned, so it cannot have seen it run.
        host.submit(
            &SubmitDesc::new(&[list])
                .waiting_on(gate, round)
                .signalling(done, round),
        )
        .unwrap();
        assert_eq!(host.memory_stats().unwrap().command_pools_in_flight, 1);
        let signal_info = vk::SemaphoreSignalInfo::default()
            .semaphore(gate_sem.raw())
            .value(round);
        unsafe { host.context.device.signal_semaphore(&signal_info) }.unwrap();
        host.wait_fence(done, round, Some(10_000_000_000)).unwrap();
        // The host's own timeline, without moving what the host has cached.
        let submitted = host.last_submitted.load(Ordering::Acquire);
        let wait = vk::SemaphoreWaitInfo::default()
            .semaphores(std::slice::from_ref(&host.timeline_semaphore))
            .values(std::slice::from_ref(&submitted));
        unsafe { host.context.device.wait_semaphores(&wait, 10_000_000_000) }.unwrap();
        assert!(host.last_completed.load(Ordering::Acquire) < submitted);

        if round == 1 {
            host.reset_command_list(list).unwrap();
        } else {
            host.destroy_command_list(list);
        }
        let stats = host.memory_stats().unwrap();
        assert_eq!(stats.command_pools_in_flight, 0, "round {round}");
    }
    drop(gate_sem);
    host.destroy_fence(done);
    host.destroy_fence(gate);
    host.destroy_buffer(dst);
    host.destroy_buffer(src);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn a_list_begun_on_one_thread_is_ended_on_another() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    let list = host.create_command_list(CommandListKind::Copy).unwrap();
    let done = host.create_fence(0).unwrap();
    for round in 1..=8 {
        let begins = Arc::clone(&host);
        finishes("begin", move || begins.begin_command_list(list)).unwrap();
        let ends = Arc::clone(&host);
        finishes("end", move || ends.end_command_list(list)).unwrap();
        host.submit(&SubmitDesc::new(&[list]).signalling(done, round))
            .unwrap();
    }
    host.wait_fence(done, 8, Some(10_000_000_000)).unwrap();
    host.destroy_command_list(list);
    host.destroy_fence(done);
    assert_eq!(host.memory_stats().unwrap().command_pools_held, 0);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn idle_pools_are_bounded_and_a_long_list_retires_its_pool() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    let custom = PoolCacheLimits {
        max_per_bucket: 2,
        max_internal: 1,
        max_total_pools: 4,
        discard_bytes: 16 * CMD_BASE_BYTES,
        drain_bytes: POOL_DRAIN_BYTES,
        ..host.command_pools.limits()
    };
    host.command_pools.set_limits(custom);

    // Five lists recording at once have five pools; two are kept.
    let lists: Vec<_> = (0..5)
        .map(|_| {
            let list = host.create_command_list(CommandListKind::Copy).unwrap();
            host.begin_command_list(list).unwrap();
            list
        })
        .collect();
    assert_eq!(host.memory_stats().unwrap().command_pools_held, 5);
    for &list in &lists {
        host.end_command_list(list).unwrap();
    }
    for list in lists {
        host.destroy_command_list(list);
    }
    // No submission is needed for the pools over the bound to go.
    let stats = host.memory_stats().unwrap();
    assert_eq!(stats.command_pools_cached, 2);
    assert_eq!(stats.live_command_pools, 2);

    let src = host
        .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let dst = host
        .create_buffer(&BufferDesc::new(256, BufferUsage::STAGING).in_memory(MemoryClass::Device))
        .unwrap();
    // A very long list: its pool is handed out no more, and goes once the list
    // has run.
    let big = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(big).unwrap();
    for index in 0..20 {
        // Each copy writes its own bytes, so none needs a barrier.
        let copy = BufferCopy::new(BufferRange::new(src, 0, 8), dst, index * 8);
        host.copy_buffer(big, &copy).unwrap();
    }
    host.end_command_list(big).unwrap();
    assert_eq!(host.memory_stats().unwrap().command_pools_in_flight, 1);
    host.submit(&SubmitDesc::new(&[big])).unwrap();
    catch_up(&host);
    let stats = host.memory_stats().unwrap();
    assert_eq!(stats.command_pools_in_flight, 0);
    assert_eq!(stats.live_command_pools, 1);

    host.destroy_command_list(big);
    host.destroy_buffer(dst);
    host.destroy_buffer(src);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn list_lifecycle_and_invalid_submit_do_not_wait_for_submission_lock() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();

    let src = host
        .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let dst = host
        .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Device))
        .unwrap();
    let dead_buf = host
        .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Device))
        .unwrap();

    // Hold `submission` across the entire worker thread execution.
    let held = host.submission();
    let other = Arc::clone(&host);
    finishes(
        "create, begin, record, end, reset, destroy, and invalid submit",
        move || {
            let list = other.create_command_list(CommandListKind::Copy).unwrap();
            other.begin_command_list(list).unwrap();
            other
                .copy_buffer(list, &BufferCopy::new(BufferRange::new(src, 0, 16), dst, 0))
                .unwrap();
            // Submitting an open list must fail without waiting for `submission`.
            assert_eq!(
                other.submit(&SubmitDesc::new(&[list])),
                Err(GpuError::InvalidArgument("command list is not closed"))
            );
            other.end_command_list(list).unwrap();
            // Duplicate list must fail without waiting for `submission`.
            assert_eq!(
                other.submit(&SubmitDesc::new(&[list, list])),
                Err(GpuError::InvalidArgument(
                    "duplicate command list in submission",
                ))
            );
            // Reset and destroy must finish without waiting for `submission`.
            other.reset_command_list(list).unwrap();
            other.destroy_command_list(list);
            // Stale list must fail without waiting for `submission`.
            assert_eq!(
                other.submit(&SubmitDesc::new(&[list])),
                Err(GpuError::InvalidHandle)
            );
            // A list referencing a destroyed buffer must fail without waiting for `submission`.
            let list_dead = other.create_command_list(CommandListKind::Copy).unwrap();
            other.begin_command_list(list_dead).unwrap();
            other
                .copy_buffer(
                    list_dead,
                    &BufferCopy::new(BufferRange::new(src, 0, 16), dead_buf, 0),
                )
                .unwrap();
            other.end_command_list(list_dead).unwrap();
            other.destroy_buffer(dead_buf);
            assert_eq!(
                other.submit(&SubmitDesc::new(&[list_dead])),
                Err(GpuError::InvalidHandle)
            );
            other.destroy_command_list(list_dead);
        },
    );
    drop(held);

    host.destroy_buffer(dst);
    host.destroy_buffer(src);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

/// A submit checks its lists before it takes the submission lock. An object
/// destroyed after that check is not covered by any committed value, so the
/// submit has to look again under the lock.
#[test]
fn a_destroy_between_the_check_and_the_submission_lock_refuses_the_submit() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    let src = host
        .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let dst = host
        .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Device))
        .unwrap();
    let list = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(list).unwrap();
    host.copy_buffer(list, &BufferCopy::new(BufferRange::new(src, 0, 16), dst, 0))
        .unwrap();
    host.end_command_list(list).unwrap();

    let held = host.submission();
    let other = Arc::clone(&host);
    let submit = std::thread::spawn(move || other.submit(&SubmitDesc::new(&[list])));
    // The submit keeps the list locked from its first check to its end.
    let entry = host.list_entry(list).unwrap();
    let start = std::time::Instant::now();
    while entry.try_lock().is_ok() {
        assert!(start.elapsed() < Duration::from_secs(30), "no submit began");
        std::thread::yield_now();
    }
    std::thread::sleep(Duration::from_millis(200));
    host.destroy_buffer(dst);
    drop(held);
    assert_eq!(submit.join().unwrap(), Err(GpuError::InvalidHandle));

    host.destroy_command_list(list);
    host.destroy_buffer(src);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn many_threads_create_record_submit_and_destroy_lists_concurrently() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();

    const THREADS: usize = 4;
    const ITERS: usize = 64;
    let start = Arc::new(Barrier::new(THREADS));
    let mut handles = Vec::with_capacity(THREADS);

    for tid in 0..THREADS {
        let host = Arc::clone(&host);
        let start = Arc::clone(&start);
        handles.push(std::thread::spawn(move || {
            let src = host
                .create_buffer(
                    &BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Upload),
                )
                .unwrap();
            let dst = host
                .create_buffer(
                    &BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
                )
                .unwrap();
            let fence = host.create_fence(0).unwrap();
            let copy = BufferCopy::new(BufferRange::new(src, 0, 8), dst, 0);
            let kind = if tid % 2 == 0 {
                CommandListKind::Copy
            } else {
                CommandListKind::Graphics
            };

            start.wait();
            for iter in 1..=ITERS {
                let tag = ((tid as u64) << 32) | (iter as u64);
                let mut map = host.map_buffer(src, 0, 8).unwrap();
                map.write(0, &tag.to_le_bytes()).unwrap();
                host.unmap_buffer(map);

                let list = host.create_command_list(kind).unwrap();
                host.begin_command_list(list).unwrap();
                host.copy_buffer(list, &copy).unwrap();
                host.end_command_list(list).unwrap();
                host.submit(&SubmitDesc::new(&[list]).signalling(fence, iter as u64))
                    .unwrap();

                if iter % 2 == 1 {
                    // Destroy while likely still in flight to stress retirement
                    // and concurrent reclamation.
                    host.destroy_command_list(list);
                    host.wait_fence(fence, iter as u64, Some(10_000_000_000))
                        .unwrap();
                } else {
                    // Wait first, then destroy to stress immediate pool reset
                    // and reuse.
                    host.wait_fence(fence, iter as u64, Some(10_000_000_000))
                        .unwrap();
                    host.destroy_command_list(list);
                }

                let mut out = [0u8; 8];
                let mut map = host.map_buffer(dst, 0, 8).unwrap();
                map.read(0, &mut out).unwrap();
                host.unmap_buffer(map);
                assert_eq!(u64::from_le_bytes(out), tag);
            }

            host.destroy_fence(fence);
            host.destroy_buffer(dst);
            host.destroy_buffer(src);
        }));
    }

    for handle in handles {
        handle.join().unwrap();
    }
    host.wait_idle().unwrap();
    let stats = host.memory_stats().unwrap();
    assert_eq!(stats.command_pools_held, 0);
    assert!(stats.live_command_pools <= THREADS as u64, "{stats:?}");
    assert!(
        stats.command_lists_recording_peak <= THREADS as u64,
        "{stats:?}"
    );
    assert_pools_add_up(&stats);

    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn two_threads_preserve_submission_order_with_shared_timeline_fence() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();

    let src_a = host
        .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let src_b = host
        .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let dst = host
        .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Readback))
        .unwrap();
    let shared = host.create_fence(0).unwrap();

    // Part 1: Chained ordering across two threads sharing one timeline fence.
    // Thread A submits `v -> v + 1` (writing `a_word`), notifies Thread B
    // immediately after `submit` returns, and Thread B submits `v + 1 -> v + 2`
    // (writing `b_word`). GPU execution must strictly preserve A then B.
    let mut next_val = 0u64;
    for round in 0..32u32 {
        let a_word = 0xA000_0000u32 | round;
        let b_word = 0xB000_0000u32 | round;
        let mut map = host.map_buffer(src_a, 0, 4).unwrap();
        map.write(0, &a_word.to_le_bytes()).unwrap();
        host.unmap_buffer(map);
        let mut map = host.map_buffer(src_b, 0, 4).unwrap();
        map.write(0, &b_word.to_le_bytes()).unwrap();
        host.unmap_buffer(map);

        let v0 = next_val;
        let v1 = v0 + 1;
        let v2 = v0 + 2;
        next_val = v2;

        let (tx, rx) = mpsc::channel();
        let h_a = Arc::clone(&host);
        let h_b = Arc::clone(&host);
        let t_a = std::thread::spawn(move || {
            let list = h_a.create_command_list(CommandListKind::Copy).unwrap();
            h_a.begin_command_list(list).unwrap();
            h_a.copy_buffer(
                list,
                &BufferCopy::new(BufferRange::new(src_a, 0, 4), dst, 0),
            )
            .unwrap();
            h_a.end_command_list(list).unwrap();
            h_a.submit(
                &SubmitDesc::new(&[list])
                    .waiting_on(shared, v0)
                    .signalling(shared, v1),
            )
            .unwrap();
            let _ = tx.send(());
            h_a.destroy_command_list(list);
        });
        let t_b = std::thread::spawn(move || {
            let list = h_b.create_command_list(CommandListKind::Copy).unwrap();
            h_b.begin_command_list(list).unwrap();
            h_b.copy_buffer(
                list,
                &BufferCopy::new(BufferRange::new(src_b, 0, 4), dst, 0),
            )
            .unwrap();
            h_b.end_command_list(list).unwrap();
            rx.recv().unwrap();
            h_b.submit(
                &SubmitDesc::new(&[list])
                    .waiting_on(shared, v1)
                    .signalling(shared, v2),
            )
            .unwrap();
            h_b.destroy_command_list(list);
        });
        t_a.join().unwrap();
        t_b.join().unwrap();

        host.wait_fence(shared, v2, Some(10_000_000_000)).unwrap();
        let mut out = [0u8; 4];
        let mut map = host.map_buffer(dst, 0, 4).unwrap();
        map.read(0, &mut out).unwrap();
        host.unmap_buffer(map);
        assert_eq!(u32::from_le_bytes(out), b_word);
    }

    // Part 2: Simultaneous race on the shared timeline fence from two threads.
    // (a) Same target value: exactly one succeeds and the other is refused.
    for _ in 0..24 {
        let target = next_val + 1;
        next_val = target;
        let barrier = Arc::new(Barrier::new(2));
        let h1 = Arc::clone(&host);
        let h2 = Arc::clone(&host);
        let b1 = Arc::clone(&barrier);
        let b2 = Arc::clone(&barrier);
        let t1 = std::thread::spawn(move || {
            let list = h1.create_command_list(CommandListKind::Copy).unwrap();
            h1.begin_command_list(list).unwrap();
            h1.end_command_list(list).unwrap();
            b1.wait();
            let res = h1.submit(&SubmitDesc::new(&[list]).signalling(shared, target));
            h1.destroy_command_list(list);
            res
        });
        let t2 = std::thread::spawn(move || {
            let list = h2.create_command_list(CommandListKind::Copy).unwrap();
            h2.begin_command_list(list).unwrap();
            h2.end_command_list(list).unwrap();
            b2.wait();
            let res = h2.submit(&SubmitDesc::new(&[list]).signalling(shared, target));
            h2.destroy_command_list(list);
            res
        });
        let r1 = t1.join().unwrap();
        let r2 = t2.join().unwrap();
        let no_advance = Err(GpuError::InvalidArgument(
            "fence signal does not advance the fence",
        ));
        assert!(
            (r1 == Ok(()) && r2 == no_advance) || (r1 == no_advance && r2 == Ok(())),
            "expected exactly one winner on duplicate signal: r1={r1:?}, r2={r2:?}"
        );
        host.wait_fence(shared, target, Some(10_000_000_000))
            .unwrap();
    }

    // (b) Racing `v + 1` vs `v + 2`: if `v + 2` lands first, `v + 1` must be
    // refused rather than submitted backwards to Vulkan.
    for _ in 0..24 {
        let low = next_val + 1;
        let high = next_val + 2;
        next_val = high;
        let barrier = Arc::new(Barrier::new(2));
        let h1 = Arc::clone(&host);
        let h2 = Arc::clone(&host);
        let b1 = Arc::clone(&barrier);
        let b2 = Arc::clone(&barrier);
        let t_low = std::thread::spawn(move || {
            let list = h1.create_command_list(CommandListKind::Copy).unwrap();
            h1.begin_command_list(list).unwrap();
            h1.end_command_list(list).unwrap();
            b1.wait();
            let res = h1.submit(&SubmitDesc::new(&[list]).signalling(shared, low));
            h1.destroy_command_list(list);
            res
        });
        let t_high = std::thread::spawn(move || {
            let list = h2.create_command_list(CommandListKind::Copy).unwrap();
            h2.begin_command_list(list).unwrap();
            h2.end_command_list(list).unwrap();
            b2.wait();
            let res = h2.submit(&SubmitDesc::new(&[list]).signalling(shared, high));
            h2.destroy_command_list(list);
            res
        });
        let r_low = t_low.join().unwrap();
        let r_high = t_high.join().unwrap();
        let no_advance = Err(GpuError::InvalidArgument(
            "fence signal does not advance the fence",
        ));
        assert_eq!(r_high, Ok(()), "higher signal must always succeed");
        assert!(
            r_low == Ok(()) || r_low == no_advance,
            "lower signal must either precede high or be refused: {r_low:?}"
        );
        host.wait_fence(shared, high, Some(10_000_000_000)).unwrap();
        assert_eq!(host.fence_value(shared), Ok(high));
    }

    host.wait_idle().unwrap();
    host.destroy_fence(shared);
    host.destroy_buffer(dst);
    host.destroy_buffer(src_b);
    host.destroy_buffer(src_a);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn command_pool_cache_releases_everything_on_device_loss() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();

    // Three idle pools.
    let idle_lists: Vec<_> = (0..3)
        .map(|_| {
            let list = host.create_command_list(CommandListKind::Copy).unwrap();
            host.begin_command_list(list).unwrap();
            list
        })
        .collect();
    for list in idle_lists {
        host.destroy_command_list(list);
    }
    assert_eq!(host.memory_stats().unwrap().command_pools_cached, 3);

    // One of them holds a buffer that is pending behind a gated fence.
    let gate = host.create_fence(0).unwrap();
    let done = host.create_fence(0).unwrap();
    let gate_sem = host.fences_read().fence(gate).unwrap();
    host.fences_write().schedule_for_test(gate, 1);

    let busy = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(busy).unwrap();
    host.end_command_list(busy).unwrap();
    host.submit(
        &SubmitDesc::new(&[busy])
            .waiting_on(gate, 1)
            .signalling(done, 1),
    )
    .unwrap();
    host.destroy_command_list(busy);
    assert_eq!(host.memory_stats().unwrap().command_pools_cached, 3);

    // Trigger the device-lost transition without calling `vkGetDeviceFaultInfoEXT`
    // on a live device (which violates `VUID-vkGetDeviceFaultInfoEXT-device-07336`):
    // the pools with nothing pending go at once, while the other stays until its
    // submission completes or `Drop` waits for idle.
    assert_eq!(
        super::device::vk_error(vk::Result::ERROR_DEVICE_LOST),
        GpuError::DeviceLost
    );
    assert!(host.mark_device_lost());
    assert!(!host.mark_device_lost());
    let stats = host.memory_stats().unwrap();
    assert_eq!(stats.command_pools_cached, 0);
    assert_eq!(stats.live_command_pools, 1);
    assert_eq!(stats.command_pools_in_flight, 1);
    assert_eq!(validation_errors() - before, 0);

    // A pool of a list begun after device loss is not kept.
    let after = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(after).unwrap();
    host.destroy_command_list(after);
    assert_eq!(host.memory_stats().unwrap().command_pools_cached, 0);

    // Unblock the real device so teardown finishes cleanly with zero errors.
    let signal_info = vk::SemaphoreSignalInfo::default()
        .semaphore(gate_sem.raw())
        .value(1);
    unsafe { host.context.device.signal_semaphore(&signal_info) }.unwrap();
    drop(gate_sem);
    host.wait_fence(done, 1, Some(10_000_000_000)).unwrap();
    host.wait_idle().unwrap();
    assert_eq!(host.memory_stats().unwrap().live_command_pools, 0);

    host.destroy_fence(done);
    host.destroy_fence(gate);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

/// Every live pool is behind a list, waits for the GPU or is kept.
fn assert_pools_add_up(stats: &HostMemoryStats) {
    assert_eq!(
        stats.live_command_pools,
        stats.command_pools_held + stats.command_pools_in_flight + stats.command_pools_cached,
        "{stats:?}"
    );
}

#[test]
fn a_burst_of_lists_comes_back_down_to_the_cache_bound() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    let burst = 4 * host.command_pools.limits().max_total_pools.max(1);
    let gate = host.create_fence(0).unwrap();
    let done = host.create_fence(0).unwrap();
    let gate_sem = host.fences_read().fence(gate).unwrap();
    host.fences_write().schedule_for_test(gate, 1);

    let lists: Vec<_> = (0..burst)
        .map(|_| {
            let list = host.create_command_list(CommandListKind::Copy).unwrap();
            host.begin_command_list(list).unwrap();
            list
        })
        .collect();
    let stats = host.memory_stats().unwrap();
    assert_eq!(stats.command_pools_held, burst as u64);
    assert_pools_add_up(&stats);
    for &list in &lists {
        host.end_command_list(list).unwrap();
    }
    host.submit(
        &SubmitDesc::new(&lists)
            .waiting_on(gate, 1)
            .signalling(done, 1),
    )
    .unwrap();
    // Destroyed before the GPU has run them: the pools over the bound wait.
    for list in lists {
        host.destroy_command_list(list);
    }
    let stats = host.memory_stats().unwrap();
    assert_eq!(stats.command_pools_held, 0);
    assert!(stats.command_pools_in_flight > 0, "{stats:?}");
    assert_pools_add_up(&stats);

    let signal_info = vk::SemaphoreSignalInfo::default()
        .semaphore(gate_sem.raw())
        .value(1);
    unsafe { host.context.device.signal_semaphore(&signal_info) }.unwrap();
    drop(gate_sem);
    host.wait_fence(done, 1, Some(10_000_000_000)).unwrap();
    host.wait_idle().unwrap();
    // Any later submission takes the finished pools back.
    host.submit(&SubmitDesc::new(&[]).signalling(done, 2))
        .unwrap();
    host.wait_fence(done, 2, Some(10_000_000_000)).unwrap();

    let stats = host.memory_stats().unwrap();
    assert_eq!(stats.command_pools_in_flight, 0);
    assert!(
        stats.live_command_pools <= host.command_pools.limits().max_total_pools as u64,
        "{stats:?}"
    );
    assert_pools_add_up(&stats);

    host.destroy_fence(done);
    host.destroy_fence(gate);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn last_submitted_tracks_host_submissions_lock_free() {
    use std::sync::atomic::Ordering;

    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    let base = host.submission_count();
    assert_eq!(host.last_submitted.load(Ordering::Acquire), base);

    let fence = host.create_fence(0).unwrap();
    host.submit(&SubmitDesc::new(&[]).signalling(fence, 1))
        .unwrap();
    let after_submit = host.submission_count();
    assert!(after_submit > base);
    assert_eq!(
        host.last_submitted.load(Ordering::Acquire),
        after_submit,
        "last_submitted must mirror committed timeline values without taking submission"
    );

    host.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();
    host.wait_idle().unwrap();
    assert!(host.last_completed.load(Ordering::Acquire) >= after_submit);

    host.destroy_fence(fence);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn destroy_texture_and_view_retire_slots_at_same_gate_and_scrub_before_views_go() {
    let Some((host, _device)) = host() else {
        return;
    };
    let Some(set_mutex) = host.texture_set.as_ref() else {
        return;
    };
    let before = validation_errors();
    let baseline = write_set(set_mutex).used_slots();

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

    let heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            4,
        ))
        .unwrap();
    host.write_descriptors(
        heap,
        0,
        &[Descriptor::Texture(view1), Descriptor::Texture(view2)],
    )
    .unwrap();
    host.wait_idle().unwrap();

    let read_record = |slot: usize| -> [u8; 32] {
        let heaps = host.heaps_read();
        let base = heaps
            .get(heap)
            .unwrap()
            .memory
            .as_ref()
            .unwrap()
            .mapped()
            .unwrap();
        let mut out = [0u8; 32];
        // SAFETY: `heap` is live and has 4 * 32 bytes persistently mapped.
        unsafe {
            std::ptr::copy_nonoverlapping(base.add(slot * 32), out.as_mut_ptr(), 32);
        }
        out
    };
    assert_ne!(read_record(0), [0u8; 32], "view1 T# must be non-zero");
    assert_ne!(read_record(1), [0u8; 32], "view2 T# must be non-zero");

    // Gate submission 1 behind `gate1` so it stays in flight while we destroy.
    let gate1 = host.create_fence(0).unwrap();
    let done1 = host.create_fence(0).unwrap();
    let gate1_sem = host.fences_read().fence(gate1).unwrap();
    host.fences_write().schedule_for_test(gate1, 1);

    let list1 = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(list1).unwrap();
    host.clear_render_target(list1, view1, [0.1, 0.2, 0.3, 1.0])
        .unwrap();
    host.end_command_list(list1).unwrap();
    host.submit(
        &SubmitDesc::new(&[list1])
            .waiting_on(gate1, 1)
            .signalling(done1, 1),
    )
    .unwrap();
    let gate_value = host.submission_count();

    // Destroy `tex1` (image + view1 + slot1) and `view2` (view2 + slot2) at `gate_value`.
    host.destroy_texture(tex1);
    host.destroy_texture_view(view2);
    assert_eq!(host.submission().views_retired.len(), 2);
    assert!(host.textures_read().has_retired());
    assert!(write_set(set_mutex).has_retired());
    assert_ne!(
        read_record(0),
        [0u8; 32],
        "slot must not scrub before gate_value completes"
    );
    assert_ne!(
        read_record(1),
        [0u8; 32],
        "slot must not scrub before gate_value completes"
    );

    // Queue a second submission `gate_value + 1` that stays blocked on `gate2`.
    let gate2 = host.create_fence(0).unwrap();
    let done2 = host.create_fence(0).unwrap();
    let gate2_sem = host.fences_read().fence(gate2).unwrap();
    host.fences_write().schedule_for_test(gate2, 1);
    host.submit(
        &SubmitDesc::new(&[])
            .waiting_on(gate2, 1)
            .signalling(done2, 1),
    )
    .unwrap();

    // Complete ONLY `gate_value`, keeping `gate_value + 1` in flight.
    let signal1 = vk::SemaphoreSignalInfo::default()
        .semaphore(gate1_sem.raw())
        .value(1);
    unsafe { host.context.device.signal_semaphore(&signal1) }.unwrap();
    drop(gate1_sem);
    host.wait_fence(done1, 1, Some(10_000_000_000)).unwrap();

    // Collect at `gate_value`: slots must scrub AND views/image must drain at
    // `gate_value` (proving slots shared `gate_value` and did not slip to `gate_value + 1`).
    let completed = host.poll_timeline_completed();
    assert!(completed >= gate_value);
    host.release_due(host.submission(), completed);
    assert_eq!(
        read_record(0),
        [0u8; 32],
        "view1 T# must be scrubbed once gate_value completes"
    );
    assert_eq!(
        read_record(1),
        [0u8; 32],
        "view2 T# must be scrubbed once gate_value completes"
    );
    assert!(host.submission().views_retired.is_empty());
    assert!(!host.textures_read().has_retired());
    assert_eq!(write_set(set_mutex).used_slots(), baseline);

    // Unblock submission 2 and clean up.
    let signal2 = vk::SemaphoreSignalInfo::default()
        .semaphore(gate2_sem.raw())
        .value(1);
    unsafe { host.context.device.signal_semaphore(&signal2) }.unwrap();
    drop(gate2_sem);
    host.wait_fence(done2, 1, Some(10_000_000_000)).unwrap();
    host.wait_idle().unwrap();

    host.destroy_texture(tex2);
    host.destroy_descriptor_heap(heap);
    host.destroy_command_list(list1);
    host.destroy_fence(done2);
    host.destroy_fence(gate2);
    host.destroy_fence(done1);
    host.destroy_fence(gate1);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn detach_swapchain_images_invalidates_lists_and_defers_views_and_slots_until_idle() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    let baseline = host
        .texture_set
        .as_ref()
        .map(|set| write_set(set).used_slots());

    let backing = host
        .allocator
        .create_image(
            vk::Extent3D {
                width: 4,
                height: 4,
                depth: 1,
            },
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT,
            MemoryKind::Device,
        )
        .unwrap();
    let swap_desc = TextureDesc::texture_2d(
        4,
        4,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            sampled: true,
            render_target: true,
            ..TextureUsage::NONE
        },
    );
    let swap_tex = host.textures_write().insert_swapchain_image(
        swap_desc,
        VkTexture {
            sparse: None,
            image: backing.image,
            allocation: None,
            placed_heap: None,
            req_size: None,
            cached_address: None,
        },
    );
    let swap_view = host
        .create_texture_view(&TextureViewDesc::level_zero(
            swap_tex,
            Format::R8G8B8A8Unorm,
        ))
        .unwrap();
    let srv_heap = if host.texture_set.is_some() {
        let heap = host
            .create_descriptor_heap(&DescriptorHeapDesc::new(
                DescriptorKind::ShaderResourceView,
                2,
            ))
            .unwrap();
        host.write_descriptors(heap, 0, &[Descriptor::Texture(swap_view)])
            .unwrap();
        Some(heap)
    } else {
        None
    };

    // Record a list referencing `swap_view` BEFORE detaching.
    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(list).unwrap();
    host.clear_render_target(list, swap_view, [0.0, 0.0, 0.0, 1.0])
        .unwrap();
    host.end_command_list(list).unwrap();

    // Park an unrelated submission in flight so `last > completed`.
    let gate = host.create_fence(0).unwrap();
    let done = host.create_fence(0).unwrap();
    let gate_sem = host.fences_read().fence(gate).unwrap();
    host.fences_write().schedule_for_test(gate, 1);
    host.submit(&SubmitDesc::new(&[]).waiting_on(gate, 1).signalling(done, 1))
        .unwrap();

    // Detach swapchain images BEFORE waiting: handles leave `textures` now, so
    // submitting `list` is immediately rejected with `InvalidHandle` while the
    // view and slot remain safely deferred until `last` completes.
    let last = host.detach_swapchain_images(&[swap_tex]);
    assert_eq!(host.texture_desc(swap_tex), Err(GpuError::InvalidHandle));
    assert_eq!(
        host.submit(&SubmitDesc::new(&[list])),
        Err(GpuError::InvalidHandle)
    );
    assert_eq!(host.submission().views_retired.len(), 1);

    // Complete the in-flight submission and release due objects.
    let signal = vk::SemaphoreSignalInfo::default()
        .semaphore(gate_sem.raw())
        .value(1);
    unsafe { host.context.device.signal_semaphore(&signal) }.unwrap();
    drop(gate_sem);
    host.wait_fence(done, 1, Some(10_000_000_000)).unwrap();
    host.wait_idle().unwrap();
    assert!(host.poll_timeline_completed() >= last);
    assert!(host.submission().views_retired.is_empty());
    if let (Some(set), Some(expected)) = (host.texture_set.as_ref(), baseline) {
        assert_eq!(write_set(set).used_slots(), expected);
        if let Some(heap) = srv_heap {
            assert_eq!(write_set(set).record_slot(heap, 0), None);
        }
    }

    if let Some(heap) = srv_heap {
        host.destroy_descriptor_heap(heap);
    }
    host.destroy_command_list(list);
    host.destroy_fence(done);
    host.destroy_fence(gate);
    host.allocator.destroy_image(backing);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn destroy_buffer_waits_for_active_submit_buffer_gate_without_holding_buffers_lock() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();

    let desc = BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Upload);
    let buf = host.create_buffer(&desc).unwrap();

    // Hold the submit-buffer critical section (simulating Phase 2 between
    // `verify_lists_still_live` and `vkQueueSubmit2`).
    let gate = host.buf_submit_gate.enter();

    // `buffers` lock is NOT held across the submit window: creating and
    // inspecting buffers on another thread completes immediately.
    let other_create = Arc::clone(&host);
    let extra = finishes("create_buffer during active submit gate", move || {
        let extra = other_create.create_buffer(&desc).unwrap();
        assert_eq!(other_create.buffer_desc(extra), Ok(desc));
        extra
    });

    // `destroy_buffer` removes `buf` from the table promptly, then waits on
    // `buf_submit_gate` before releasing `VkBuffer` and its memory.
    let other_destroy = Arc::clone(&host);
    let (done_tx, done_rx) = mpsc::channel();
    let destroyer = std::thread::spawn(move || {
        other_destroy.destroy_buffer(buf);
        let _ = done_tx.send(());
    });
    let start = Instant::now();
    while host.buffer_desc(buf).is_ok() {
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "destroy_buffer did not remove handle from BufferTable"
        );
        std::thread::yield_now();
    }
    assert!(
        done_rx.recv_timeout(Duration::from_millis(60)).is_err(),
        "destroy_buffer released VkBuffer while submit gate was still active"
    );

    drop(gate);
    done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("destroy_buffer did not wake after submit gate exited");
    destroyer.join().unwrap();

    // Same guarantee for the `destroy_on_unmap` path in `unmap_buffer`.
    let mapped = host.create_buffer(&desc).unwrap();
    let (mapped_tx, mapped_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel();
    let (u_done_tx, u_done_rx) = mpsc::channel();
    let other_unmap = Arc::clone(&host);
    let unmapper = std::thread::spawn(move || {
        let range = other_unmap.map_buffer(mapped, 0, 64).unwrap();
        other_unmap.destroy_buffer(mapped);
        let _ = mapped_tx.send(());
        go_rx.recv().unwrap();
        other_unmap.unmap_buffer(range);
        let _ = u_done_tx.send(());
    });
    mapped_rx.recv().unwrap();
    let gate2 = host.buf_submit_gate.enter();
    go_tx.send(()).unwrap();
    let start = Instant::now();
    while host.buffer_desc(mapped).is_ok() {
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "unmap_buffer did not remove destroy_on_unmap handle from BufferTable"
        );
        std::thread::yield_now();
    }
    assert!(
        u_done_rx.recv_timeout(Duration::from_millis(60)).is_err(),
        "unmap_buffer released destroy_on_unmap VkBuffer while submit gate was still active"
    );
    drop(gate2);
    u_done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("unmap_buffer did not wake after submit gate exited");
    unmapper.join().unwrap();

    host.destroy_buffer(extra);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
#[ignore = "microbenchmark: run with GANTRY_VKHOST_CONFORMANCE=1 cargo test -p gantry-host --release bench_small_copy_lists_1_2_4_threads -- --ignored --nocapture"]
fn bench_small_copy_lists_1_2_4_threads() {
    if std::env::var("GANTRY_VKHOST_CONFORMANCE").as_deref() != Ok("1") {
        println!("SKIPPED: GANTRY_VKHOST_CONFORMANCE is not 1; the benchmark did not run");
        return;
    }
    let device = std::env::var("GANTRY_VKHOST_DEVICE")
        .ok()
        .map(|index| index.parse().expect("GANTRY_VKHOST_DEVICE is an index"))
        .or(Some(0));
    let validate = std::env::var("GANTRY_VKHOST_BENCH_VALIDATION").as_deref() == Ok("1");
    let _guard = DEVICE_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let before = validation_errors();
    let context = Context::new(validate, device, None).expect("a headless Vulkan device");
    let host = Arc::new(VkHost::new(context).expect("a VkHost"));

    const TOTAL_LISTS: usize = 2_000;
    const IN_FLIGHT_WINDOW: u64 = 4;

    for threads in [1usize, 2, 4] {
        let per_thread = TOTAL_LISTS / threads;
        let start = Arc::new(Barrier::new(threads + 1));
        let mut handles = Vec::with_capacity(threads);

        for _ in 0..threads {
            let host = Arc::clone(&host);
            let start = Arc::clone(&start);
            handles.push(std::thread::spawn(move || {
                let src = host
                    .create_buffer(
                        &BufferDesc::new(256, BufferUsage::STAGING).in_memory(MemoryClass::Upload),
                    )
                    .unwrap();
                let dst = host
                    .create_buffer(
                        &BufferDesc::new(256, BufferUsage::STAGING).in_memory(MemoryClass::Device),
                    )
                    .unwrap();
                let fence = host.create_fence(0).unwrap();
                let copy = BufferCopy::new(BufferRange::new(src, 0, 64), dst, 0);

                let mut create_ns = 0u128;
                let mut record_ns = 0u128;
                let mut submit_ns = 0u128;
                let mut destroy_ns = 0u128;

                start.wait();
                for i in 1..=(per_thread as u64) {
                    if i > IN_FLIGHT_WINDOW {
                        host.wait_fence(fence, i - IN_FLIGHT_WINDOW, Some(10_000_000_000))
                            .unwrap();
                    }

                    let t0 = Instant::now();
                    let list = host.create_command_list(CommandListKind::Copy).unwrap();
                    let t1 = Instant::now();
                    host.begin_command_list(list).unwrap();
                    host.copy_buffer(list, &copy).unwrap();
                    host.end_command_list(list).unwrap();
                    let t2 = Instant::now();
                    host.submit(&SubmitDesc::new(&[list]).signalling(fence, i))
                        .unwrap();
                    let t3 = Instant::now();
                    host.destroy_command_list(list);
                    let t4 = Instant::now();

                    create_ns += (t1 - t0).as_nanos();
                    record_ns += (t2 - t1).as_nanos();
                    submit_ns += (t3 - t2).as_nanos();
                    destroy_ns += (t4 - t3).as_nanos();
                }
                host.wait_fence(fence, per_thread as u64, Some(10_000_000_000))
                    .unwrap();

                host.destroy_fence(fence);
                host.destroy_buffer(dst);
                host.destroy_buffer(src);
                (create_ns, record_ns, submit_ns, destroy_ns)
            }));
        }

        start.wait();
        let wall_start = Instant::now();
        let mut total_create_ns = 0u128;
        let mut total_record_ns = 0u128;
        let mut total_submit_ns = 0u128;
        let mut total_destroy_ns = 0u128;
        for handle in handles {
            let (c, r, s, d) = handle.join().unwrap();
            total_create_ns += c;
            total_record_ns += r;
            total_submit_ns += s;
            total_destroy_ns += d;
        }
        let wall_ms = wall_start.elapsed().as_secs_f64() * 1_000.0;
        let lists_f = TOTAL_LISTS as f64;
        let create_us = total_create_ns as f64 / (lists_f * 1_000.0);
        let record_us = total_record_ns as f64 / (lists_f * 1_000.0);
        let submit_us = total_submit_ns as f64 / (lists_f * 1_000.0);
        let destroy_us = total_destroy_ns as f64 / (lists_f * 1_000.0);
        println!(
            "bench small-copy ({TOTAL_LISTS} lists, {threads} thread(s)): wall={wall_ms:.2} ms | per-list: create={create_us:.2} us, record={record_us:.2} us, submit={submit_us:.2} us, destroy={destroy_us:.2} us"
        );
        host.wait_idle().unwrap();
    }

    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn a_resource_heap_write_does_not_wait_for_a_submission() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    let texture = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let view = host
        .create_texture_view(&TextureViewDesc::level_zero(texture, Format::R8G8B8A8Unorm))
        .unwrap();
    let mut desc = DescriptorHeapDesc::new(DescriptorKind::ShaderResourceView, 8);
    desc.shader_visible = true;
    let heap = host.create_descriptor_heap(&desc).unwrap();

    // A queue submit holds this lock.
    let held = host.submission();
    let other = Arc::clone(&host);
    finishes("a resource descriptor write or copy", move || {
        let descriptors = [Descriptor::Texture(view)];
        // Into an empty slot, over a texture, and a copy of it.
        other.write_descriptors(heap, 0, &descriptors).unwrap();
        other.write_descriptors(heap, 0, &descriptors).unwrap();
        other
            .copy_descriptors(&[DescriptorCopy::new(
                DescriptorRange::new(heap, 4, 1),
                DescriptorRange::new(heap, 0, 1),
            )])
            .unwrap();
    });
    drop(held);

    host.destroy_descriptor_heap(heap);
    host.destroy_texture_view(view);
    host.destroy_texture(texture);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn copy_descriptors_gates_range_epoch_and_invalidates_ranges_accurately() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();

    let buf_desc = BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Upload);
    let buf = host.create_buffer(&buf_desc).unwrap();
    let addr = host.buffer_address(buf).unwrap();
    let bv = BufferView::raw(addr, 64);

    let texture = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let live_view = host
        .create_texture_view(&TextureViewDesc::level_zero(texture, Format::R8G8B8A8Unorm))
        .unwrap();
    let dead_view = host
        .create_texture_view(&TextureViewDesc::level_zero(texture, Format::R8G8B8A8Unorm))
        .unwrap();

    let mut vis_desc = DescriptorHeapDesc::new(DescriptorKind::ShaderResourceView, 16);
    vis_desc.shader_visible = true;
    let vis_heap = host.create_descriptor_heap(&vis_desc).unwrap();

    let mut stg_desc = DescriptorHeapDesc::new(DescriptorKind::ShaderResourceView, 16);
    stg_desc.shader_visible = false;
    let stg_heap = host.create_descriptor_heap(&stg_desc).unwrap();

    // Seed staging heap: 0 = buffer, 1 = live_view, 2 = dead_view, 3 = None (unwritten).
    host.write_descriptors(
        stg_heap,
        0,
        &[
            Descriptor::Buffer(bv),
            Descriptor::Texture(live_view),
            Descriptor::Texture(dead_view),
        ],
    )
    .unwrap();
    // Seed visible heap slot 0..=1 with live buffer & live texture so range is valid.
    host.write_descriptors(
        vis_heap,
        0,
        &[Descriptor::Buffer(bv), Descriptor::Texture(live_view)],
    )
    .unwrap();

    // 1. Live buffer copy into shader-visible heap does NOT bump range_epoch.
    let e0 = host.range_epoch.load(Ordering::Acquire);
    host.copy_descriptors(&[DescriptorCopy::new(
        DescriptorRange::new(vis_heap, 4, 1),
        DescriptorRange::new(stg_heap, 0, 1),
    )])
    .unwrap();
    assert_eq!(host.range_epoch.load(Ordering::Acquire), e0);

    // 2. Live texture copy into shader-visible heap does NOT bump range_epoch.
    host.copy_descriptors(&[DescriptorCopy::new(
        DescriptorRange::new(vis_heap, 5, 1),
        DescriptorRange::new(stg_heap, 1, 1),
    )])
    .unwrap();
    assert_eq!(host.range_epoch.load(Ordering::Acquire), e0);

    // 3. Single-slot self-copy of live buffer and live texture does NOT bump range_epoch.
    host.copy_descriptors(&[DescriptorCopy::new(
        DescriptorRange::new(vis_heap, 4, 1),
        DescriptorRange::new(vis_heap, 4, 1),
    )])
    .unwrap();
    host.copy_descriptors(&[DescriptorCopy::new(
        DescriptorRange::new(vis_heap, 5, 1),
        DescriptorRange::new(vis_heap, 5, 1),
    )])
    .unwrap();
    assert_eq!(host.range_epoch.load(Ordering::Acquire), e0);

    // 4. Multi-slot copy of mixed live buffer + live texture does NOT bump range_epoch.
    host.copy_descriptors(&[DescriptorCopy::new(
        DescriptorRange::new(vis_heap, 6, 2),
        DescriptorRange::new(stg_heap, 0, 2),
    )])
    .unwrap();
    assert_eq!(host.range_epoch.load(Ordering::Acquire), e0);

    // 5. Copy into non-shader-visible heap (even None) does NOT bump range_epoch.
    host.copy_descriptors(&[DescriptorCopy::new(
        DescriptorRange::new(stg_heap, 10, 1),
        DescriptorRange::new(stg_heap, 3, 1),
    )])
    .unwrap();
    assert_eq!(host.range_epoch.load(Ordering::Acquire), e0);

    // 6. Overlapping single-copy (multi-slot) within shader-visible heap preserves order
    //    and does not bump range_epoch when all slots are live.
    host.copy_descriptors(&[DescriptorCopy::new(
        DescriptorRange::new(vis_heap, 7, 2),
        DescriptorRange::new(vis_heap, 6, 2),
    )])
    .unwrap();
    assert_eq!(host.range_epoch.load(Ordering::Acquire), e0);
    {
        let heaps = host.heaps_read();
        let h = heaps.get(vis_heap).unwrap();
        assert_eq!(h.record(7), h.record(6));
        assert_eq!(h.record(8), h.record(1));
    }

    // 7. Create a recording list that uses Used::Range(vis_heap, 4, 2) and verify live.
    let list_id = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(list_id).unwrap();
    let list_arc = host.list_entry(list_id).unwrap();
    {
        let mut entry = lock_list(&list_arc);
        entry
            .list
            .uses(&[super::commands::Used::Range(DescriptorRange::new(
                vis_heap, 4, 2,
            ))]);
        assert!(host.recording_live(&entry.list).is_ok());
    }

    // Copy an unwritten (`None`) slot into vis_heap[4]: MUST bump range_epoch and
    // invalidate the recording list via `verify_ranges_only`.
    let e_before_none = host.range_epoch.load(Ordering::Acquire);
    host.copy_descriptors(&[DescriptorCopy::new(
        DescriptorRange::new(vis_heap, 4, 1),
        DescriptorRange::new(stg_heap, 3, 1),
    )])
    .unwrap();
    let e_after_none = host.range_epoch.load(Ordering::Acquire);
    assert!(e_after_none > e_before_none);
    {
        let entry = lock_list(&list_arc);
        assert_eq!(
            host.recording_live(&entry.list).err(),
            Some(GpuError::InvalidHandle)
        );
    }

    // 8. Re-populate vis_heap[4] with live buffer, start a fresh recording list referencing
    //    vis_heap[4..6], destroy `dead_view` (before `set.due` scrubs it), verify list
    //    at the post-destroy epoch, then copy `dead_view` into vis_heap[5].
    host.copy_descriptors(&[DescriptorCopy::new(
        DescriptorRange::new(vis_heap, 4, 1),
        DescriptorRange::new(stg_heap, 0, 1),
    )])
    .unwrap();
    host.reset_command_list(list_id).unwrap();
    host.begin_command_list(list_id).unwrap();

    // Destroy `dead_view` (note: stg_heap[2] still holds the dead T# record until scrubbed).
    host.destroy_texture_view(dead_view);
    {
        let mut entry = lock_list(&list_arc);
        entry
            .list
            .uses(&[super::commands::Used::Range(DescriptorRange::new(
                vis_heap, 4, 2,
            ))]);
        // At this moment vis_heap[4..6] holds live buffer + live_view, so it is live.
        assert!(host.recording_live(&entry.list).is_ok());
    }

    // Copying dead_view into non-shader-visible stg_heap[11] must NOT bump range_epoch.
    let e_before_stg_dead = host.range_epoch.load(Ordering::Acquire);
    host.copy_descriptors(&[DescriptorCopy::new(
        DescriptorRange::new(stg_heap, 11, 1),
        DescriptorRange::new(stg_heap, 2, 1),
    )])
    .unwrap();
    assert_eq!(host.range_epoch.load(Ordering::Acquire), e_before_stg_dead);

    // Copying dead_view into shader-visible vis_heap[5] MUST bump range_epoch and
    // invalidate the recording list even though destroy_epoch did NOT move again!
    let d_before = host.destroy_epoch.load(Ordering::Acquire);
    host.copy_descriptors(&[DescriptorCopy::new(
        DescriptorRange::new(vis_heap, 5, 1),
        DescriptorRange::new(stg_heap, 2, 1),
    )])
    .unwrap();
    assert_eq!(host.destroy_epoch.load(Ordering::Acquire), d_before);
    assert!(host.range_epoch.load(Ordering::Acquire) > e_before_stg_dead);
    {
        let entry = lock_list(&list_arc);
        assert!(entry.list.only_ranges_stale((
            host.destroy_epoch.load(Ordering::Acquire),
            host.buf_destroy_epoch.load(Ordering::Acquire),
            host.range_epoch.load(Ordering::Acquire),
        )));
        assert_eq!(
            host.recording_live(&entry.list).err(),
            Some(GpuError::InvalidHandle)
        );
    }

    // 9. Multi-copy batch mixing a live buffer and a scrubbed/dead view into shader-visible
    //    heap bumps range_epoch and matches single-slot behavior (dead T# stored as None).
    host.copy_descriptors(&[
        DescriptorCopy::new(
            DescriptorRange::new(vis_heap, 10, 1),
            DescriptorRange::new(stg_heap, 0, 1),
        ),
        DescriptorCopy::new(
            DescriptorRange::new(vis_heap, 11, 1),
            DescriptorRange::new(stg_heap, 2, 1),
        ),
    ])
    .unwrap();
    {
        let heaps = host.heaps_read();
        let h = heaps.get(vis_heap).unwrap();
        assert_eq!(h.record(10), h.record(0));
        // If `dead_view` was scrubbed by `set.due`, vis_heap[11] is `None`;
        // either way it invalidated the range check above.
        assert_eq!(h.record(11), None);
    }

    host.reset_command_list(list_id).unwrap();
    host.destroy_command_list(list_id);
    host.destroy_descriptor_heap(stg_heap);
    host.destroy_descriptor_heap(vis_heap);
    host.destroy_texture_view(live_view);
    host.destroy_texture(texture);
    host.destroy_buffer(buf);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}
