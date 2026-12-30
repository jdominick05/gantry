//! Live-device tests for pending-transition cancellation on `destroy_texture`
//! and reclaim-and-retry on memory allocation refusals.
//!
//! Run with `GANTRY_VKHOST_CONFORMANCE=1` (and optionally
//! `GANTRY_VKHOST_DEVICE=N`), sharing the serialized device lock with
//! [`super::tests_locks`].

use ash::vk;
use gantry_host_api::command::{Barrier, CommandListKind, SubmitDesc};
use gantry_host_api::descriptor::{DescriptorHeapDesc, DescriptorKind, SamplerDesc};
use gantry_host_api::pipeline::{RootSignatureDesc, StaticSampler};
use gantry_host_api::query::{QueryHeapDesc, QueryKind};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, MemoryHeapDesc, ResourceState, SubresourceRange,
    TextureAspect, TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::sparse::TilePoolDesc;
use gantry_host_api::{GpuError, HostGpu};

use super::tests_locks::host;
use crate::context::validation_errors;

#[test]
fn texture_created_and_destroyed_without_submit_frees_immediately_and_keeps_queue_order() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    let baseline = host.memory_stats().unwrap();
    let desc = TextureDesc::texture_2d(64, 64, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);

    let base_submits = host.submission_count();
    let t1 = host.create_texture(&desc).unwrap();
    let t2 = host.create_texture(&desc).unwrap();
    let t3 = host.create_texture(&desc).unwrap();
    assert_eq!(host.submission_count(), base_submits);
    assert_eq!(host.pending_texture_transitions(), 3);
    assert_eq!(
        host.memory_stats().unwrap().live_image_count,
        baseline.live_image_count + 3
    );

    // Destroying `t2` before any submit drops only `t2`'s queued transition,
    // frees its memory at once, submits nothing, and leaves `[t1, t3]` in order.
    host.destroy_texture(t2);
    assert_eq!(host.submission_count(), base_submits);
    assert_eq!(host.pending_texture_transitions(), 2);
    assert!(!host.textures_read().has_retired());
    assert_eq!(
        host.memory_stats().unwrap().live_image_count,
        baseline.live_image_count + 2
    );
    let queued_order: Vec<_> = host
        .submission()
        .pending_transitions
        .iter()
        .map(|pending| pending.texture)
        .collect();
    assert_eq!(queued_order, vec![t1, t3]);

    // The next submit flushes `[t1, t3]` first and then runs the caller's list
    // using both textures from their expected `Common` initial state.
    let list = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(list).unwrap();
    host.barriers(
        list,
        &[
            Barrier::texture(
                t1,
                SubresourceRange::single(TextureAspect::Color),
                ResourceState::Common,
                ResourceState::ShaderResource,
            ),
            Barrier::texture(
                t3,
                SubresourceRange::single(TextureAspect::Color),
                ResourceState::Common,
                ResourceState::ShaderResource,
            ),
        ],
    )
    .unwrap();
    host.end_command_list(list).unwrap();

    host.submit(&SubmitDesc::new(&[list])).unwrap();
    assert_eq!(host.submission_count(), base_submits + 2);
    assert_eq!(host.pending_texture_transitions(), 0);
    host.wait_idle().unwrap();

    // Even while an unrelated earlier submission is still in flight, a newly
    // created texture with no slotted views that is destroyed before any submit
    // frees at once without flushing, whereas an already-submitted texture
    // stays deferred until the in-flight submission completes.
    let gate = host.create_fence(0).unwrap();
    let done = host.create_fence(0).unwrap();
    let gate_sem = host.fences_read().fence(gate).unwrap();
    host.fences_write().schedule_for_test(gate, 1);

    let submitted_tex = host.create_texture(&desc).unwrap();
    host.submit(&SubmitDesc::new(&[]).waiting_on(gate, 1).signalling(done, 1))
        .unwrap();
    let mid_submits = host.submission_count();
    assert_eq!(host.pending_texture_transitions(), 0);

    let ephemeral = host.create_texture(&desc).unwrap();
    assert_eq!(host.pending_texture_transitions(), 1);
    let count_with_ephemeral = host.memory_stats().unwrap().live_image_count;
    host.destroy_texture(ephemeral);
    assert_eq!(host.submission_count(), mid_submits);
    assert_eq!(host.pending_texture_transitions(), 0);
    assert!(!host.textures_read().has_retired());
    assert_eq!(
        host.memory_stats().unwrap().live_image_count,
        count_with_ephemeral - 1
    );

    // A view that was destroyed before its texture waits for the submission in
    // flight, so the texture waits too: an image outlives its views.
    let viewed = host.create_texture(&desc).unwrap();
    let view = host
        .create_texture_view(&TextureViewDesc::level_zero(viewed, Format::R8G8B8A8Unorm))
        .unwrap();
    host.destroy_texture_view(view);
    host.destroy_texture(viewed);
    assert_eq!(host.submission_count(), mid_submits);
    assert!(host.textures_read().has_retired());

    // Destroying `submitted_tex` while `gate` is still held must defer it.
    host.destroy_texture(submitted_tex);
    assert!(host.textures_read().has_retired());

    let signal = vk::SemaphoreSignalInfo::default()
        .semaphore(gate_sem.raw())
        .value(1);
    unsafe { host.context.device.signal_semaphore(&signal) }.unwrap();
    drop(gate_sem);
    host.wait_fence(done, 1, Some(10_000_000_000)).unwrap();
    host.wait_idle().unwrap();
    assert!(!host.textures_read().has_retired());

    host.destroy_texture(t1);
    host.destroy_texture(t3);
    host.destroy_command_list(list);
    host.destroy_fence(done);
    host.destroy_fence(gate);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn refused_allocation_reclaims_completed_retirements_and_stops_after_two_tries() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    let baseline = host.memory_stats().unwrap();

    // Create a texture and a shader-visible descriptor heap, submit a gated
    // submission, and destroy both while that submission is still in flight so
    // they stay parked in retired queues.
    let tex_desc = TextureDesc::texture_2d(128, 128, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
    let retired_tex = host.create_texture(&tex_desc).unwrap();
    let retired_heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            64,
        ))
        .unwrap();

    let gate = host.create_fence(0).unwrap();
    let done = host.create_fence(0).unwrap();
    let gate_sem = host.fences_read().fence(gate).unwrap();
    host.fences_write().schedule_for_test(gate, 1);
    host.submit(&SubmitDesc::new(&[]).waiting_on(gate, 1).signalling(done, 1))
        .unwrap();
    let gate_value = host.submission_count();

    host.destroy_texture(retired_tex);
    host.destroy_descriptor_heap(retired_heap);
    assert!(host.textures_read().has_retired());
    assert!(host.heaps_read().has_retired());

    // Complete the GPU work and wait on the caller's fence (`wait_fence` does
    // not call `release_due`), leaving completed retirements holding memory.
    let signal = vk::SemaphoreSignalInfo::default()
        .semaphore(gate_sem.raw())
        .value(1);
    unsafe { host.context.device.signal_semaphore(&signal) }.unwrap();
    drop(gate_sem);
    host.wait_fence(done, 1, Some(10_000_000_000)).unwrap();
    // Wait directly on the host timeline semaphore without touching
    // `last_completed` or calling `release_due`, so the test does not race
    // between the two signal semaphores of the submit on multi-threaded drivers.
    let wait_sems = [host.timeline_semaphore];
    let wait_vals = [gate_value];
    let wait_info = vk::SemaphoreWaitInfo::default()
        .semaphores(&wait_sems)
        .values(&wait_vals);
    unsafe {
        host.context
            .device
            .wait_semaphores(&wait_info, 10_000_000_000)
    }
    .unwrap();
    assert!(host.textures_read().has_retired());
    assert!(host.heaps_read().has_retired());
    let before_retry = host.memory_stats().unwrap();
    assert_eq!(before_retry.live_image_count, baseline.live_image_count + 1);
    assert_eq!(
        before_retry.live_buffer_count,
        baseline.live_buffer_count + 1
    );

    // Force a single memory refusal on a dedicated heap allocation: the host
    // must poll the completed timeline once, release the completed retirements
    // (returning emptied suballocator blocks to the driver), and succeed on
    // the second try.
    host.reclaim.fail_next_alloc(1);
    let heap = host
        .create_heap(&MemoryHeapDesc::new(64 * 1024, MemoryClass::Device))
        .unwrap();
    assert!(!host.textures_read().has_retired());
    assert!(!host.heaps_read().has_retired());
    let after_ok = host.memory_stats().unwrap();
    assert_eq!(after_ok.live_image_count, baseline.live_image_count);
    assert_eq!(after_ok.live_buffer_count, baseline.live_buffer_count);
    assert_eq!(after_ok.allocation_retries_succeeded, 1);
    assert_eq!(after_ok.allocation_retries_failed, 0);

    // Force three refusals: one create must try exactly twice (leaving 1
    // injected refusal unconsumed) and return `OutOfMemory`.
    host.reclaim.fail_next_alloc(3);
    let refused = host.create_buffer(&BufferDesc::new(256, BufferUsage::STAGING));
    assert_eq!(refused, Err(GpuError::OutOfMemory));
    assert_eq!(host.reclaim.remaining_injected_refusals(), 1);
    let after_fail = host.memory_stats().unwrap();
    assert_eq!(after_fail.allocation_retries_succeeded, 1);
    assert_eq!(after_fail.allocation_retries_failed, 1);
    host.reclaim.fail_next_alloc(0);

    host.destroy_heap(heap);
    host.destroy_fence(done);
    host.destroy_fence(gate);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn refused_allocation_never_releases_incomplete_work_or_past_device_loss() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    let tex_desc = TextureDesc::texture_2d(32, 32, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);

    let gate = host.create_fence(0).unwrap();
    let done = host.create_fence(0).unwrap();
    let gate_sem = host.fences_read().fence(gate).unwrap();
    host.fences_write().schedule_for_test(gate, 1);

    let inflight = host.create_texture(&tex_desc).unwrap();
    host.submit(&SubmitDesc::new(&[]).waiting_on(gate, 1).signalling(done, 1))
        .unwrap();
    let gate_value = host.submission_count();
    host.destroy_texture(inflight);
    assert!(host.textures_read().has_retired());

    // While `gate` is still unsignalled, a retry must not wait for the GPU and
    // must not release `inflight`.
    host.reclaim.fail_next_alloc(1);
    let buf1 = host
        .create_buffer(&BufferDesc::new(256, BufferUsage::STAGING))
        .unwrap();
    assert!(host.textures_read().has_retired());
    assert_eq!(host.memory_stats().unwrap().allocation_retries_succeeded, 1);

    // Mark the device lost BEFORE signalling `gate`: even after the underlying
    // fence and host timeline finish, `reclaim_due_once` must not query past
    // pre-loss `last_completed`, so `inflight` remains retired until idle/drop.
    assert!(host.mark_device_lost());
    let signal = vk::SemaphoreSignalInfo::default()
        .semaphore(gate_sem.raw())
        .value(1);
    unsafe { host.context.device.signal_semaphore(&signal) }.unwrap();
    drop(gate_sem);
    host.wait_fence(done, 1, Some(10_000_000_000)).unwrap();
    let wait_sems = [host.timeline_semaphore];
    let wait_vals = [gate_value];
    let wait_info = vk::SemaphoreWaitInfo::default()
        .semaphores(&wait_sems)
        .values(&wait_vals);
    unsafe {
        host.context
            .device
            .wait_semaphores(&wait_info, 10_000_000_000)
    }
    .unwrap();

    host.reclaim.fail_next_alloc(1);
    let buf2 = host
        .create_buffer(&BufferDesc::new(256, BufferUsage::STAGING))
        .unwrap();
    assert!(host.textures_read().has_retired());
    assert_eq!(host.memory_stats().unwrap().allocation_retries_succeeded, 2);

    host.wait_idle().unwrap();
    assert!(!host.textures_read().has_retired());

    host.destroy_buffer(buf2);
    host.destroy_buffer(buf1);
    host.destroy_fence(done);
    host.destroy_fence(gate);
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}

#[test]
fn refused_allocation_retries_across_create_paths() {
    let Some((host, _device)) = host() else {
        return;
    };
    let before = validation_errors();
    let mut expected_ok = 0u64;

    // Buffer
    host.reclaim.fail_next_alloc(1);
    let buf = host
        .create_buffer(&BufferDesc::new(256, BufferUsage::STAGING))
        .unwrap();
    expected_ok += 1;

    // Texture
    let tex_desc = TextureDesc::texture_2d(16, 16, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
    host.reclaim.fail_next_alloc(1);
    let tex = host.create_texture(&tex_desc).unwrap();
    expected_ok += 1;

    // Placed heap, placed buffer, and placed texture
    let tex_req = host.texture_memory_requirements(&tex_desc).unwrap();
    let heap_size = tex_req.size.max(64 * 1024);
    host.reclaim.fail_next_alloc(1);
    let heap = host
        .create_heap(
            &MemoryHeapDesc::new(heap_size, MemoryClass::Device).with_alignment(tex_req.alignment),
        )
        .unwrap();
    expected_ok += 1;

    host.reclaim.fail_next_alloc(1);
    let placed_buf = host
        .create_placed_buffer(heap, 0, &BufferDesc::new(256, BufferUsage::STAGING))
        .unwrap();
    expected_ok += 1;

    host.reclaim.fail_next_alloc(1);
    let placed_tex = host.create_placed_texture(heap, 0, &tex_desc).unwrap();
    expected_ok += 1;

    // Shader-visible descriptor heap
    host.reclaim.fail_next_alloc(1);
    let desc_heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            8,
        ))
        .unwrap();
    expected_ok += 1;

    // Root signature with static sampler (S# upload table)
    let sig = if host.texture_set.is_some() {
        let samplers = [StaticSampler {
            shader_register: 0,
            register_space: 0,
            desc: SamplerDesc::default(),
        }];
        host.reclaim.fail_next_alloc(1);
        let sig = host
            .create_root_signature(&RootSignatureDesc::new(&[]).with_static_samplers(&samplers))
            .unwrap();
        expected_ok += 1;
        Some(sig)
    } else {
        None
    };

    // Query heap (if supported)
    let query_heap = if host.features().queries {
        host.reclaim.fail_next_alloc(1);
        let qh = host
            .create_query_heap(&QueryHeapDesc::new(QueryKind::Occlusion, 4))
            .unwrap();
        expected_ok += 1;
        Some(qh)
    } else {
        None
    };

    // Sparse reserved texture and tile pool (if supported)
    let sparse_pair = if host.features().sparse_textures {
        let sparse_desc =
            TextureDesc::texture_2d(256, 256, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
        host.reclaim.fail_next_alloc(1);
        let rtex = host.create_reserved_texture(&sparse_desc).unwrap();
        expected_ok += 1;
        host.reclaim.fail_next_alloc(1);
        let pool = host.create_tile_pool(&TilePoolDesc::new(4)).unwrap();
        expected_ok += 1;
        Some((rtex, pool))
    } else {
        None
    };

    let stats = host.memory_stats().unwrap();
    assert_eq!(stats.allocation_retries_succeeded, expected_ok);
    assert_eq!(stats.allocation_retries_failed, 0);

    if let Some((rtex, pool)) = sparse_pair {
        host.destroy_texture(rtex);
        host.destroy_tile_pool(pool);
    }
    if let Some(qh) = query_heap {
        host.destroy_query_heap(qh);
    }
    if let Some(sig) = sig {
        host.destroy_root_signature(sig);
    }
    host.destroy_descriptor_heap(desc_heap);
    host.destroy_texture(placed_tex);
    host.destroy_buffer(placed_buf);
    host.destroy_heap(heap);
    host.destroy_texture(tex);
    host.destroy_buffer(buf);
    host.wait_idle().unwrap();
    drop(host);
    assert_eq!(validation_errors() - before, 0);
}
