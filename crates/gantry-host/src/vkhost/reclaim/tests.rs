//! Device-free tests for allocation reclaim-and-retry rules and pending
//! texture transition cancellation.

use std::cell::Cell;

use ash::vk;
use gantry_host_api::device::HostMemoryStats;
use gantry_host_api::resource::{Format, TextureDesc, TextureUsage, TextureViewDesc};
use gantry_host_api::GpuError;

use super::{is_memory_refusal_vk, AllocError, AllocReclaim};
use crate::vkhost::device::vk_error;
use crate::vkhost::textures::TextureTable;
use crate::vkhost::TRANSITION_PENDING;

fn stats(reclaim: &AllocReclaim) -> (u64, u64) {
    let mut s = HostMemoryStats::default();
    reclaim.report(&mut s);
    (s.allocation_retries_succeeded, s.allocation_retries_failed)
}

#[test]
fn first_try_success_never_reclaims_or_bumps_counters() {
    let reclaim = AllocReclaim::new();
    let attempts = Cell::new(0u32);
    let reclaims = Cell::new(0u32);

    let got = reclaim.retry(
        || -> Result<u32, AllocError> {
            attempts.set(attempts.get() + 1);
            Ok(42)
        },
        AllocError::is_memory_refusal,
        || reclaims.set(reclaims.get() + 1),
    );

    assert!(matches!(got, Ok(42)));
    assert_eq!(attempts.get(), 1);
    assert_eq!(reclaims.get(), 0);
    assert_eq!(stats(&reclaim), (0, 0));
}

#[test]
fn memory_refusal_reclaims_once_and_succeeds_on_retry() {
    for err_kind in [
        || AllocError::Vk(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
        || AllocError::Vk(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
        || AllocError::Allocator(anyhow::Error::new(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)),
        || AllocError::Allocator(anyhow::Error::new(vk::Result::ERROR_OUT_OF_HOST_MEMORY)),
    ] {
        let reclaim = AllocReclaim::new();
        let attempts = Cell::new(0u32);
        let reclaims = Cell::new(0u32);
        let freed = Cell::new(false);

        let got = reclaim.retry(
            || -> Result<&'static str, AllocError> {
                attempts.set(attempts.get() + 1);
                if freed.get() {
                    Ok("allocated")
                } else {
                    Err(err_kind())
                }
            },
            AllocError::is_memory_refusal,
            || {
                reclaims.set(reclaims.get() + 1);
                freed.set(true);
            },
        );

        assert!(matches!(got, Ok("allocated")));
        assert_eq!(attempts.get(), 2);
        assert_eq!(reclaims.get(), 1);
        assert_eq!(stats(&reclaim), (1, 0));
    }
}

#[test]
fn second_memory_refusal_returns_out_of_memory_after_exactly_two_tries() {
    let reclaim = AllocReclaim::new();
    let attempts = Cell::new(0u32);
    let reclaims = Cell::new(0u32);

    let got = reclaim.retry(
        || -> Result<u32, AllocError> {
            attempts.set(attempts.get() + 1);
            Err(AllocError::Vk(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY))
        },
        AllocError::is_memory_refusal,
        || reclaims.set(reclaims.get() + 1),
    );

    match got {
        Err(AllocError::Vk(res)) => assert_eq!(vk_error(res), GpuError::OutOfMemory),
        _ => panic!("expected OutOfMemory after two tries"),
    }
    assert_eq!(attempts.get(), 2);
    assert_eq!(reclaims.get(), 1);
    assert_eq!(stats(&reclaim), (0, 1));
}

#[test]
fn non_memory_errors_never_reclaim_or_retry() {
    let cases: Vec<fn() -> AllocError> = vec![
        || AllocError::Vk(vk::Result::ERROR_DEVICE_LOST),
        || AllocError::Vk(vk::Result::ERROR_INVALID_EXTERNAL_HANDLE),
        || AllocError::Allocator(anyhow::Error::new(vk::Result::ERROR_DEVICE_LOST)),
        || AllocError::Allocator(anyhow::anyhow!("no memory type")),
        || AllocError::Gpu(GpuError::InvalidArgument("bad")),
        || AllocError::Gpu(GpuError::Unsupported("memory class")),
        || AllocError::Gpu(GpuError::OutOfRange),
    ];
    assert!(is_memory_refusal_vk(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY));
    assert!(is_memory_refusal_vk(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
    assert!(!is_memory_refusal_vk(vk::Result::ERROR_DEVICE_LOST));
    assert!(!is_memory_refusal_vk(
        vk::Result::ERROR_INVALID_EXTERNAL_HANDLE
    ));

    for make_err in cases {
        let reclaim = AllocReclaim::new();
        let attempts = Cell::new(0u32);
        let reclaims = Cell::new(0u32);

        let got = reclaim.retry(
            || -> Result<u32, AllocError> {
                attempts.set(attempts.get() + 1);
                Err(make_err())
            },
            AllocError::is_memory_refusal,
            || reclaims.set(reclaims.get() + 1),
        );

        assert!(got.is_err());
        assert_eq!(attempts.get(), 1);
        assert_eq!(reclaims.get(), 0);
        assert_eq!(stats(&reclaim), (0, 0));
    }
}

#[test]
fn device_loss_on_second_try_counts_as_failed_retry_without_third_try() {
    let reclaim = AllocReclaim::new();
    let attempts = Cell::new(0u32);
    let reclaims = Cell::new(0u32);

    let got = reclaim.retry(
        || -> Result<u32, AllocError> {
            let n = attempts.get() + 1;
            attempts.set(n);
            if n == 1 {
                Err(AllocError::Vk(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY))
            } else {
                Err(AllocError::Vk(vk::Result::ERROR_DEVICE_LOST))
            }
        },
        AllocError::is_memory_refusal,
        || reclaims.set(reclaims.get() + 1),
    );

    match got {
        Err(AllocError::Vk(res)) => assert_eq!(vk_error(res), GpuError::DeviceLost),
        _ => panic!("expected DeviceLost on second try"),
    }
    assert_eq!(attempts.get(), 2);
    assert_eq!(reclaims.get(), 1);
    assert_eq!(stats(&reclaim), (0, 1));
}

#[test]
fn fault_injector_consumes_at_most_two_refusals_per_call() {
    let reclaim = AllocReclaim::new();
    reclaim.fail_next_alloc(3);

    let attempts = Cell::new(0u32);
    let reclaims = Cell::new(0u32);
    let got = reclaim.retry(
        || -> Result<u32, AllocError> {
            attempts.set(attempts.get() + 1);
            if reclaim.take_injected_refusal() {
                return Err(AllocError::Vk(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY));
            }
            Ok(7)
        },
        AllocError::is_memory_refusal,
        || reclaims.set(reclaims.get() + 1),
    );

    assert!(got.is_err());
    assert_eq!(attempts.get(), 2);
    assert_eq!(reclaims.get(), 1);
    // One injected refusal remains, proving no third try ran.
    assert_eq!(reclaim.remaining_injected_refusals(), 1);
    assert_eq!(stats(&reclaim), (0, 1));

    // Next call hits the last injected refusal on try 1, then succeeds on try 2.
    let got2 = reclaim.retry(
        || -> Result<u32, AllocError> {
            if reclaim.take_injected_refusal() {
                return Err(AllocError::Vk(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY));
            }
            Ok(9)
        },
        AllocError::is_memory_refusal,
        || {},
    );
    assert!(matches!(got2, Ok(9)));
    assert_eq!(reclaim.remaining_injected_refusals(), 0);
    assert_eq!(stats(&reclaim), (1, 1));
}

#[test]
fn dropping_pending_transition_releases_unsubmitted_texture_at_once_and_preserves_queue_order() {
    let desc = TextureDesc::texture_2d(16, 16, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
    let mut table: TextureTable<&'static str, Option<u32>> = TextureTable::new();

    let t1 = table.insert(desc, "t1", TRANSITION_PENDING);
    let t2 = table.insert(desc, "t2", TRANSITION_PENDING);
    let t3 = table.insert(desc, "t3", TRANSITION_PENDING);
    let mut pending_queue = vec![t1, t2, t3];

    // Destroy t2 while its transition is still queued and an unrelated
    // submission `last = 5` is in flight (`completed = 3`).
    let before = pending_queue.len();
    pending_queue.retain(|&id| id != t2);
    let dropped_pending = pending_queue.len() < before;
    assert!(dropped_pending);
    assert_eq!(pending_queue, vec![t1, t3]);

    // Clearing `ready` to 0 and retiring with gate 0 (no slotted views) makes
    // t2 due immediately even though `last (5) > completed (3)`.
    table.set_ready(t2, 0);
    let (gate, views) = table
        .retire_with(
            t2,
            |vs| {
                if dropped_pending && vs.iter().all(Option::is_none) {
                    0
                } else {
                    5
                }
            },
            |_| {},
        )
        .expect("owned texture");
    assert_eq!(gate, 0);
    assert!(views.is_empty());
    assert_eq!(table.due(3), vec!["t2"]);
    assert!(!table.has_retired());

    // Remaining queued textures stay pending until the next flush patches them.
    assert_eq!(table.get(t1).unwrap().ready, TRANSITION_PENDING);
    assert_eq!(table.get(t3).unwrap().ready, TRANSITION_PENDING);

    // A queued texture whose view took a fixed-set slot stays gated on `last`
    // while `last > completed`, so Set 0 slots/views are never freed under an
    // in-flight submission.
    let t4 = table.insert(desc, "t4", TRANSITION_PENDING);
    let _v4 = table.insert_view(
        TextureViewDesc::level_zero(t4, Format::R8G8B8A8Unorm),
        Some(1),
    );
    table.set_ready(t4, 0);
    let (gate4, views4) = table
        .retire_with(
            t4,
            |vs| {
                if vs.iter().all(Option::is_none) {
                    0
                } else {
                    5
                }
            },
            |_| {},
        )
        .expect("owned texture");
    assert_eq!(gate4, 5);
    assert_eq!(views4, vec![Some(1)]);
    assert!(table.due(4).is_empty());
    assert_eq!(table.due(5), vec!["t4"]);
}
