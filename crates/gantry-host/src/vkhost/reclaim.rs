//! Reclaim-and-retry helper for memory allocation refusals in [`VkHost`].
//!
//! When a driver allocation (`vkAllocateMemory`, suballocator block growth,
//! dedicated heap creation, or resource/query/staging allocation) fails with
//! `VK_ERROR_OUT_OF_DEVICE_MEMORY` or `VK_ERROR_OUT_OF_HOST_MEMORY`, this
//! module reads the completed host-timeline value once without waiting on the
//! GPU, releases every retired object whose work has already completed via
//! [`VkHost::release_due`], and retries the allocation exactly once.
//!
//! # Lock ordering and re-entry safety
//!
//! Callers must hold no lock at Level 3 (`submission`) or higher, and must
//! never hold `Allocator`'s internal mutex while calling
//! [`VkHost::retry_on_oom`]. Callers either hold no host locks at all
//! (buffers, textures, heaps, placed resources, sparse resources, query heaps,
//! descriptor heaps, static-sampler tables) or only a single Level 2 per-list
//! `VkListEntry` mutex (cross-path texture copy staging and GPU-counted
//! indirect dispatch scratch, after dropping their table read locks).
//!
//! [`VkHost::reclaim_due_once`] acquires `submission` (Level 3) and passes it
//! to [`VkHost::release_due`], which acquires Levels 4, 5, 6, 8, 9, and 3a
//! strictly beneath Level 3, drops `submission`, and then destroys collected
//! handles and frees memory outside all table locks. None of those destructors
//! calls back into any create path, `retry_on_oom`, or `release_due`, so
//! neither deadlock nor re-entry is possible.
//!
//! # Memory ordering
//!
//! - Retry counters (`succeeded`, `failed`) use `Ordering::Relaxed`: they are
//!   independent monotonic diagnostic totals that synchronize no other state.
//! - Timeline completion reads use `Ordering::Acquire` / `Ordering::AcqRel`
//!   (`DeviceLossGate::is_lost`, `last_completed`), pairing with `Release` /
//!   `AcqRel` stores on completion and device loss; `release_due` synchronizes
//!   the retired queues under the `submission` `Mutex` and maintains
//!   `other_retired_min` with `Ordering::SeqCst`.
//! - The test-only refusal counter uses `Ordering::Release` on writes and
//!   `Ordering::AcqRel` / `Ordering::Acquire` on `fetch_update` decrements.
//! - All atomics used are 32-bit or 64-bit (`AtomicU32`, `AtomicU64`),
//!   supported across Windows, Linux, and macOS on both x86-64 and ARM64.

use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use gantry_host_api::device::HostMemoryStats;
use gantry_host_api::{GpuError, GpuResult};

use super::VkHost;

/// Whether a raw Vulkan result is a memory allocation refusal eligible for one
/// reclaim-and-retry attempt.
#[inline]
pub(super) fn is_memory_refusal_vk(result: vk::Result) -> bool {
    matches!(
        result,
        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY
    )
}

/// Raw error produced by a single allocation attempt inside
/// [`VkHost::retry_on_oom`].
///
/// Keeping the raw Vulkan result separate from mapped [`GpuError`] ensures that
/// non-memory driver errors (`ERROR_DEVICE_LOST`,
/// `ERROR_INVALID_EXTERNAL_HANDLE`, unsupported memory class, or validation
/// errors) are never mistaken for `OutOfMemory` and never trigger a retry.
pub(super) enum AllocError {
    Vk(vk::Result),
    Allocator(anyhow::Error),
    Gpu(GpuError),
}

impl AllocError {
    /// True only when the underlying failure is `ERROR_OUT_OF_DEVICE_MEMORY` or
    /// `ERROR_OUT_OF_HOST_MEMORY`.
    pub(super) fn is_memory_refusal(&self) -> bool {
        match self {
            Self::Vk(result) => is_memory_refusal_vk(*result),
            Self::Allocator(err) => err
                .downcast_ref::<vk::Result>()
                .is_some_and(|&result| is_memory_refusal_vk(result)),
            Self::Gpu(_) => false,
        }
    }

    pub(super) fn into_gpu_error(self, host: &VkHost, site: &str) -> GpuError {
        match self {
            Self::Vk(result) => host.map_vk_error(site, result),
            Self::Allocator(err) => host.map_allocation_error(site, &err),
            Self::Gpu(err) => host.note_gpu_error(site, err),
        }
    }
}

/// Running totals of refused allocations that triggered reclaim-and-retry, plus
/// a test-only fault injector.
#[derive(Default)]
pub(super) struct AllocReclaim {
    succeeded: AtomicU64,
    failed: AtomicU64,
    #[cfg(test)]
    fail_next: std::sync::atomic::AtomicU32,
}

impl AllocReclaim {
    pub(super) fn new() -> Self {
        Self::default()
    }

    /// Populate the allocation-retry fields of `stats`.
    pub(super) fn report(&self, stats: &mut HostMemoryStats) {
        stats.allocation_retries_succeeded = self.succeeded.load(Ordering::Relaxed);
        stats.allocation_retries_failed = self.failed.load(Ordering::Relaxed);
    }

    /// Inject `count` consecutive `VK_ERROR_OUT_OF_DEVICE_MEMORY` refusals in
    /// tests (replacing any previous remaining count).
    #[cfg(test)]
    pub(super) fn fail_next_alloc(&self, count: u32) {
        self.fail_next.store(count, Ordering::Release);
    }

    /// Remaining injected refusals (for tests verifying exact try counts).
    #[cfg(test)]
    pub(super) fn remaining_injected_refusals(&self) -> u32 {
        self.fail_next.load(Ordering::Acquire)
    }

    #[cfg(test)]
    fn take_injected_refusal(&self) -> bool {
        self.fail_next
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1))
            .is_ok()
    }

    /// Run `attempt`. If it fails with a memory refusal (`is_oom`), call
    /// `reclaim` once and run `attempt` one more time, recording whether that
    /// retry succeeded or failed. Never retries more than once.
    pub(super) fn retry<T, E>(
        &self,
        mut attempt: impl FnMut() -> Result<T, E>,
        is_oom: impl Fn(&E) -> bool,
        reclaim: impl FnOnce(),
    ) -> Result<T, E> {
        let first = attempt();
        let Err(err) = first else {
            return first;
        };
        if !is_oom(&err) {
            return Err(err);
        }
        reclaim();
        match attempt() {
            Ok(value) => {
                self.succeeded.fetch_add(1, Ordering::Relaxed);
                Ok(value)
            }
            Err(second_err) => {
                self.failed.fetch_add(1, Ordering::Relaxed);
                Err(second_err)
            }
        }
    }
}

impl VkHost {
    /// Read the completed host-timeline value once without waiting on the GPU,
    /// then release every retired object whose timeline work (and sparse bind
    /// timeline work, where applicable) has already completed.
    ///
    /// When the device is already lost, uses only the pre-loss `last_completed`
    /// watermark so nothing with uncompleted work is ever released.
    pub(super) fn reclaim_due_once(&self) {
        let completed = if self.is_device_lost() {
            self.last_completed.load(Ordering::Acquire)
        } else {
            self.poll_timeline_completed()
        };
        let submission = self.submission();
        self.release_due(submission, completed);
    }

    /// Run an allocation attempt; on `VK_ERROR_OUT_OF_DEVICE_MEMORY` or
    /// `VK_ERROR_OUT_OF_HOST_MEMORY`, release completed retirements once
    /// without waiting on the GPU and retry the allocation exactly once.
    ///
    /// Precondition: the caller holds no lock at Level 3 (`submission`) or
    /// higher and does not hold `Allocator`'s internal lock.
    pub(super) fn retry_on_oom<T>(
        &self,
        site: &str,
        mut attempt: impl FnMut() -> Result<T, AllocError>,
    ) -> GpuResult<T> {
        let run = || {
            #[cfg(test)]
            if self.reclaim.take_injected_refusal() {
                return Err(AllocError::Vk(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY));
            }
            attempt()
        };
        self.reclaim
            .retry(run, AllocError::is_memory_refusal, || {
                self.reclaim_due_once();
            })
            .map_err(|err| err.into_gpu_error(self, site))
    }
}

#[cfg(test)]
mod tests;
