//! Device info, feature translation, buffer description checks, and error
//! mapping helpers for [`VkHost`](super::VkHost).

use ash::vk;
use gantry_host_api::descriptor::BufferView;
use gantry_host_api::device::{
    A8Support, Features as HostFeatures, HostImportBudget, MemoryBudgetUsage,
};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
use gantry_host_api::{GpuError, GpuResult};

use super::heaps::max_heap_slots;
use super::image_addresses::format_image_fault_lines;
use super::loss::{
    format_loss_report, format_other_thread_reporting, null_fault_line, LOSS_REPORT_WAIT_TIMEOUT,
};
use super::placed::VkBuffer;
use super::{BufferTable, VkHost};
use crate::context::Context;
use crate::resources::MemoryKind;

/// `(major, minor)` of the API this host drives the device at: the instance
/// asks for Vulkan 1.3, so a newer device still runs as 1.3.
pub(super) fn api_version(raw: u32) -> (u32, u32) {
    let raw = raw.min(vk::API_VERSION_1_3);
    (vk::api_version_major(raw), vk::api_version_minor(raw))
}

/// `(major, minor)` of a `driverVersion`, which each vendor packs its own way.
pub(super) fn driver_version(vendor_id: u32, raw: u32) -> (u32, u32) {
    match vendor_id {
        // NVIDIA: 10.8.8.6 bits.
        0x10de => ((raw >> 22) & 0x3ff, (raw >> 14) & 0xff),
        // Intel's Windows driver: 18.14 bits.
        0x8086 if cfg!(windows) => (raw >> 14, raw & 0x3fff),
        // AMD, Mesa and the rest: VK_MAKE_VERSION's 10.10.12 bits.
        _ => (raw >> 22, (raw >> 12) & 0x3ff),
    }
}

/// Whether host and device memory are one physical memory.
pub(super) fn unified_memory(device_type: vk::PhysicalDeviceType) -> bool {
    matches!(
        device_type,
        vk::PhysicalDeviceType::INTEGRATED_GPU | vk::PhysicalDeviceType::CPU
    )
}

/// Whether the physical device offers `VK_EXT_memory_budget`.
pub(super) fn memory_budget_supported(context: &Context) -> bool {
    unsafe {
        context
            .instance
            .enumerate_device_extension_properties(context.pd)
    }
    .map(|extensions| {
        extensions.iter().any(|extension| {
            extension.extension_name_as_c_str() == Ok(ash::ext::memory_budget::NAME)
        })
    })
    .unwrap_or(false)
}

/// Live process-scoped device-local memory usage and budget from
/// `VK_EXT_memory_budget`, or `None` when the physical device does not offer
/// the extension.
///
/// When the extension is available on a device with no `DEVICE_LOCAL` heap,
/// this returns `Some(MemoryBudgetUsage { device_local_usage: 0,
/// device_local_budget: 0 })`.
pub(super) fn query_memory_budget_usage(
    context: &Context,
    memory: &vk::PhysicalDeviceMemoryProperties,
    supported: bool,
) -> Option<MemoryBudgetUsage> {
    if !supported {
        return None;
    }
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut memory2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    unsafe {
        context
            .instance
            .get_physical_device_memory_properties2(context.pd, &mut memory2)
    };
    Some(device_local_memory_budget_usage(
        memory,
        &budget.heap_usage,
        &budget.heap_budget,
    ))
}

/// Usage and budget of the heap of memory type `type_index`, which is the type
/// an import of host memory takes. Without `VK_EXT_memory_budget` the budget is
/// the heap's size and there is no usage. `None` for a type the device does not
/// have.
pub(super) fn query_host_import_budget(
    context: &Context,
    memory: &vk::PhysicalDeviceMemoryProperties,
    supported: bool,
    type_index: u32,
) -> Option<HostImportBudget> {
    if !supported {
        return heap_import_budget(memory, type_index, None);
    }
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut memory2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    unsafe {
        context
            .instance
            .get_physical_device_memory_properties2(context.pd, &mut memory2)
    };
    heap_import_budget(
        memory,
        type_index,
        Some((&budget.heap_usage, &budget.heap_budget)),
    )
}

/// The figures of the heap of memory type `type_index`; `live` holds the
/// driver's usage and budget by heap.
pub(super) fn heap_import_budget(
    memory: &vk::PhysicalDeviceMemoryProperties,
    type_index: u32,
    live: Option<(&[u64], &[u64])>,
) -> Option<HostImportBudget> {
    if type_index >= memory.memory_type_count {
        return None;
    }
    let index = memory.memory_types.get(type_index as usize)?.heap_index as usize;
    if index >= memory.memory_heap_count as usize {
        return None;
    }
    let heap = memory.memory_heaps.get(index)?;
    let (usage, budget) = match live {
        Some((usage, budget)) => (Some(*usage.get(index)?), *budget.get(index)?),
        None => (None, heap.size),
    };
    Some(HostImportBudget {
        usage,
        budget,
        device_local: heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
    })
}

/// Sum `heap_usage` and `heap_budget` over every `DEVICE_LOCAL` heap,
/// saturating on overflow.
///
/// A device with no `DEVICE_LOCAL` heap sums to zero usage and zero budget.
pub(super) fn device_local_memory_budget_usage(
    memory: &vk::PhysicalDeviceMemoryProperties,
    heap_usage: &[u64],
    heap_budget: &[u64],
) -> MemoryBudgetUsage {
    let heap_count = (memory.memory_heap_count as usize)
        .min(memory.memory_heaps.len())
        .min(heap_usage.len())
        .min(heap_budget.len());
    let mut device_local_usage = 0u64;
    let mut device_local_budget = 0u64;
    for i in 0..heap_count {
        if memory.memory_heaps[i]
            .flags
            .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        {
            device_local_usage = device_local_usage.saturating_add(heap_usage[i]);
            device_local_budget = device_local_budget.saturating_add(heap_budget[i]);
        }
    }
    MemoryBudgetUsage {
        device_local_usage,
        device_local_budget,
    }
}

/// The largest buffer this host creates. `Allocator` gives a buffer that does
/// not fit a shared block its own allocation, rounded up to 64 KiB, so the
/// limit is `maxBufferSize` or the largest such allocation, whichever is less.
pub(super) fn max_buffer_bytes(max_buffer_size: u64, max_allocation: u64) -> u64 {
    max_buffer_size.min(max_allocation & !((64 << 10) - 1))
}

/// A full mip chain for the largest 2D edge: `floor(log2(edge)) + 1`.
pub(super) fn mip_levels(edge: u32) -> u32 {
    u32::BITS - edge.leading_zeros()
}

/// The neutral feature record: the device's limits, and a capability flag
/// only where this host implements the methods. `presentation` says whether
/// the context was opened with a window, which a swapchain needs.
pub(super) fn timestamp_support(valid_bits: u32, period_ns: f32) -> (bool, u64) {
    if valid_bits == 0 || !period_ns.is_finite() || period_ns <= 0.0 {
        return (false, 0);
    }
    let hz = (1_000_000_000.0_f64 / f64::from(period_ns)).round();
    if !hz.is_finite() || hz < 1.0 || hz > u64::MAX as f64 {
        return (false, 0);
    }
    (true, hz as u64)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn host_features(
    limits: &vk::PhysicalDeviceLimits,
    max_buffer_bytes: u64,
    presentation: bool,
    a8: A8Support,
    texture_compression_bc: bool,
    queries: bool,
    timestamps: bool,
    timestamp_frequency: u64,
    sampler_mirror_once: bool,
) -> HostFeatures {
    HostFeatures {
        // Every host-visible memory class is HOST_COHERENT.
        coherent_memory: true,
        // A fence is a timeline semaphore (#155).
        timeline_fences: true,
        // A render pass is a dynamic-rendering instance (#161).
        dynamic_rendering: true,
        // (#177) A heap is device-addressable memory holding console records,
        // and a table is a heap address (RFC 0008 section 4); not
        // `VK_EXT_descriptor_buffer`.
        descriptor_buffers: true,
        // A Win32 surface swapchain (#165), which needs the surface and
        // swapchain extensions only a windowed context enables.
        single_plane_swapchain: presentation,
        max_texture_2d: limits.max_image_dimension2_d,
        max_texture_3d: limits.max_image_dimension3_d,
        max_array_layers: limits.max_image_array_layers,
        max_mip_levels: mip_levels(limits.max_image_dimension2_d),
        max_buffer_bytes,
        // RFC 0008 section 2.3: the push-constant block, capped at D3D12's
        // 64-dword root signature.
        max_root_constants_dwords: (limits.max_push_constants_size / 4).min(64),
        // (#177) RFC 0008 heaps are plain memory with no device limit of
        // their own: D3D12's tier-1 heap size, or fewer when 32-byte records
        // would not fit one buffer.
        max_descriptor_heap_size: max_heap_slots(max_buffer_bytes),
        max_vertex_buffers: limits.max_vertex_input_bindings,
        indirect_draws: true,
        queries,
        timestamps,
        timestamp_frequency,
        // (#189) RFC 0010 global barriers: one `vkCmdPipelineBarrier2`.
        global_barriers: true,
        // (RFC 0013 VH1) A heap root is a block field holding a shader-visible
        // heap's own address and size, so it needs no device feature: the
        // heap's buffer already has a device address (RFC 0004). The slot 0
        // sentinels of RFC 0005 are written where the texture set exists.
        descriptor_heap_roots: true,
        concurrent_descriptor_writes: true,
        // (stencil) The reference is `vkCmdSetStencilReference` before each
        // draw of a pipeline with a stencil test: core Vulkan 1.0.
        stencil_reference: true,
        // (RFC 0011 F2a) The native A8 rule the device reports; `fallback` is
        // F2b's.
        a8,
        texture_compression_bc,
        selective_depth_stencil_clears: true,
        // (#274) `samplerMirrorClampToEdge`, enabled whenever the device has it.
        sampler_mirror_once,
        // (RFC 0012 TV3) Typed buffer views stay V#s in memory; the host
        // validates rows 1-9 and writes the Table 47 format code and DST_SEL
        // into word 3.
        typed_buffer_views: true,
        buffer_counters: true,
        blend_factor: true,
        sparse_render_targets: true,
        indirect_dispatch_multi: true,
        indirect_dispatch_count: true,
        transfer_clears_and_resolve: true,
        ..HostFeatures::default()
    }
}

/// The Vulkan usage for a neutral one. `Allocator::create_buffer` adds
/// `SHADER_DEVICE_ADDRESS` on top, which is how translated shaders reach every
/// buffer (RFC 0004).
pub(super) fn buffer_usage(usage: BufferUsage) -> vk::BufferUsageFlags {
    [
        (usage.copy_source, vk::BufferUsageFlags::TRANSFER_SRC),
        (usage.copy_dest, vk::BufferUsageFlags::TRANSFER_DST),
        (usage.vertex, vk::BufferUsageFlags::VERTEX_BUFFER),
        (usage.index, vk::BufferUsageFlags::INDEX_BUFFER),
        (usage.constant, vk::BufferUsageFlags::UNIFORM_BUFFER),
        (usage.shader_read, vk::BufferUsageFlags::STORAGE_BUFFER),
        (usage.unordered_access, vk::BufferUsageFlags::STORAGE_BUFFER),
        (usage.indirect, vk::BufferUsageFlags::INDIRECT_BUFFER),
    ]
    .into_iter()
    .filter(|&(on, _)| on)
    .fold(vk::BufferUsageFlags::empty(), |flags, (_, flag)| {
        flags | flag
    })
}

pub(super) fn memory_kind(class: MemoryClass) -> MemoryKind {
    match class {
        MemoryClass::Device => MemoryKind::Device,
        MemoryClass::Upload => MemoryKind::Upload,
        MemoryClass::Readback => MemoryKind::Readback,
        MemoryClass::DeviceHostCoherent => MemoryKind::DeviceHostCoherent,
    }
}

/// The rules a description must meet before any Vulkan object exists, with
/// `MockHost`'s categories so a trace compares equal on both hosts.
pub(super) fn check_buffer_desc(desc: &BufferDesc, max_bytes: u64) -> GpuResult<()> {
    if desc.size == 0 {
        return Err(GpuError::InvalidArgument("zero-size buffer"));
    }
    if desc.size > max_bytes {
        return Err(GpuError::OutOfMemory);
    }
    if !desc.usage.any() {
        return Err(GpuError::InvalidArgument("buffer has no usage"));
    }
    Ok(())
}

/// What the allocator returned must serve the description: a host-visible
/// class needs a host mapping, and the buffer's GPU base address must be
/// dword-aligned and stay within one canonical 48-bit range so untyped and
/// dword-granularity V#s never drop low or high address bits (RFC 0004;
/// sub-4-byte typed views at byte/halfword offsets sit inside a dword-aligned
/// allocation).
pub(super) fn check_placement(
    desc: &BufferDesc,
    address: u64,
    host_base: Option<u64>,
) -> GpuResult<()> {
    if desc.memory.is_host_visible() && host_base.is_none() {
        return Err(GpuError::Unsupported("host-visible memory"));
    }
    if address == 0 || address % 4 != 0 {
        return Err(GpuError::Unsupported("dword-aligned buffer address"));
    }
    if !BufferView::is_canonical_48bit_range(address, desc.size) {
        return Err(GpuError::Unsupported("buffer address above 48 bits"));
    }
    Ok(())
}

pub(super) fn vk_error(result: vk::Result) -> GpuError {
    match result {
        vk::Result::ERROR_DEVICE_LOST => GpuError::DeviceLost,
        // `vkWaitSemaphores` ran out of its budget.
        vk::Result::TIMEOUT => GpuError::Timeout,
        // Every other failure the buffer, memory, command, submit and wait
        // calls document is an allocation the driver could not make.
        _ => GpuError::OutOfMemory,
    }
}

/// The category of an `Allocator::create_buffer` failure.
pub(super) fn allocation_error(error: &anyhow::Error) -> GpuError {
    match error.downcast_ref::<vk::Result>() {
        Some(&result) => vk_error(result),
        // The allocator's own refusal: no memory type on this device has the
        // class's properties.
        None => GpuError::Unsupported("memory class"),
    }
}

impl VkHost {
    /// Record device loss once without querying `VK_EXT_device_fault` and
    /// release all already-idle cached command pools; in-flight pools remain
    /// retired until `Drop` waits for idle. Returns `true` on the first
    /// transition into the lost state.
    #[cfg(test)]
    pub(crate) fn mark_device_lost(&self) -> bool {
        if !self.loss.mark_lost_without_report() {
            return false;
        }
        self.drain_command_pools();
        true
    }

    /// Bounded non-deadlocking read lock on `self.buffers` for device-loss
    /// address resolution.
    fn try_buffers_read_bounded(
        &self,
    ) -> Option<std::sync::RwLockReadGuard<'_, BufferTable<VkBuffer>>> {
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(50);
        loop {
            match self.buffers.try_read() {
                Ok(guard) => return Some(guard),
                Err(std::sync::TryLockError::Poisoned(poison)) => return Some(poison.into_inner()),
                Err(std::sync::TryLockError::WouldBlock) => {
                    if std::time::Instant::now() >= deadline {
                        return None;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
        }
    }

    /// Say which released buffers held a fault address.
    fn log_retired(&self, i: usize, addr: u64) {
        let found = self.allocator.retired().find(addr, 4);
        for r in &found.holding {
            eprintln!(
                "[vk-fault]   addr[{i}] in a released buffer: base={:#018x} size={:#x} (INSIDE +{:#x}) kind={:?} released after submission {} and {} ms ago",
                r.address,
                r.size,
                addr - r.address,
                r.kind,
                r.after_submission,
                r.when.elapsed().as_millis(),
            );
        }
        if found.holding.is_empty() {
            eprintln!(
                "[vk-fault]   addr[{i}] in no released buffer ({} releases kept, older ones gone: {})",
                found.kept, found.wrapped
            );
        }
    }

    fn log_fault_addresses(&self, addrs: &[vk::DeviceFaultAddressInfoEXT]) {
        let buffers = self.try_buffers_read_bounded();
        let image_ranges = addrs
            .iter()
            .any(|info| info.reported_address != 0)
            .then(|| self.image_address_ranges_now());
        for (i, info) in addrs.iter().enumerate() {
            let addr = info.reported_address;
            if addr == 0 {
                eprintln!(
                    "{}",
                    null_fault_line(i, info.address_type, info.address_precision)
                );
                continue;
            }
            self.log_retired(i, addr);
            for line in self.allocator.retired().block_lines(i, addr) {
                eprintln!("{line}");
            }
            if let Some(report) = &self.context.address_report {
                for line in report.log().lines(i, addr) {
                    eprintln!("{line}");
                }
            }
            if let Some(ranges) = &image_ranges {
                for line in format_image_fault_lines(i, addr, ranges) {
                    eprintln!("{line}");
                }
            }
            let Some(buffers) = buffers.as_deref() else {
                continue;
            };
            let nearest_prev_base = buffers
                .by_address
                .range(..=addr)
                .next_back()
                .map(|(&base, ids)| {
                    for &id in ids {
                        if let Ok(entry) = buffers.entry(id) {
                            let end = base.saturating_add(entry.desc.size);
                            let relation = if addr < end {
                                format!("INSIDE +{:#x}", addr - base)
                            } else {
                                format!("AFTER_END +{:#x}", addr - end)
                            };
                            eprintln!(
                                "[vk-fault]   addr[{i}] prev buf={id:?} base={base:#018x} size={:#x} ({relation}) mem={:?} usage={:?}",
                                entry.desc.size, entry.desc.memory, entry.desc.usage
                            );
                        }
                    }
                    base
                });
            if let Some((id, offset, desc)) = buffers.resolve_address(addr) {
                let base = addr - offset;
                if nearest_prev_base != Some(base) {
                    eprintln!(
                        "[vk-fault]   addr[{i}] enclosing buf={id:?} base={base:#018x} size={:#x} (INSIDE +{offset:#x}) mem={:?} usage={:?}",
                        desc.size, desc.memory, desc.usage
                    );
                }
            }
            if let Some((&base, ids)) = buffers.by_address.range(addr..).next() {
                for &id in ids {
                    if let Ok(entry) = buffers.entry(id) {
                        eprintln!(
                            "[vk-fault]   addr[{i}] next buf={id:?} base={base:#018x} size={:#x} (BEFORE -{:#x}) mem={:?} usage={:?}",
                            entry.desc.size,
                            base.saturating_sub(addr),
                            entry.desc.memory,
                            entry.desc.usage
                        );
                    }
                }
            }
        }
    }

    /// Query `VK_EXT_device_fault` once on `ERROR_DEVICE_LOST` before anything
    /// else in the loss handler touches the device, write the report (or a
    /// one-line fallback with call site and timeline values when the driver has
    /// no fault info), map faulting GPU addresses against live buffers, and
    /// block racing threads up to a bounded timeout until the report is written.
    pub(crate) fn report_device_lost(&self, site: &str) {
        let completed = self
            .last_completed
            .load(std::sync::atomic::Ordering::Acquire);
        let submitted = self
            .last_submitted
            .load(std::sync::atomic::Ordering::Acquire);
        self.loss.report_with_timeout(
            LOSS_REPORT_WAIT_TIMEOUT,
            || {
                let report = self.context.query_device_fault_report();
                let marker_entries = self.markers.read();
                let open_calls = self.call_marks.read_open_submissions(&marker_entries);
                // Kept before anything is printed, for a caller that will not wait for that.
                self.keep_loss_report(&report, &marker_entries, &open_calls);
                let mut lines = format_loss_report(site, completed, submitted, &report);
                if let Some(first) = lines.first_mut() {
                    // Said at once, so that a missing mark below is not read as anything.
                    first.push_str(" markers=");
                    first.push_str(self.markers.state());
                    if let Some(call_state) = self.call_marks.state_label() {
                        first.push_str(" call_marks=");
                        first.push_str(call_state);
                    }
                }
                for line in lines {
                    eprintln!("{line}");
                }
                let addresses = report.addresses();
                if !addresses.is_empty() {
                    self.log_fault_addresses(addresses);
                }
                if self.markers.is_on() {
                    let marker_lines =
                        super::markers::format_marks_with_calls(&marker_entries, &open_calls);
                    for line in marker_lines {
                        eprintln!("{line}");
                    }
                } else if let Some(note) = self.call_marks.unavailable_note() {
                    eprintln!("{note}");
                }
                let _ = std::io::Write::flush(&mut std::io::stderr());
            },
            || {
                self.drain_command_pools();
            },
            || {
                eprintln!(
                    "{}",
                    format_other_thread_reporting(site, completed, submitted)
                );
                let _ = std::io::Write::flush(&mut std::io::stderr());
            },
        );
    }

    pub(crate) fn map_vk_error(&self, site: &str, result: vk::Result) -> GpuError {
        if result == vk::Result::ERROR_DEVICE_LOST {
            self.report_device_lost(site);
        }
        vk_error(result)
    }

    pub(crate) fn map_allocation_error(&self, site: &str, error: &anyhow::Error) -> GpuError {
        match error.downcast_ref::<vk::Result>() {
            Some(&result) => self.map_vk_error(site, result),
            None => GpuError::Unsupported("memory class"),
        }
    }

    pub(crate) fn note_gpu_error(&self, site: &str, error: GpuError) -> GpuError {
        if error == GpuError::DeviceLost {
            self.report_device_lost(site);
        }
        error
    }
}
