//! Device-free checks of `VkHost`'s bookkeeping and report arithmetic. The
//! device proof is `resources --vkhost`.

use super::*;

const TOKEN: u64 = TOKEN_TAG | 7;
const BASE: u64 = 0x1_0000;

fn table() -> BufferTable<&'static str> {
    BufferTable::new(HostToken::new(TOKEN))
}

fn upload(size: u64) -> BufferDesc {
    BufferDesc::new(size, BufferUsage::STAGING).in_memory(MemoryClass::Upload)
}

/// A range over `storage` as host `token` would mint it. The ranges here are
/// only ever unmapped, never read or written.
fn range(storage: &mut [u8], buffer: BufferId, offset: u64, token: u64) -> MappedRange<'static> {
    // SAFETY: `storage` outlives every range built from it in these tests, is
    // not otherwise accessed while the range exists, and is exactly `len`
    // bytes.
    unsafe {
        MappedRange::new(
            buffer,
            offset,
            storage.len() as u64,
            storage.as_mut_ptr() as usize,
            HostToken::new(token),
        )
    }
}

#[test]
fn a_destroyed_id_is_rejected_after_its_slot_is_reused() {
    let mut table = table();
    let first = table.insert(upload(64), Some(BASE), "first");
    assert_eq!(table.destroy(first), Some("first"));
    assert_eq!(table.desc(first), Err(GpuError::InvalidHandle));

    // The slot is reused with the next generation, and the old id names
    // nothing: not the description, the payload or a mapping.
    let second = table.insert(upload(32), Some(BASE), "second");
    assert_eq!(second.index(), first.index());
    assert_ne!(second.generation(), first.generation());
    assert_eq!(table.desc(first), Err(GpuError::InvalidHandle));
    assert_eq!(table.payload(first).err(), Some(GpuError::InvalidHandle));
    assert_eq!(table.map(first, 0, 4), Err(GpuError::InvalidHandle));
    assert_eq!(table.desc(second).unwrap().size, 32);
    assert_eq!(table.payload(second), Ok(&"second"));

    // A second destroy, and a destroy of an id never minted, are no-ops.
    assert_eq!(table.destroy(first), None);
    assert_eq!(table.destroy(BufferId::new(9, 0)), None);
    assert_eq!(table.payload(second), Ok(&"second"));
}

#[test]
fn a_slot_at_the_last_generation_is_retired() {
    let mut table = table();
    let first = table.insert(upload(4), Some(BASE), "first");
    table.slots[first.index() as usize].generation = u32::MAX;
    let last = BufferId::new(first.index(), u32::MAX);
    assert_eq!(table.destroy(last), Some("first"));
    // Wrapping to generation 0 would let `first` alias the new buffer, so the
    // slot is never handed out again.
    let next = table.insert(upload(4), Some(BASE), "next");
    assert_ne!(next.index(), first.index());
    assert_eq!(table.desc(last), Err(GpuError::InvalidHandle));
    assert_eq!(table.desc(first), Err(GpuError::InvalidHandle));
}

#[test]
fn a_mapping_follows_the_window_rules() {
    let mut table = table();
    let buffer = table.insert(upload(16), Some(BASE), "upload");
    let device = table.insert(
        BufferDesc::new(16, BufferUsage::VERTEX),
        Some(BASE),
        "device",
    );

    assert_eq!(
        table.map(buffer, 0, 0),
        Err(GpuError::InvalidArgument("zero-size mapping"))
    );
    // A device-local buffer is refused even when its memory happens to be
    // host-visible: the class decides, and the table drops the host address.
    assert_eq!(
        table.map(device, 0, 16),
        Err(GpuError::Unsupported("device-local memory is not mappable"))
    );
    assert_eq!(table.map(buffer, 15, 2), Err(GpuError::OutOfRange));
    assert_eq!(table.map(buffer, 1, u64::MAX), Err(GpuError::OutOfRange));
    assert_eq!(table.map(buffer, 16, 1), Err(GpuError::OutOfRange));

    // The address is the window's first byte, and only one window is open.
    assert_eq!(table.map(buffer, 4, 12), Ok(BASE + 4));
    assert_eq!(
        table.map(buffer, 0, 4),
        Err(GpuError::InvalidArgument("buffer is already mapped"))
    );

    // Only the open window, from this host, closes it.
    let mut storage = [0u8; 12];
    assert_eq!(table.unmap(&range(&mut storage, buffer, 0, TOKEN)), None);
    assert_eq!(
        table.map(buffer, 0, 4),
        Err(GpuError::InvalidArgument("buffer is already mapped"))
    );
    assert_eq!(table.unmap(&range(&mut storage, buffer, 4, TOKEN)), None);
    assert_eq!(table.map(buffer, 15, 1), Ok(BASE + 15));
}

#[test]
fn another_hosts_range_is_ignored() {
    // Two hosts can mint the same id; a range from the other one must not
    // close this host's window.
    let mut table = table();
    let buffer = table.insert(upload(8), Some(BASE), "upload");
    assert_eq!(table.map(buffer, 0, 8), Ok(BASE));
    let mut storage = [0u8; 8];
    assert_eq!(table.unmap(&range(&mut storage, buffer, 0, 1)), None);
    assert_eq!(
        table.map(buffer, 0, 8),
        Err(GpuError::InvalidArgument("buffer is already mapped"))
    );

    // ... even when it was waiting to release the buffer.
    assert_eq!(table.destroy(buffer), None);
    assert_eq!(table.unmap(&range(&mut storage, buffer, 0, 1)), None);
    assert_eq!(table.desc(buffer).unwrap().size, 8);
    assert_eq!(
        table.unmap(&range(&mut storage, buffer, 0, TOKEN)),
        Some("upload")
    );
}

#[test]
fn destroying_a_mapped_buffer_waits_for_its_unmap() {
    let mut table = table();
    let buffer = table.insert(upload(8), Some(BASE), "mapped");
    assert_eq!(table.map(buffer, 0, 8), Ok(BASE));

    // The storage stays alive, and the id keeps answering, until the window
    // closes; the window is still the only one.
    assert_eq!(table.destroy(buffer), None);
    assert_eq!(table.destroy(buffer), None);
    assert_eq!(table.desc(buffer).unwrap().size, 8);
    assert_eq!(
        table.map(buffer, 0, 8),
        Err(GpuError::InvalidArgument("buffer is already mapped"))
    );

    let mut storage = [0u8; 8];
    assert_eq!(
        table.unmap(&range(&mut storage, buffer, 0, TOKEN)),
        Some("mapped")
    );
    assert_eq!(table.desc(buffer), Err(GpuError::InvalidHandle));
    assert_eq!(table.destroy(buffer), None);
    assert_eq!(table.unmap(&range(&mut storage, buffer, 0, TOKEN)), None);
}

#[test]
fn an_unmap_without_a_pending_destroy_keeps_the_buffer() {
    let mut table = table();
    let buffer = table.insert(upload(8), Some(BASE), "kept");
    assert_eq!(table.map(buffer, 0, 8), Ok(BASE));
    let mut storage = [0u8; 8];
    assert_eq!(table.unmap(&range(&mut storage, buffer, 0, TOKEN)), None);
    assert_eq!(table.payload(buffer), Ok(&"kept"));
    assert_eq!(table.destroy(buffer), Some("kept"));
}

#[test]
fn teardown_drains_every_payload() {
    let mut table = table();
    let mapped = table.insert(upload(8), Some(BASE), "mapped");
    let pending = table.insert(upload(8), Some(BASE), "pending");
    let gone = table.insert(upload(8), Some(BASE), "gone");
    table.insert(upload(8), Some(BASE), "plain");
    table.map(mapped, 0, 8).unwrap();
    table.map(pending, 0, 8).unwrap();
    assert_eq!(table.destroy(pending), None);
    assert_eq!(table.destroy(gone), Some("gone"));

    let mut drained = table.drain();
    drained.sort_unstable();
    assert_eq!(drained, ["mapped", "pending", "plain"]);
    assert!(table.drain().is_empty());
}

#[test]
fn a_host_visible_buffer_without_a_mapping_is_refused() {
    // The table cannot map what the allocator did not map; creation refuses
    // that placement first, so this is the defence behind it.
    let mut table = table();
    let buffer = table.insert(upload(8), None, "unmapped");
    assert_eq!(
        table.map(buffer, 0, 8),
        Err(GpuError::Unsupported("host-visible memory"))
    );
}

#[test]
fn descriptions_are_checked_before_any_allocation() {
    let max = 1 << 20;
    assert_eq!(
        check_buffer_desc(&BufferDesc::new(0, BufferUsage::STAGING), max),
        Err(GpuError::InvalidArgument("zero-size buffer"))
    );
    assert_eq!(
        check_buffer_desc(&BufferDesc::new(16, BufferUsage::NONE), max),
        Err(GpuError::InvalidArgument("buffer has no usage"))
    );
    assert_eq!(
        check_buffer_desc(&BufferDesc::new(max + 1, BufferUsage::STAGING), max),
        Err(GpuError::OutOfMemory)
    );
    assert_eq!(
        check_buffer_desc(&BufferDesc::new(max, BufferUsage::STAGING), max),
        Ok(())
    );
    assert_eq!(check_buffer_desc(&upload(1), max), Ok(()));
}

#[test]
fn placements_need_a_mapping_and_a_dword_aligned_address() {
    let device = BufferDesc::new(16, BufferUsage::VERTEX);
    assert_eq!(check_placement(&device, 0x1000, None), Ok(()));
    assert_eq!(check_placement(&upload(16), 0x1000, Some(BASE)), Ok(()));
    // Canonical low-half and sign-extended high-half 48-bit ranges are accepted.
    assert_eq!(
        check_placement(&device, 0x0000_7FFF_FFFF_FFF0, None),
        Ok(())
    );
    assert_eq!(
        check_placement(&device, 0xFFFF_8000_0000_1000, None),
        Ok(())
    );
    assert_eq!(
        check_placement(&upload(16), 0x1000, None),
        Err(GpuError::Unsupported("host-visible memory"))
    );
    for address in [0, 0x1002] {
        assert_eq!(
            check_placement(&device, address, None),
            Err(GpuError::Unsupported("dword-aligned buffer address"))
        );
    }
    // Non-canonical 48-bit addresses and ranges crossing the VA hole or u64::MAX are rejected.
    let wide = BufferDesc::new(32, BufferUsage::VERTEX);
    for (desc, address) in [
        (&device, 0x0001_0000_0000_1000),
        (&device, 0x0000_8000_0000_0000),
        (&wide, 0x0000_7FFF_FFFF_FFF0),
        (&wide, 0xFFFF_FFFF_FFFF_FFF0),
    ] {
        assert_eq!(
            check_placement(desc, address, None),
            Err(GpuError::Unsupported("buffer address above 48 bits")),
            "address {address:#018x}"
        );
    }
}

#[test]
fn every_usage_flag_reaches_vulkan() {
    use vk::BufferUsageFlags as F;
    assert_eq!(buffer_usage(BufferUsage::NONE), F::empty());
    assert_eq!(
        buffer_usage(BufferUsage::STAGING),
        F::TRANSFER_SRC | F::TRANSFER_DST
    );
    assert_eq!(buffer_usage(BufferUsage::VERTEX), F::VERTEX_BUFFER);
    assert_eq!(buffer_usage(BufferUsage::INDEX), F::INDEX_BUFFER);
    assert_eq!(
        buffer_usage(BufferUsage::CONSTANT),
        F::UNIFORM_BUFFER | F::STORAGE_BUFFER
    );
    let writable = BufferUsage {
        unordered_access: true,
        indirect: true,
        ..BufferUsage::NONE
    };
    assert_eq!(
        buffer_usage(writable),
        F::STORAGE_BUFFER | F::INDIRECT_BUFFER
    );
}

#[test]
fn memory_classes_pick_the_allocator_kinds() {
    assert_eq!(memory_kind(MemoryClass::Device), MemoryKind::Device);
    assert_eq!(memory_kind(MemoryClass::Upload), MemoryKind::Upload);
    assert_eq!(memory_kind(MemoryClass::Readback), MemoryKind::Readback);
    assert_eq!(
        memory_kind(MemoryClass::DeviceHostCoherent),
        MemoryKind::DeviceHostCoherent
    );
}

#[test]
fn features_report_limits_and_only_implemented_capabilities() {
    let limits = vk::PhysicalDeviceLimits {
        max_image_dimension2_d: 16384,
        max_image_dimension3_d: 2048,
        max_image_array_layers: 2048,
        max_push_constants_size: 256,
        max_vertex_input_bindings: 32,
        ..Default::default()
    };
    let features = host_features(
        &limits,
        1 << 30,
        false,
        A8Support::NONE,
        false,
        false,
        false,
        0,
        false,
    );
    assert_eq!(features.max_texture_2d, 16384);
    assert_eq!(features.a8, A8Support::NONE);
    assert!(!features.texture_compression_bc);
    assert!(
        host_features(
            &limits,
            1 << 30,
            false,
            A8Support::NONE,
            true,
            false,
            false,
            0,
            false
        )
        .texture_compression_bc
    );
    assert_eq!(features.max_texture_3d, 2048);
    assert_eq!(features.max_array_layers, 2048);
    assert_eq!(features.max_mip_levels, 15);
    assert_eq!(features.max_buffer_bytes, 1 << 30);
    assert_eq!(features.max_root_constants_dwords, 64);
    assert_eq!(features.max_vertex_buffers, 32);
    // (#177, #326) The heap bound (2^22 slots, RFC 0013 section 17.1), which
    // 32-byte records of a 1 GiB buffer hold; a smaller buffer limit holds
    // fewer.
    assert_eq!(features.max_descriptor_heap_size, 1 << 22);
    assert_eq!(
        host_features(
            &limits,
            32 * 1000 + 31,
            false,
            A8Support::NONE,
            false,
            false,
            false,
            0,
            false
        )
        .max_descriptor_heap_size,
        1000
    );

    // Mapped buffers (#153), fences (#155), render passes (#161) and heaps
    // in buffer memory (#177) are the capabilities these slices implement;
    // the swapchain (#165) needs a context opened with a window.
    assert!(features.coherent_memory);
    assert!(features.timeline_fences);
    assert!(features.dynamic_rendering);
    assert!(features.descriptor_buffers);
    assert!(!features.single_plane_swapchain);
    let windowed = host_features(
        &limits,
        1 << 30,
        true,
        A8Support::NONE,
        false,
        false,
        false,
        0,
        false,
    );
    assert!(windowed.single_plane_swapchain);
    assert_eq!(
        HostFeatures {
            single_plane_swapchain: false,
            ..windowed
        },
        features,
        "a window changes no other flag or limit"
    );
    // (#189) RFC 0010's global barriers are one `vkCmdPipelineBarrier2`; its
    // other two groups wait for their slices.
    assert!(features.global_barriers);
    assert!(!features.memory_commands);
    assert!(!features.value_waits);
    // RFC 0009 capabilities enabled on VkHost (#272).
    assert!(features.indirect_draws);
    assert!(features.selective_depth_stencil_clears);
    assert!(!features.queries);
    assert!(!features.timestamps);
    assert_eq!(features.timestamp_frequency, 0);
    let timed = host_features(
        &limits,
        1 << 30,
        false,
        A8Support::NONE,
        false,
        true,
        true,
        100_000_000,
        false,
    );
    assert!(timed.queries);
    assert!(timed.timestamps);
    assert_eq!(timed.timestamp_frequency, 100_000_000);
    // (#274) `samplerMirrorClampToEdge` is reported exactly as the context
    // says, and changes no other flag or limit.
    assert!(!features.sampler_mirror_once);
    let mirrored = host_features(
        &limits,
        1 << 30,
        false,
        A8Support::NONE,
        false,
        false,
        false,
        0,
        true,
    );
    assert!(mirrored.sampler_mirror_once);
    assert_eq!(
        HostFeatures {
            sampler_mirror_once: false,
            ..mirrored
        },
        features
    );
    // (RFC 0014 H3) `host_features` leaves `mesh_shaders` to the constructor,
    // which sets it from the device's enabled feature, like the sampler fields.
    assert!(!features.mesh_shaders);
    assert!(!features.sparse_resources);
    // (RFC 0012 SX1) `host_features` leaves the four sampler fields to their
    // owners: `extended_samplers` follows the texture set and is set where the
    // set is created, `sampler_reduction` also needs the device and is set there (SX2), and
    // custom colours wait for SX3.
    assert!(!features.extended_samplers);
    assert!(!features.sampler_reduction);
    assert!(!features.sampler_custom_border_colors);
    assert_eq!(features.max_custom_border_colors, 0);
    // (RFC 0013 VH1) A heap root needs no device feature: the host sets the
    // flag, and the texture set's sentinels belong to the constructor.
    assert!(features.descriptor_heap_roots);
    // The stencil reference is `vkCmdSetStencilReference`, core Vulkan: no
    // device feature gates it.
    assert!(features.stencil_reference);
    // (#360) The depth bounds range and conservative rasterization are the
    // constructor's, set from the device's feature and extension like the
    // mesh flag: `host_features` leaves both false.
    assert!(!features.depth_bounds);
    assert!(!features.conservative_rasterization);
    // (#373) `VK_KHR_fragment_shader_barycentric` likewise.
    assert!(!features.fragment_shader_barycentric);
    // (RFC 0017 D7) `shaderSignedZeroInfNanPreserveFloat32` is read from
    // `VkPhysicalDeviceVulkan12Properties` in the constructor.
    assert!(!features.shader_signed_zero_inf_nan_preserve_float32);
    assert!(!features.shader_denorm_flush_to_zero_float32);
    // `device_host_coherent_*` are populated from physical device memory
    // properties in the constructor.
    assert!(!features.device_host_coherent_buffers);
    assert_eq!(features.device_host_coherent_heap_bytes, 0);

    // RFC 0008 section 2.3: the push-constant block when it is the smaller.
    let small = vk::PhysicalDeviceLimits {
        max_push_constants_size: 128,
        ..limits
    };
    assert_eq!(
        host_features(
            &small,
            1,
            false,
            A8Support::NONE,
            false,
            false,
            false,
            0,
            false
        )
        .max_root_constants_dwords,
        32
    );
}

#[test]
fn mip_chains_end_at_one_texel() {
    assert_eq!(mip_levels(0), 0);
    assert_eq!(mip_levels(1), 1);
    assert_eq!(mip_levels(2), 2);
    assert_eq!(mip_levels(16383), 14);
    assert_eq!(mip_levels(16384), 15);
    assert_eq!(mip_levels(u32::MAX), 32);
}

#[test]
fn the_largest_buffer_is_one_allocation() {
    // maxBufferSize decides when it is the smaller.
    assert_eq!(max_buffer_bytes(1 << 30, 4 << 30), 1 << 30);
    // Otherwise the largest allocation, rounded down to the allocator's
    // 64 KiB block granularity.
    assert_eq!(max_buffer_bytes(1 << 40, (4 << 30) + 123), 4 << 30);
}

#[test]
fn versions_decode_per_vendor() {
    // The instance asks for 1.3, so a 1.4 device still runs at 1.3.
    assert_eq!(api_version(vk::make_api_version(0, 1, 4, 309)), (1, 3));
    assert_eq!(api_version(vk::make_api_version(0, 1, 3, 250)), (1, 3));
    // VK_MAKE_VERSION packing (AMD, Mesa).
    assert_eq!(driver_version(0x1002, (2 << 22) | (1 << 12) | 302), (2, 1));
    // NVIDIA's 10.8.8.6 packing.
    assert_eq!(driver_version(0x10de, (580 << 22) | (97 << 14)), (580, 97));
}

#[test]
fn only_integrated_and_cpu_devices_share_memory() {
    assert!(unified_memory(vk::PhysicalDeviceType::INTEGRATED_GPU));
    assert!(unified_memory(vk::PhysicalDeviceType::CPU));
    assert!(!unified_memory(vk::PhysicalDeviceType::DISCRETE_GPU));
    assert!(!unified_memory(vk::PhysicalDeviceType::VIRTUAL_GPU));
}

#[test]
fn the_budget_sums_device_local_heaps_only() {
    let mut memory = vk::PhysicalDeviceMemoryProperties {
        memory_heap_count: 3,
        ..Default::default()
    };
    memory.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
    memory.memory_heaps[2].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
    let mut usage = [0u64; vk::MAX_MEMORY_HEAPS];
    usage[0] = 4 << 30;
    usage[1] = 10 << 30;
    usage[2] = 64 << 20;
    // A heap past the count is not a heap.
    usage[3] = 1 << 40;
    let mut budget = [0u64; vk::MAX_MEMORY_HEAPS];
    budget[0] = 16 << 30;
    budget[1] = 32 << 30;
    budget[2] = 256 << 20;
    // A heap past the count is not a heap.
    budget[3] = 1 << 40;
    memory.memory_heaps[3].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
    assert_eq!(
        device_local_memory_budget_usage(&memory, &usage, &budget),
        MemoryBudgetUsage {
            device_local_usage: (4 << 30) + (64 << 20),
            device_local_budget: (16 << 30) + (256 << 20),
        }
    );

    // A device with no DEVICE_LOCAL heaps sums to (0, 0).
    let mut host_only = vk::PhysicalDeviceMemoryProperties {
        memory_heap_count: 2,
        ..Default::default()
    };
    host_only.memory_heaps[0].flags = vk::MemoryHeapFlags::empty();
    host_only.memory_heaps[1].flags = vk::MemoryHeapFlags::MULTI_INSTANCE;
    assert_eq!(
        device_local_memory_budget_usage(&host_only, &usage, &budget),
        MemoryBudgetUsage {
            device_local_usage: 0,
            device_local_budget: 0,
        }
    );

    // Saturating addition prevents overflow across multiple DEVICE_LOCAL heaps.
    let mut saturating = vk::PhysicalDeviceMemoryProperties {
        memory_heap_count: 2,
        ..Default::default()
    };
    saturating.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
    saturating.memory_heaps[1].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
    let mut large_usage = [0u64; vk::MAX_MEMORY_HEAPS];
    large_usage[0] = u64::MAX - 10;
    large_usage[1] = 100;
    let mut large_budget = [0u64; vk::MAX_MEMORY_HEAPS];
    large_budget[0] = u64::MAX - 5;
    large_budget[1] = 50;
    assert_eq!(
        device_local_memory_budget_usage(&saturating, &large_usage, &large_budget),
        MemoryBudgetUsage {
            device_local_usage: u64::MAX,
            device_local_budget: u64::MAX,
        }
    );
}

#[test]
fn allocation_failures_keep_their_category() {
    let error = |result: vk::Result| allocation_error(&anyhow::Error::from(result));
    assert_eq!(
        error(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
        GpuError::OutOfMemory
    );
    assert_eq!(
        error(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
        GpuError::OutOfMemory
    );
    assert_eq!(error(vk::Result::ERROR_DEVICE_LOST), GpuError::DeviceLost);
    assert_eq!(
        allocation_error(&anyhow::anyhow!("no memory type Readback for 16 bytes")),
        GpuError::Unsupported("memory class")
    );
    // A fence wait that runs out of its budget is a timeout, not a failure.
    assert_eq!(vk_error(vk::Result::TIMEOUT), GpuError::Timeout);
}

#[test]
fn rect_list_gs_cache_stats_track_entries_and_spirv_bytes() {
    use super::rect_list::{
        rect_list_gs_cache_stats, RectListBuiltin, RectListGsCache, RectListGsKey,
    };
    use ash::vk::Handle as _;

    let cache = RectListGsCache::new(HashMap::new());
    assert_eq!(rect_list_gs_cache_stats(&cache), (0, 0));

    let k1 = RectListGsKey {
        block_builtins: vec![RectListBuiltin::Position],
        bare_builtins: Vec::new(),
        locations: Vec::new(),
        fs_primitive_id: None,
    };
    let k2 = RectListGsKey {
        block_builtins: vec![RectListBuiltin::Position],
        bare_builtins: Vec::new(),
        locations: Vec::new(),
        fs_primitive_id: Some(true),
    };
    {
        let mut map = cache.lock().unwrap();
        map.insert(k1, (vk::ShaderModule::from_raw(1), 512));
        map.insert(k2, (vk::ShaderModule::from_raw(2), 1024));
    }
    assert_eq!(rect_list_gs_cache_stats(&cache), (2, 1536));

    cache.lock().unwrap().clear();
    assert_eq!(rect_list_gs_cache_stats(&cache), (0, 0));
}

#[test]
fn tokens_are_distinct_and_never_a_mock_token() {
    let first = host_token(1);
    let second = host_token(2);
    assert_ne!(first, second);
    // MockHost counts its tokens from 1.
    for mock in 1..=16 {
        assert_ne!(first, HostToken::new(mock));
    }
}

#[test]
fn vkhost_is_an_object_safe_send_sync_host() {
    fn send_sync<T: Send + Sync + 'static>() {}
    send_sync::<VkHost>();
    // `Box<dyn HostGpu>` accepts a VkHost; nothing here needs a device.
    fn boxed(host: VkHost) -> Box<dyn HostGpu> {
        Box::new(host)
    }
    let _ = boxed;
}

// ── command lists, fences and submission (#155) ─────────────────────────────

use super::commands::{
    buffer_state, Begin, Fences, ListState, Plan, Registry, SignalPath, NOT_RECORDING,
};
use crate::barriers::ResourceState as VkState;
use gantry_host_api::command::BufferRange;
use gantry_host_api::handle::CommandListTag;
use gantry_host_api::resource::{ResourceState, SubresourceRange, TextureAspect};

/// Lists carry a name and fences a stand-in semaphore number.
type TestCommands = Commands<&'static str, u32>;
type TestFences = Fences<u32>;

const NOT_CLOSED: GpuError = GpuError::InvalidArgument("command list is not closed");
const ALREADY_OPEN: GpuError = GpuError::InvalidArgument("command list is already open");
const NEVER_SIGNALLED: GpuError =
    GpuError::InvalidArgument("submission waits on a value that was never signalled");
const NO_ADVANCE: GpuError = GpuError::InvalidArgument("fence signal does not advance the fence");
const TOO_FAR: GpuError = GpuError::InvalidArgument("fence signal is too far ahead of the fence");

/// A list that has been begun and ended, ready to submit.
fn ready_list(commands: &mut TestCommands, name: &'static str) -> CommandListId {
    let list = commands.create_list(name, CommandListKind::Copy);
    commands.begun(list, None);
    commands.ended(list, true);
    list
}

/// A plan with every buffer live, every fence counter at `counter` and a
/// timeline step limit of 100.
fn plan_at(
    commands: &TestCommands,
    desc: &SubmitDesc<'_>,
    counter: u64,
) -> GpuResult<Plan<&'static str, u32>> {
    plan_with(commands, &TestFences::new(), desc, counter)
}

/// [`plan_at`] against `fences`.
fn plan_with(
    commands: &TestCommands,
    fences: &TestFences,
    desc: &SubmitDesc<'_>,
    counter: u64,
) -> GpuResult<Plan<&'static str, u32>> {
    commands.plan(desc, fences, |_| true, |_| Ok(counter), 100)
}

#[test]
fn list_and_fence_ids_are_generational() {
    let mut registry: Registry<CommandListTag, &str> = Registry::new();
    let first = registry.insert("first");
    assert_eq!(registry.remove(first), Some("first"));
    assert_eq!(registry.get(first).err(), Some(GpuError::InvalidHandle));

    // The slot is reused with the next generation; the old id names nothing.
    let second = registry.insert("second");
    assert_eq!(second.index(), first.index());
    assert_ne!(second.generation(), first.generation());
    assert_eq!(registry.get(first).err(), Some(GpuError::InvalidHandle));
    assert_eq!(registry.get_mut(first).err(), Some(GpuError::InvalidHandle));
    assert_eq!(registry.remove(first), None);
    assert_eq!(registry.get(second), Ok(&"second"));

    // A slot at the last generation is never handed out again.
    let last = registry.insert("last");
    registry.retire_slot_for_test(last.index());
    let at_max = CommandListId::new(last.index(), u32::MAX);
    assert_eq!(registry.remove(at_max), Some("last"));
    let next = registry.insert("next");
    assert_ne!(next.index(), last.index());
    assert_eq!(registry.get(at_max).err(), Some(GpuError::InvalidHandle));
}

#[test]
fn registry_reuses_freed_slots_from_free_stack_and_skips_retired() {
    let mut registry: Registry<CommandListTag, u32> = Registry::new();
    let a = registry.insert(1);
    let b = registry.insert(2);
    let c = registry.insert(3);
    let d = registry.insert(4);
    assert_eq!((a.index(), b.index(), c.index(), d.index()), (0, 1, 2, 3));

    // Freeing via `remove` pushes to the free stack; double-remove does not
    // duplicate the slot.
    assert_eq!(registry.remove(b), Some(2));
    assert_eq!(registry.remove(b), None);
    assert_eq!(registry.remove(d), Some(4));

    // Inserts pop from the free stack in O(1) LIFO order with bumped generations.
    let reused_d = registry.insert(40);
    let reused_b = registry.insert(20);
    assert_eq!(reused_d.index(), d.index());
    assert_eq!(reused_d.generation(), d.generation() + 1);
    assert_eq!(reused_b.index(), b.index());
    assert_eq!(reused_b.generation(), b.generation() + 1);
    assert_eq!(registry.get(d).err(), Some(GpuError::InvalidHandle));
    assert_eq!(registry.get(b).err(), Some(GpuError::InvalidHandle));

    // `remove_matching` pushes reusable freed slots and skips `u32::MAX`-retired slots.
    registry.retire_slot_for_test(c.index());
    let removed = registry.remove_matching(|&v| v == 1 || v == 3);
    assert_eq!(removed, vec![1, 3]);
    let reused_a = registry.insert(10);
    assert_eq!(reused_a.index(), a.index());
    assert_eq!(reused_a.generation(), a.generation() + 1);
    // Slot `c` reached `u32::MAX`, so the next insert allocates a fresh slot.
    let fresh = registry.insert(50);
    assert_eq!(fresh.index(), 4);
    assert_eq!(fresh.generation(), 0);

    // `drain` empties every live slot and returns non-retired slots to the free stack.
    let mut drained: Vec<u32> = registry.drain().collect();
    drained.sort_unstable();
    assert_eq!(drained, vec![10, 20, 40, 50]);
    for _ in 0..4 {
        let id = registry.insert(99);
        assert_ne!(id.index(), c.index(), "retired slot must never be reused");
        assert!(
            id.index() < 5,
            "drained slots must be reused before growing"
        );
    }
    let grown = registry.insert(100);
    assert_eq!(grown.index(), 5);
}

#[test]
fn fences_signal_fence_checks_scheduled_and_max_step() {
    let mut fences = TestFences::new();
    let fence = fences.create_fence(42, 5);

    // Non-advancing (`<= scheduled`) is a no-op and never queries or signals.
    for value in [0, 4, 5] {
        let mut queried = false;
        let mut signalled = false;
        assert_eq!(
            fences.signal_fence(
                fence,
                value,
                |_| {
                    queried = true;
                    Ok(5)
                },
                100,
                |_, _, _| {
                    signalled = true;
                    Ok(None)
                },
            ),
            Ok(())
        );
        assert!(!queried);
        assert!(!signalled);
        assert_eq!(fences.fence_entry(fence).unwrap().scheduled, 5);
    }

    // Distance past `max_step` fails cleanly without signalling or updating `scheduled`.
    let mut signalled = false;
    assert_eq!(
        fences.signal_fence(
            fence,
            106,
            |&sem| {
                assert_eq!(sem, 42);
                Ok(5)
            },
            100,
            |_, _, _| {
                signalled = true;
                Ok(None)
            },
        ),
        Err(TOO_FAR)
    );
    assert!(!signalled);
    assert_eq!(fences.fence_entry(fence).unwrap().scheduled, 5);

    // A failing signal callback leaves `scheduled` and `last_use` unchanged.
    assert_eq!(
        fences.signal_fence(
            fence,
            10,
            |_| Ok(5),
            100,
            |_, _, _| Err(GpuError::DeviceLost),
        ),
        Err(GpuError::DeviceLost)
    );
    assert_eq!(fences.fence_entry(fence).unwrap().scheduled, 5);
    assert_eq!(fences.fence_entry(fence).unwrap().last_use, 0);

    // When `counter >= scheduled` (no pending queue signal), takes `SignalPath::Host`.
    let mut seen = None;
    assert_eq!(
        fences.signal_fence(
            fence,
            105,
            |_| Ok(5),
            100,
            |&sem, val, path| {
                seen = Some((sem, val, path));
                Ok(None)
            },
        ),
        Ok(())
    );
    assert_eq!(seen, Some((42, 105, SignalPath::Host)));
    assert_eq!(fences.fence_entry(fence).unwrap().scheduled, 105);
    assert_eq!(fences.fence_entry(fence).unwrap().last_use, 0);

    // When `counter < scheduled` (pending queue signal in flight), takes
    // `SignalPath::Queue` and records the returned host-timeline use.
    let mut queue_seen = None;
    assert_eq!(
        fences.signal_fence(
            fence,
            110,
            |_| Ok(50),
            100,
            |&sem, val, path| {
                queue_seen = Some((sem, val, path));
                Ok(Some(77))
            },
        ),
        Ok(())
    );
    assert_eq!(queue_seen, Some((42, 110, SignalPath::Queue)));
    assert_eq!(fences.fence_entry(fence).unwrap().scheduled, 110);
    assert_eq!(fences.fence_entry(fence).unwrap().last_use, 77);

    // Destroyed fence returns `InvalidHandle`.
    fences.destroy_fence(fence);
    assert_eq!(
        fences.signal_fence(fence, 111, |_| Ok(110), 100, |_, _, _| Ok(None)),
        Err(GpuError::InvalidHandle)
    );
}

/// Whether `used` is a buffer `table` still holds.
fn live_buffer<T>(table: &BufferTable<T>, used: Used) -> bool {
    matches!(used, Used::Buffer(buffer) if table.desc(buffer).is_ok())
}

#[test]
fn a_list_records_only_between_begin_and_end() {
    let mut commands = TestCommands::new();
    let live = |_: Used| true;
    let list = commands.create_list("list", CommandListKind::Copy);

    // A new list is closed: it records nothing until it is begun.
    assert_eq!(commands.recording(list, live), Err(NOT_RECORDING));
    assert_eq!(commands.to_begin(list, 0), Ok(Begin::Reuse("list")));
    commands.begun(list, None);
    assert_eq!(commands.list(list).unwrap().state, ListState::Recording);
    assert_eq!(commands.recording(list, live), Ok("list"));
    // A second begin is refused while it records.
    assert_eq!(commands.to_begin(list, 0), Err(ALREADY_OPEN));

    // Ended and not submitted: neither open for recording nor for a begin.
    commands.ended(list, true);
    assert_eq!(commands.list(list).unwrap().state, ListState::Ready);
    assert_eq!(commands.recording(list, live), Err(NOT_RECORDING));
    assert_eq!(commands.to_begin(list, 0), Err(ALREADY_OPEN));

    // Reset discards the recording from any state.
    assert_eq!(commands.reset(list), Ok(()));
    assert_eq!(commands.list(list).unwrap().state, ListState::Closed);
    commands.begun(list, None);
    commands.uses(list, &[BufferId::new(0, 0).into()]);
    assert_eq!(commands.reset(list), Ok(()));
    assert!(commands.list(list).unwrap().used.is_empty());

    // A failed vkEndCommandBuffer loses the recording and closes the list.
    commands.begun(list, None);
    commands.uses(list, &[TextureId::new(0, 0).into()]);
    commands.ended(list, false);
    let entry = commands.list(list).unwrap();
    assert_eq!(entry.state, ListState::Closed);
    assert!(entry.used.is_empty());

    // A destroyed id is refused everywhere, also after its slot is reused.
    assert_eq!(commands.destroy_list(list, 0), Some("list"));
    assert_eq!(
        commands.to_begin(list, 0).err(),
        Some(GpuError::InvalidHandle)
    );
    assert_eq!(commands.recording(list, live), Err(GpuError::InvalidHandle));
    assert_eq!(commands.reset(list), Err(GpuError::InvalidHandle));
    assert_eq!(commands.destroy_list(list, 0), None);
    let reused = commands.create_list("reused", CommandListKind::Copy);
    assert_eq!(reused.index(), list.index());
    assert_eq!(
        commands.to_begin(list, 0).err(),
        Some(GpuError::InvalidHandle)
    );
    assert_eq!(
        plan_at(&commands, &SubmitDesc::new(&[list]), 0),
        Err(GpuError::InvalidHandle)
    );
    assert_eq!(commands.to_begin(reused, 0), Ok(Begin::Reuse("reused")));
}

#[test]
fn a_list_whose_buffer_was_destroyed_is_refused_until_reset() {
    let mut buffers = table();
    let kept = buffers.insert(upload(64), Some(BASE), "kept");
    let doomed = buffers.insert(upload(64), Some(BASE), "doomed");
    let mut commands = TestCommands::new();
    let list = commands.create_list("list", CommandListKind::Copy);
    commands.begun(list, None);
    commands.uses(list, &[kept.into(), doomed.into(), kept.into()]);
    // Each buffer is remembered once.
    let used = &commands.list(list).unwrap().used;
    assert_eq!(used.len(), 2);
    assert!(used.contains(&Used::Buffer(kept)));
    assert!(used.contains(&Used::Buffer(doomed)));
    assert_eq!(
        commands.recording(list, |used| live_buffer(&buffers, used)),
        Ok("list")
    );

    // Vulkan invalidated the command buffer: it records and ends nothing.
    assert_eq!(buffers.destroy(doomed), Some("doomed"));
    assert_eq!(
        commands.recording(list, |used| live_buffer(&buffers, used)),
        Err(GpuError::InvalidHandle)
    );
    // A buffer that reuses the slot does not revive it.
    let reused = buffers.insert(upload(64), Some(BASE), "reused");
    assert_eq!(reused.index(), doomed.index());
    assert_eq!(
        commands.recording(list, |used| live_buffer(&buffers, used)),
        Err(GpuError::InvalidHandle)
    );

    // An ended list whose buffer died is refused at submission and stays
    // ready, so nothing is half submitted.
    let ended = commands.create_list("ended", CommandListKind::Copy);
    commands.begun(ended, None);
    commands.uses(ended, &[kept.into()]);
    commands.ended(ended, true);
    assert_eq!(buffers.destroy(kept), Some("kept"));
    let lists = [ended];
    let desc = SubmitDesc::new(&lists);
    assert_eq!(
        commands.plan(
            &desc,
            &TestFences::new(),
            |used| live_buffer(&buffers, used),
            |_| Ok(0),
            100
        ),
        Err(GpuError::InvalidHandle)
    );
    assert_eq!(commands.list(ended).unwrap().state, ListState::Ready);

    // Reset forgets the dead buffers.
    commands.reset(list).unwrap();
    commands.begun(list, None);
    assert_eq!(
        commands.recording(list, |used| live_buffer(&buffers, used)),
        Ok("list")
    );
}

#[test]
fn a_submission_is_checked_whole_before_anything_changes() {
    let mut commands = TestCommands::new();
    let ready = ready_list(&mut commands, "ready");
    let open = commands.create_list("open", CommandListKind::Copy);
    commands.begun(open, None);
    let stale_list = commands.create_list("stale", CommandListKind::Copy);
    commands.destroy_list(stale_list, 0);
    let mut fences = TestFences::new();
    let fence = fences.create_fence(7, 0);
    let stale_fence = fences.create_fence(8, 0);
    fences.destroy_fence(stale_fence);
    let one = [ready];
    let twice = [ready, ready];
    let with_stale = [ready, stale_list];
    let with_open = [ready, open];
    let only_open = [open];

    let refusals = [
        (
            SubmitDesc::new(&[]),
            GpuError::InvalidArgument("empty submission"),
        ),
        (
            SubmitDesc::new(&twice),
            GpuError::InvalidArgument("duplicate command list in submission"),
        ),
        (SubmitDesc::new(&with_stale), GpuError::InvalidHandle),
        (SubmitDesc::new(&with_open), NOT_CLOSED),
        (
            SubmitDesc::new(&one).waiting_on(stale_fence, 0),
            GpuError::InvalidHandle,
        ),
        (SubmitDesc::new(&one).waiting_on(fence, 1), NEVER_SIGNALLED),
        (
            SubmitDesc::new(&one).signalling(stale_fence, 1),
            GpuError::InvalidHandle,
        ),
        // A timeline semaphore only moves forward.
        (SubmitDesc::new(&one).signalling(fence, 0), NO_ADVANCE),
        // maxTimelineSemaphoreValueDifference.
        (SubmitDesc::new(&one).signalling(fence, 101), TOO_FAR),
    ];
    for (desc, expected) in refusals {
        assert_eq!(
            plan_with(&commands, &fences, &desc, 0),
            Err(expected),
            "{desc:?}"
        );
    }
    // Nothing changed: the list is still ready and the fence still at 0.
    assert_eq!(commands.list(ready).unwrap().state, ListState::Ready);
    let entry = fences.fence_entry(fence).unwrap();
    assert_eq!((entry.scheduled, entry.last_use), (0, 0));

    // A submission of no lists is not empty when it names a fence: it plans
    // the fence side alone. One that names nothing stays refused above.
    assert_eq!(
        plan_with(
            &commands,
            &fences,
            &SubmitDesc::new(&[]).signalling(fence, 1),
            0
        ),
        Ok(Plan {
            lists: vec![],
            wait: None,
            signal: Some((7, 1)),
        })
    );
    assert_eq!(
        plan_with(
            &commands,
            &fences,
            &SubmitDesc::new(&[]).waiting_on(fence, 1),
            0
        ),
        Err(NEVER_SIGNALLED)
    );

    // The order: a list before the wait, the wait before the signal.
    assert_eq!(
        plan_with(
            &commands,
            &fences,
            &SubmitDesc::new(&only_open).waiting_on(fence, 9),
            0
        ),
        Err(NOT_CLOSED)
    );
    assert_eq!(
        plan_with(
            &commands,
            &fences,
            &SubmitDesc::new(&one)
                .waiting_on(fence, 9)
                .signalling(fence, 0),
            0
        ),
        Err(NEVER_SIGNALLED)
    );
    // The step limit is inclusive, and a wait for the initial value is
    // already met.
    assert_eq!(
        plan_with(
            &commands,
            &fences,
            &SubmitDesc::new(&one)
                .waiting_on(fence, 0)
                .signalling(fence, 100),
            0
        ),
        Ok(Plan {
            lists: vec!["ready"],
            wait: None,
            signal: Some((7, 100)),
        })
    );
}

#[test]
fn an_accepted_submission_closes_its_lists_and_schedules_its_signal() {
    let mut commands = TestCommands::new();
    let first = ready_list(&mut commands, "first");
    let second = ready_list(&mut commands, "second");
    let mut fences = TestFences::new();
    let fence = fences.create_fence(3, 5);

    // The lists run in the submission's order.
    let both = [second, first];
    let desc = SubmitDesc::new(&both)
        .waiting_on(fence, 5)
        .signalling(fence, 6);
    assert_eq!(
        plan_with(&commands, &fences, &desc, 5),
        Ok(Plan {
            lists: vec!["second", "first"],
            wait: None,
            signal: Some((3, 6)),
        })
    );
    commands.submitted(&desc, 1);
    fences.submitted_fences(&desc, 1);
    for list in [first, second] {
        let entry = commands.list(list).unwrap();
        assert_eq!(
            (entry.state, entry.submitted, entry.used.len()),
            (ListState::Closed, 1, 0)
        );
    }
    let entry = fences.fence_entry(fence).unwrap();
    assert_eq!((entry.scheduled, entry.last_use), (6, 1));

    // The submission consumed the lists; a begin while it runs records into
    // a fresh pool.
    assert_eq!(
        plan_with(&commands, &fences, &SubmitDesc::new(&[first]), 6),
        Err(NOT_CLOSED)
    );
    assert_eq!(commands.to_begin(first, 0), Ok(Begin::Fresh));

    // A later submission may wait for the scheduled value: the queue waits
    // while the counter is below it, and not once it is reached.
    let third = [ready_list(&mut commands, "third")];
    let waiting = SubmitDesc::new(&third).waiting_on(fence, 6);
    assert_eq!(
        plan_with(&commands, &fences, &waiting, 5).unwrap().wait,
        Some((3, 6))
    );
    assert_eq!(
        plan_with(&commands, &fences, &waiting, 6).unwrap().wait,
        None
    );
    assert_eq!(
        plan_with(
            &commands,
            &fences,
            &SubmitDesc::new(&third).waiting_on(fence, 7),
            6
        ),
        Err(NEVER_SIGNALLED)
    );
    // The step is measured from the counter, not from the scheduled value.
    let far = SubmitDesc::new(&third).signalling(fence, 106);
    assert_eq!(plan_with(&commands, &fences, &far, 5), Err(TOO_FAR));
    assert!(plan_with(&commands, &fences, &far, 6).is_ok());
}

#[test]
fn begin_reuses_an_idle_pool_and_replaces_one_still_in_flight() {
    let mut commands = TestCommands::new();
    // Never submitted: its own pool is reset and reused.
    let new = commands.create_list("new", CommandListKind::Copy);
    assert_eq!(commands.to_begin(new, 0), Ok(Begin::Reuse("new")));

    let list = ready_list(&mut commands, "first");
    commands.submitted(&SubmitDesc::new(&[list]), 3);
    // Submission 3 has completed: reuse.
    assert_eq!(commands.to_begin(list, 3), Ok(Begin::Reuse("first")));
    assert_eq!(commands.to_begin(list, 7), Ok(Begin::Reuse("first")));
    // It may still run: a fresh pool, never a reset of the old one.
    assert_eq!(commands.to_begin(list, 2), Ok(Begin::Fresh));
    commands.begun(list, Some("second"));
    let entry = commands.list(list).unwrap();
    assert_eq!(
        (entry.payload, entry.state, entry.submitted),
        ("second", ListState::Recording, 0)
    );
    // The old pool is released only once submission 3 completes.
    assert!(commands.due(2).is_empty());
    assert_eq!(commands.due(3), [Retired::List("first")]);

    // The fresh pool records, ends and submits like the old one, and can be
    // replaced in turn.
    commands.ended(list, true);
    assert_eq!(
        plan_at(&commands, &SubmitDesc::new(&[list]), 0).map(|plan| plan.lists),
        Ok(vec!["second"])
    );
    commands.submitted(&SubmitDesc::new(&[list]), 4);
    assert_eq!(commands.to_begin(list, 3), Ok(Begin::Fresh));
    commands.begun(list, Some("third"));
    // The newest pool was never submitted, so destroying the list releases
    // it at once; the one it replaced still waits for submission 4.
    assert_eq!(commands.destroy_list(list, 3), Some("third"));
    assert!(commands.due(3).is_empty());
    assert_eq!(commands.due(4), [Retired::List("second")]);

    // A refused begin replaces nothing.
    let open = commands.create_list("open", CommandListKind::Copy);
    commands.begun(open, None);
    assert_eq!(commands.to_begin(open, 0), Err(ALREADY_OPEN));
    assert!(commands.due(u64::MAX).is_empty());
}

#[test]
fn destroyed_lists_and_fences_wait_for_their_last_submission() {
    let mut commands = TestCommands::new();
    let idle = commands.create_list("idle", CommandListKind::Copy);
    let busy = ready_list(&mut commands, "busy");
    let mut fences = TestFences::new();
    let waited = fences.create_fence(1, 0);
    let signalled = fences.create_fence(2, 0);
    let unused = fences.create_fence(3, 0);
    let lists = [busy];
    let desc = SubmitDesc::new(&lists)
        .waiting_on(waited, 0)
        .signalling(signalled, 1);
    plan_with(&commands, &fences, &desc, 0).unwrap();
    commands.submitted(&desc, 4);
    fences.submitted_fences(&desc, 4);

    // Never submitted: released at once.
    assert_eq!(commands.destroy_list(idle, 3), Some("idle"));
    assert_eq!(
        commands.release_fence(fences.destroy_fence(unused), 3),
        Some(3)
    );
    // Used by submission 4, which is still running at 3: retired.
    assert_eq!(commands.destroy_list(busy, 3), None);
    assert_eq!(
        commands.release_fence(fences.destroy_fence(waited), 3),
        None
    );
    assert_eq!(
        commands.release_fence(fences.destroy_fence(signalled), 3),
        None
    );
    // A stale id releases nothing.
    assert_eq!(
        commands.release_fence(fences.destroy_fence(signalled), 3),
        None
    );
    // The ids are dead at once all the same.
    assert_eq!(
        commands.to_begin(busy, 0).err(),
        Some(GpuError::InvalidHandle)
    );
    assert_eq!(fences.fence(signalled), Err(GpuError::InvalidHandle));

    assert!(commands.due(3).is_empty());
    assert_eq!(
        commands.due(4),
        [Retired::List("busy"), Retired::Fence(1), Retired::Fence(2)]
    );
    assert!(commands.due(u64::MAX).is_empty());

    // Destroyed after its submission completed: released at once.
    let done = ready_list(&mut commands, "done");
    commands.submitted(&SubmitDesc::new(&[done]), 5);
    assert_eq!(commands.destroy_list(done, 5), Some("done"));
}

#[test]
fn teardown_drains_every_list_fence_and_retired_payload() {
    let mut commands = TestCommands::new();
    let busy = ready_list(&mut commands, "busy");
    commands.submitted(&SubmitDesc::new(&[busy]), 1);
    assert_eq!(commands.destroy_list(busy, 0), None);
    let open = commands.create_list("open", CommandListKind::Copy);
    commands.begun(open, None);
    let mut fences = TestFences::new();
    fences.create_fence(9, 0);

    assert_eq!(
        commands.drain(),
        [Retired::List("busy"), Retired::List("open")]
    );
    assert!(commands.drain().is_empty());
    assert_eq!(fences.drain(), [9]);
    assert!(fences.drain().is_empty());
}

#[test]
fn copies_are_checked_in_mocks_order() {
    let mut table = table();
    let staging = |size| BufferDesc::new(size, BufferUsage::STAGING);
    let a = table.insert(staging(64), None, "a");
    let b = table.insert(staging(64), None, "b");
    let vertex = table.insert(BufferDesc::new(64, BufferUsage::VERTEX), None, "vertex");
    let source_only = BufferUsage {
        copy_source: true,
        ..BufferUsage::NONE
    };
    let source_only = table.insert(BufferDesc::new(64, source_only), None, "source");
    let gone = table.insert(staging(64), None, "gone");
    table.destroy(gone);
    let copy = |src, offset, size, dst, dst_offset| {
        check_copy(
            &BufferCopy::new(BufferRange::new(src, offset, size), dst, dst_offset),
            |id| table.desc(id),
        )
    };

    // Accepted: the whole buffer, the last byte, byte-granular offsets and
    // the two disjoint halves of one buffer.
    assert_eq!(copy(a, 0, 64, b, 0), Ok(()));
    assert_eq!(copy(a, 63, 1, b, 63), Ok(()));
    assert_eq!(copy(a, 1, 6, b, 3), Ok(()));
    assert_eq!(copy(a, 0, 32, a, 32), Ok(()));

    // Each side's handle, then its usage, then its range; the source first.
    assert_eq!(copy(gone, 0, 4, b, 0), Err(GpuError::InvalidHandle));
    assert_eq!(copy(a, 0, 4, gone, 0), Err(GpuError::InvalidHandle));
    assert_eq!(
        copy(vertex, 0, 128, gone, 0),
        Err(GpuError::InvalidArgument(
            "source buffer is not a copy source"
        ))
    );
    assert_eq!(copy(a, 0, 128, vertex, 0), Err(GpuError::OutOfRange));
    assert_eq!(
        copy(a, 0, 4, source_only, 128),
        Err(GpuError::InvalidArgument(
            "destination buffer is not a copy destination"
        ))
    );

    // Ranges: empty, one past either end, and offsets that wrap.
    assert_eq!(copy(a, 0, 0, b, 0), Err(GpuError::OutOfRange));
    assert_eq!(copy(a, 61, 4, b, 0), Err(GpuError::OutOfRange));
    assert_eq!(copy(a, 0, 4, b, 61), Err(GpuError::OutOfRange));
    assert_eq!(copy(a, u64::MAX, 2, b, 0), Err(GpuError::OutOfRange));
    assert_eq!(copy(a, 0, 2, b, u64::MAX), Err(GpuError::OutOfRange));

    // Overlap last, inside one buffer only, in either direction.
    let overlapping = Err(GpuError::InvalidArgument("overlapping buffer copy"));
    assert_eq!(copy(a, 0, 32, a, 31), overlapping);
    assert_eq!(copy(a, 8, 16, a, 0), overlapping);
    assert_eq!(copy(a, 0, 64, a, 0), overlapping);
    // A range check still comes first.
    assert_eq!(copy(a, 0, 33, a, 32), Err(GpuError::OutOfRange));
}

#[test]
fn buffer_barriers_translate_neutral_states() {
    use ResourceState as N;
    let cases = [
        // Contents not preserved: nothing earlier to wait for.
        (N::Undefined, VkState::Common),
        (N::Common, VkState::Common),
        (N::ShaderResource, VkState::NonPixelShaderResource),
        (N::UnorderedAccess, VkState::UnorderedAccess),
        (N::CopySource, VkState::CopySource),
        (N::CopyDest, VkState::CopyDest),
        (N::VertexBuffer, VkState::VertexAndConstantBuffer),
        (N::IndexBuffer, VkState::IndexBuffer),
        (N::IndirectArgument, VkState::IndirectArgument),
    ];
    for (neutral, translated) in cases {
        assert_eq!(buffer_state(neutral), Ok(translated), "{neutral:?}");
    }
    for texture_only in [
        N::RenderTarget,
        N::DepthStencilRead,
        N::DepthStencilWrite,
        N::Present,
    ] {
        assert_eq!(
            buffer_state(texture_only),
            Err(GpuError::InvalidArgument(
                "buffer barrier names a texture state"
            )),
            "{texture_only:?}"
        );
    }
}

#[test]
fn barrier_batches_are_checked_whole() {
    use ResourceState as N;
    let mut table = table();
    let a = table.insert(upload(16), Some(BASE), "a");
    let gone = table.insert(upload(16), Some(BASE), "gone");
    table.destroy(gone);
    let check = |barriers: &[Barrier]| {
        super::commands::check_barriers(
            barriers,
            |id| table.desc(id),
            |_| Err(GpuError::InvalidHandle),
        )
    };
    let good = Barrier::buffer(a, N::Common, N::CopySource);

    // An empty batch is legal; same-state and repeated transitions are kept
    // for the recorder, which merges them.
    assert_eq!(check(&[]), Ok(vec![]));
    assert_eq!(
        check(&[good, Barrier::buffer(a, N::CopySource, N::CopySource)]),
        Ok(vec![
            Checked::Buffer(a, VkState::Common, VkState::CopySource),
            Checked::Buffer(a, VkState::CopySource, VkState::CopySource),
        ])
    );

    // One bad barrier refuses the whole batch.
    let texture = Barrier::texture(
        TextureId::new(0, 0),
        SubresourceRange::single(TextureAspect::Color),
        N::Common,
        N::ShaderResource,
    );
    let refusals = [
        (
            Barrier::buffer(gone, N::Common, N::CopySource),
            GpuError::InvalidHandle,
        ),
        // A texture id that names no texture.
        (texture, GpuError::InvalidHandle),
        (
            Barrier::buffer(a, N::CopyDest, N::Undefined),
            GpuError::InvalidArgument("barrier to the undefined state"),
        ),
        (
            Barrier::buffer(a, N::Common, N::RenderTarget),
            GpuError::InvalidArgument("buffer barrier names a texture state"),
        ),
        (
            Barrier::buffer(a, N::Present, N::Common),
            GpuError::InvalidArgument("buffer barrier names a texture state"),
        ),
        // The target is checked before its states.
        (
            Barrier::buffer(gone, N::Common, N::Undefined),
            GpuError::InvalidHandle,
        ),
    ];
    for (bad, expected) in refusals {
        assert_eq!(check(&[good, bad]), Err(expected), "{bad:?}");
    }
}

#[test]
fn buffer_table_resolves_live_addresses_and_drops_destroyed() {
    let mut table = table();
    let a = table.insert_with_address(upload(64), None, 0x1000, "a");
    let b = table.insert_with_address(upload(128), None, 0x2000, "b");

    assert_eq!(table.resolve_address(0), None);
    assert_eq!(table.resolve_address(0x0FFF), None);
    assert_eq!(table.resolve_address(0x1000), Some((a, 0, upload(64))));
    assert_eq!(table.resolve_address(0x103F), Some((a, 63, upload(64))));
    assert_eq!(table.resolve_address(0x1040), None);
    assert_eq!(table.resolve_address(0x2010), Some((b, 16, upload(128))));

    table.destroy(a);
    assert_eq!(table.resolve_address(0x1000), None);
    assert_eq!(table.resolve_address(0x2010), Some((b, 16, upload(128))));

    // Reusing `a`'s slot with a new address resolves to the new generation.
    let c = table.insert_with_address(upload(32), None, 0x1000, "c");
    assert_ne!(c, a);
    assert_eq!(table.resolve_address(0x1004), Some((c, 4, upload(32))));

    // Same-base placed aliases coexist: destroying one keeps the other resolvable,
    // and a shorter alias never shadows a longer one past the shorter alias's end.
    let alias_long = table.insert_with_address(upload(128), None, 0x1000, "alias_long");
    assert_eq!(table.resolve_address(0x1004), Some((c, 4, upload(32))));
    assert_eq!(
        table.resolve_address(0x1050),
        Some((alias_long, 0x50, upload(128)))
    );
    assert_eq!(table.destroy(c), Some("c"));
    assert_eq!(
        table.resolve_address(0x1004),
        Some((alias_long, 4, upload(128)))
    );
    assert_eq!(
        table.resolve_address(0x1050),
        Some((alias_long, 0x50, upload(128)))
    );
    assert_eq!(table.destroy(alias_long), Some("alias_long"));
    assert_eq!(table.resolve_address(0x1000), None);
    assert!(!table.by_address.contains_key(&0x1000));

    // Nested placed buffer inside a larger outer buffer: addresses inside the
    // nested span resolve to the nested buffer, while addresses past the nested
    // buffer's end still fall back to the enclosing outer buffer.
    let outer = table.insert_with_address(upload(0x400), None, 0x3000, "outer");
    let inner = table.insert_with_address(upload(0x80), None, 0x3100, "inner");
    assert_eq!(
        table.resolve_address(0x3050),
        Some((outer, 0x50, upload(0x400)))
    );
    assert_eq!(
        table.resolve_address(0x3120),
        Some((inner, 0x20, upload(0x80)))
    );
    assert_eq!(
        table.resolve_address(0x3180),
        Some((outer, 0x180, upload(0x400)))
    );
    assert_eq!(
        table.resolve_address(0x33FF),
        Some((outer, 0x3FF, upload(0x400)))
    );
    assert_eq!(table.resolve_address(0x3400), None);
    assert_eq!(table.destroy(inner), Some("inner"));
    assert_eq!(
        table.resolve_address(0x3120),
        Some((outer, 0x120, upload(0x400)))
    );

    table.drain();
    assert_eq!(table.resolve_address(0x2010), None);
    assert_eq!(table.resolve_address(0x3050), None);
}

#[test]
fn buffer_table_reuses_freed_slots_in_constant_time_and_skips_retired() {
    let mut table = table();
    let s0 = table.insert(upload(16), Some(BASE), "s0");
    let s1 = table.insert(upload(16), Some(BASE), "s1");
    let s2 = table.insert(upload(16), Some(BASE), "s2");
    assert_eq!(table.slots.len(), 3);

    // Free s1 then s0; LIFO reuse pops s0 then s1 without growing `slots`.
    assert_eq!(table.destroy(s1), Some("s1"));
    assert_eq!(table.destroy(s0), Some("s0"));
    let r0 = table.insert(upload(32), Some(BASE), "r0");
    let r1 = table.insert(upload(32), Some(BASE), "r1");
    assert_eq!(table.slots.len(), 3);
    assert_eq!(r0.index(), s0.index());
    assert_eq!(r0.generation(), s0.generation() + 1);
    assert_eq!(r1.index(), s1.index());
    assert_eq!(r1.generation(), s1.generation() + 1);

    // Retire s2 at u32::MAX, drain everything, and confirm reused inserts never
    // reclaim s2 while reusing r0/r1's slots.
    table.slots[s2.index() as usize].generation = u32::MAX;
    let drained = table.drain();
    assert_eq!(drained.len(), 3);
    let a = table.insert(upload(8), Some(BASE), "a");
    let b = table.insert(upload(8), Some(BASE), "b");
    let c = table.insert(upload(8), Some(BASE), "c");
    assert_ne!(a.index(), s2.index());
    assert_ne!(b.index(), s2.index());
    assert_ne!(c.index(), s2.index());
    assert_eq!(table.slots.len(), 4);
}

#[test]
fn timestamp_support_requires_valid_bits_and_positive_finite_period() {
    assert_eq!(timestamp_support(0, 10.0), (false, 0));
    assert_eq!(timestamp_support(64, 0.0), (false, 0));
    assert_eq!(timestamp_support(64, -1.0), (false, 0));
    assert_eq!(timestamp_support(64, f32::NAN), (false, 0));
    assert_eq!(timestamp_support(64, f32::INFINITY), (false, 0));
    assert_eq!(timestamp_support(64, 10.0), (true, 100_000_000));
    assert_eq!(timestamp_support(36, 40.0), (true, 25_000_000));
}

#[test]
fn pipeline_cache_blob_validation_rejects_truncated_wrong_header_and_mismatch() {
    let uuid = [7u8; vk::UUID_SIZE];
    let make = |size: u32, ver: u32, vendor: u32, dev: u32, id: [u8; vk::UUID_SIZE]| {
        let mut blob = Vec::with_capacity(64);
        blob.extend_from_slice(&size.to_le_bytes());
        blob.extend_from_slice(&ver.to_le_bytes());
        blob.extend_from_slice(&vendor.to_le_bytes());
        blob.extend_from_slice(&dev.to_le_bytes());
        blob.extend_from_slice(&id);
        blob.extend_from_slice(&[0xAA; 16]);
        blob
    };
    let valid = make(32, 1, 0x1002, 0x744c, uuid);
    assert_eq!(
        validate_pipeline_cache_blob(&valid, 0x1002, 0x744c, uuid),
        Ok(())
    );
    assert_eq!(
        validate_pipeline_cache_blob(&valid[..32], 0x1002, 0x744c, uuid),
        Ok(())
    );
    assert!(valid_pipeline_cache_blob(&valid, 0x1002, 0x744c, uuid));
    assert!(valid_pipeline_cache_blob(
        &valid[..32],
        0x1002,
        0x744c,
        uuid
    ));

    for short in [&[][..], &valid[..6], &valid[..31]] {
        assert_eq!(
            validate_pipeline_cache_blob(short, 0x1002, 0x744c, uuid),
            Err(PipelineCacheRejectReason::TooShort)
        );
        assert!(!valid_pipeline_cache_blob(short, 0x1002, 0x744c, uuid));
    }

    let cases = [
        (
            make(28, 1, 0x1002, 0x744c, uuid),
            PipelineCacheRejectReason::InvalidHeaderSize,
        ),
        (
            make(36, 1, 0x1002, 0x744c, uuid),
            PipelineCacheRejectReason::InvalidHeaderSize,
        ),
        (
            make(32, 0, 0x1002, 0x744c, uuid),
            PipelineCacheRejectReason::InvalidHeaderVersion,
        ),
        (
            make(32, 2, 0x1002, 0x744c, uuid),
            PipelineCacheRejectReason::InvalidHeaderVersion,
        ),
        (
            make(32, 1, 0x10DE, 0x744c, uuid),
            PipelineCacheRejectReason::VendorMismatch,
        ),
        (
            make(32, 1, 0x1002, 0x9999, uuid),
            PipelineCacheRejectReason::DeviceMismatch,
        ),
        (
            make(32, 1, 0x1002, 0x744c, [9u8; vk::UUID_SIZE]),
            PipelineCacheRejectReason::UuidMismatch,
        ),
    ];
    for (blob, expected) in cases {
        assert_eq!(
            validate_pipeline_cache_blob(&blob, 0x1002, 0x744c, uuid),
            Err(expected)
        );
        assert!(!valid_pipeline_cache_blob(&blob, 0x1002, 0x744c, uuid));
    }

    // Precedence: header size is checked before version, vendor, device, and UUID.
    let all_wrong = make(16, 9, 0xDEAD, 0xBEEF, [0u8; vk::UUID_SIZE]);
    assert_eq!(
        validate_pipeline_cache_blob(&all_wrong, 0x1002, 0x744c, uuid),
        Err(PipelineCacheRejectReason::InvalidHeaderSize)
    );
    let version_wrong = make(32, 9, 0xDEAD, 0xBEEF, [0u8; vk::UUID_SIZE]);
    assert_eq!(
        validate_pipeline_cache_blob(&version_wrong, 0x1002, 0x744c, uuid),
        Err(PipelineCacheRejectReason::InvalidHeaderVersion)
    );
    let vendor_wrong = make(32, 1, 0xDEAD, 0xBEEF, [0u8; vk::UUID_SIZE]);
    assert_eq!(
        validate_pipeline_cache_blob(&vendor_wrong, 0x1002, 0x744c, uuid),
        Err(PipelineCacheRejectReason::VendorMismatch)
    );
    let device_wrong = make(32, 1, 0x1002, 0xBEEF, [0u8; vk::UUID_SIZE]);
    assert_eq!(
        validate_pipeline_cache_blob(&device_wrong, 0x1002, 0x744c, uuid),
        Err(PipelineCacheRejectReason::DeviceMismatch)
    );
}

#[test]
fn pipeline_cache_init_status_helpers_report_acceptance_and_silent_discard() {
    let not_supplied = PipelineCacheInitStatus::NotSupplied;
    assert_eq!(not_supplied.supplied_bytes(), 0);
    assert_eq!(not_supplied.post_init_bytes(), None);
    assert_eq!(not_supplied.empty_baseline_bytes(), None);
    assert!(!not_supplied.was_accepted());
    assert!(!not_supplied.was_replaced_with_empty());
    assert_eq!(not_supplied.driver_retained_data(), None);
    assert!(!not_supplied.is_warm_accepted());

    let empty = PipelineCacheInitStatus::EmptySupplied;
    assert_eq!(empty.supplied_bytes(), 0);
    assert_eq!(empty.post_init_bytes(), None);
    assert_eq!(empty.empty_baseline_bytes(), None);
    assert!(!empty.was_accepted());
    assert!(!empty.was_replaced_with_empty());
    assert_eq!(empty.driver_retained_data(), None);
    assert!(!empty.is_warm_accepted());

    let warm = PipelineCacheInitStatus::Accepted {
        supplied_bytes: 4096,
        post_init_bytes: Some(4096),
        empty_baseline_bytes: Some(52),
    };
    assert_eq!(warm.supplied_bytes(), 4096);
    assert_eq!(warm.post_init_bytes(), Some(4096));
    assert_eq!(warm.empty_baseline_bytes(), Some(52));
    assert!(warm.was_accepted());
    assert!(!warm.was_replaced_with_empty());
    assert_eq!(warm.driver_retained_data(), Some(true));
    assert!(warm.is_warm_accepted());

    // Without an empty baseline probe, falls back to the 32-byte header size.
    let just_over_header = PipelineCacheInitStatus::Accepted {
        supplied_bytes: 33,
        post_init_bytes: Some(33),
        empty_baseline_bytes: None,
    };
    assert_eq!(just_over_header.empty_baseline_bytes(), None);
    assert_eq!(just_over_header.driver_retained_data(), Some(true));
    assert!(just_over_header.is_warm_accepted());

    // Driver returned VK_SUCCESS but collapsed a large blob to an empty 32-byte header.
    let silently_discarded_32 = PipelineCacheInitStatus::Accepted {
        supplied_bytes: 4096,
        post_init_bytes: Some(32),
        empty_baseline_bytes: Some(32),
    };
    assert_eq!(silently_discarded_32.supplied_bytes(), 4096);
    assert_eq!(silently_discarded_32.post_init_bytes(), Some(32));
    assert_eq!(silently_discarded_32.empty_baseline_bytes(), Some(32));
    assert!(silently_discarded_32.was_accepted());
    assert!(!silently_discarded_32.was_replaced_with_empty());
    assert_eq!(silently_discarded_32.driver_retained_data(), Some(false));
    assert!(!silently_discarded_32.is_warm_accepted());

    // Driver whose empty cache carries trailing metadata (e.g. 52 bytes on AMD Windows):
    // collapsing a large blob to 52 bytes must be reported as NOT retained.
    let silently_discarded_52 = PipelineCacheInitStatus::Accepted {
        supplied_bytes: 6076,
        post_init_bytes: Some(52),
        empty_baseline_bytes: Some(52),
    };
    assert_eq!(silently_discarded_52.driver_retained_data(), Some(false));
    assert!(!silently_discarded_52.is_warm_accepted());

    let probe_failed = PipelineCacheInitStatus::Accepted {
        supplied_bytes: 4096,
        post_init_bytes: None,
        empty_baseline_bytes: Some(52),
    };
    assert!(probe_failed.was_accepted());
    assert!(!probe_failed.was_replaced_with_empty());
    assert_eq!(probe_failed.driver_retained_data(), None);
    assert!(!probe_failed.is_warm_accepted());

    let header_rejected = PipelineCacheInitStatus::HeaderRejectedFallback {
        supplied_bytes: 128,
        reason: PipelineCacheRejectReason::UuidMismatch,
        post_init_bytes: Some(32),
    };
    assert_eq!(header_rejected.supplied_bytes(), 128);
    assert_eq!(header_rejected.post_init_bytes(), Some(32));
    assert_eq!(header_rejected.empty_baseline_bytes(), None);
    assert!(!header_rejected.was_accepted());
    assert!(header_rejected.was_replaced_with_empty());
    assert_eq!(header_rejected.driver_retained_data(), None);
    assert!(!header_rejected.is_warm_accepted());

    let driver_rejected = PipelineCacheInitStatus::DriverRejectedFallback {
        supplied_bytes: 256,
        vk_result: vk::Result::ERROR_OUT_OF_HOST_MEMORY.as_raw(),
        post_init_bytes: Some(32),
    };
    assert_eq!(driver_rejected.supplied_bytes(), 256);
    assert_eq!(driver_rejected.post_init_bytes(), Some(32));
    assert_eq!(driver_rejected.empty_baseline_bytes(), None);
    assert!(!driver_rejected.was_accepted());
    assert!(driver_rejected.was_replaced_with_empty());
    assert_eq!(driver_rejected.driver_retained_data(), None);
    assert!(!driver_rejected.is_warm_accepted());
}

#[test]
fn pipeline_cache_data_reads_exact_bytes_and_handles_shorter_write() {
    let payload: Vec<u8> = (0..40u8).map(|i| i.wrapping_mul(7) ^ 0xA5).collect();
    let mut query_calls = 0usize;
    let mut fill_calls = 0usize;

    let bytes = unsafe {
        read_pipeline_cache_data(
            |size| {
                query_calls += 1;
                *size = payload.len();
                vk::Result::SUCCESS
            },
            |ptr, size| {
                fill_calls += 1;
                assert_eq!(*size, payload.len());
                std::ptr::copy_nonoverlapping(payload.as_ptr(), ptr, payload.len());
                vk::Result::SUCCESS
            },
        )
    };
    assert_eq!(bytes, Ok(payload));
    assert_eq!(query_calls, 1);
    assert_eq!(fill_calls, 1);

    // A driver may report fewer initialized bytes than the queried upper bound;
    // only the written prefix may be exposed.
    let short_payload = [0x11u8, 0x22, 0x33, 0x44, 0x55];
    let shorter = unsafe {
        read_pipeline_cache_data(
            |size| {
                *size = 32;
                vk::Result::SUCCESS
            },
            |ptr, size| {
                assert_eq!(*size, 32);
                std::ptr::copy_nonoverlapping(short_payload.as_ptr(), ptr, short_payload.len());
                *size = short_payload.len();
                vk::Result::SUCCESS
            },
        )
    };
    assert_eq!(shorter, Ok(short_payload.to_vec()));
}

#[test]
fn pipeline_cache_data_zero_size_returns_empty_without_calling_fill() {
    let mut query_calls = 0usize;
    let mut fill_calls = 0usize;

    let bytes = unsafe {
        read_pipeline_cache_data(
            |size| {
                query_calls += 1;
                *size = 0;
                vk::Result::SUCCESS
            },
            |_ptr, _size| {
                fill_calls += 1;
                vk::Result::SUCCESS
            },
        )
    };
    assert_eq!(bytes, Ok(Vec::new()));
    assert_eq!(query_calls, 1);
    assert_eq!(fill_calls, 0);
}

#[test]
fn pipeline_cache_data_allocation_failure_returns_out_of_memory() {
    for oversized in [usize::MAX, (isize::MAX as usize) + 1] {
        let mut query_calls = 0usize;
        let mut fill_calls = 0usize;

        let result = unsafe {
            read_pipeline_cache_data(
                |size| {
                    query_calls += 1;
                    *size = oversized;
                    vk::Result::SUCCESS
                },
                |_ptr, _size| {
                    fill_calls += 1;
                    vk::Result::SUCCESS
                },
            )
        };
        assert_eq!(result, Err(GpuError::OutOfMemory));
        assert_eq!(query_calls, 1);
        assert_eq!(fill_calls, 0);
    }
}

#[test]
fn pipeline_cache_data_retries_on_incomplete_and_succeeds_after_growth() {
    let grown_payload: Vec<u8> = (0..24u8).map(|i| i ^ 0x5A).collect();
    let mut query_calls = 0usize;
    let mut fill_calls = 0usize;

    let result = unsafe {
        read_pipeline_cache_data(
            |size| {
                query_calls += 1;
                *size = if query_calls == 1 {
                    8
                } else {
                    grown_payload.len()
                };
                vk::Result::SUCCESS
            },
            |ptr, size| {
                fill_calls += 1;
                if fill_calls == 1 {
                    assert_eq!(*size, 8);
                    std::ptr::copy_nonoverlapping(grown_payload.as_ptr(), ptr, 8);
                    vk::Result::INCOMPLETE
                } else {
                    assert_eq!(*size, grown_payload.len());
                    std::ptr::copy_nonoverlapping(grown_payload.as_ptr(), ptr, grown_payload.len());
                    vk::Result::SUCCESS
                }
            },
        )
    };
    assert_eq!(result, Ok(grown_payload));
    assert_eq!(query_calls, 2);
    assert_eq!(fill_calls, 2);
}

#[test]
fn pipeline_cache_data_persistent_incomplete_fails_after_retry_cap() {
    let mut query_calls = 0usize;
    let mut fill_calls = 0usize;

    let result = unsafe {
        read_pipeline_cache_data(
            |size| {
                query_calls += 1;
                *size = 16 * query_calls;
                vk::Result::SUCCESS
            },
            |_ptr, size| {
                fill_calls += 1;
                assert_eq!(*size, 16 * fill_calls);
                vk::Result::INCOMPLETE
            },
        )
    };
    assert_eq!(result, Err(vk_error(vk::Result::INCOMPLETE)));
    assert_eq!(query_calls, PIPELINE_CACHE_DATA_MAX_ATTEMPTS);
    assert_eq!(fill_calls, PIPELINE_CACHE_DATA_MAX_ATTEMPTS);
}

#[test]
fn pipeline_cache_data_rejects_out_of_bounds_written_size_on_success() {
    for reported_written in [9usize, usize::MAX] {
        let mut query_calls = 0usize;
        let mut fill_calls = 0usize;

        let result = unsafe {
            read_pipeline_cache_data(
                |size| {
                    query_calls += 1;
                    *size = 8;
                    vk::Result::SUCCESS
                },
                |_ptr, size| {
                    fill_calls += 1;
                    assert_eq!(*size, 8);
                    *size = reported_written;
                    vk::Result::SUCCESS
                },
            )
        };
        assert_eq!(result, Err(GpuError::OutOfRange));
        assert_eq!(query_calls, 1);
        assert_eq!(fill_calls, 1);
    }
}

#[test]
fn pipeline_cache_data_propagates_vulkan_errors_from_query_and_fill() {
    let mut fill_calls = 0usize;
    let query_err = unsafe {
        read_pipeline_cache_data(
            |_size| vk::Result::ERROR_DEVICE_LOST,
            |_ptr, _size| {
                fill_calls += 1;
                vk::Result::SUCCESS
            },
        )
    };
    assert_eq!(query_err, Err(GpuError::DeviceLost));
    assert_eq!(fill_calls, 0);

    let mut query_calls = 0usize;
    let mut fill_calls = 0usize;
    let fill_err = unsafe {
        read_pipeline_cache_data(
            |size| {
                query_calls += 1;
                *size = 16;
                vk::Result::SUCCESS
            },
            |_ptr, _size| {
                fill_calls += 1;
                vk::Result::ERROR_DEVICE_LOST
            },
        )
    };
    assert_eq!(fill_err, Err(GpuError::DeviceLost));
    assert_eq!(query_calls, 1);
    assert_eq!(fill_calls, 1);
}

#[test]
fn fill_buffer_validation_follows_rfc_0025() {
    let dst_id = BufferId::new(0, 0);
    let no_dst_id = BufferId::new(1, 0);
    let lookup = |id: BufferId| {
        if id == dst_id {
            Ok(BufferDesc::new(
                64,
                BufferUsage {
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            ))
        } else if id == no_dst_id {
            Ok(BufferDesc::new(
                64,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::NONE
                },
            ))
        } else {
            Err(GpuError::InvalidHandle)
        }
    };

    // Valid whole and subrange fills.
    assert_eq!(
        check_fill_buffer(&BufferFill::whole(dst_id, 64, 0xDEAD_BEEF), lookup),
        Ok(())
    );
    assert_eq!(
        check_fill_buffer(&BufferFill::new(dst_id, 16, 32, 0x1234_5678), lookup),
        Ok(())
    );
    assert_eq!(
        check_fill_buffer(&BufferFill::new(dst_id, 60, 4, 0), lookup),
        Ok(())
    );

    // Invalid handle.
    assert_eq!(
        check_fill_buffer(&BufferFill::whole(BufferId::new(9, 0), 16, 0), lookup),
        Err(GpuError::InvalidHandle)
    );
    // Missing copy_dest.
    assert_eq!(
        check_fill_buffer(&BufferFill::whole(no_dst_id, 16, 0), lookup),
        Err(GpuError::InvalidArgument(
            "destination buffer is not a copy destination"
        ))
    );
    // Unaligned offset.
    assert_eq!(
        check_fill_buffer(&BufferFill::new(dst_id, 2, 16, 0), lookup),
        Err(GpuError::InvalidArgument(
            "fill offset must be 4-byte aligned"
        ))
    );
    // Zero size and unaligned size.
    assert_eq!(
        check_fill_buffer(&BufferFill::new(dst_id, 0, 0, 0), lookup),
        Err(GpuError::InvalidArgument(
            "fill size must be non-zero and 4-byte aligned"
        ))
    );
    assert_eq!(
        check_fill_buffer(&BufferFill::new(dst_id, 0, 6, 0), lookup),
        Err(GpuError::InvalidArgument(
            "fill size must be non-zero and 4-byte aligned"
        ))
    );
    // offset >= size, OOB, and overflow.
    assert_eq!(
        check_fill_buffer(&BufferFill::new(dst_id, 64, 4, 0), lookup),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(
        check_fill_buffer(&BufferFill::new(dst_id, 48, 32, 0), lookup),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(
        check_fill_buffer(&BufferFill::new(dst_id, u64::MAX - 3, 4, 0), lookup),
        Err(GpuError::OutOfRange)
    );
}

#[test]
fn fences_and_commands_support_arc_pinned_semaphores() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct DropCounter(Arc<AtomicUsize>);
    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let drops = Arc::new(AtomicUsize::new(0));
    let mut commands: Commands<&'static str, Arc<DropCounter>> = Commands::new();
    let mut fences: Fences<Arc<DropCounter>> = Fences::new();

    let fence = fences.create_fence(Arc::new(DropCounter(Arc::clone(&drops))), 0);
    // Simulate an in-flight `wait_fence` / `fence_value` cloning the `Arc`.
    let pinned = fences.fence(fence).unwrap();
    assert_eq!(Arc::strong_count(&pinned), 2);

    // Destroy while `last_use <= completed`: registry + release drop their ref,
    // but the pinned caller keeps the semaphore alive until its call finishes.
    let removed = fences.destroy_fence(fence);
    let released = commands.release_fence(removed, 0);
    assert!(released.is_some());
    drop(released);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert_eq!(Arc::strong_count(&pinned), 1);

    drop(pinned);
    assert_eq!(drops.load(Ordering::SeqCst), 1);

    // Destroy while `last_use > completed`: retired queue + caller both pin it.
    let fence2 = fences.create_fence(Arc::new(DropCounter(Arc::clone(&drops))), 0);
    let submit = SubmitDesc::new(&[]).signalling(fence2, 1);
    fences.submitted_fences(&submit, 5);
    let pinned2 = fences.fence(fence2).unwrap();
    let removed2 = fences.destroy_fence(fence2);
    assert!(commands.release_fence(removed2, 4).is_none());
    // GPU completes while caller is still waiting: retired ref drops, caller keeps it alive.
    let due = commands.due(5);
    assert_eq!(due.len(), 1);
    drop(due);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    drop(pinned2);
    assert_eq!(drops.load(Ordering::SeqCst), 2);
}

#[test]
fn plan_fences_with_hints_skips_live_queries_when_monotonic_bound_suffices() {
    use std::cell::Cell;

    let mut fences: Fences<Arc<u32>> = Fences::new();
    let s1 = Arc::new(1u32);
    let s2 = Arc::new(2u32);
    let f1 = fences.create_fence(Arc::clone(&s1), 0);
    let f2 = fences.create_fence(Arc::clone(&s2), 5);
    fences.submitted_fences(&SubmitDesc::new(&[]).signalling(f1, 10), 1);

    let calls = Cell::new(0usize);
    let live_counter = |_sem: Arc<u32>| -> GpuResult<u64> {
        calls.set(calls.get() + 1);
        Ok(10)
    };

    // Signal within max_step from hint: zero live counter queries.
    let desc = SubmitDesc::new(&[]).signalling(f1, 20);
    let (wait, signal) = fences
        .plan_fences_with_hints(&desc, &live_counter, 50, None, Some((&s1, 0)), Arc::ptr_eq)
        .unwrap();
    assert!(wait.is_none());
    assert_eq!(signal.map(|(_, v)| v), Some(20));
    assert_eq!(calls.get(), 0);

    // Signal past max_step from stale hint (0): falls back to live counter (10)
    // and succeeds because 20 - 10 <= 10.
    let (_, signal) = fences
        .plan_fences_with_hints(&desc, &live_counter, 10, None, Some((&s1, 0)), Arc::ptr_eq)
        .unwrap();
    assert_eq!(signal.map(|(_, v)| v), Some(20));
    assert_eq!(calls.get(), 1);

    // Wait already reached according to hint (>= wait.value): elided with zero queries.
    calls.set(0);
    let wait_desc = SubmitDesc::new(&[]).waiting_on(f1, 10);
    let (wait, _) = fences
        .plan_fences_with_hints(
            &wait_desc,
            &live_counter,
            50,
            Some((&s1, 10)),
            None,
            Arc::ptr_eq,
        )
        .unwrap();
    assert!(wait.is_none());
    assert_eq!(calls.get(), 0);

    // Wait still ahead of hint, within max_step on both sides: kept with zero queries.
    let (wait, _) = fences
        .plan_fences_with_hints(
            &wait_desc,
            &live_counter,
            50,
            Some((&s1, 4)),
            None,
            Arc::ptr_eq,
        )
        .unwrap();
    assert_eq!(wait.map(|(_, v)| v), Some(10));
    assert_eq!(calls.get(), 0);

    // Hint pointing at a different semaphore is ignored and falls back to live counter.
    let (wait, _) = fences
        .plan_fences_with_hints(
            &wait_desc,
            &live_counter,
            50,
            Some((&s2, 0)),
            None,
            Arc::ptr_eq,
        )
        .unwrap();
    assert!(wait.is_none());
    assert_eq!(calls.get(), 1);

    // Invalid wait value still refuses before checking signal.
    let bad = SubmitDesc::new(&[]).waiting_on(f1, 11).signalling(f2, 5);
    assert_eq!(
        fences.plan_fences_with_hints(&bad, &live_counter, 50, None, None, Arc::ptr_eq),
        Err(GpuError::InvalidArgument(
            "submission waits on a value that was never signalled",
        ))
    );
}

#[test]
fn host_imports_are_measured_on_the_heap_of_their_memory_type() {
    let mut memory = vk::PhysicalDeviceMemoryProperties {
        memory_heap_count: 2,
        memory_type_count: 2,
        ..Default::default()
    };
    memory.memory_heaps[0] = vk::MemoryHeap {
        size: 64 << 30,
        flags: vk::MemoryHeapFlags::empty(),
    };
    memory.memory_heaps[1] = vk::MemoryHeap {
        size: 24 << 30,
        flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
    };
    memory.memory_types[0].heap_index = 1;
    memory.memory_types[1].heap_index = 0;
    let mut usage = [0u64; vk::MAX_MEMORY_HEAPS];
    let mut budget = [0u64; vk::MAX_MEMORY_HEAPS];
    usage[0] = 5 << 30;
    budget[0] = 30 << 30;
    budget[1] = 20 << 30;
    assert_eq!(
        heap_import_budget(&memory, 1, Some((&usage, &budget))),
        Some(HostImportBudget {
            usage: Some(5 << 30),
            budget: 30 << 30,
            device_local: false,
        })
    );
    // Without the driver's account: the heap's size and no usage.
    assert_eq!(
        heap_import_budget(&memory, 1, None),
        Some(HostImportBudget {
            usage: None,
            budget: 64 << 30,
            device_local: false,
        })
    );
    // One shared heap is reported as device-local.
    memory.memory_heap_count = 1;
    memory.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
    let shared = heap_import_budget(&memory, 1, None).expect("the one heap");
    assert!(shared.device_local);
    assert_eq!(heap_import_budget(&memory, 0, None), None, "no such heap");
    assert_eq!(heap_import_budget(&memory, 2, None), None, "no such type");
}
