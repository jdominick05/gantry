//! Live GPU buffer address range tracking on `VkHost`.
//!
//! Needs a Vulkan 1.3 device, like the conformance tests: without
//! `GANTRY_VKHOST_CONFORMANCE=1` it prints a `SKIPPED:` line and returns, and
//! `GANTRY_VKHOST_DEVICE=N` picks the device. The context has the validation
//! layer on.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::BTreeSet;

use gantry_host::context::{validation_errors, Context};
use gantry_host::vkhost::VkHost;
use gantry_host_api::descriptor::{DescriptorHeapDesc, DescriptorKind};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
use gantry_host_api::{BufferAddressRange, GpuError, HostGpu, MemoryHeapDesc};

const ENABLE: &str = "GANTRY_VKHOST_CONFORMANCE";
const DEVICE: &str = "GANTRY_VKHOST_DEVICE";
const BUF_BYTES: u64 = 4096;
const HEAP_SLOTS: u32 = 64;
const VIEW_RECORD_BYTES: u64 = 32;

struct AlignedHostAlloc {
    ptr: *mut u8,
    layout: Layout,
}

impl AlignedHostAlloc {
    fn new(size: usize, align: usize) -> Self {
        let layout = Layout::from_size_align(size, align).expect("valid host layout");
        // SAFETY: `size` is non-zero and `align` is a non-zero power of two.
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "failed to allocate aligned host memory");
        Self { ptr, layout }
    }

    fn as_usize(&self) -> usize {
        self.ptr as usize
    }
}

impl Drop for AlignedHostAlloc {
    fn drop(&mut self) {
        // SAFETY: `ptr` was allocated with `self.layout` by `alloc_zeroed`.
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

#[test]
fn buffer_address_ranges_cover_buffers_heaps_and_imports_until_destroyed() {
    if std::env::var(ENABLE).as_deref() != Ok("1") {
        println!("SKIPPED: {ENABLE} is not 1; the buffer address test did not run");
        return;
    }
    let device = std::env::var(DEVICE).map_or(0, |index| {
        index
            .parse()
            .unwrap_or_else(|_| panic!("{DEVICE}={index:?} is not a device index"))
    });
    let before = validation_errors();
    {
        // Declared before `host` so `host` drops and waits idle before any
        // imported host allocation is freed, even if an assertion panics.
        let mut _imported_backing: Option<AlignedHostAlloc> = None;

        let context = Context::new(true, Some(device), None).expect("a headless Vulkan device");
        let host = VkHost::new(context).expect("a host");

        let gen0 = host
            .buffer_address_generation()
            .expect("VkHost tracks live buffer address ranges");
        let snap0 = host.buffer_address_ranges();
        assert_eq!(snap0.generation, gen0);
        assert_eq!(host.buffer_address_generation(), Some(gen0));

        // 1. Regular buffer.
        let buf = host
            .create_buffer(&BufferDesc::new(BUF_BYTES, BufferUsage::STAGING))
            .expect("buffer");
        let buf_addr = host.buffer_address(buf).expect("buffer address");
        let buf_range = BufferAddressRange {
            base: buf_addr,
            size: BUF_BYTES,
        };
        let gen1 = host.buffer_address_generation().unwrap();
        assert!(gen1 > gen0);
        let snap1 = host.buffer_address_ranges();
        assert_eq!(snap1.generation, gen1);
        assert!(
            snap1.ranges.contains(&buf_range),
            "buffer range {buf_range:?} missing from {:?}",
            snap1.ranges
        );

        // 2. Shader-visible descriptor heap (internal upload buffer).
        let before_heap: BTreeSet<BufferAddressRange> = snap1.ranges.iter().copied().collect();
        let heap = host
            .create_descriptor_heap(&DescriptorHeapDesc::new(
                DescriptorKind::ShaderResourceView,
                HEAP_SLOTS,
            ))
            .expect("shader-visible descriptor heap");
        let gen2 = host.buffer_address_generation().unwrap();
        assert!(gen2 > gen1);
        let snap2 = host.buffer_address_ranges();
        assert_eq!(snap2.generation, gen2);
        let expected_heap_bytes = u64::from(HEAP_SLOTS) * VIEW_RECORD_BYTES;
        let new_heap_ranges: Vec<BufferAddressRange> = snap2
            .ranges
            .iter()
            .copied()
            .filter(|r| !before_heap.contains(r) && r.size == expected_heap_bytes)
            .collect();
        assert_eq!(
            new_heap_ranges.len(),
            1,
            "expected one new {expected_heap_bytes}-byte heap range, got {new_heap_ranges:?}"
        );
        let heap_range = new_heap_ranges[0];
        assert_ne!(heap_range.base, 0);

        // 3. Aliased placed buffers sharing one base with different sizes.
        let small_desc =
            BufferDesc::new(BUF_BYTES, BufferUsage::STAGING).in_memory(MemoryClass::Device);
        let large_desc =
            BufferDesc::new(BUF_BYTES * 2, BufferUsage::STAGING).in_memory(MemoryClass::Device);
        let large_req = host
            .buffer_memory_requirements(&large_desc)
            .expect("placed requirements");
        let mem_heap = host
            .create_heap(
                &MemoryHeapDesc::new(large_req.size, MemoryClass::Device)
                    .with_alignment(large_req.alignment),
            )
            .expect("placed heap");
        let placed_small = host
            .create_placed_buffer(mem_heap, 0, &small_desc)
            .expect("small placed buffer");
        let placed_large = host
            .create_placed_buffer(mem_heap, 0, &large_desc)
            .expect("large placed buffer");
        let placed_base = host.buffer_address(placed_small).expect("small address");
        assert_eq!(
            host.buffer_address(placed_large).expect("large address"),
            placed_base
        );
        let small_range = BufferAddressRange {
            base: placed_base,
            size: BUF_BYTES,
        };
        let large_range = BufferAddressRange {
            base: placed_base,
            size: BUF_BYTES * 2,
        };
        let snap_placed = host.buffer_address_ranges();
        assert!(snap_placed.ranges.contains(&small_range));
        assert!(snap_placed.ranges.contains(&large_range));

        // Destroying the larger alias keeps the smaller one listed.
        host.destroy_buffer(placed_large);
        let snap_after_large = host.buffer_address_ranges();
        assert!(snap_after_large.ranges.contains(&small_range));
        assert!(!snap_after_large.ranges.contains(&large_range));
        host.destroy_buffer(placed_small);
        host.destroy_heap(mem_heap);
        assert!(!host.buffer_address_ranges().ranges.contains(&small_range));

        // 4. Imported host memory allocation, where supported.
        let mut imported: Option<(gantry_host_api::BufferId, BufferAddressRange)> = None;
        if let Some(align) = host.host_memory_import_alignment() {
            assert!(align.is_power_of_two(), "alignment {align} is not pow2");
            let import_bytes = if align >= BUF_BYTES {
                align
            } else {
                BUF_BYTES.div_ceil(align) * align
            };
            let backing = AlignedHostAlloc::new(import_bytes as usize, align as usize);
            let import_ptr = backing.as_usize();
            _imported_backing = Some(backing);
            let import_desc =
                BufferDesc::new(import_bytes, BufferUsage::STAGING).in_memory(MemoryClass::Upload);
            // SAFETY: `_imported_backing` outlives `host` and `imported` is
            // destroyed before `host` drops; no other import overlaps it.
            match unsafe { host.import_host_buffer(&import_desc, import_ptr) } {
                Ok(id) => {
                    let addr = host.buffer_address(id).expect("imported buffer address");
                    let range = BufferAddressRange {
                        base: addr,
                        size: import_bytes,
                    };
                    let snap_imp = host.buffer_address_ranges();
                    assert!(
                        snap_imp.ranges.contains(&range),
                        "imported range {range:?} missing from {:?}",
                        snap_imp.ranges
                    );
                    imported = Some((id, range));
                }
                Err(GpuError::Unsupported(why)) => {
                    println!("SKIPPED: import_host_buffer unsupported on this device ({why})");
                }
                Err(err) => panic!("import_host_buffer failed unexpectedly: {err:?}"),
            }
        } else {
            println!("SKIPPED: host memory import is unavailable on this device");
        }

        // Destroy everything, wait idle, and verify all ranges are gone.
        host.destroy_buffer(buf);
        host.destroy_descriptor_heap(heap);
        if let Some((id, _)) = imported {
            host.destroy_buffer(id);
        }
        host.wait_idle().expect("wait idle");

        let gen_end = host.buffer_address_generation().unwrap();
        let snap_end = host.buffer_address_ranges();
        assert_eq!(snap_end.generation, gen_end);
        assert!(
            !snap_end.ranges.contains(&buf_range),
            "destroyed buffer range {buf_range:?} still listed"
        );
        assert!(
            !snap_end.ranges.contains(&heap_range),
            "destroyed descriptor heap range {heap_range:?} still listed"
        );
        if let Some((_, imp_range)) = imported {
            assert!(
                !snap_end.ranges.contains(&imp_range),
                "destroyed imported range {imp_range:?} still listed"
            );
        }
    }
    assert_eq!(
        validation_errors() - before,
        0,
        "Vulkan validation errors during buffer address range test"
    );
}
