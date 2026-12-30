//! A transition of one buffer also orders the accesses made to its memory
//! through another: two placed buffers share a heap range, one is written, the
//! write is transitioned, the other is read.
//!
//! Needs a Vulkan 1.3 device, like the conformance tests: without
//! `GANTRY_VKHOST_CONFORMANCE=1` it prints a `SKIPPED:` line and returns, and
//! `GANTRY_VKHOST_DEVICE=N` picks the device. The context has the validation
//! layer with synchronization validation on.

use gantry_host::context::{validation_errors, Context};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferFill, BufferRange, CommandListKind, SubmitDesc,
};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use gantry_host_api::{HostGpu, MemoryHeapDesc};

const ENABLE: &str = "GANTRY_VKHOST_CONFORMANCE";
const DEVICE: &str = "GANTRY_VKHOST_DEVICE";
const BYTES: u64 = 64 * 1024;
const PATTERN: u32 = 0x5A5A_1234;

#[test]
fn a_transition_orders_an_aliasing_buffer_too() {
    if std::env::var(ENABLE).as_deref() != Ok("1") {
        println!("SKIPPED: {ENABLE} is not 1; the aliased buffer test did not run");
        return;
    }
    let device = std::env::var(DEVICE).map_or(0, |index| {
        index
            .parse()
            .unwrap_or_else(|_| panic!("{DEVICE}={index:?} is not a device index"))
    });
    let before = validation_errors();
    {
        let context = Context::new(true, Some(device), None).expect("a headless Vulkan device");
        let host = VkHost::new(context).expect("a host");
        let usage = BufferUsage::STAGING;
        let placed = BufferDesc::new(BYTES, usage).in_memory(MemoryClass::Device);
        let needs = host
            .buffer_memory_requirements(&placed)
            .expect("requirements");
        let heap = host
            .create_heap(
                &MemoryHeapDesc::new(needs.size, MemoryClass::Device)
                    .with_alignment(needs.alignment),
            )
            .expect("a heap");
        let written = host
            .create_placed_buffer(heap, 0, &placed)
            .expect("the first buffer");
        let read = host
            .create_placed_buffer(heap, 0, &placed)
            .expect("the second buffer over the same memory");
        let readback = host
            .create_buffer(&BufferDesc::new(BYTES, usage).in_memory(MemoryClass::Readback))
            .expect("a readback buffer");

        let list = host
            .create_command_list(CommandListKind::Graphics)
            .expect("a list");
        host.begin_command_list(list).expect("begin");
        host.barriers(
            list,
            &[Barrier::buffer(
                written,
                ResourceState::Common,
                ResourceState::CopyDest,
            )],
        )
        .expect("barrier");
        host.fill_buffer(list, &BufferFill::new(written, 0, BYTES, PATTERN))
            .expect("fill through the first");
        // Only the written buffer is named.
        host.barriers(
            list,
            &[Barrier::buffer(
                written,
                ResourceState::CopyDest,
                ResourceState::CopySource,
            )],
        )
        .expect("barrier");
        host.copy_buffer(
            list,
            &BufferCopy::new(BufferRange::new(read, 0, BYTES), readback, 0),
        )
        .expect("copy from the second");
        host.end_command_list(list).expect("end");
        let fence = host.create_fence(0).expect("a fence");
        host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))
            .expect("submit");
        host.wait_fence(fence, 1, Some(10_000_000_000))
            .expect("the work");

        let mut bytes = vec![0u8; BYTES as usize];
        let mut window = host.map_buffer(readback, 0, BYTES).expect("map");
        window.read(0, &mut bytes).expect("read");
        host.unmap_buffer(window);
        assert!(bytes
            .chunks_exact(4)
            .all(|word| word == PATTERN.to_le_bytes()));
    }
    assert_eq!(
        validation_errors() - before,
        0,
        "Vulkan validation errors, synchronization validation included"
    );
}
