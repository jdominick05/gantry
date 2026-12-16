# RFC 0021 — Placed Resources & Aliased GPU Heaps

- **Status:** Accepted (Implemented in `gantry-host-api` & `gantry-host`)
- **Issue:** [#8](https://github.com/jdominick05/gantry/issues/8)

## Summary

Adds explicit GPU memory heap allocation (`HeapId`, `MemoryHeapDesc`, `MemoryRequirements`) and placed/aliased buffer and texture creation (`create_placed_buffer`, `create_placed_texture`) to `HostGpu` as an RFC 0009 backwards-compatible extension gated by `Features::placed_resources`.

## Neutral API (`gantry-host-api`)

- **`handle.rs` / `lib.rs`:** `HeapId` (`Id<HeapTag>`).
- **`resource.rs`:**
  - `MemoryHeapDesc { pub size: u64, pub memory: MemoryClass, pub alignment: u64 }` (`new(size, memory)` defaults `alignment` to `64 * 1024`; `with_alignment` overrides it).
  - `MemoryRequirements { pub size: u64, pub alignment: u64 }`.
- **`device.rs`:** `Features::placed_resources: bool` (defaults to `false`).
- **`host.rs`:** RFC 0009 default methods returning `Err(GpuError::Unsupported("placed resources"))` (and no-op `destroy_heap`):
  - `buffer_memory_requirements(&self, desc: &BufferDesc) -> GpuResult<MemoryRequirements>`
  - `texture_memory_requirements(&self, desc: &TextureDesc) -> GpuResult<MemoryRequirements>`
  - `create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId>`
  - `destroy_heap(&self, heap: HeapId)`
  - `create_placed_buffer(&self, heap: HeapId, offset: u64, desc: &BufferDesc) -> GpuResult<BufferId>`
  - `create_placed_texture(&self, heap: HeapId, offset: u64, desc: &TextureDesc) -> GpuResult<TextureId>`

## `VkHost` Implementation (`gantry-host`)

1. **Alignment & Granularity:** `buffer_memory_requirements` and `texture_memory_requirements` query Vulkan memory requirements and raise `alignment` to `max(req.alignment, limits.buffer_image_granularity.max(1))`, so buffers and optimal-tiling images placed in the same `MemoryClass::Device` heap never violate `bufferImageGranularity`.
2. **Heap Memory Type Selection:**
   - `MemoryClass::Device` prefers a `DEVICE_LOCAL` memory type compatible with both buffers and optimal-tiling images (`VK_IMAGE_CREATE_ALIAS_BIT`), enabling aliasing buffers and textures in one heap.
   - `MemoryClass::Upload` and `MemoryClass::Readback` select `HOST_VISIBLE` (preferring `HOST_COHERENT`, and `HOST_CACHED` for `Readback`) and map the entire `VkDeviceMemory` once on `create_heap`. Placed buffers compute `host_base + offset` without calling `vkMapMemory` again, and flush/invalidate non-coherent ranges if needed.
   - When `bufferDeviceAddress` is enabled, heaps allocate with `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT` so placed buffers support `buffer_address()`.
3. **Reference-Counted Heap Lifetime:** `HeapBacking` is wrapped in `Arc<HeapBacking>`. `destroy_heap` removes the `HeapId` slot immediately (making subsequent placements fail with `GpuError::InvalidHandle`), while every placed `VkBuffer` and `VkTexture` holds an `Arc<HeapBacking>` clone so `VkDeviceMemory` is freed only after all bound resources are destroyed.

## Verification

- `gantry-host-api` conformance (`placed_resources_follow_their_flag`), growth (`the_required_methods_are_frozen`), and trace tests.
- `gantry-host` unit tests (`vkhost::placed::tests`) and GPU conformance test (`placed_resources_and_aliased_heaps_on_vkhost`).
- `cargo run --release --bin placed_resources -- --device 0 --validation` (compute buffer + aliased 64x64 RGBA8 texture at offset `0` of the same `Device` heap, 0 Vulkan validation errors).
