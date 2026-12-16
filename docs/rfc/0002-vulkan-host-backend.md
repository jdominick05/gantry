# RFC 0002 — Vulkan host backend

Status: V0–V5 and V6a (global barriers, #189) landed; RFC 0011 formats/A8 (F1–F2b) and multi-dimensional/storage/cube views (#210, #238, #240, #244, #254, #262) landed; V6b–V6f, V7 and V8 remain open.
Goal: run the runtime on Vulkan, Windows first, Linux after.

## 1. Scope

The HLE (the console's system DLLs), the D3D12X translation and the shader
translator stay. Only the host GPU calls change. This is
not the zero-copy path that was measured at ~2-3 ms and is not the
motivation. The motivation is portability, RADV, and control of the
driver.

## 2. Host D3D12 surface

From the runtime's GPU layer (occurrences):

| Interface | Uses | Interface | Uses |
|---|---:|---|---:|
| `ID3D12Resource` | 387 | `ID3D12CommandAllocator` | 42 |
| `ID3D12Device` | 97 | `ID3D12Fence` | 37 |
| `ID3D12GraphicsCommandList` | 81 | `ID3D12Heap` | 30 |
| `ID3D12DescriptorHeap` | 49 | `ID3D12QueryHeap` | 20 |
| `ID3D12CommandQueue` | 49 | `ID3D12CommandSignature` | 14 |
| `ID3D12PipelineState` | 49 | `ID3D12Device13` | 9 |
| `ID3D12RootSignature` | 49 | `ID3D12GraphicsCommandList4` | 9 |
| `ID3D12GraphicsCommandList6` | 5 | `ID3D12PipelineLibrary1` | 5 |

| Method | Uses | Method | Uses |
|---|---:|---|---:|
| `ResourceBarrier` | 120 | `CreateDescriptorHeap` | 26 |
| `SetComputeRootUnorderedAccessView` | 47 | `CreateCommandList` | 21 |
| `CreateCommittedResource` | 45 | `CreateRootSignature` | 21 |
| `SetPipelineState` | 41 | `CreateFence` | 20 |
| `CreateShaderResourceView` | 37 | `SetComputeRootDescriptorTable` | 16 |
| `SetComputeRootSignature` | 34 | `CreateComputePipelineState` | 14 |
| `Dispatch` | 31 | `SetDescriptorHeaps` | 14 |
| `ExecuteCommandLists` | 30 | `CreatePlacedResource` | 9 |
| `CreateDescriptorHeap` | 26 | `CreateCommandSignature` | 7 |
| `CreateGraphicsPipelineState` | 6 | `CreateSampler` | 7 |

Advanced paths: `CopyBufferRegion` 58, `CopyTextureRegion` 47,
`ExecuteIndirect` 23, `DispatchMesh` 17, `WriteBufferImmediate` 12,
`ClearRenderTargetView` 11, `OMSetRenderTargets` 11,
`ClearDepthStencilView` 8, `ResolveSubresource` 8, `IASetVertexBuffers` 6,
`CreateReservedResource` 6, `UpdateTileMappings` 6,
`DrawIndexedInstanced` 4, `SetMarker` 4, `Begin/EndRenderPass` 1 each,
`CopyTileMappings` 1, `ExecuteBundle` 1.

## 3. Vulkan features available

Windows AMD proprietary driver 26.11.2 (LLPC), Vulkan 1.4.359, RX 7900 XTX:

```
VK_KHR_dynamic_rendering (+ local_read)   VK_KHR_synchronization2
VK_EXT_descriptor_indexing (rev 2)        VK_EXT_descriptor_buffer
VK_KHR_buffer_device_address              VK_KHR_timeline_semaphore
VK_EXT_mesh_shader                        VK_KHR_draw_indirect_count
VK_KHR_swapchain (rev 70)                 VK_KHR_present_wait2
VK_KHR_maintenance1..11                   VK_EXT_extended_dynamic_state 1..3
VK_KHR_acceleration_structure / ray_*     VK_KHR_fragment_shading_rate
VK_EXT_memory_budget / memory_priority    VK_EXT_pageable_device_local_memory
VK_EXT_external_memory_host               VK_EXT_robustness2
VK_KHR_shader_float_controls (+2)         VK_EXT_swapchain_maintenance1
```

All required features are present. The hard part is the descriptor and
barrier mapping, not missing extensions. Sparse binding/residency is core
Vulkan; the tiled-resource path maps there.

## 4. Architecture

- The runtime's GPU layer keeps the D3D12X object model and the command translation.
- A `HostGpu` trait separates the host API: device, resources, descriptors,
  pipelines, lists, queues, fences, swapchain.
- `D3d12Host` wraps the current code; `VkHost` is new.
- Selection: a build feature and a runtime switch (name TBD in the external
  host runtime; the xtask switch test requires every documented environment
  switch to be read
  by code, so it is not named here yet).
- `tools/vulkan-backend` proves the platform layer before the integration.

## 5. Mapping

| D3D12 | Vulkan |
|---|---|
| Device, queue, fence | `VkDevice`, `VkQueue`, timeline semaphore |
| Committed/placed resource | `VkDeviceMemory` + `VkBuffer`/`VkImage` |
| Reserved resource + tile mappings | sparse binding/residency (`vkQueueBindSparse`) |
| Descriptor heap, root signature, root constants | push-constant addresses ([RFC 0008](0008-root-signature-addressing.md)); `VK_EXT_descriptor_buffer` only for RFC 0005's texture set |
| PSO (graphics/compute/mesh) | `VkPipeline` + dynamic rendering + `VK_EXT_mesh_shader` |
| Command list/allocator | `VkCommandBuffer`/pool |
| `ResourceBarrier` | `vkCmdPipelineBarrier2` |
| Draw, dispatch, `DispatchMesh` | `vkCmdDraw*`, `vkCmdDispatch*`, `vkCmdDrawMeshTasksEXT` |
| `ExecuteIndirect` | `vkCmdDrawIndirectCount`/`vkCmdDispatchIndirect`; command signatures need a per-signature layout |
| `CopyBufferRegion`/`CopyTextureRegion` | `vkCmdCopyBuffer`/`vkCmdCopyImage*` |
| `ResolveSubresource` | `vkCmdResolveImage` |
| Clear + `OMSetRenderTargets` | dynamic rendering with clear/loadOp |
| Query heap | `VkQueryPool` |
| `WriteBufferImmediate` | timeline semaphore or a small copy |
| Swapchain/present | `VkSwapchainKHR` + `VK_KHR_present_wait2` |
| Pipeline library | `VkPipelineCache` |
| `SetMarker` | debug utils |
| FidelityFX DLLs | FSR Vulkan SDK or the runtime's shaders (later) |

### 5.1 Shader path and conformance

The Vulkan host must emit SPIR-V directly from the console's gfx10 code,
not DXIL. The shader differential harness (`tools/shader-diff` on
`feat/shader-differential` @ `ab2dc73`) measured the hardware/compiler
ceiling as bit-exact for the core math (`fadd`, `fmul`, `ffma`, `fdiv`,
`fsqrt`, `frsqrt`, `fsin`, `fcos`, `fexp`, `flog`, integer ops; `fpow`
99.79% with 140 NaN-edge cases). The risk is the emitter, not RDNA2 ->
RDNA3.

Host contract:

- `translate_gfx10(container, options) -> Vec<u32>` (SPIR-V), with wave
  size, denormal mode, contraction and entry point.
- descriptor layout/reflection: bindings, sets, types, static samplers.
- a way to run a module with a synthetic descriptor set; the harness owns
  the Vulkan dispatch.

The harness's `--spirv <file>` is the hook. It grows into the conformance
suite: float-mode matrix, wave/subgroup, LDS/atomics, descriptors/bindless,
textures, raster, RT, suite coverage, fuzzing and a CI hash baseline.

### 5.2 Why a native host, and the baseline

vkd3d-proton already maps D3D12 -> Vulkan and is the baseline. The native
host is for: removing the DXIL -> SPIR-V hop (shader accuracy), RADV
control, and the explicit memory/layout control Vulkan exposes. Every
milestone should be compared against "D3D12 host + vkd3d" for correctness
and cost.

### 5.3 Invariants

Each AGENTS invariant needs a Vulkan equivalent or an explicit "D3D12
only": the faces fix (compute wait), the RDNA4 crash shield, FSR 4.1.2 ML,
HUD-less FG, the tearing swapchain (IMMEDIATE), and the OOM guards.

### 5.4 Review follow-ups

- ExecuteIndirect: `VK_EXT_device_generated_commands` first,
  `DrawIndirectCount` as fallback.
- Barriers: per-subresource layout tracking, or
  `VK_KHR_unified_image_layouts`.
- `WriteBufferImmediate`: `VK_AMD_buffer_marker` or `vkCmdUpdateBuffer`.
- Sparse: feature checks and a sparse-binding queue.
- Present: mode mapping, present_wait2, exclusive fullscreen, HDR.
- Pipeline cache: `VkPipelineCache` for `warm`, keyed by driver UUID.
- Validation-clean is a milestone gate; `present` should respect
  `heavy.lock` once it shares the workspace's run gate (V2).

### 5.5 External reference (studied, not vendored)

A GPL-3.0 D3D12.X runner for the same console family was read as reference
(local checkout, no code copied). Five observations either confirm or change
this plan:

- **Console descriptors are memory.** A view descriptor is 32 B (T#/V#), a
  sampler 16 B (S#), and a descriptor table is a 32-bit GPU address that
  shaders dereference. Descriptor sets would force a shader-ABI rewrite;
  descriptor buffers (`VK_EXT_descriptor_buffer`) keep the address model.
  Decision: V3 builds the descriptor path on descriptor buffers and
  `pipeline.rs`'s sets stay for host-internal test shaders only.
  (Superseded for `HostGpu` heaps by
  [RFC 0008](0008-root-signature-addressing.md) section 4: those heaps hold
  console records in plain device-addressable memory, and descriptor buffers
  hold only RFC 0005's image and sampler arrays.)
- **Title-owned GPU memory is sparse.** Titles reserve gigabytes and commit
  64 KiB pages themselves; the CPU and the GPU share addresses, so a
  dirty-page upload (64 B granularity) must precede each
  `ExecuteCommandLists`. That is the same coherency problem that sank
  zero-copy imports. V6 should plan a sparse/committed window plus
  an upload ring instead of host pointers.
- **Present is a resource copy, not a swapchain call.** Titles hand `PresentX`
  a plane that describes the composition resource, and the reference copies it
  on the title's queue after the implicit COMMON/PRESENT promotion. The host
  swapchain consumes that resource, which is exactly what V1 proves.
- **Wave64 vs wave32.** The reference runs wave64 programs as two wave32
  halves, because D3D12/HLSL cannot pin `WaveGetLaneCount()` to 64. Measured
  on this box (`bin/probe`): all three GPUs report a default subgroup size of
  64, `subgroupSizeControl` min 32 / max 64, and `requiredSubgroupSizeStages`
  covering fragment, compute, task and mesh on both 7900s (compute only on the
  integrated GPU). So the emitter should request `requiredSubgroupSize = 64`
  where the stage supports it and keep the two-halves split only as the
  fallback. Note the default is driver policy, not a guarantee: RADV can
  default compute to wave32, so relying on the default would be a latent bug.
- **RT-off lighting.** With rays unavailable, the target title's screen-probe
  resolve leaves indoor diffuse light near zero and reads stale probe memory;
  the reference patches that with a bounded ambient estimate after the
  resolve. Out of scope for the host, but it explains the "RT structures never
  built" symptom in section 5.2.

## 6. Milestones

- **V0 — inventory + feature probe.** This RFC. Done.
- **V1 — platform layer.** Win32 window, `VkSurface`, swapchain, clear and
  present (originally prototyped in `tools/vulkan-backend`; now `crates/gantry-host/`). Proves Windows Vulkan presentation.
- **V2 - resources and descriptors.** Allocator, buffers/images,
  descriptors, pipelines (compute first). Landed as V2a context, V2b
  resources/sync, V2c descriptor sets + compute; descriptor buffers follow in
  V3 (section 5.5).
- **V3 — command translation.** Landed as V3a descriptor buffers, V3b
  barriers, V3c graphics pipeline, and V3d the command list: `command.rs`
  records barriers, buffer/image copies, resolves, clears, dynamic-rendering
  passes, indexed draws and dispatches over a frame slot and submits through
  its timeline. `bin/commands` proves it with one command buffer holding a
  compute dispatch, a buffer copy, a barrier and an indexed quad, reading both
  back. Mesh shaders, indirect, sparse/tiled and present-on-frames remain.
- **V4 — trait boundary.** The `HostGpu` trait (`crates/gantry-host-api`) separating the runtime's GPU layer (`D3d12Host` outside this repo) from `VkHost` and `MockHost`.
- **V5 — `VkHost` menus.** Boot, menus, present. Slice 1 (#153) landed:
  `vkhost.rs` implements `HostGpu` over `Context` and `Allocator` with the
  real adapter/device/feature reports and the buffer lifecycle (create,
  destroy, description, address, map, unmap) plus `wait_idle`;
  `resources --vkhost` proves it. Slice 2 (#155) landed command lists (one
  pool and primary buffer each), buffer barriers through `Barriers`, buffer
  copies through the `CommandList` recorder, timeline-semaphore fences and
  one-`vkQueueSubmit2` submission over the host's own timeline, with
  `Features::timeline_fences` set; `resources --vkhost` copies upload ->
  device -> readback, waits on the fence and compares exactly, and replays the
  `buffer_copy` trace. Slice 3 (#157) landed textures and views (optimal
  images from the shared allocator, moved into their initial state by a host
  submission nothing waits for), texture barriers through `Barriers` over
  mip/layer windows with the old layout taken from `before`, and
  `vkCmdCopyImage`/buffer-image copies in the transfer layouts;
  `resources --vkhost` reads back buffer -> texture -> buffer and texture ->
  texture copies exactly. The two clears waited for the render-pass slice.
  Slice 4 (#159) landed RFC 0008 root signatures (the push-constant field
  list, the shared refusals and the block budget; static samplers as RFC 0005
  sampler slots in a host-owned texture set plus an S# table), SPIR-V
  compute and dynamic-rendering graphics pipelines whose modules are checked
  against the signature, pipeline binds and the three root bindings over a
  per-list shadow of the block; `resources --vkhost` creates, binds and pushes
  both kinds on the device with `--validation`. `set_descriptor_table` checks
  the table against the signature and then needs the heap slice. Slice 5
  (#161) landed render passes as dynamic-rendering instances over the
  attachment views in their `RenderTarget`/`DepthStencilWrite` layouts, both
  clears as one-attachment instances with a clear load, dynamic viewports and
  scissors with counts, vertex and index bindings recorded by the draw that
  reads them, draws, indexed draws and dispatches, with
  `Features::dynamic_rendering` set; a draw or dispatch whose signature has a
  descriptor table or whose pipeline declares RFC 0005's set answered
  `"descriptor heaps"` (slice 7 binds the set). `resources --vkhost` reads
  back a clear, a triangle, scissored and indexed draws (RGBA8 and D32) and
  a dispatch through root
  constants, a root SRV and a root UAV exactly. Slice 6 (#165) landed the
  single-plane Win32 swapchain: a `VkSurfaceKHR` per `SurfaceTarget::Win32`,
  planned from the surface's capabilities, formats and present modes
  (unavailable formats and modes, an image count above the surface's
  maximum and a destroyed window are refused by name). Its images are
  texture ids the swapchain owns, so views, barriers, clears, passes and
  copies take them, and `Present`/`Common` name `PRESENT_SRC_KHR` on them.
  Acquire and present each make one host submission that orders them
  against the caller's work, one image is acquired at a time, and a resize
  waits for the device, recreates the chain over the old one, bumps the
  generation and invalidates the old ids. `Features::single_plane_swapchain`
  is set on a context opened with a window. `present --vkhost` acquires,
  clears, reads back exactly and presents frames at 320x200, resizes the
  window and swapchain, and checks a minimise, all with `--validation`.
  Slice 7 (#168) landed RFC 0005's fixed set on draws and dispatches: a
  pipeline that declares set 0 is no longer refused, and its draw or
  dispatch binds the host's one descriptor-buffer copy of the set (offset 0
  of the heap, as set 0; the set's bindings are visible to the vertex,
  fragment and compute stages). Host-specific `VkHost` methods, not
  `HostGpu` ones, fill it: `image_slot(view)` writes a view into an image
  slot the view owns until it or its texture is destroyed, and
  `acquire_sampler_slot`/`release_sampler_slot` hold and give back a sampler
  slot shared with every equal description, static samplers included. A
  slot let go is reused only once every submission made before then has
  completed. `texsample --vkhost` samples the RFC 0005 texture through the
  set from a dispatch and from a fragment-stage draw and reads both back
  exactly. G1 (#177) landed descriptor heaps as RFC 0008 section 4 describes
  them, plain upload buffers of 32-byte console records (16-byte S#s), not
  `VK_EXT_descriptor_buffer`: writes and copies after `MockHost`'s rows, a T#
  on the view's image slot and an S# on a shared sampler slot, and
  `set_descriptor_table` writing each range's heap address into the block,
  with `Features::descriptor_buffers` set. A draw or dispatch whose table no
  binding wrote is refused by name. `resources --vkhost` dispatches through
  a table's range addresses and reads back the results and the records
  exactly.
- **V6 — world.** V6a (`global_barriers`, #189) landed on `VkHost`. Memory commands (V6b), value waits (V6c), queries/timestamps (V6d), indirect draws (V6e), and sparse/tiled (V6f) remain `Unsupported` defaults.
- **V7 — FidelityFX/FSR/FG and present pacing.**
- **V8 — Linux/RADV.** The Win32 host layer is a separate port.

## 7. Risks

- **Feature enablement:** passing the structs filled by
  `vkGetPhysicalDeviceFeatures2` straight to `vkCreateDevice` enables every
  supported feature and stalls AMD's driver. Query into one set of structs and
  enable from a fresh one, flag by flag. Found during the V2 review.
- **Descriptor model:** root signatures/tables/root constants vs Vulkan
  sets/push constants/descriptor buffer. The largest piece.
- **Barriers:** 120 calls; synchronization2 correctness.
- **ExecuteIndirect:** D3D12 command signatures with arbitrary layouts do
  not map 1:1 to Vulkan indirect structures.
- **Tiled resources:** 6 reserved resources and 6 tile mappings; sparse.
- **Mesh shaders:** 17 `DispatchMesh`; `VK_EXT_mesh_shader` is present.
- **Performance:** a Windows Vulkan backend may be slower than D3D12; the
  goal is portability/control, not a Windows speedup.
- **FidelityFX:** the shipped DLLs are D3D12.
- **Linux:** the Win32 host layer (sections, SEH, TLS, fibers, COM, MF,
  XAudio2, GameInput) is a separate port.

## 8. Non-goals

- Zero-copy.
- The two unimplemented pipeline methods and the 270 dropped draws
  (separate correctness work).
