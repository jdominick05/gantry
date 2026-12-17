# macOS / Apple Silicon Hardware Report — Apple M3 Ultra (Mac Studio)

- **Status:** Baseline discovery snapshot for issue #13 (companion to the living [macOS compatibility matrix](macos-compatibility-matrix.md)).
- **Baseline:** hardware/toolchain baseline against `main` at `067f3d9` ("fix: support canonical 48-bit high-half buffer addresses (#11)"); documentation added on `docs/macos-hardware-matrix` in `7cb97cd`.
- **Scope:** Model-level hardware, OS, toolchain, Vulkan/MoltenVK capabilities, and baseline build/runtime evidence for Apple Silicon. No application code is changed by this report.

> **Privacy note:** This report is sanitized to model-level facts. Device serials, hardware UUIDs, provisioning UDIDs, `registryID`, `deviceUUID`/`driverUUID`/`pipelineCacheUUID`, LUIDs, user/machine paths, credentials, and session IDs are intentionally omitted. Raw dumps stay outside the repository; reproduce only the fields listed below with the commands in [Reproducing the observations](#9-reproducing-the-observations).

---

## 1. Host and GPU summary

| Item | Observed value |
|---|---|
| Machine / SoC | Mac Studio, Apple M3 Ultra (arm64), 1 Metal device (`default_device` = Apple M3 Ultra) |
| GPU | Integrated 60-core Apple GPU, unified memory; `hasUnifiedMemory=true`, `headless=false`, `lowPower=false`, `removable=false` |
| Memory | 256 GiB unified memory (`hw.memsize = 274877906944` bytes) |
| CPU | 28 cores: 20 performance + 8 efficiency (`hw.ncpu = 28`, `hw.perflevel0.physicalcpu = 20`, `hw.perflevel1.physicalcpu = 8`) |
| Native host page size | 16384 bytes (`hw.pagesize`) |
| OS | macOS 27.2.1 (build 26B131), Darwin 27.2.0 arm64 (`RELEASE_ARM64_T6031`) |
| Metal | Metal 4; `supportsFamily` probe reports true for Apple1–Apple9, Mac2, Common1–Common3, and Metal3 |
| Metal working-set limits | `recommendedMaxWorkingSetSize = 239143780352` bytes (222.72 GiB); `maxBufferLength = 179357827072` bytes (167.04 GiB) |
| Metal threadgroup limits | `maxThreadsPerThreadgroup = 1024 x 1024 x 1024` |
| Rosetta 2 | Installed; `arch -x86_64` works. An x86_64 process reports `sysctl.proc_translated = 1` and `hw.pagesize = 4096` |

## 2. OS, compiler and toolchain versions

| Tool | Version / note |
|---|---|
| Rust | `rustc 1.100.1 (20ddd0171 2026-11-25)`, `cargo 1.100.1`, `rustup 1.29.4` |
| Rust std targets | `aarch64-apple-darwin` (native) and `x86_64-apple-darwin` (Rosetta / cross-check) installed |
| Apple compiler / SDK | Apple clang 21, Xcode Command Line Tools SDK 27.2 |
| Homebrew | 7.0.21 |
| MoltenVK | 1.4.2 (Homebrew `molten-vk` 1.4.2) |
| Vulkan loader | 1.4.363 (`vulkan-loader`) |
| Vulkan headers / utility libraries / tools | 1.4.363 (`vulkan-headers`, `vulkan-utility-libraries`, `vulkan-tools`) |
| Vulkan validation layers | 1.4.363 (`VK_LAYER_KHRONOS_validation` 1.4.363) |
| SPIR-V tools / headers | SPIRV-Tools v2026.4 (`spirv-tools` 1.4.363, 2026-09-10), `spirv-headers` 1.4.363 |
| glslang | 16.7.0 |
| Other installed Homebrew Vulkan packages | `vulkan-extensionlayer`, `vulkan-profiles`, `vulkan-volk`, `spirv-cross`, `spirv-llvm-translator` |

## 3. Vulkan / MoltenVK device summary

`vulkaninfo` reports one instance and one physical device (`GPU0`). Identifier fields (device/driver UUIDs, pipeline-cache UUID, LUID) are omitted here.

| Field | Value |
|---|---|
| Loader instance version | 1.4.363 |
| API version | 1.4.357 (`4211045`) |
| Driver | MoltenVK (`DRIVER_ID_MOLTENVK`), driver version `0.2.2210` (`10402`), driver info `1.4.2` |
| Conformance version | 1.4.4.0 |
| Device | Apple M3 Ultra, `deviceType = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU` |
| Vendor / device ID | `vendorID = 0x106b` (Apple), `deviceID = 0x1b020209` |
| Layered API | Metal (`PHYSICAL_DEVICE_LAYERED_API_METAL_KHR`) |
| Portability driver | Yes — advertises `VK_KHR_portability_subset` revision 1 |
| Memory heaps / types | 1 unified heap (`MEMORY_HEAP_DEVICE_LOCAL_BIT`), size 256 GiB, budget 222.72 GiB (matches Metal `recommendedMaxWorkingSetSize`); 3 memory types: device-local; device-local + host-visible + host-coherent + host-cached; device-local + lazily-allocated |

### Instance extensions observed (19 total)

Key entries: `VK_KHR_portability_enumeration` (rev 1), `VK_KHR_surface` (rev 25), `VK_EXT_metal_surface` (rev 1), `VK_MVK_macos_surface` (rev 3), `VK_KHR_get_physical_device_properties2` (rev 2), `VK_KHR_external_memory_capabilities`, `VK_KHR_external_semaphore_capabilities`, `VK_EXT_debug_utils`, `VK_EXT_layer_settings`, `VK_EXT_headless_surface`, `VK_EXT_surface_maintenance1`, `VK_KHR_surface_maintenance1`, `VK_EXT_swapchain_colorspace`, `VK_KHR_device_group_creation`, `VK_KHR_external_fence_capabilities`, `VK_KHR_get_surface_capabilities2`, `VK_KHR_surface_protected_capabilities`, `VK_EXT_debug_report`, `VK_LUNARG_direct_driver_loading`.

### Device extensions observed (130 total)

Present and relevant to Gantry:

- Core/presentation: `VK_KHR_swapchain` (rev 70), `VK_KHR_swapchain_maintenance1`, `VK_KHR_swapchain_mutable_format`, `VK_KHR_surface_maintenance1`, `VK_KHR_present_id`, `VK_KHR_present_id2`, `VK_KHR_present_wait`, `VK_KHR_present_wait2`.
- Portability: `VK_KHR_portability_subset` (rev 1).
- Rendering and synchronization: `VK_KHR_dynamic_rendering` (rev 1), `VK_KHR_dynamic_rendering_local_read` (rev 1), `VK_KHR_synchronization2` (rev 1), `VK_KHR_timeline_semaphore` (rev 2).
- Memory and descriptors: `VK_KHR_buffer_device_address` (rev 1), `VK_EXT_descriptor_indexing` (rev 2), `VK_EXT_external_memory_host` (rev 1), `VK_EXT_external_memory_metal` (rev 1), `VK_EXT_metal_objects` (rev 2), `VK_KHR_maintenance5` (rev 1).
- Shading: `VK_EXT_shader_demote_to_helper_invocation` (rev 1), `VK_EXT_subgroup_size_control` (rev 2), `VK_KHR_fragment_shader_barycentric` (rev 1), `VK_KHR_shader_float16_int8` (rev 1), `VK_KHR_shader_subgroup_extended_types` (rev 1), `VK_KHR_16bit_storage`, `VK_KHR_8bit_storage`.
- Formats/samplers: `VK_EXT_4444_formats`, `VK_EXT_texel_buffer_alignment`, `VK_EXT_texture_compression_astc_hdr`, `VK_EXT_robustness2`, `VK_EXT_inline_uniform_block`.

### Explicitly absent or unsupported on MoltenVK 1.4.2

| Missing extension or feature | State |
|---|---|
| `VK_EXT_descriptor_buffer` | Extension absent |
| `VK_EXT_mesh_shader` (`meshShader`, `taskShader`) | Extension absent |
| `VK_EXT_custom_border_color` (`customBorderColors`) | Extension absent |
| `VK_EXT_border_color_swizzle` | Extension absent |
| `VK_EXT_conservative_rasterization` | Extension absent |
| `VK_EXT_device_fault` | Extension absent |
| `VK_EXT_shader_image_atomic_int64` | Extension absent |
| `samplerFilterMinmax` / `filterMinmaxImageComponentMapping` | `false` / `false` |
| `depthBounds` | `false` |
| `samplerMipLodBias` | `false` (reported by `VK_KHR_portability_subset`) |
| `tessellationIsolines` / `tessellationPointMode` | `false` / `false` (portability subset) |
| `geometryShader` / `shaderCullDistance` / `shaderFloat64` | `false` |
| `wideLines` / `logicalOp` / `pipelineStatisticsQuery` | `false` |
| `sparseBinding` and sparse-residency features | `false` |
| `multiviewGeometryShader` / `multiviewTessellationShader` | `false` |
| `bufferDeviceAddressCaptureReplay` / `bufferDeviceAddressMultiDevice` | `false` / `false` |

### Key features observed

| Feature | Observed | Feature | Observed |
|---|---|---|---|
| `dynamicRendering` | `true` | `synchronization2` | `true` |
| `timelineSemaphore` | `true` | `bufferDeviceAddress` | `true` |
| `descriptorIndexing` | `true` | `runtimeDescriptorArray` | `true` |
| `descriptorBindingPartiallyBound` | `true` | `shaderSampledImageArrayNonUniformIndexingNative` | `true` |
| `shaderStorageImageArrayNonUniformIndexingNative` | `true` | `shaderUniformBufferArrayNonUniformIndexingNative` | `false` |
| `shaderStorageBufferArrayNonUniformIndexingNative` | `false` | `shaderStorageImageArrayNonUniformIndexing` | `true` |
| `shaderInt64` | `true` | `shaderInt16` | `true` |
| `shaderFloat16` | `true` | `storageBuffer8BitAccess` | `true` |
| `storageBuffer16BitAccess` | `true` | `storageInputOutput16` | `true` |
| `shaderSubgroupExtendedTypes` | `true` | `subgroupSizeControl` | `true` |
| `computeFullSubgroups` | `true` | `maintenance5` | `true` |
| `multiview` | `true` | `separateDepthStencilLayouts` | `true` |
| `textureCompressionBC` | `true` | `textureCompressionASTC_LDR` | `true` |
| `textureCompressionASTC_HDR` | `true` | `textureCompressionETC2` | `true` |
| `samplerAnisotropy` | `true` | `samplerMirrorClampToEdge` | `true` |
| `shaderDemoteToHelperInvocation` | `true` | `fragmentShaderBarycentric` | `true` |
| `shaderImageGatherExtended` | `true` | `shaderResourceMinLod` | `true` |
| `shaderStorageImageExtendedFormats` | `true` | `shaderStorageImageWriteWithoutFormat` | `true` |
| `shaderClipDistance` | `true` | `shaderOutputLayer` / `shaderOutputViewportIndex` | `true` / `true` |
| `independentBlend` | `true` | `dualSrcBlend` | `true` |
| `multiDrawIndirect` | `true` | `drawIndirectFirstInstance` | `true` |
| `multiViewport` | `true` | `largePoints` | `true` |
| `depthBiasClamp` | `true` | `fillModeNonSolid` | `true` |

## 4. Limits and alignment

| Limit | Observed value |
|---|---|
| `maxComputeSharedMemorySize` | 32768 bytes (32 KiB) |
| `maxComputeWorkGroupInvocations` | 1024 |
| `maxComputeWorkGroupSize` | 1024 x 1024 x 1024 |
| `maxComputeWorkGroupCount` | 1073741824 x 1073741824 x 1073741824 |
| `maxComputeWorkgroupSubgroups` | 256 |
| `maxPerStageDescriptorSamplers` | 16 |
| `maxPerStageDescriptorSampledImages` | 256 |
| `maxPerStageDescriptorStorageImages` | 256 |
| `maxPerStageDescriptorUniformBuffers` / `StorageBuffers` | 31 / 31 |
| `maxPerStageResources` | 287 |
| `maxBoundDescriptorSets` | 8 |
| `maxSamplerAllocationCount` | 500000 |
| `maxColorAttachments` | 8 |
| `maxFragmentDualSrcAttachments` | 1 |
| `maxImageDimension2D` / `maxImageDimensionCube` | 16384 / 16384 |
| `maxImageDimension3D` | 2048 |
| `maxImageArrayLayers` | 2048 |
| `maxPushConstantsSize` | 4096 |
| `maxMemoryAllocationSize` | `0x29c28f4000` = 179357827072 bytes (167.04 GiB, matches Metal `maxBufferLength`) |
| `minMemoryMapAlignment` | 64 bytes |
| `nonCoherentAtomSize` | 16 bytes |
| `bufferImageGranularity` | 16 bytes |
| `optimalBufferCopyOffsetAlignment` | 16 bytes |
| `minImportedHostPointerAlignment` (`VK_EXT_external_memory_host`) | `0x4000` = 16384 bytes (matches the native 16 KiB host page size) |

## 5. Subgroup properties

| Property | Observed value |
|---|---|
| Default `subgroupSize` | 32 |
| `minSubgroupSize` / `maxSubgroupSize` | 4 / 32 |
| `maxComputeWorkgroupSubgroups` | 256 |
| `subgroupSizeControl` / `computeFullSubgroups` | `true` / `true` |
| `requiredSubgroupSizeStages` | **None** |
| Supported subgroup stages | `TESSELLATION_CONTROL`, `FRAGMENT`, `COMPUTE` |
| Supported operations | `BASIC`, `VOTE`, `ARITHMETIC`, `BALLOT`, `SHUFFLE`, `SHUFFLE_RELATIVE`, `CLUSTERED`, `QUAD`, `ROTATE`, `ROTATE_CLUSTERED` |
| `quadOperationsInAllStages` | `true` |
| `maxTimelineSemaphoreValueDifference` | `18446744073709551615` (`UINT64_MAX`) |

**Caveat:** Although `subgroupSizeControl` and `computeFullSubgroups` are true, MoltenVK reports `requiredSubgroupSizeStages = None`. Gantry's exact-width checks (for example `Context::require_compute_subgroup_size`) refuse a requested wave width when the stage is not listed, so wave-state pipelines that pin 32 lanes can be refused even though the device advertises size control. This needs a dedicated validation run.

## 6. `VK_KHR_portability_subset` flags

| Feature flag | Value | Feature flag | Value |
|---|---|---|---|
| `constantAlphaColorBlendFactors` | `true` | `events` | `true` |
| `imageViewFormatReinterpretation` | `true` | `imageViewFormatSwizzle` | `true` |
| `imageView2DOn3DImage` | `true` | `multisampleArrayImage` | `true` |
| `mutableComparisonSamplers` | `true` | `pointPolygons` | `false` |
| `samplerMipLodBias` | `false` | `separateStencilMaskRef` | `true` |
| `shaderSampleRateInterpolationFunctions` | `true` | `tessellationIsolines` | `false` |
| `tessellationPointMode` | `false` | `triangleFans` | `true` |
| `vertexAttributeAccessBeyondStride` | `true` | `minVertexInputBindingStrideAlignment` | 1 |

## 7. Rosetta 2 and x86_64 observations

- Rosetta 2 installed successfully and `arch -x86_64` executes x86_64 processes.
- In an x86_64 process: `sysctl.proc_translated = 1` and `hw.pagesize = 4096`; native arm64 reports `hw.pagesize = 16384`.
- The workspace `cargo check --workspace --all-targets --target x86_64-apple-darwin` passes (compile check; runtime not exercised).
- `spirv-val` (SPIRV-Tools v2026.4) is installed and can run under Rosetta (target list includes x86-64 and AArch64).
- **Caveat:** Any host-memory import, page watcher, or guest memory map must query the process page size rather than assume 4 KiB or 16 KiB; the Rosetta process page size differs from native.

## 8. Baseline build and runtime status

### Passing baseline

| Check | Result |
|---|---|
| Native arm64 `cargo check --workspace --all-targets` | Pass (`gantry-host-api`, `gfx10-spv`, `gantry-host`) |
| x86_64 `cargo check --workspace --all-targets --target x86_64-apple-darwin` | Pass |
| Release build of `probe` and `resources` | Builds; runtime blocked (below) |

### Observed runtime blockers

1. **Loader discovery fails by default.** `Context::new` calls `ash::Entry::load()`, which searches default dynamic-loader paths. The Homebrew `libvulkan.dylib` is not in that default search path, so `probe` exits 1 with `dlopen(libvulkan.dylib, 0x0005)` failures for the tried locations and no Vulkan device created. Setting `DYLD_LIBRARY_PATH` to the Homebrew `lib` directory lets the loader load (see [Reproducing the observations](#9-reproducing-the-observations)), but does not fix blocker 2.
2. **Portability enumeration is missing from `Context`.** `Context::new` does not add `VK_KHR_portability_enumeration` to the instance extensions and does not set `VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR` in `VkInstanceCreateInfo.flags`. With the Homebrew loader reachable, `vkCreateInstance` fails with `VK_ERROR_INCOMPATIBLE_DRIVER` ("Unable to find a Vulkan driver"); with validation enabled the layer reports:

   ```text
   [validation] ERROR GENERAL: vkCreateInstance: Found drivers that contain devices which support the portability subset, but the instance does not enumerate portability drivers! Applications that wish to enumerate portability drivers must set the VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR bit in the VkInstanceCreateInfo flags and enable the VK_KHR_portability_enumeration instance extension.
   [validation] ERROR GENERAL: vkCreateInstance: Found no drivers!
   ```

   `resources --validation` exits 1 after this error. No demo reaches device selection or shader execution.

3. **Follow-on portability/device requirements (not yet reached at runtime).** MoltenVK advertises `VK_KHR_portability_subset`, which applications are expected to enable at device creation when advertised. `Context` does not currently enable it. Presentation is also not implemented for macOS: `SurfaceTarget` has only `Win32`, and off-Windows `WindowTarget` is a stub that `Context::new` rejects for windowed use (RFC 0019 proposes `SurfaceTarget::MetalLayer { layer: usize }`). Device gaps listed in [section 3](#explicitly-absent-or-unsupported-on-moltenvk-142) (no descriptor buffers, mesh shaders, custom border colors, conservative rasterization, device fault, shader image atomic int64; `samplerFilterMinmax=false`, `depthBounds=false`, `requiredSubgroupSizeStages=None`) are capability-gated or need later slices.

## 9. Reproducing the observations

Run on the macOS host; keep raw output out of issues and replace any identifier fields with `REDACTED` before sharing.

```bash
# OS, CPU, memory and native page size
sw_vers
uname -a
sysctl -n hw.ncpu hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu
sysctl -n hw.memsize hw.pagesize

# Toolchain
rustc -vV
rustup target list --installed
clang --version
xcrun --show-sdk-version
brew --version
brew list --versions molten-vk vulkan-loader vulkan-headers vulkan-validationlayers vulkan-tools spirv-tools glslang

# Metal capabilities: model-level values only; do not print registryID or device UUIDs
swift - <<'SWIFT'
import Metal
for d in MTLCopyAllDevices() {
    print("device=\(d.name)")
    print("hasUnifiedMemory=\(d.hasUnifiedMemory)")
    print("recommendedMaxWorkingSetSize=\(d.recommendedMaxWorkingSetSize)")
    print("maxBufferLength=\(d.maxBufferLength)")
    let t = d.maxThreadsPerThreadgroup
    print("maxThreadsPerThreadgroup=\(t.width)x\(t.height)x\(t.depth)")
    print("apple9=\(d.supportsFamily(.apple9))")
    print("metal3=\(d.supportsFamily(.metal3))")
}
SWIFT

# Vulkan / MoltenVK (Homebrew Apple Silicon prefix)
export DYLD_LIBRARY_PATH="/opt/homebrew/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export VK_ICD_FILENAMES="/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json"
vulkaninfo --summary
vulkaninfo

# Note: vulkaninfo output includes deviceUUID, driverUUID, pipelineCacheUUID,
# deviceLUID and layout UUIDs. Record only model-level fields (deviceName,
# apiVersion, driverVersion, driverInfo, conformanceVersion, vendorID,
# deviceID, deviceType, extension and feature flags, limits) in reports.

# Rosetta 2 checks
arch -x86_64 /usr/bin/true
arch -x86_64 sysctl -in sysctl.proc_translated
arch -x86_64 sysctl -in hw.pagesize
sysctl -in hw.pagesize

# Gantry baseline
cargo check --workspace --all-targets
cargo check --workspace --all-targets --target x86_64-apple-darwin
cargo run --release --bin probe
cargo run --release --bin resources -- --validation

# Loader discovery experiment (does not fix portability enumeration)
export DYLD_LIBRARY_PATH="$(brew --prefix)/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
cargo run --release --bin probe
```

See [macos-compatibility-matrix.md](macos-compatibility-matrix.md) for the per-feature implementation, validation, correctness, performance, and blocker status.
