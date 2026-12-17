# RFC 0019 — Cross-Platform Surfaces & Portable Host Targets

- **Status:** Partially implemented — the macOS `SurfaceTarget::MetalLayer` + `CAMetalLayer` / `VK_EXT_metal_surface` presentation item is implemented by [RFC 0022](0022-macos-presentation.md); Linux X11/Wayland and the remaining umbrella items are still proposed (Target: `v0.2.0`–`v0.3.0`)
- **Crates:** `gantry-host-api`, `gantry-host`

## Problem

1. `SurfaceTarget` in `gantry-host-api` currently implements only `SurfaceTarget::Win32`, leaving Linux X11/Wayland and macOS presentation unimplemented (`V8`).
2. Tier-1 hardware parity is needed on Linux Mesa RADV (RDNA3) alongside Windows AMD Vulkan, plus explicit capability profiles for Tier-2 (NVIDIA/Intel) and post-Alpha targets (MoltenVK / Asahi Honeykrisp, Adreno Turnip).

## Proposed Design

1. **Neutral surface targets:** Extend `SurfaceTarget` (via RFC 0009 non-breaking growth) with `Xlib { display: usize, window: u64 }`, `Wayland { display: usize, surface: usize }`, and `MetalLayer { layer: usize }` with zero platform handle types in `gantry-host-api`. The macOS subset (`MetalLayer { layer: usize }` plus the `macos::Window` / `VK_EXT_metal_surface` path) is implemented by [RFC 0022](0022-macos-presentation.md); the Linux targets remain proposed.
2. **Linux `VkHost` presentation:** Implement `VK_KHR_xlib_surface` and `VK_KHR_wayland_surface` in `gantry-host/src/context.rs` and enable `present --vkhost` and `raymarch --window` on Linux.
3. **Capability profiles & BCn fallback:** Document exact Vulkan 1.3 feature floors per target (`subgroupSizeControl`, `descriptorBuffer`, `shaderDemoteToHelperInvocation`, `meshShader`, `textureCompressionBC`) and design an optional compute BCn-to-RGBA/ASTC transcoder for targets lacking hardware `BC1`–`BC7`.
4. **Independent backend readiness:** Keep `HostGpu` free of Vulkan-specific assumptions so a native Metal 3 backend can implement `HostGpu` cleanly outside `gantry-host`.

## Exit Criteria

- `present --vkhost` and `raymarch --window` passing with 0 validation errors on Linux (Wayland/X11 + RADV) and Windows.
