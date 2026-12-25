# Third-Party Components and Provenance

Gantry is licensed under the **MIT License** (see [LICENSE](LICENSE)). This file records provenance, derived tables, and direct Cargo dependencies.

## Original Source

The GFX10 decoder, SSA IR, I/O model, CFG planner, and SPIR-V emitter in `crates/gfx10-spv`, the `HostGpu` API and `MockHost` in `crates/gantry-host-api`, the Vulkan 1.3 host and demo binaries in `crates/gantry-host`, and design records `docs/rfc/0002`–`0022` are original works licensed under the MIT License.

No source code was copied from third-party GPU emulators, translation layers, or drivers. SPIR-V opcode numbers were verified against the public Khronos SPIR-V specification and headers; no source code was copied from them.

## Derived Components

### Mesa (`aco_opcodes.py`) — MIT

`crates/gfx10-spv/src/gfx10/opcodes.rs` is generated from Mesa's `src/amd/compiler/aco_opcodes.py` (`mesa-22.3.0`, GFX10 column), `Copyright (c) 2018 Valve Corporation`, licensed under the MIT License. The full copyright and permission notice is preserved at the top of `opcodes.rs`. Only the opcode-name table is derived; no other Mesa code is present.

### `tools/privacy_scan.py` — MIT

Adapted from the author's `caminus` tooling and licensed under the MIT License by the copyright holder.

## Reference Specifications (Facts Only — No Code Copied)

### AMD GPUOpen Ray Tracing Library (`GPUOpen-Drivers/gpurt`) — MIT

- **Repository:** `https://github.com/GPUOpen-Drivers/gpurt` (archived read-only AMD GPUOpen repository)
- **Pinned commit:** `7b226d48b46b7e92fec3b9ecc5712e5bf2bf3dd9` (`dev` branch, 2025-04-29)
- **License:** MIT License (`LICENSE`: `Copyright (c) 2022 GPUOpen Drivers`; per-file headers `Copyright (c) 2018-2025` / `Copyright (c) 2024-2025 Advanced Micro Devices, Inc.`)
- **Scope & clean-room boundary:** Consulted strictly for GFX10 (RTIP 1.0/1.1) BVH architectural data-layout facts (64-byte granule, 3-bit node type tags, `box16`/`box32`/`triangle` byte layouts, `0xFFFF_FFFF` miss sentinel, and mode-1 `triangle_id` barycentric swizzle fields) recorded as own-words prose and tables (`PublicSpec`) in [`docs/rfc/0017-ray-node-test-lowering.md`](docs/rfc/0017-ray-node-test-lowering.md) under owner decision OD-1. **Zero source code or shader code is copied into this repository.**

## Direct Crate Dependencies

| Crate | Manifest | Resolved (`Cargo.lock`) | License | Used By / Scope |
|---|---|---|---|---|
| `ash` | `0.38` | `0.38.0+1.3.281` | MIT OR Apache-2.0 | `gantry-host` — Vulkan 1.3 bindings (`loaded` feature) |
| `anyhow` | `1` | `1.0.105` | MIT OR Apache-2.0 | `gantry-host` — error context in host setup and demos |
| `naga` | `30` | `30.0.2` | MIT OR Apache-2.0 | `gantry-host` — optional WGSL -> SPIR-V for test demos (`wgsl` feature, off by default) |
| `windows-sys` | `0.61` | `0.61.2` | MIT OR Apache-2.0 | `gantry-host` — Win32 window and Vulkan surface creation (`cfg(windows)`) |
| `thiserror` | `2` | `2.0.21` | MIT OR Apache-2.0 | `gfx10-spv` — typed `ShaderError` definitions |

`gantry-host-api` has no third-party dependencies (`std` only). No dependency is vendored; `Cargo.lock` pins exact versions and transitive dependencies.

On macOS, `gantry-host` links Apple's system frameworks AppKit, Metal, QuartzCore, Foundation, CoreGraphics and the Objective-C runtime (`objc`) through item-level `#[link]` attributes in the `cfg(target_os = "macos")` module (`crates/gantry-host/src/macos/objc.rs`), using original raw Objective-C runtime FFI declarations written against the public Apple APIs. These are operating-system frameworks linked at build/run time and are not redistributed; no Cargo dependency, `build.rs`, vendored source, or third-party binding code is added (RFC 0022).

## Data & Test Assets

No game data, console firmware, shader dumps, or GPU captures exist in this repository. All demos synthesize inputs at runtime, and all test shaders are hand-encoded machine words derived from the public AMD RDNA2 ISA documentation.
