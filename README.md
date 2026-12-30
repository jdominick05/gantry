<p align="center">
  <img src="docs/assets/gantry-banner.svg" alt="Gantry — RDNA2 (GFX10.3) to SPIR-V 1.6 Compiler and Vulkan 1.3 Host" width="100%">
</p>

<p align="center">
  <strong>Clean-room, MIT-licensed Rust workspace: an AMD RDNA2 (GFX10.3) machine-code to Vulkan 1.3 SPIR-V 1.6 compiler and a neutral D3D12-style Vulkan 1.3 host layer.</strong>
</p>

<p align="center">
  <a href="https://github.com/jdominick05/gantry/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/jdominick05/gantry/ci.yml?branch=main&label=CI&style=flat-square&color=e11d48" alt="CI Status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-e11d48?style=flat-square" alt="License: MIT"></a>
  <a href="docs/rfc/0018-api-stabilization-and-crates-io.md"><img src="https://img.shields.io/badge/Status-v0.1.0--alpha.2-f59e0b?style=flat-square" alt="Status: v0.1.0-alpha.2"></a>
  <img src="https://img.shields.io/badge/Rust-1.88%2B-334155?style=flat-square" alt="Rust 1.88+">
  <img src="https://img.shields.io/badge/Vulkan-1.3_%7C_SPIR--V_1.6-1e293b?style=flat-square" alt="Vulkan 1.3 | SPIR-V 1.6">
</p>

<p align="center">
  <a href="#visual-highlights">Visual Suite</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#hardware--platform-support">Hardware Tiers</a> ·
  <a href="#architecture-overview">Architecture</a> ·
  <a href="#capability-summary-v010-alpha2">Capabilities</a> ·
  <a href="docs/demos.md">Demos</a> ·
  <a href="docs/rfc/">RFCs</a>
</p>

---

> **Status: `v0.1.0-alpha.2` (Public Alpha)** — APIs are pre-1.0 and will stabilize in `0.2.0` ([RFC 0018](docs/rfc/0018-api-stabilization-and-crates-io.md)).

**Gantry** provides two composable, clean-room GPU libraries:

1. **`gfx10-spv`** — An AMD RDNA2 (**GFX10.3**) machine-code decoder, SSA IR, structured CFG planner, and **Vulkan 1.3 SPIR-V 1.6** compiler using physical-storage-buffer addressing.
2. **`gantry-host-api` + `gantry-host`** — An object-safe `HostGpu` trait for D3D12-family runtimes, paired with a CPU reference (`MockHost`), a conformance/trace oracle, and a **Vulkan 1.3** backend (`VkHost`) built on dynamic rendering, timeline semaphores, and descriptor-as-memory heaps.

The repository contains no game code, console firmware, shader dumps, or title-specific logic. Every shader in the tests and demos is hand-assembled from the public AMD RDNA2 ISA specification and verified by CPU readback under Vulkan validation.

## Visual Highlights

Every image below is rendered from hand-assembled RDNA2/GFX10.3 machine code compiled through `gfx10-spv` to Vulkan 1.3 SPIR-V 1.6 on `VkHost` with `VK_LAYER_KHRONOS_validation` enabled (`0` validation errors). `raymarch-alpha.png` is the 1280x720 `raymarch` capture, while CI gates the five 256x256 gallery scenes alongside a 320x180 `raymarch` golden reference in [`tests/golden/`](tests/golden/) via `visual_suite` and `tools/visual_check.py`.

| `raymarch` (`compute`, 1280x720 / 320x180) | `gfxstage` (`VS + PS`, 256x256) | `mesh_shader` (`MeshEXT + PS`, 256x256) |
|---|---|---|
| ![raymarch SDF render](docs/assets/raymarch-alpha.png) | ![gfxstage VS+PS render](docs/assets/gfxstage-alpha.png) | ![mesh_shader 3D star and ribbons](docs/assets/mesh-shader.png) |
| `emit_compute_root`, structured CFG loops/branches, `v_sin`/`v_cos`/`v_rsq`, `s_buffer_load` + divergent `buffer_load_dwordx4(idxen)` | `emit_vertex_root`/`emit_fragment_root`, `flip_y`, `OpDemoteToHelperInvocation`, WQM `image_sample`, divergent linear-to-sRGB | `emit_mesh_root` (`VK_EXT_mesh_shader`), procedural 3D 8-point jewel star + intersecting Z-tilted crystal ribbons (`D32Float`) |

| `textures_formats` (`compute` bindless, 256x256) | `wave_lds` (`compute` LDS + wave, 256x256) | `depth_blend` (`VS + PS`, 256x256) |
|---|---|---|
| ![textures_formats 2x2 contact sheet](docs/assets/textures-formats.png) | ![wave_lds LDS and quad wave tiles](docs/assets/wave-lds.png) | ![depth_blend Z-occlusion and alpha blend](docs/assets/depth-blend.png) |
| `ResourceHeap` + `SamplerHeap`: BC3 block decode (TL), `image_sample_l` mip 0–3 (TR), Nearest/Linear + Wrap/Mirror/Clamp (BL), `F16`/`10:10:10:2`/`sRGB` (BR) | `16x16` workgroup `ds_write_b32`/`ds_read_b32` + `s_barrier` tile exchange, `s_wqm_b32` (`OpGroupNonUniformQuadSwap`), divergent loops/branches | `D32Float` intersecting 3D Z-occlusion, `SrcAlpha`/`OneMinusSrcAlpha` overlapping RGB discs, `16..240` scissor clip, smooth vertex interpolation |

---

## Quickstart

**Prerequisites:** Rust `1.88+`, a Vulkan 1.3 driver (or Mesa `llvmpipe` for headless software execution), and `VK_LAYER_KHRONOS_validation` for `--validation`.

```bash
# 1. Run CPU unit tests across all three crates (no GPU required)
cargo test --workspace

# 2. List available Vulkan physical devices and device indices
cargo run --release --bin probe

# 3. Compile and run the hand-assembled GFX10.3 visual testing suite on device 0
cargo run --release --bin visual_suite -- --all --device 0 --validation --dump-dir target/visual-actual
python3 -I tools/visual_check.py --golden-dir tests/golden --actual-dir target/visual-actual --diff-dir target/visual-diffs

# 4. Run the standalone raymarcher (headless PNG dump or Win32 swapchain window)
cargo run --release --bin raymarch -- --device 0 --validation --dump-png raymarch.png
```

On Windows, `raymarch` also supports a live Win32 swapchain window:

```bash
cargo run --release --bin raymarch -- --window --device 0 --validation
```

On macOS (MoltenVK, [RFC 0022](docs/rfc/0022-macos-presentation.md)), `present` (both modes)
and `raymarch --window` open a native `CAMetalLayer` window through `VK_EXT_metal_surface`;
`--width`/`--height` are backing pixels and windowed runs need a logged-in GUI session:

```bash
cargo run --release --bin present -- --vkhost --frames 12 --validation
cargo run --release --bin raymarch -- --window --frames 60 --width 640 --height 360 --validation
```

---

## Hardware & Platform Support

Gantry emits portable Vulkan 1.3 SPIR-V 1.6 (pure 32-bit lowerings for 16-bit VALU/IO, zero vendor-only extensions required for core paths) and gates every change under `VK_LAYER_KHRONOS_validation` with synchronization validation enabled.

| Tier | Platforms / Drivers | Support Level | Verification |
|---|---|---|---|
| **Tier 1** | **AMD RDNA3** (Windows Vulkan + Linux Mesa RADV) | Primary hardware target | Full headless, graphics, mesh, and wave-state demo suite |
| **Tier 1 (CI)** | **Linux `x86_64` Mesa `llvmpipe`** | Required GitHub Actions gate | `cargo test --release --workspace` + `scripts/linux-validation.sh` |
| **Tier 2** | **NVIDIA** & **Intel** Vulkan 1.3 drivers | Best-effort | Portable SPIR-V 1.6; file a [Hardware Report](.github/ISSUE_TEMPLATE/hardware_report.yml) for driver quirks |
| **macOS** | **Apple Silicon** (MoltenVK, `VK_EXT_metal_surface` / `CAMetalLayer`) | Native window presentation and headless demos ([RFC 0022](docs/rfc/0022-macos-presentation.md)) | `present --vkhost`, `present`, `raymarch --window` with `--validation` on the macOS guest |
| **Planned** | **Asahi Linux** & **Adreno** (Turnip) | Post-Alpha ([RFC 0019](docs/rfc/0019-cross-platform-surfaces-and-targets.md)) | Tracked via feature-flag gating |

> **Windowing note:** Every demo except `present` and `raymarch --window` is headless and runs on `x86_64-unknown-linux-gnu`, `x86_64-pc-windows-msvc` and macOS (headless). Windowed `present` and `raymarch --window` support Win32 on Windows and `CAMetalLayer` on macOS (MoltenVK, `VK_EXT_metal_surface`, [RFC 0022](docs/rfc/0022-macos-presentation.md)); X11/Wayland surfaces are tracked in [RFC 0019](docs/rfc/0019-cross-platform-surfaces-and-targets.md).

---

## Workspace Layout

```text
crates/
  gfx10-spv/          GFX10 decoder, SSA IR, I/O model, CFG planner, SPIR-V 1.6 emitters
  gantry-host-api/    std-only HostGpu trait, handles, MockHost, conformance & trace oracle
  gantry-host/        Vulkan 1.3 layer, VkHost (HostGpu over Vulkan), and 34 proof/demo bins
docs/
  architecture.md     Crate boundaries, byte-for-byte shader ABI, VkHost locking & lifetimes
  demos.md            Catalogue of all 34 demo binaries, CLI flags, and CPU readbacks
  assets/             Branding assets (banner, icon, social preview) and README showcase PNGs
  rfc/                Design records 0002–0022
scripts/
  linux-validation.sh Headless validation + visual PNG suite run in CI on Mesa lavapipe
tests/
  golden/             Compressed golden PNG references for visual_suite regression gating
tools/
  privacy_scan.py     Clean-room and secret/path hygiene scanner
  visual_check.py     Pure-stdlib PNG regression comparator, compressor, and diff generator
```

---

## Architecture Overview

### Crate Boundaries

```mermaid
flowchart LR
    host["gantry-host"]
    api["gantry-host-api"]
    shader["gfx10-spv"]
    ash["ash 0.38"]
    anyhow["anyhow 1"]
    naga["naga 30"]
    winsys["windows-sys 0.61"]
    frameworks["macOS system frameworks"]
    thiserror["thiserror 2"]

    host --> api
    host --> shader
    host --> ash
    host --> anyhow
    host -. "feature wgsl" .-> naga
    host -. "cfg(windows)" .-> winsys
    host -. "cfg(target_os = 'macos')" .-> frameworks
    shader --> thiserror
```

- **`gantry-host-api`** depends only on `std` and names no Vulkan, D3D12, or window-system types: `SurfaceTarget::Win32` carries two `usize` fields and `SurfaceTarget::MetalLayer` one, not platform handles. This allows `VkHost`, `MockHost`, or external backends to implement the same object-safe `HostGpu` trait.
- **`gantry-host`** adds no crate for macOS windows: `macos.rs` and private `macos/objc.rs` use `cfg(target_os = "macos")` raw Objective-C runtime FFI and link Apple's AppKit, Metal, QuartzCore, Foundation, CoreGraphics and `objc` system frameworks; Windows/Linux compile no Apple code ([RFC 0022](docs/rfc/0022-macos-presentation.md)). `display.rs` holds the platform-neutral DPI/resize rules.
- **`gfx10-spv`** depends only on `thiserror` and is independent of any host runtime.
- **`gantry-host`** implements `HostGpu` over Vulkan 1.3 (`VkHost`). Its library imports only `spirv::TextureReflection` from `gfx10-spv`; emitter calls live in tests and demo binaries.
- **`naga`** is opt-in (`--features wgsl`) for the four WGSL test demos (`commands`, `compute`, `edge`, `graphics`).

### System Boundary

```mermaid
flowchart LR
    subgraph outside["External Runtime / Caller"]
        runtime["Host Runtime"]
    end

    subgraph repo["Gantry Workspace"]
        shader["gfx10-spv<br/>GFX10.3 → SPIR-V 1.6"]
        seam["gantry-host-api<br/>HostGpu trait"]
        mock["MockHost"]
        vkhost["VkHost<br/>in gantry-host"]
    end

    gpu["Vulkan 1.3 Device"]

    runtime -- "1: GFX10.3 code bytes" --> shader
    shader -- "2: SPIR-V words" --> runtime
    runtime -- "3: HostGpu calls" --> seam
    seam --- mock
    seam --- vkhost
    vkhost --> gpu
```

### Shader & Memory Model

Translated shaders receive **device addresses, not per-draw descriptor sets** ([RFC 0004](docs/rfc/0004-shader-memory-addressing.md), [RFC 0008](docs/rfc/0008-root-signature-addressing.md)):

```mermaid
flowchart LR
    push["Push-constant block<br/>(root signature)"]
    heap["Descriptor heap<br/>(plain buffer of records)"]
    bufmem["Buffer memory<br/>(SHADER_DEVICE_ADDRESS)"]
    set0["Fixed Set 0<br/>(sampled / sampler / storage arrays)"]
    image["Image or Sampler"]

    push -- "Root V# (address + size)" --> bufmem
    push -- "Table / Heap base address" --> heap
    heap -- "32B V# → OpConvertUToPtr + bounds check" --> bufmem
    heap -- "32B T# or 16B S# → slot index" --> set0
    set0 --> image
```

- **Fail-closed compilation:** `gfx10-spv` never emits a partially translated module. Unsupported opcodes or invariants return `ShaderError::Unsupported { offset, what }` with a stable reason string.
- **Recommended entry points (`0.1.0-alpha.2`):** `emit_compute_with_options`, `emit_compute_root_with`, `emit_vertex_root_with_options`, `emit_fragment_root_with_options`, and `emit_mesh_root_with_options` in `gfx10_spv::spirv`.

---

## Capability Summary (`v0.1.0-alpha.2`)

Full per-opcode rules and demo readbacks live in [docs/architecture.md](docs/architecture.md) and [docs/demos.md](docs/demos.md).

### Shader Compiler (`gfx10-spv`)

| Domain | Implemented Capabilities | Primary Proof Demos |
|---|---|---|
| **Stages** | Compute (`emit_compute*`), Vertex (`emit_vertex_root*`), Fragment (`emit_fragment_root*`), Mesh/NGG (`emit_mesh_root*` -> `MeshEXT`) | `visual_suite`, `raymarch`, `gfxstage`, `gfxstage --mesh` |
| **ALU & Fidelity** | Vector & scalar 32/64-bit ALU (including `NULL` source/dst, 64-bit `s_bfe`/`s_bitcmp`/`v_ashrrev`/`v_mad_*64_32`, `s_pack`/`s_sext`/`s_cmov`/`s_absdiff`/`s_quadmask`/`s_bitreplicate`, `v_sad`/`v_msad`/`v_qsad`/`v_mqsad`/`v_lerp`/`v_sat_pk`, packed `v_dot2`/`v_dot4`/`v_dot8`), SCC carry/borrow & bit-scans, VOP3 `omod`/`clamp`/`opsel`, SDWA, portable 32-bit lowerings for 16-bit & packed `f16`/`i16`/`u16` VALU (`fmamk`/`fmaak`/`ldexp`/`frexp`/`cvt_norm`), `f64` compares/class/`ldexp`/`frexp`/saturating `cvt`, domain-guarded transcendentals, legacy `f32` FMA & revolution-domain `v_sin`/`v_cos` | `alu`, `alu2`, `fidelity`, `scc` |
| **Control Flow & Wave State** | Reducible CFG planner (Tier 2/3 loop ladders, multi-exit synthetic loops, shared-tail DAGs, synthetic merges, bounded PC-relative jump tables), exact subgroup-size pinning, per-lane `EXEC`/`VCC` masks, `v_mbcnt`, broadcasts, DPP (`fi=0/1`), `v_permlane[x]16_b32`, `ds_swizzle`/`ds_bpermute`, Fragment `wave_reduce` (`OpGroupNonUniform*` arithmetic) | `select`, `branches`, `execguard`, `execwave`, `waveops`, `dpp`, `gfxstage --permlane` |
| **Memory & Addressing** | `global_*`, `smem` (`s_load_dword*`, `s_buffer_load_dword*`, PC-relative `.rodata` SMEM/MUBUF/global loads + affine pointers), raw/structured/typed `MUBUF`/`MTBUF` (`buffer_*`, `tbuffer_*`, sub-dword CAS, 32-bit atomics), bounded per-invocation `scratch_*`, workgroup LDS (`ds_*`, atomics, `s_barrier`) | `global`, `smem`, `smem --rodata`, `cbuffer`, `mubuf`, `lds`, `ldsatomics` |
| **Images & Bindless** | Fixed set-0 bindless sampled/sampler/storage arrays (`1D`/`1DArray`/`2D`/`2DArray`/`3D`/`Cube`/`CubeArray`), `image_load`/`load_mip`, `image_sample[_c][_d\|_cd\|_l\|_b\|_lz][_cl][_o][_g16]`, `image_gather4[_c][_l\|_lz][_o]`, `image_store`/`store_mip` (mip 0), all 16 32/64-bit `image_atomic_*` (including CAS-lowered `inc`/`dec`/`fcmpswap`/`fmin`/`fmax`), `image_get_resinfo` (`a16`), `image_get_lod`, sequential & NSA (with overflow) addressing, `d16`/`a16`/`g16`/`unorm`, static samplers, descriptor-heap roots + non-uniform waterfall loops, opt-in `ReadOnlyResource` disjointness | `texload`, `texsample`, `texstore` |
| **Pixel & Vertex/Mesh I/O** | `v_interp_*`, Whole-Quad Mode (WQM, mid-WQM discards + re-widening & dead-quad culling), Fragment Exact Entry-`EXEC` Mode (EFEM), `OpDemoteToHelperInvocation`, opt-in raw barycentrics & `PerVertexKHR` (`v_interp_mov_f32` + 16-bit), mixed-width `ParamWidths`, `PositionOutputs` (`ClipDistance`/`CullDistance`/`PointSize`/`Layer`/`ViewportIndex`), opt-in `BvhMode::{StubMiss, Software}` (`box16`/`box32`/watertight triangle, `BvhAddressMode::{Direct, GuestVaHook}`, `BvhFloatMode::{CheckedPortable, NativeFloatPreserve}`) | `gfxstage` (`--f16io`, `--barycentric`, `--pos-outputs`, `--wqm-side`, `--dpp-pixel`, `--masked-sample`), `texload --bvh-stub`, `texload --bvh` |

### Vulkan 1.3 Host (`gantry-host-api` & `gantry-host`)

| Domain | Implemented Capabilities | Primary Proof Demos |
|---|---|---|
| **Core `HostGpu` & `VkHost`** | Sharded per-list/per-table locking, suballocated memory & deferred timeline retirement, `VK_EXT_external_memory_host` zero-copy buffer import (`import_host_buffer`), D3D12->Vulkan barrier translation, dynamic rendering, root-signature push constants, descriptor heaps & bindless heap roots with slot scrub-on-release | `resources --vkhost`, `commands`, `edge` |
| **Formats & Samplers** | 62 neutral formats (`BC1`–`BC7`, depth/stencil, sRGB-with-storage, native + fallback `A8Unorm`, size-compatible compressed <-> uncompressed block copies with tail-mip fallback), 39 typed buffer view formats, extended samplers (separate min/mag, min/max reduction, custom border colors) | `formats --vkhost`, `texsample --vkhost`, `mubuf --tbuffer --vkhost` |
| **Execution & Pipeline State** | Indirect draws & dispatches (`dispatch_indirect_ex` multi + GPU-counted), occlusion & timestamp queries, selective depth/stencil clears, global barriers, stencil reference, depth bounds, blend factor, dual-source blend, depth bias clamp, sparse render targets (`begin_render_pass_ex`), conservative rasterization, fragment barycentrics, graphics subgroup-size pinning, `VkPipelineCache` seeding, `VK_EXT_mesh_shader` pipelines | `resources --vkhost`, `gfxstage --mesh`, `cargo test -p gantry-host --test conformance` |
| **Presentation & Testing** | Win32 and macOS `CAMetalLayer` (`VK_EXT_metal_surface`) swapchains (`present --vkhost`, `present`, `raymarch --window`), `MockHost` CPU reference, 47-case conformance suite, JSONL cross-host trace recorder/player | `present --vkhost`, `raymarch --window`, `cargo test` |
| **Post-Alpha** | X11/Wayland surfaces ([RFC 0019](docs/rfc/0019-cross-platform-surfaces-and-targets.md)), `memory_commands`, `value_waits`, sparse resources, reference ISA interpreter ([RFC 0016](docs/rfc/0016-gfx10-reference-interpreter.md)) | Tracked in RFCs |

---

## Verification

```bash
# Workspace unit tests (CPU only)
cargo test --workspace

# Formatting and build check
cargo fmt -p gantry-host -- --check
cargo check --workspace --all-targets
cargo check --workspace --all-targets --features wgsl

# Clean-room & privacy scan + visual PNG tool self-test
python3 -I tools/privacy_scan.py .
python3 -I tools/visual_check.py --self-test

# Headless Vulkan validation + golden PNG gate (Linux / Mesa llvmpipe)
bash scripts/linux-validation.sh
```

> **Formatting note:** Do **not** run `cargo fmt --all` or `cargo fmt -p gfx10-spv` — imported decoder/IR files (`gfx10/`, `ir.rs`, `io.rs`) preserve their original layout. Format the host crate with `cargo fmt -p gantry-host`.

To dump emitted SPIR-V modules and validate them with Khronos `spirv-val`:

```bash
GANTRY_SPV_DIR=./spv-dump cargo test -p gfx10-spv
spirv-val --target-env vulkan1.3 ./spv-dump/*.spv
```

---

## Downstream & Next

Gantry is developed as a standalone MIT-licensed GPU and shader foundation suitable for emulators, shader toolchains, and Vulkan backends (including the clean-room Nyxia emulator project in a separate repository). `gfx10-spv` and `gantry-host-api` carry no emulator runtime dependencies. Planned next: a broader visual regression demo suite (`MeshEXT`, bindless BCn/sampler atlas, wave/DPP/LDS/barycentric proofs; [RFC 0020](docs/rfc/0020-open-shader-conformance-suite.md)).

---

## Documentation, Contributing & Security

- **[docs/architecture.md](docs/architecture.md)** — Crate boundaries, shader ABI byte layouts, lock hierarchy, and verification oracles.
- **[docs/demos.md](docs/demos.md)** — Demo binary catalogue and CPU readback checks.
- **[docs/rfc/](docs/rfc/)** — Design records `0002`–`0022`.
- **[CONTRIBUTING.md](CONTRIBUTING.md)** — Verification gate, hardware reports, and clean-room rules.
- **[SECURITY.md](SECURITY.md)** — Private vulnerability reporting.
- **[THIRD_PARTY.md](THIRD_PARTY.md)** — Provenance and dependency notices.

## License

Licensed under the **MIT License**. See [LICENSE](LICENSE) and [THIRD_PARTY.md](THIRD_PARTY.md).
