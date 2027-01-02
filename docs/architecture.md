# Gantry architecture

This document describes how the code in this repository is put together: what
the three crates are, what crosses each boundary, what the shader ABI looks like
byte for byte, and how `VkHost` orders, locks and retires its objects. It
describes `main` as built, and names the module that implements each rule so a
claim can be checked against the source.

Rationale lives in the design records under [`rfc/`](rfc/); this document links
to them instead of repeating them. Working conventions, the verification gate,
and formatting rules are in [`../CONTRIBUTING.md`](../CONTRIBUTING.md). What each
demo proves is in [`demos.md`](demos.md).

Contents:

1. [System boundary](#1-system-boundary)
2. [Crates and dependency rules](#2-crates-and-dependency-rules)
3. [The seam: `HostGpu`](#3-the-seam-hostgpu)
4. [Shader backend](#4-shader-backend)
5. [Shader ABI](#5-shader-abi)
6. [`VkHost`](#6-vkhost)
7. [The concrete Vulkan layer](#7-the-concrete-vulkan-layer)
8. [Verification](#8-verification)
9. [Design records](#9-design-records)

## 1. System boundary

Gantry provides two independent libraries (`gfx10-spv` and
`gantry-host-api` / `gantry-host`) that an external GPU runtime uses side by
side. Neither calls the other at run time; the external runtime is the only
component that holds both.

```mermaid
flowchart LR
    subgraph outside["outside this repository"]
        runtime["external host runtime"]
        d3d["D3d12Host"]
    end

    subgraph repo["this repository"]
        shader["gfx10-spv<br/>machine code to SPIR-V"]
        seam["gantry-host-api<br/>HostGpu trait"]
        mock["MockHost"]
        vkhost["VkHost<br/>in gantry-host"]
    end

    gpu["Vulkan 1.3 device"]

    runtime -- "1: GFX10 code bytes" --> shader
    shader -- "2: SPIR-V words" --> runtime
    runtime -- "3: HostGpu calls" --> seam
    seam --- mock
    seam --- vkhost
    seam -.- d3d
    vkhost --> gpu
```

Solid lines without arrows are trait implementations in this repository; the
dotted one is an implementation the trait is designed for but that lives
elsewhere.

- **Edge 1 and 2.** The runtime hands `gfx10-spv` a shader's code bytes and gets
  back a `SpirvModule`: the words plus a small reflection record
  ([section 4.4](#44-what-a-module-reports)). The runtime, not this repository,
  parses the shader container and decides what each input register means.
- **Edge 3.** The runtime passes those words to a host as
  `ShaderCode::Spirv(&[u32])` inside a pipeline description
  (`gantry-host-api/src/pipeline.rs`). `VkHost` never sees a `SpirvModule`:
  it reads everything it needs back out of the words
  (`vkhost/shaders.rs`, `Module::scan`).
- **Implementations.** `HostGpu` has two implementations here: `MockHost`, a CPU
  reference in the API crate, and `VkHost`, the Vulkan one. The trait is
  designed for a third, a runtime's own D3D12 host, which the API crate's
  documentation calls `D3d12Host`; it is not in this repository and nothing
  here depends on it.

Nothing in this repository plays the runtime. The callers that exist here are
tests and the demo binaries, which is why each demo builds its own inputs and
checks its own readback ([section 8](#8-verification)).

## 2. Crates and dependency rules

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

| Crate | Edition | Depends on | Provides |
|---|---|---|---|
| `gantry-host-api` | 2024 | nothing but `std` | the `HostGpu` trait, ids, descriptions, `GpuError`, `MockHost`, the conformance suite, the trace recorder and player |
| `gfx10-spv` | 2024 | `thiserror` | `gfx10` (decoder), `ir` (SSA), `io` (the I/O model), `spirv` (the emitters), and `cfg` (crate-private control-flow planning) |
| `gantry-host` | 2021 | both crates above, `ash`, `anyhow`; `naga` behind `wgsl`; `windows-sys` on Windows; macOS system frameworks (AppKit, Metal, QuartzCore, Foundation, CoreGraphics, objc) on macOS | the concrete Vulkan layer, `vkhost::VkHost`, and the demo binaries |

The manifests are `Cargo.toml` and `crates/*/Cargo.toml`. Rules the manifests
and the crate docs enforce:

- **The API crate depends on nothing.** It names no Vulkan, D3D12 or window
  type; `SurfaceTarget::Win32` carries two `usize` values and
  `SurfaceTarget::MetalLayer` carries one (`CAMetalLayer` pointer bits). That
  is what lets a D3D12 host and a Vulkan host implement it without importing
  each other (`gantry-host-api/src/lib.rs`).
- **The macOS window layer adds no Cargo dependency.** `macos.rs` and its
  private `macos/objc.rs` are `cfg(target_os = "macos")`; they link the system
  frameworks through item-level `#[link]` attributes and the Objective-C
  runtime (no `build.rs`, no `objc2` crate). Windows and Linux builds compile no
  Apple code; `display.rs` is platform-neutral (RFC 0022 section 3).
- **The shader crate knows no host.** It has no dependency on either other
  crate and returns `ShaderError`, never `anyhow`.
- **The host uses the shader crate for one type and for its tests.** The only
  item the host library imports from `gfx10-spv` is
  `spirv::TextureReflection`, the constants of the fixed texture set
  (`texture.rs`, `vkhost/pipelines.rs`, `vkhost/shaders.rs`). Every call to an
  emitter is in a demo binary or a test.
- **`naga` is test support.** It compiles the host's own WGSL test shaders and
  is off by default. The four demos that need it (`commands`, `compute`,
  `edge`, `graphics`) are `required-features = ["wgsl"]`.
- **Editions differ.** `if let ... && let ...` compiles in `gfx10-spv` and not
  in `gantry-host`.

## 3. The seam: `HostGpu`

`HostGpu` (`gantry-host-api/src/host.rs`) is one object-safe trait:
`Send + Sync`, every method takes `&self`, no method is generic and there are no
associated types. A caller holds a `Box<dyn HostGpu>` and may call it from
several threads without a lock of its own; each host synchronises internally.

### 3.1 Method groups

The trait has 63 required methods and 34 default methods.
`gantry-host-api/tests/growth.rs` pins both lists by name.

| Group | Methods cover | `VkHost` module |
|---|---|---|
| Device | adapter, device info, features and limits | `vkhost/mod.rs` |
| Buffers | create, destroy, description, address, live buffer address ranges (`buffer_address_generation`, `buffer_address_ranges`), map, unmap, host memory import | `vkhost/mod.rs` (`BufferTable`), `buffer_addresses.rs` |
| Textures and views | create, destroy, description, views | `vkhost/textures.rs` |
| Descriptors | heaps, writes, copies, `descriptors_written` | `vkhost/heaps.rs`, `vkhost/records.rs` |
| Pipelines | root signatures, graphics and compute pipelines | `vkhost/roots.rs`, `vkhost/shaders.rs`, `vkhost/pipelines.rs` |
| Mesh bring-up, device-free checks, pipelines and draws (RFC 0014 H2, H3) | `VkHost::mesh_limits`, `VkHost::check_mesh_pipeline`, `HostGpu::{create_mesh_pipeline, create_mesh_pipeline_ex, draw_mesh_tasks, draw_mesh_tasks_indirect}` | `context.rs` (`MeshLimits`), `vkhost/mesh.rs`, `vkhost/shaders.rs`, `vkhost/pipelines.rs` (`FirstStage`), `vkhost/draws.rs` |
| Queries and timestamps | create/destroy query heap, reset, begin/end, resolve, write timestamp | `vkhost/queries.rs`, `vkhost/mod.rs` |
| Command lists | begin, end, reset, barriers, global barriers, copies, clears, render passes, binds, draws, dispatches | `vkhost/commands.rs`, `vkhost/draws.rs`, `vkhost/execution.rs` |
| Fences and submission | fences, `submit`, `wait_fence`, `wait_idle` | `vkhost/commands.rs`, `vkhost/mod.rs` |
| Swapchain | create, info, acquire, present, resize, destroy | `vkhost/swapchain.rs`, `vkhost/present.rs` |

The 34 default methods are the growth surface ([RFC 0009](rfc/0009-hostgpu-api-growth.md),
[RFC 0010](rfc/0010-hostgpu-execution.md), [RFC 0012](rfc/0012-typed-buffer-views-extended-samplers.md),
[RFC 0013](rfc/0013-bindless-descriptor-heap-roots.md), [RFC 0014](rfc/0014-mesh-shaders.md)). Each fallible one answers
`GpuError::Unsupported("<capability>")` until a host overrides it and sets the
matching `Features` flag; the two destroys among them (`destroy_query_heap`,
`destroy_tile_pool`) default to a no-op (`host_memory_import_alignment` defaults to `None`):

| Capability | `Unsupported` name | `Features` flag | Implemented by |
|---|---|---|---|
| Indirect draws & dispatches (`draw_indirect`, `draw_indexed_indirect`, `dispatch_indirect`) | `"indirect draws"` | `indirect_draws` | `VkHost` (`vkhost/mod.rs`, `vkhost/draws.rs`) |
| Multi & GPU-counted indirect dispatch (`dispatch_indirect_ex`) | `"indirect dispatch multi"` / `"indirect dispatch count"` | `indirect_dispatch_multi`, `indirect_dispatch_count` | `VkHost` (`vkhost/mod.rs`, `vkhost/pipelines.rs` `ClampDispatchPipeline`) |
| Queries (`create_query_heap`, `reset_queries`, `begin_query`, `end_query`, `resolve_queries`) | `"queries"` | `queries` | `VkHost` where `occlusionQueryPrecise` is supported (`vkhost/queries.rs`) |
| Timestamps (`create_query_heap(Timestamp)`, `write_timestamp`, `resolve_queries`) | `"timestamps"` | `timestamps` (`timestamp_frequency`) | `VkHost` where `timestampValidBits > 0` (`vkhost/queries.rs`) |
| Mesh shaders (`create_mesh_pipeline`, `create_mesh_pipeline_ex`, `draw_mesh_tasks`, `draw_mesh_tasks_indirect`; RFC 0014 H1) | `"mesh shaders"` | `mesh_shaders` | `VkHost` on a device that meets the floor (RFC 0014 H3, [section 12.4](rfc/0014-mesh-shaders.md)) |
| Sparse resources | `"sparse resources"` | `sparse_resources` | no host |
| Reserved textures (`create_reserved_texture`, `texture_tiling`, tile pools, tile mappings, `sparse_memory_stats`, `sparse_timing_stats`; RFC 0009 section 4.5) | `"sparse textures"` (`"sparse resources"` from a host that has no sparse resources at all) | `sparse_textures` | `VkHost` where `sparseBinding`, `sparseResidencyImage2D`, `residencyNonResidentStrict` and a queue family that binds sparse memory are offered (`vkhost/sparse.rs`); `MockHost` (opt-in via `with_sparse_textures`; it times nothing and leaves `sparse_timing_stats` to the default) |
| Global barriers | `"global barriers"` | `global_barriers` | `VkHost` (`vkhost/execution.rs`) |
| Memory commands | `"memory commands"` | `memory_commands` | no host |
| Value waits | `"value waits"` | `value_waits` | no host |
| Selective depth/stencil clears (`clear_depth_stencil_planes`) | `"selective depth/stencil clears"` | `selective_depth_stencil_clears` | `VkHost` (`vkhost/mod.rs`, `vkhost/draws.rs`) |
| View component mapping (`create_texture_view_mapped` with a non-identity `ComponentMapping`; sampled views only) | `"view component mapping"` | `view_component_mapping` | `VkHost` unless the portability subset lacks `imageViewFormatSwizzle`; on the A8 fallback path alpha reads the red byte and the colour channels read zero |
| Sampler mirror-once (`AddressMode::MirrorOnce`) | `"sampler mirror once"` | `sampler_mirror_once` | `VkHost` where `samplerMirrorClampToEdge` is supported |
| Extended samplers (`SamplerDescEx`, `create_root_signature_ex`; RFC 0012 SX1) | `"extended samplers"` | `extended_samplers` | `VkHost` where RFC 0005's set 0 exists (descriptor-buffer or legacy update-after-bind backend, RFC 0023) |
| Sampler reduction (`Min` / `Max`; RFC 0012 SX2) | `"sampler reduction"` | `sampler_reduction` | `VkHost` where `samplerFilterMinmax` and `filterMinmaxImageComponentMapping` are supported |
| Sampler custom border colours (RFC 0012 SX3) | `"sampler custom border colour"` | `sampler_custom_border_colors` (`max_custom_border_colors`) | `VkHost` where `customBorderColors` and `customBorderColorWithoutFormat` are supported |
| Typed buffer views (`Descriptor::Buffer` with `format`; RFC 0012 TV3) | `"typed buffer view"` | `typed_buffer_views` | `VkHost` (`vkhost/heaps.rs`) |
| Buffer counters (`Descriptor::CountedBuffer`: the counter address is in words 4-5 of the buffer record) | `"buffer counter"` | `buffer_counters` | `VkHost` (`vkhost/heaps.rs`) |
| Stencil reference (`set_stencil_reference`; state is `DepthState::stencil`) | `"stencil reference"` | `stencil_reference` | `VkHost`; `MockHost` records the state and answers the name |
| Depth bounds (`set_depth_bounds`; enable is `DepthState::depth_bounds_test`) | `"depth bounds"` | `depth_bounds` | `VkHost` where core `depthBounds` is supported; `MockHost` records the enable and answers the name |
| Blend factor (`set_blend_factor`; `BlendFactor::Constant*`) | `"blend factor"` | `blend_factor` | `VkHost` (`vkhost/mod.rs`, `vkhost/pipelines.rs`) |
| Dual-source blend (`BlendFactor::{Src1,OneMinusSrc1}*`) | `"dual source blend"` | `dual_source_blend` | `VkHost` where `dualSrcBlend` and `maxFragmentDualSrcAttachments > 0` |
| Depth bias clamp (`DepthBias::clamp`) | `"depth bias clamp"` | `depth_bias_clamp` | `VkHost` where `depthBiasClamp` is supported |
| Sparse render targets (`begin_render_pass_ex` with `None` colour holes) | `"sparse render targets"` | `sparse_render_targets` | `VkHost` (`vkhost/mod.rs`, `vkhost/draws.rs`) |
| Graphics subgroup-size pinning (`create_graphics_pipeline_ex`) | `"subgroup size"` | — (checked against device `SubgroupCaps`; explicit or RFC 0024 exact default-width fallback) | `VkHost` (`vkhost/mod.rs`, `vkhost/shaders.rs`) |
| Separate depth/stencil layouts (`TextureAspect::{Depth, Stencil}` barriers) | `"separate depth/stencil layouts"` | `separate_depth_stencil_layouts` | `VkHost` where `separateDepthStencilLayouts` is supported |
| Conservative rasterization overestimate (`RasterState::conservative_raster`) | `"conservative rasterization"` | `conservative_rasterization` | `VkHost` where `VK_EXT_conservative_rasterization` is offered; `MockHost` refuses and answers the name |
| Fragment shader barycentrics (`FragmentBarycentricKHR` / `BaryCoordKHR`) | `"fragment shader barycentric"` | `fragment_shader_barycentric` | `VkHost` where `VK_KHR_fragment_shader_barycentric` is offered; `MockHost` reports `false` |
| Descriptor heap roots (`RootParameter::{ResourceHeap, SamplerHeap}`, `set_descriptor_heaps`; RFC 0013 HR1) | `"descriptor heap roots"` | `descriptor_heap_roots` | `VkHost` (`MockHost` answers the name) |
| Host memory import (`host_memory_import_alignment`, `import_host_buffer`) | `"host memory import"` | — (`host_memory_import_alignment()` returns `Option<u64>`) | `VkHost` where `VK_EXT_external_memory_host` is supported |
| Persistent host pointer & ReBAR (`buffer_host_ptr`, `MemoryClass::DeviceHostCoherent`) | `"buffer_host_ptr"` / `"device-local host-coherent memory unavailable"` | `device_host_coherent_buffers` (`device_host_coherent_heap_bytes`) | `VkHost` (`vkhost/tables.rs`, `resources.rs`) where the device exposes `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT`; `MockHost` (opt-in via `with_device_host_coherent`) |

The required set is frozen: a new capability is a set of default methods, never
a change to an existing signature.

### 3.2 Ids

Every object is an `Id<Tag>` (`handle.rs`): a 32-bit slot index and a 32-bit
generation, with a marker type so a texture id cannot be passed where a buffer
id is expected. A host bumps the generation when it reuses a slot, so a stale id
answers `GpuError::InvalidHandle` instead of naming the slot's new occupant. A
slot whose generation reaches `u32::MAX` is never reused
(`vkhost/commands.rs`, `Registry`).

### 3.3 Errors

`GpuError` (`error.rs`) is a plain enum with static reasons. A host that cannot
express a request refuses it; nothing is approximated.

| Variant | Meaning |
|---|---|
| `OutOfMemory` | the device could not satisfy an allocation |
| `DeviceLost` | the device was removed, reset or lost |
| `InvalidHandle` | the id was never minted, was destroyed, or is stale |
| `InvalidArgument(what)` | well-formed arguments that break a named rule |
| `Unsupported(what)` | the device or this API version cannot express the request |
| `OutOfRange` | a value outside what the resource or device allows |
| `Timeout` | a wait did not reach its value in time |
| `SurfaceLost` | the presentation surface went away |
| `OutOfDate` | the swapchain no longer matches its surface |
| `HostClosed` | the host was shut down by its owner; the device is fine |

`VkHost` runs `MockHost`'s checks first, in the mock's order and with the mock's
reason strings, and only then its own Vulkan-specific refusals. Two hosts
therefore refuse the same bad call the same way, which is what lets one trace
replay on both.

### 3.4 Contract oracles

Two test-support libraries ship inside the API crate, so a host in another crate
is held to the same rules as the mock.

- **Conformance** (`conformance.rs`). A table of 47 cases, each run on a fresh
  host. 35 are `Contract` cases, which check what the trait documents and run on
  every host. 12 are `MockPolicy` cases, which check validation the trait leaves
  to the host and run only against `MockHost`. `conformance_with_counters` is
  the exact profile for the mock; `conformance_with_fixtures` is the portable
  profile for a real host, which supplies valid shaders and its own window
  through `conformance::Fixtures`.
- **Trace** (`trace/`). `RecordingHost` wraps any host, forwards every call and
  records the ones the schema covers as JSONL: one header line, then one
  operation per line with its expected outcome. A call outside the schema is
  still forwarded, and the trace then ends in `TraceError::Unrecordable`
  instead of being written with a gap. `TracePlayer` replays the script on another host by logical
  id and reports the first divergence. A capability the target lacks is
  `Report::Skip`, never a pass. A trace is written by a script such as
  `trace::fixture::buffer_copy`; it holds no handle values, addresses,
  timestamps or title data. The schema today covers the buffer path.

## 4. Shader backend

`gfx10-spv` turns GFX10.3 (RDNA2) machine code into SPIR-V 1.6. The opcode
tables span the GFX10 family; the emitter targets the console's GFX10.3 ISA.

### 4.1 Stages

```mermaid
flowchart TB
    bytes["code bytes"]
    hand["Io, RootBlock, SgprBinding<br/>built by the caller"]

    subgraph build["ir::build"]
        direction TB
        decode["gfx10::decode<br/>follow control flow from offset 0"]
        leaders["block leaders"]
        unspill["unspill"]
        effects["effects<br/>register reads and writes"]
        split["split_irreducible"]
        rename["rename to SSA"]
        decode --> leaders --> unspill --> effects --> split --> rename
    end

    program["Program"]

    subgraph emitters["spirv"]
        direction TB
        skeleton["emit<br/>block structure only"]
        ioemit["emit_io<br/>one block"]
        plan["cfg::plan"]
        stage["emit_stage<br/>emit_compute*, emit_vertex_root*<br/>emit_fragment_root*, emit_mesh_root*"]
        plan --> stage
    end

    module["SpirvModule<br/>words and reflection"]
    err["ShaderError"]

    bytes --> decode
    rename --> program
    program --> skeleton
    program --> ioemit
    program --> plan
    hand --> ioemit
    hand --> stage
    skeleton --> module
    ioemit --> module
    stage --> module
    build -. "Isa, Unsupported" .-> err
    emitters -. "Unsupported, Malformed" .-> err
```

- **`ir::build(code, wave64, vgprs)`** (`ir.rs`) is the only entry a caller
  needs for decoding: it calls `gfx10::decode` itself. The decoder follows
  control flow from offset 0 instead of sweeping linearly, because compilers put
  constant tables after the program, and it resolves the
  `s_getpc_b64 ... s_setpc_b64` far-jump idiom (`gfx10/mod.rs`).
- **The IR is one `Inst` per machine instruction.** Nothing is raised: an
  instruction keeps its opcode name, machine words and decoded fields. SSA is
  over register dwords, so a 64-bit address is two values. SCC, M0 and EXEC are
  explicit reads. `unspill` rewrites scalars the compiler parked in VGPR lanes
  as scalar moves with codes from `PARKED` (128) up, which no machine word can
  hold.
- **`cfg::plan`** (`cfg.rs`, crate-private) is called only by the
  `emit_stage` family (`spirv/emit_stage/mod.rs`: `emit_compute*`,
  `emit_vertex_root*`, `emit_fragment_root*`, `emit_mesh_root*`). It turns a reducible CFG
  into SPIR-V's structured form: a selection merge per diamond or `if`, one
  synthetic continue block per loop, and a synthetic entry block when block 0 is
  a loop header. It emits nothing and refuses shapes it cannot nest. A loop header
  that is also a selection (its conditional chooses between two body blocks)
  gets a second label for the conditional (`Plan::header_body`), because one
  block cannot hold both `OpLoopMerge` and `OpSelectionMerge`. A loop whose
  one outside successor is also reached from outside the loop gets a synthetic
  merge block (`Plan::merges`) in front of it: every exit branches there, it
  branches on, and a phi in the successor names it for the loop's edges. A
  loop with several outside successors gets the same synthetic merge for
  every exit, with a selector phi and a dispatch selection from it to the
  successors (#349). A selection whose arms never reconverge at a real
  block gets the analogous synthetic merge in front of the virtual exit
  (#369): region end blocks that may branch to it as a structured exit do
  so instead of returning and it returns with no phis; end blocks inside
  an inner selection, a loop body or a dispatch arm keep their own return.
  `emit` and `emit_io` do not call it: `emit` writes one label per block and
  only unconditional jumps between them, and `emit_io` takes exactly one block.
- **`io::Io`** (`io.rs`) is a model the caller fills in by hand: which `Value`
  is a thread id, which export is a colour target. Deriving it from a shader
  container is the runtime's job; no parser for one exists here.
- **Opcode names are the key across every layer.** `gfx10/opcodes.rs` maps
  (encoding, opcode) to AMD's name; operand widths, control flow, register
  effects and the emitters all match on that name. Supporting an instruction
  means checking each layer.

### 4.2 Entry points

All are in `gfx10_spv::spirv` (`spirv/mod.rs`, `spirv/emit_stage/{compute,graphics,mesh}.rs`).

| Entry point | Inputs | Control flow | Used for |
|---|---|---|---|
| `emit(program, stage)` | `Program`, `Stage` | block structure only; refuses any block with instructions, phis or a conditional exit | the module skeleton |
| `emit_io(program, io, stage)` | plus `Io` | one block | literal moves, `v_add/sub/mul_f32`, colour exports; logical addressing |
| `emit_compute(program, io, push_dwords, local_size)` | plus push size and `LocalSize` | `cfg::plan` | compute with SGPRs `s0..s{push_dwords-1}` as a flat `u32` push block |
| `emit_compute_with_lds(.., lds_bytes)` / `emit_compute_with_initial_round` / `emit_compute_with_options` | plus LDS allocation and optional `EmitOptions` | `cfg::plan` | compute with `Workgroup` array ([RFC 0007](rfc/0007-lds-dpp.md)), custom `FP_ROUND`, or `EmitOptions` |
| `emit_compute_root` / `emit_compute_root_with` | plus `RootBlock`, `SgprBinding`s, and optional `EmitOptions` | `cfg::plan` | compute whose push block is an [RFC 0008](rfc/0008-root-signature-addressing.md) root signature ([section 5.1](#51-the-root-block)) |
| `emit_vertex_root` / `emit_vertex_root_with` / `emit_vertex_root_with_options` | plus `RootBlock`, `SgprBinding`s, `VertexOptions`, optional `ParamWidths` and `EmitOptions` | `cfg::plan` | root-signature vertex shaders (`VertexIndex`/`InstanceIndex`/attributes, `flip_y`, `exp pos0..pos3`/`param*`) |
| `emit_fragment_root` / `emit_fragment_root_with` / `emit_fragment_root_with_options` | plus `RootBlock`, `SgprBinding`s, optional `ParamWidths` and `EmitOptions` | `cfg::plan` | root-signature fragment shaders (`v_interp_*`, `s_wqm_*`, `OpDemoteToHelperInvocation`, implicit-LOD sampling, `exp mrt*`/`mrtz`) |
| `emit_mesh_root` / `emit_mesh_root_with` / `emit_mesh_root_with_options` | plus `RootBlock`, `SgprBinding`s, `MeshShape`, `MeshOptions`, optional `ParamWidths` and `EmitOptions` | `cfg::plan` | root-signature mesh shaders (`MeshEXT`, `s_sendmsg`, LDS/`s_barrier`, late-elected arms, [RFC 0014](rfc/0014-mesh-shaders.md)) |
| `emit_address_probe()` | none | none | a fixed scaffold module that loads and stores through a raw address; not a translation |

`emit_compute` delegates to `emit_compute_with_lds` with `lds_bytes = 0`; the `*_with_options` entry points are the recommended public surface in `v0.1.0-alpha.2` (alongside `emit_compute_root_with`).

### 4.3 Errors

`ShaderError` (`lib.rs`) carries static strings and never allocates.

| Variant | Raised by | Meaning |
|---|---|---|
| `Isa { offset, reason }` | `gfx10::decode`, `ir::build` | the bytes are not a valid program: a size that is not a multiple of 4, a branch into the middle of an instruction or a block |
| `Unsupported { offset, what }` | `ir::build`, `cfg::plan`, every emitter that takes a `Program` | valid code this backend does not translate yet; `what` is a stable name tests assert on |
| `Malformed(reason)` | `cfg::plan`, the emitters, `RootBlock` validation | an input that is not a well-formed request (an empty program; a caller's `RootBlock` that overlaps, is unaligned or is too small) or a broken emitter invariant (a body literal the pre-pass did not register) |
| `NotDxbc` | nothing in this repository | reserved for a container parser that lives outside it |

**No emitter returns a partly translated module.** A caller that gets
`Unsupported` can fall back to another path for that shader; a caller that gets
`Ok` has a complete module.

### 4.4 What a module reports

`SpirvModule` (`spirv/mod.rs`) is the words plus what a host cannot cheaply
recover from them:

| Field | Meaning |
|---|---|
| `words` | the module |
| `texture: Option<TextureReflection>` | present when the module declares the fixed texture set; says which of its three arrays it uses |
| `required_subgroup_size: Option<u32>` | the exact wave width a wave-state module needs (32 or 64); `None` for a lane-local module |
| `lds_array_bytes` | the `Workgroup` array size in bytes; 0 when the module declares no LDS |
| `uses_subgroup_shuffle`, `uses_subgroup_ballot`, `uses_subgroup_vote`, `uses_subgroup_arithmetic` | which subgroup operations the module emits |

The push-constant block is not a field: it is declared inside the words. On the
concrete layer `ComputePipeline::new` takes the reflection values as arguments
and checks them against the device (`pipeline.rs`, `context.rs`). `VkHost`
takes only words and scans them itself.

#### 4.4.1 Subgroup-size plans (RFC 0024)

An exact subgroup width requested by a wave-state module is decided by one pure
predicate in `context.rs` (`plan_subgroup_size`, exposed through
`Features::subgroup_size_plan` and `Context::compute_subgroup_size_plan[_ops]`)
shared with `VkHost` (`vkhost/shaders.rs`, `vkhost/mesh.rs`):

- **Explicit** (`SubgroupSizeMode::Explicit`): when `subgroupSizeControl` is
  enabled and the stage is in `requiredSubgroupSizeStages`, the pipeline chains
  `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` with the requested
  width; range, stage, operation, `computeFullSubgroups` and `02756`/`02757`
  checks are unchanged. `Context::require_compute_subgroup_size[_ops]` remain
  `Result<()>` wrappers over the additive
  `Context::compute_subgroup_size_plan[_ops] -> Result<SubgroupSizePlan>`.
- **Default-width fallback** (`SubgroupSizeMode::DefaultWidthFallback`): only
  when explicit stage control is unavailable, and only when the power-of-two
  requested width exactly equals the device's reported default `subgroupSize`,
  the stage and required subgroup operations (with `subgroupBroadcastDynamicId`
  where needed) are supported, and for mesh `computeFullSubgroups` holds and X
  is a multiple of the default width (`VUID-...-flags-02759`). The
  required-size structure is omitted and `ALLOW_VARYING_SUBGROUP_SIZE_BIT` is
  never set. Compute/vertex/fragment never set `REQUIRE_FULL_SUBGROUPS`; mesh
  keeps it in fallback while dropping only the explicit `02756` product bound.
  Any other width (16 or 64 on a 32-wide default device, for example), default
  `0`, missing stage/ops or a workgroup violation is a named refusal
  (`SubgroupSizeRefusal`). Workgroup constraints are enforced when a module
  `LocalSize` is supplied; `Context`'s compute capability check has none, while
  `VkHost` and the mesh checks always enforce them. Explicit requests whose
  module declares no subgroup operations keep their prior behavior and do not
  gain a subgroup-stage gate.

Why exact-width only: a wave-state module's EXEC and ballot model needs the
console wave width; accepting a different width could split or merge the wave.
**SPIR-V 1.6 caveat:** Gantry emits SPIR-V 1.6, so a stage created without the
required-size structure still permits varying subgroup sizes within
`[minSubgroupSize, maxSubgroupSize]`. The fallback is spec-exact when that range
is a singleton; on a wider range such as MoltenVK's `4..=32` with default `32`
it relies on the implementation honoring its advertised default width (the
hardware validation evidence is on Apple Silicon). It is not general
subgroup-size pinning without `requiredSubgroupSizeStages`, and documentation
must not claim otherwise.

#### 4.4.2 Compiler epochs

`gfx10_spv` exports two `u32` semantic epoch constants from both `spirv` and
the crate root: `SPIRV_COMPILER_EPOCH` and `SPIRV_BVH_EPOCH`. Bump
`SPIRV_COMPILER_EPOCH` for any change that can alter a `SpirvModule`'s emitted
words or derived fields under default `EmitOptions` (IR/CFG/ALU/memory/stage
lowering, or refusal-to-success changes), and bump `SPIRV_BVH_EPOCH`
additionally when `BvhMode::{StubMiss, Software}` lowering changes; host-only,
doc-only, test-only, and refusal-message-only changes bump neither. Downstream
caches must never use an epoch as a standalone key: always combine it with the
input shader bytes, `Io`, `RootBlock`/bindings, wave/local-size/LDS parameters,
and all `EmitOptions` values. `crates/gfx10-spv/src/spirv/tests/epoch.rs` pins
golden FNV-1a-64 digests across representative stages and BVH modes to catch
unbumped semantic drift.

### 4.5 How the writer is ordered

The `Writer` appends words in call order with no per-section buffers, so
SPIR-V's required layout (capabilities, extensions, memory model, entry point,
execution modes, decorations, types and constants, functions) is the order of
the calls. An emitter that declares constants therefore collects them in a
literal pre-pass before the body (`emit` declares none and has no pre-pass). Ids
are reserved before their definitions. Opcode and enum numbers are literal
constants; there is deliberately no SPIR-V crate.

### 4.6 Arithmetic coverage and known deviations

The ALU emitter (`spirv/alu_spec.rs`, `spirv/wide.rs`, `spirv/half.rs`, and
`spirv/emit_stage/{alu,wide,half,half_extra}.rs`) lowers scalar and vector
RDNA2 (GFX10.3) arithmetic against the public AMD *"RDNA 2" Instruction Set
Architecture: Reference Guide* (sections 12.1–12.19) and public LLVM AMDGPU
documentation, without raising the Vulkan 1.3 device floor:

- **Scalar 32/64-bit ALU:** integer, bitwise, carry/borrow, shifts, bitfield
  mask/extract (`s_bfe_{u,i}{32,64}`), `s_bitcmp{0,1}_b{32,64}`,
  `s_pack_{ll,lh,hh}_b32_b16`, `s_sext_i32_{i8,i16}`, `s_cmov_b{32,64}`,
  `s_cmovk_i32`, `s_absdiff_i32`, bit counts/scans (`s_bcnt{0,1}_i32_b{32,64}`,
  `s_ff{0,1}_i32_b{32,64}`, `s_flbit_i32{,_b32,_b64,_i64}`),
  `s_bitreplicate_b64_b32`, `s_quadmask_b{32,64}`, and exact `SCC` rules.
- **Vector integer, media, and 64-bit ALU:** 32-bit integer/bitwise/3-op logic
  including `v_xor3_b32`, 24-bit multiplies (`v_mul_hi_{u32_u24,i32_i24}`),
  SAD/MSAD/QSAD/MQSAD (`v_sad_{u8,hi_u8,u16,u32}`, `v_msad_u8`,
  `v_qsad_pk_u16_u8`, `v_mqsad_pk_u16_u8`, `v_mqsad_u32_u8`), `v_lerp_u8`,
  `v_sat_pk_u8_i16`, 64-bit vector shifts (`v_{lshlrev,lshrrev}_b64`,
  `v_ashrrev_i64`), and VOP3B `v_mad_{u64_u32,i64_i32}`.
- **Packed dot products (`emit_stage/alu/dot.rs`):** `v_dot2[c]_f32_f16`,
  `v_dot2_{i,u}32_{i,u}16`, `v_dot4[c]_i32_i8`, `v_dot4_u32_u8`, and
  `v_dot8_{i,u}32_{i,u}4`. Only the 4x8-bit byte forms emit SPIR-V 1.6
  `OpSDot`/`OpUDot` (`OpSDotAccSat`/`OpUDotAccSat` with `clamp`) and declare
  `DotProduct` + `DotProductInput4x8BitPacked` (`shaderIntegerDotProduct`,
  required by Vulkan 1.3); 2x16 and 8x4 forms lower with core 32/64-bit bitfield
  extracts and arithmetic.
- **Floating-point 16/32/64-bit ALU:** portable 32-bit lowerings for scalar and
  packed `f16` (including `v_fmamk_f16`, `v_fmaak_f16`, `v_ldexp_f16`,
  `v_frexp_{mant,exp_i16}_f16`, `v_cvt_norm_{i16,u16}_f16`), single-rounding
  legacy FMA (`v_fma_legacy_f32` VOP3 `0x140`, `v_fmac_legacy_f32` VOP2 `0x006`
  with `0 * x = +0.0`; these and `v_fma_f32` emit `GLSL.std.450 Fma`, which is
  fused on hardware that fuses but which Vulkan does not promise to fuse
  without `VK_KHR_shader_fma`), saturating `v_cvt_{i,u}32_f64` (`NaN -> 0`),
  `v_cmp[x]_*_f64` and `v_cmp[x]_class_f64`, `v_ldexp_f64` and
  `v_frexp_{mant,exp_i32}_f64`, and domain-guarded `v_{sqrt,rsq,log}_f32` /
  `v_{sqrt,rsq}_f64` (omitting all guard instructions when the operand is
  statically proven in range). Modules declare `Float64` only when the shader
  actually executes an `f64` instruction.
- **`NULL` register (`125`):** accepted as a zero-valued scalar source across
  32-, 16-, 64-, and 128-bit operands and as a discarded scalar destination
  while still executing live `SCC` updates.
- **Out of scope / refused by name:** division helpers (`v_div_*`), relative
  SGPR indexing (`s_movrel*`), scalar calls/returns, and unlowered modifiers.
- **Refused mask forms:** `s_xor_b64`, `s_nand_b64`, `s_nor_b64` and
  `s_xnor_b64` into `NULL` in wave32 and partial waves, and `s_wqm_b32` into
  `NULL` in a partial wave, when `SCC` is read. In wave32, a pair whose high
  register holds a mask that a 32-bit write left there is compared with its
  bits; 64-bit mask operations and copies that would take it as the upper lanes
  are refused. Under `Approximate` a 64-bit operation whose result or source is
  a mask takes a pair only when its high register is the upper half of a 64-bit
  mask write, is known to be 0, or holds what the launch left there.

Known arithmetic deviations from RDNA2 hardware:

| Topic | Behavior in `gfx10-spv` | Reason |
|---|---|---|
| **Denormals** | Ordinary `f32`/`f64` arithmetic uses the Vulkan device's default denormal behavior rather than modelling `MODE.FP_DENORM` per op; legacy-flush opcodes (`v_mul_legacy_f32`, `v_fma_legacy_f32`, `v_fmac_legacy_f32`, `v_mad_f32`, `v_mac_f32`, `v_rcp_f32`, `v_rcp_iflag_f32`), opt-in `F32DenormMode::HardwareFtz32`, and software bit-level `f16`/`ldexp`/`frexp` lowerings flush or preserve explicitly. Under `HardwareFtz32` the zero tests of the legacy multiply and multiply-add are float compares, which rely on the device flushing compare operands (the execution mode allows that but does not require it). | SPIR-V `DenormPreserve`/`DenormFlushToZero` execution modes are module-wide and optional on Vulkan 1.3 devices. |
| **Signed zeros in `min` / `max`** | `v_min_f32`, `v_max_f32`, `v_min_f64`, and `v_max_f64` emit `GLSL.std.450` `NMin`/`NMax`, which leave the choice between `-0.0` and `+0.0` unspecified in SPIR-V (RDNA2 orders `-0.0 < +0.0`). Bit-level `v_med3_f32` and `f16` `min`/`max` lowerings preserve `-0.0 < +0.0`. | Avoiding per-op bitcast/select overhead on the common `min`/`max` hot path. |
| **Signed zeros from the multiply-adds** | The sign of a zero result of the legacy multiply-adds and of `v_mad_f32` is the device's: they end in `GLSL.std.450` `Fma` or `OpFAdd`, and do not ask for `SignedZeroInfNanPreserve`. The `fidelity` demo accepts either sign there. `v_mul_legacy_f32` selects its `+0.0` on the bits. | Vulkan leaves the sign of a zero free without that execution mode, which is optional. |
| **`NaN`, infinities and `-0.0` without `SignedZeroInfNanPreserve`** | The guards of `v_{log,sqrt,rsq}` test the operand's bits, the `abs` and `neg` of `f64` sources change the sign bit, and `v_cvt_{i32,u32}_f64` find `NaN` and the infinities in the bits. Elsewhere, among them the clamp of `f64` results and the source modifiers of `v_cvt_f64_f32`, the behaviour for these values is the device's. | The execution mode is optional and module-wide. |
| **`IEEE` mode** | `MODE.IEEE` is not switched dynamically: `clamp` maps `NaN` to `+0.0` and `min`/`max` return the non-NaN operand (`NMin`/`NMax`), matching DX10/non-IEEE shader defaults rather than signaling-NaN propagation. | Vulkan SPIR-V does not expose floating-point exception traps or dynamic `IEEE` mode bits. |
| **Output modifiers (`omod`)** | `omod` (`*2`, `*4`, `*0.5`) lowers as a post-operation `OpFMul`, which can double-round on subnormal or overflow boundaries and does not depend on dynamic `MODE` fields; `omod` on `f16` subnormal-preserving unary ops (`v_rcp_f16`, `v_rsq_f16`, `v_frexp_mant_f16`, `v_sqrt_f16`, `v_log_f16`) is refused by name. | Keeps post-op scaling to one instruction without software floating-point emulation. |
| **`v_fma_mix{lo,hi}_f16` with `f32` sources** | Pure-`f16` inputs take the exact single-rounding `f16_fma_exact` path (`TwoSum` + round-to-odd in `emit_stage/half.rs`). When any input is `f32`, `GLSL.std.450 Fma` rounds once to `f32` and `f32_to_f16_bits` rounds a second time to `f16`, which can differ by 1 ULP when the exact result lands on an `f16` midpoint. | Avoiding double rounding on `f32` inputs without optional `shaderFloat64` requires multi-word Dekker/Veltkamp error-free expansion (`NoContraction` + subnormal scaling) that adds well over 100 SPIR-V words per op. |
| **`v_alignbyte_b32` shift mask** | Uses `S2 & 3` (`S2[1:0]`, 0–3 bytes) matching GCN/CDNA/RDNA3 documentation and GFX10.3 hardware, rather than the Nov 2020 RDNA2 PDF section 12.12 typo `S2.u[4:0]`. | Documented manual erratum (copy-paste from `v_alignbit_b32`). |

### 4.7 Image (MIMG) coverage and known deviations

The MIMG decoder (`gfx10/opcodes.rs`, `gfx10/fields.rs`), IR (`ir/effects.rs`),
and emitter (`spirv/mimg.rs`, `spirv/emit_stage/image/`) lower RDNA2 (GFX10.3)
image instructions against the public AMD *"RDNA 2" Instruction Set Architecture:
Reference Guide* (sections 8.2, 12.16, and Table 44), Vulkan 1.3 (§16.8–16.9),
SPIR-V 1.6 (§3.42.10, §3.42.18), and public LLVM AMDGPU (`gfx1030`) documentation:

- **Dimensions:** `1D`, `1DArray`, `2D`, `2DArray`, `3D`, `Cube`, and `CubeArray`
  (dispatched at runtime from T# word 3 `[30:28] == 5` on `dim = 3` and gated by
  `SampledCubeArray`). `2D MSAA` (`dim = 6`) and `2D MSAA Array` (`dim = 7`) are
  refused by name (`"2D MSAA image"`, `"2D MSAA array image"`).
- **Sampling (`image_sample*`) & LOD query (`image_get_lod`):** all combinations
  of `_c`, `_d`, `_cd`, `_l`, `_b`, `_lz`, `_cl`, `_o`, and GFX10.3 `_g16`
  (`0x020..=0x03f`, `0x060`, `0x068..=0x06f`, `0x0a2..=0x0bb`, `0x0e8..=0x0ef`).
  On `Cube`/`CubeArray`, `_o` and `unorm = 1` are refused by name; on `3D`, `_c`
  is refused by name (`"image_sample_c 3d"`). Implicit-LOD forms (`image_get_lod`,
  `_b`, and non-gradient `_cl`) require Fragment; other stages refuse by name
  (`"non-fragment implicit lod"`). Non-Fragment plain `image_sample[_c][_o]`
  lowers to explicit LOD `0.0`.
- **Gather (`image_gather4*`):** `image_gather4`, `_c`, `_l`, `_lz`, `_o`, and
  their combinations on `2D`, `2DArray`, `Cube`, and `CubeArray` (core
  `OpImageGather` / `OpImageDrefGather` for mip 0 with in-range constant offsets;
  portable 4-tap explicit-LOD lowering on `2D`/`2DArray` for non-zero/dynamic
  `_l` or dynamic/out-of-range `_o`). Gather `_b`, `_cl`, `_b_cl`, Fragment
  implicit-LOD gather, `1D`/`1DArray`/`3D` gather, and `image_gather4h` (`0x061`,
  4×1 horizontal gather) are refused by name.
- **Loads, stores, and queries:** `image_load`, `image_load_mip`, `image_store`,
  `image_store_mip` (statically zero mip; non-zero refused), and
  `image_get_resinfo` (including `a16 = 1` across all 7 dimensions). Raw packed
  no-conversion forms (`image_load[_mip]_pck[_sgn]`, `image_store[_mip]_pck`)
  and `image_msaa_load` (`0x080`) are decoded accurately and refused by name.
- **Storage-image atomics (`image_atomic_*`):** all 16 RDNA2 image atomics on
  `1D`, `1DArray`, `2D`, `2DArray`, and `3D` in both 32-bit (`R32ui`, core
  Vulkan 1.3) and 64-bit (`R64ui`, gated on `Int64Atomics` + `Int64ImageEXT`),
  with `glc` controlling return value and `a16` supported. `swap`, `cmpswap`,
  `add`, `sub`, `smin`, `umin`, `smax`, `umax`, `and`, `or`, `xor` emit native
  `OpAtomic*`; `inc`, `dec`, `fcmpswap`, `fmin`, `fmax` lower via portable
  CAS-loop helpers (`emit_stage/image/atomic_cas.rs`) using `OpAtomicLoad` +
  `OpAtomicCompareExchange` and integer IEEE-754 comparisons without requiring
  `Float64` or `VK_EXT_shader_atomic_float*`.
- **Addressing & modifiers:** sequential and non-sequential address (NSA,
  `nsize = 1..=3` including trailing sequential overflow) in exact Table 44 order
  (`offset`, `bias`, `compare`, `ddx`, `ddy`, `coords`, `slice`, `lod`/`clamp`).
  On GFX10.3 (`HasG16`), `a16` (16-bit coords/mip/clamp) and `_g16` (16-bit
  gradients) are independent; both unpack in 32-bit arithmetic with no `Float16`
  or `Int16` capability. `dmask`, `unorm`, `glc`, `dlc`, and `d16` are supported
  where defined; `slc` (`"image slc"`), `r128` (`"image r128"`), `tfe`
  (`"image tfe"`), and `lwe` (`"image lwe"`) are refused by name.

Known MIMG deviations from RDNA2 hardware:

| Topic | Behavior in `gfx10-spv` | Reason |
|---|---|---|
| **Coarse derivatives (`_cd`, `_cd_g16`)** | Lowered identically to `_d` / `_d_g16` via `OpImageSampleExplicitLod` / `OpImageSampleDrefExplicitLod` with `Grad` (sharing the same deduplicated helper). | AMD RDNA2 ISA §8.2 / §12.16 Table 101 defines `_cd` with identical explicit derivative operands while allowing coarse quad-wide LOD evaluation; Vulkan 1.3 §16.8.1–16.8.2 and SPIR-V 1.6 §3.42.10 compute per-invocation LOD from those explicit derivatives, satisfying the explicit-gradient contract. |
| **Residency (`tfe`, `lwe`)** | Refused by name (`"image tfe"`, `"image lwe"`). | Vulkan sparse residency (`OpImageSparse*`) requires optional `shaderResourceResidency` + per-dimension `sparseResidency*` device features not currently queried or bound by `gantry-host`. |
| **MSAA (`dim = 6/7`, `image_msaa_load`)** | Refused by name (`"2D MSAA image"`, `"2D MSAA array image"`, `"image_msaa_load"`). | Binding-0/2 heap slots enforce `sample_count == 1` and `shaderStorageImageMultisample` is not enabled by `gantry-host`. |
| **Cache coherence (`slc`, `dlc`)** | `slc` is refused by name (`"image slc"`) matching global/MUBUF/scratch/SMEM; `dlc` is accepted as an L1-bypass hint. | SPIR-V image operations have no per-instruction system-cache bypass qualifier. |

## 5. Shader ABI

The decision that ties the two halves together is in
[RFC 0004](rfc/0004-shader-memory-addressing.md): **console descriptors are
memory, so a translated shader receives addresses, not bindings.** Every buffer
is created with `SHADER_DEVICE_ADDRESS` (`resources.rs`,
`Allocator::create_buffer`), and a shader dereferences an address with
`OpConvertUToPtr` into the `PhysicalStorageBuffer` storage class.

```mermaid
flowchart LR
    push["push-constant block<br/>the root signature"]
    heap["descriptor heap<br/>plain buffer of records"]
    bufmem["buffer memory"]
    set0["set 0<br/>three runtime arrays"]
    image["image or sampler"]

    push -- "root V#: address and size" --> bufmem
    push -- "table range: address of a record" --> heap
    heap -- "V#: address and size" --> bufmem
    heap -- "T# or S#: word 0 is a slot" --> set0
    set0 --> image
```

A shader reaches a buffer in at most two hops and an image in three. The only
Vulkan descriptor set a translated shader ever declares is the fixed set 0
([section 5.4](#54-the-fixed-texture-set)).

### 5.1 The root block

A `HostGpu` root signature becomes one push-constant block of typed fields
([RFC 0008](rfc/0008-root-signature-addressing.md)). `vkhost/roots.rs`
(`root_layout`) places the fields in parameter order:

| Root parameter | SPIR-V member | Size | Placement | D3D12 cost |
|---|---|---|---|---|
| `Constants { dword_count }` | `dword_count` x `u32` | 4 bytes each | at the current dword | `dword_count` |
| `Cbv`, `Srv`, `Uav` (a root descriptor) | one `uvec4`: a V# | 16 bytes | aligned up to a multiple of 4 dwords | 2 |
| `ResourceHeap`, `SamplerHeap` (RFC 0013) | one `uvec4`: a V#-shaped heap base (address bits 31:0, bits 47:32 with stride 0, size in bytes, zero) the host writes from `set_descriptor_heaps` | 16 bytes | aligned up to a multiple of 4 dwords | 0 |
| `Table { ranges }` | one `uvec2` per range: a 64-bit address, low dword first | 8 bytes each | aligned up to an even dword | 1 |
| static samplers (any number) | one trailing `uvec2`: the S# table address | 8 bytes | after the last parameter | 0 |

Rules, in the order `root_layout` applies them:

1. Each parameter's own rows: a constant block of 0 or more than 64 dwords, an
   empty table, a table that mixes samplers and views, a register range past
   `u32::MAX`.
2. (RFC 0013) A second `ResourceHeap` or a second `SamplerHeap` is
   `InvalidArgument("duplicate heap root")`, after each parameter's own rows
   and before the register rows; a heap root has no register.
3. Register overlap across the whole signature.
4. The D3D12 cost above must not exceed 64 dwords, so a signature this host
   accepts is one a D3D12 host can create (heap roots cost 0, so a signature
   may have more than 64 parameters; `Bound::tables` is indexed by table
   ordinal, not parameter index).
5. The block must fit `maxPushConstantsSize`. A signature that does not fit is
   refused by name; nothing spills into a buffer.

An empty signature still pushes one `u32`, because a push-constant range cannot
be empty. Padding has no member.

Worked example: `Constants(3)`, one root SRV, and a table of two ranges, with a
static sampler.

| Dword | Bytes | Member |
|---|---|---|
| 0-2 | 0-11 | three `u32` constants |
| 3 | 12-15 | padding |
| 4-7 | 16-31 | `uvec4` V# of the root SRV |
| 8-9 | 32-39 | `uvec2` address of table range 0 |
| 10-11 | 40-47 | `uvec2` address of table range 1 |
| 12-13 | 48-55 | `uvec2` address of the S# table |

**Both sides declare the same block.** On the shader side
`emit_compute_root` takes a `RootBlock` with the same field list
(`spirv/root.rs`) and a list of `(SGPR, SgprBinding)` pairs saying which
user-data register holds which part of which field. `TablePtr32` and
`SamplerTablePtr32` are bindings, not fields: they describe a console shader
that carries a table pointer in one 32-bit SGPR, and the emitter resolves loads
through that register onto the field's full 64-bit address. A heap root
(`RootShape::Heap`, `SgprBinding::Heap(HeapBinding)`, RFC 0013 G1) is a
`uvec4` field of the same member type as a root descriptor holding a heap's
address and size in bytes; its binding is one SGPR (`Ptr32`, the low half of a
base pair whose high SGPR the program sets to a constant) or two (`Lo`, `Hi`),
and the only accepted use of the pointer is the base of an `s_load_dword*`.
`emit_stage/heap.rs` gates the load behind a wave-uniform outer branch on
`heap != 0 && size >= 4` (so a zeroed or empty heap field skips the load) and
guards each dword inside that branch via a branchless safe-address select
against the field's size and address wrap, so an index past the heap, a
negative immediate, a zero base, or a size below four bytes reads zeros without
dereferencing unmapped memory. On the host side
`vkhost/shaders.rs` (`Module::check`) compares the module's `PushConstant`
members, by byte offset and type, with the signature's layout and refuses a
mismatch by name.

**The command buffer's block always equals the list's shadow.** Each command
list keeps a CPU copy of the block (`roots.rs`, `RootState`). Binding a pipeline
with a different signature zeroes the shadow, writes the S# table address and
pushes the whole block; each root binding writes its field and pushes exactly
those dwords.

### 5.2 Descriptor records

A descriptor heap on `VkHost` is a plain buffer of console-format records, not
a `VK_EXT_descriptor_buffer` heap (`vkhost/heaps.rs`). A shader-visible heap is
one upload buffer, zeroed at creation and written through its persistent
coherent mapping; a staging heap has no memory and is only a copy source. A
table range's address is `heap address + first * stride`. A heap holds at most
`Features::max_descriptor_heap_size` slots: the device's largest buffer over 32
bytes, and at most 2^22 (4,194,304; RFC 0013 section 17.1), which keeps the
heap root's byte size in a `u32`.

| Heap kind | Stride | Record |
|---|---|---|
| `ConstantBufferView`, `ShaderResourceView`, `UnorderedAccessView` | 32 bytes | V# or T# |
| `Sampler` | 16 bytes | S# |

**V#, a buffer view** (`heaps.rs`, `buffer_record`):

| Word | Content |
|---|---|
| 0 | address bits 31:0 |
| 1 | address bits 47:32 in the low 16 bits; the 14-bit `STRIDE` in bits 29:16 (0 for raw, `1..=0x3FFF` for structured, `texel_bytes` for typed) |
| 2 | `NUM_RECORDS`: byte size when raw, record count (`size / stride`) when structured, texel count (`size / texel_bytes`) when typed |
| 3 | `OOB_SELECT` in bits 29:28 (`0` on host-encoded V#s); for typed views also `DST_SEL` (`0xFAC` with alpha, `0x3AC` with `W = SEL_1` without), 7-bit `FORMAT` code in bits 18:12, and `RESOURCE_LEVEL` (`1`) in bit 24 (`0x0100_0000 \| (code << 12) \| dst_sel`) |
| 4-5 | the counter address of a `Descriptor::CountedBuffer`: bits 31:0 in word 4, bits 63:32 in word 5; zero without a counter |
| 6-7 | zero |

A structured view requires `size % stride == 0` (`InvalidArgument` on both
`MockHost` and `VkHost`), `stride <= 0x3FFF`, and `size / stride <= u32::MAX`. A
typed view follows RFC 0012 section 8's rows 1–9 (`BufferView::check_typed`),
enforcing element alignment (`address % texel_bytes == 0`, allowing 1-byte and
2-byte alignment for sub-4-byte formats), while untyped raw/structured views
enforce 4-byte alignment; an unaligned address, an address above 48 bits, and a
record/byte/texel count above `u32::MAX` are refused by name.

**T#, a texture view** (`texture.rs`, `image_words` / `image_words_shaped`, `heaps.rs`, `texture_record_shaped`):

| Word | Content |
|---|---|
| 0 | the view's slot in the fixed set: an image slot or a storage-image slot |
| 1 | `FORMAT` in bits 28:20 (`0` for float/unorm/snorm/depth, `0x14` = `FORMAT_R32_UINT` for `R32Uint` storage, `0x3C` = `FORMAT_UINT_UNKNOWN` for other uint, `0x05` = `FORMAT_STENCIL_UINT` for stencil-only, `0x15` = `FORMAT_SINT_UNKNOWN` for sint); `width - 1` bits 1:0 in bits 31:30 |
| 2 | `width - 1` bits 13:2 in bits 11:0; `height - 1` in bits 27:14; `RESOURCE_LEVEL` in bit 31 |
| 3 | identity `DST_SEL`, one level, linear `SW_MODE`, and `TYPE` in bits 31:28 (`8` = 1D, `9` = 2D, `10` = 3D, `11` = Cube, `12` = 1DArray, `13` = 2DArray or CubeArray; `0x9000_0FAC` for 2D) |
| 4 | `depth - 1` (3D) or `layer_count - 1` (1DArray, 2DArray, CubeArray) in bits 12:0 (`BASE_ARRAY = 0`); 0 for single-layer 1D, 2D and Cube views |
| 5-7 | zero |

Word 0 is the one field a Vulkan shader cannot use as the console wrote it, so
the host replaces the base address with a slot index and leaves the rest. Which
array the slot indexes depends on the descriptor and the heap:

| Written as | In heap | Word 0 is a slot of |
|---|---|---|
| `Descriptor::Texture` | SRV | binding 0, sampled images |
| `Descriptor::Texture` | UAV | binding 2, storage images |
| `Descriptor::StorageTexture` | SRV or UAV | binding 2, storage images |

**S#, a sampler** (`heaps.rs`, `records.rs`, `vkhost/mod.rs`, `sampler_record_for`): word 0 is a sampler slot in
binding 1, word 1 bit 0 (`SAMPLER_FLOAT_ONLY = 1`) is set when the sampler is incompatible with integer/stencil views (`AddressMode::Border`, `Filter::Linear`, `max_anisotropy > 1`, or `compare.is_some()`), and words 2-3 are zero. When word 1 bit 0 is set and the T# is integer or stencil, `%uint`/`%int` image sample/gather/lod helpers return zero without invoking float-only sampler state on an integer view. The record holds one use of the slot, so the slot
outlives every record that names it. (RFC 0012 SX1) A `Descriptor::Sampler` and a
`Descriptor::SamplerEx` take their slot from one key, the extended description
with its border canonicalised (`roots.rs` `SamplerKey`), so a legacy sampler, its
`from_legacy` form and a custom colour equal to a built-in one share one slot and
one `VkSampler`, and the record is the same four words. (RFC 0012 SX2) The
reduction mode is part of that key (a `Min`, a `Max` and a weighted-average
sampler of one set of filters are three slots) and reaches Vulkan as a
`VkSamplerReductionModeCreateInfo` on the create info; the record is still the
same four words. (RFC 0012 SX3) A custom border colour reaches Vulkan as
`VK_BORDER_COLOR_FLOAT_CUSTOM_EXT` plus a `VkSamplerCustomBorderColorCreateInfoEXT`
with `VK_FORMAT_UNDEFINED` (a sampler meets its image at run time, so the device
needs `customBorderColorWithoutFormat`), chained by the one `vkCreateSampler`
call site; the colour's bits are part of the key. The set counts the custom
samplers it has created and not yet destroyed (`roots.rs` `CustomBorders`),
because a slot let go keeps its `VkSampler` until its submissions complete and
the device limits live samplers; the count is `VkHost::custom_border_samplers`.

### 5.3 What a shader does with them

The emitter's memory rules are defined in [RFC 0004](rfc/0004-shader-memory-addressing.md)
and enforced in `gfx10-spv/src/spirv/emit_stage/memory.rs`. In summary:

- Every physical load and store carries `Aligned 4`.
- A read through a V# is bounds-checked against the size word at run time. An
  out-of-bounds load returns 0 and an out-of-bounds store writes nothing; the
  check is a helper function so it does not split the caller's block.
- A base address of 0 names nothing, as with a null root view in D3D12. A load
  through it returns 0, a store or atomic does nothing and a returning atomic
  gives 0. The base is tested, not the address. This covers every V# access
  whatever its record count, and `global_*` with no SGPR pair.
- Other raw pointer accesses are not tested. `s_load*` stays an inline load. A
  `global_*` SGPR pair takes a lane register, and a zero pair with a whole
  address in that register is a legal way to address memory. A software BVH
  node is skipped only at address 0 itself, because a descriptor base of 0 is
  how a 64-bit node pointer addresses a node absolutely.
- Software BVH traversal can be bounded, against a structure that is not sound
  and would keep a loop running until the device is lost. Both bounds are off
  by default. `EmitOptions::with_bvh_call_limit` counts an invocation's node
  tests and refuses every one past the limit, which then reads nothing; this
  ends a loop that stops when its stack runs empty, not a climb along parent
  links. `EmitOptions::with_bvh_loop_limit` counts, in compute modules, the
  iterations of every loop that holds a node test. Past the limit the
  invocation returns: **it writes nothing further**, so what the program had
  still to store keeps its old content. A program with a barrier or a wave
  ordering operation gets no loop bound, because a wave that waits for the
  returned one would wait for ever; `SpirvModule::bvh_loop_bound` names the
  refusal, or the number of loops that count.
- `EmitOptions::with_loop_limit` (compute only, off by default; `emit_stage/loop_limit.rs`)
  generalizes this guard to every structured loop the emitter builds (including
  loops nested in or heading selection ladders). Each loop carries its own SSA
  `OpPhi` iteration counter that starts at 0 whenever the loop is entered from
  outside and increments by 1 on each back-edge, so sequential and nested loops
  count independently; after `limit` iterations, entry `limit + 1` leaves via
  `OpReturn` without running later stores. Programs outside compute or carrying
  `s_barrier` or a wave ordering operation (`ds_gws*`/`ds_ordered*`) are
  refused by name in `SpirvModule::loop_bound` (`LoopBound::Refused`), because
  returning one wave early can deadlock another waiting at a barrier. Optional
  `EmitOptions::with_loop_limit_report` (`LoopLimitReport`) records hits into a
  caller-named root-constant device address (`OpAtomicIAdd` at `word_offset`
  for the hit count, `OpAtomicUMax` of `ordinal + 1` at `word_offset + 1`).
  When combined with `with_bvh_loop_limit`, traversal loops covered by a
  tighter or equal BVH bound omit the redundant per-entry counter so neither
  limit counts twice.
- A vector load or store under a narrowed EXEC mask is predicated: a masked-off
  lane reads nothing and writes nothing. An `image_load` or explicit-LOD
  `image_sample*` under a narrowed EXEC is accepted only when every dword of its
  T# and S# is wave-uniform (`exec::lane_varying_values`; RFC 0013 G3): masked-off
  lanes then read the descriptor the active lanes read, and the destination write
  is the EXEC select. Other masked image forms are refused by name.
- A non-zero V# `stride` marks a structured buffer (`s_buffer_load` multiplies
  `num_records * stride` in `u64`; `MUBUF` decodes `idxen`/`offen`, `stride`,
  and `OOB_SELECT` bits `29:28` in word 3 for modes 0–3).

### 5.4 The fixed texture set

Images cannot be addresses, so [RFC 0005](rfc/0005-texture-binding.md) defines
one set that every translated texture module declares identically. The numbers
are constants on `TextureReflection`.

| Set 0 binding | Descriptor type | Layout the host writes | Filled by | Read by |
|---|---|---|---|---|
| 0 | `SAMPLED_IMAGE` runtime array (aliased `%float`/`%uint`/`%int`, `1D`/`2D`/`3D`/`Cube` + arrays) | `SHADER_READ_ONLY_OPTIMAL` | `VkHost::image_slot(view)` | `image_load*`, `image_sample*`, `image_gather4*`, `image_get_resinfo`, `image_get_lod` |
| 1 | `SAMPLER` runtime array | not applicable | `VkHost::acquire_sampler_slot(desc)` / `acquire_sampler_slot_ex(desc)`, static samplers | `image_sample*`, `image_gather4*`, `image_get_lod` |
| 2 | `STORAGE_IMAGE` runtime array (aliased `%float Unknown`/`%uint R32ui`/`%uint Unknown`/`%int Unknown`, `1D`/`1DArray`/`2D`/`2DArray`/`3D`) | `GENERAL` | `VkHost::storage_image_slot(view)` | `image_store*`, `image_atomic_*` |

- All three arrays are `PARTIALLY_BOUND`. Slot 0 of each is a sentinel that is
  never handed out; `image_store` guards its write with `exec && slot != 0`.
  (RFC 0013 VH1) The host writes slot 0 when it creates the set: a 1x1
  `R8G8B8A8_UNORM` image of zeros at bindings 0 and 2 and a point/clamp sampler at
  binding 1, so a zero T# or S# read from a heap names a defined descriptor.
  Slots `1..count` of every binding are also filled at creation—and overwritten
  whenever a slot is genuinely freed (after in-flight submissions complete, before
  its view, image, or sampler is destroyed, and before the slot can be allocated
  again, as well as on allocation rollback and host teardown)—with that binding's
  harmless descriptor so a shader that indexes a never-written or stale slot
  cannot fault the device. For image bindings (0 and 2), the harmless descriptor
  is a null image descriptor (`VK_NULL_HANDLE`) when the optional
  `nullDescriptor` feature (`VK_EXT_robustness2` or `VK_KHR_robustness2`) is
  enabled on the device, and the sentinel image view otherwise; samplers have no
  null descriptor and always use the sentinel sampler. On the descriptor-buffer
  backend the harmless descriptor bytes are encoded once at creation, so clearing
  a freed slot is a single 16–64 byte copy with no Vulkan call; on the legacy
  descriptor-set backend it is a single-element `vkUpdateDescriptorSets`.
- (RFC 0023) The set has two backends, chosen by advertised capabilities and
  reported by `VkHost::texture_binding_path()` and `probe`
  (`texture::select_binding`). When `VK_EXT_descriptor_buffer` is enabled the
  set lives in one descriptor-buffer heap (`descriptors.rs`) and pipelines get
  `VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT`, exactly as before. Otherwise,
  when descriptor indexing, runtime arrays, partially-bound, non-uniform
  sampled/storage indexing, storage write without format and both
  `descriptorBinding*UpdateAfterBind` features are enabled, the same layout is
  an ordinary descriptor set (`descriptors::FixedTextureSet`): bindings 0/1/2
  carry `PARTIALLY_BOUND | UPDATE_AFTER_BIND`, the layout carries
  `UPDATE_AFTER_BIND_POOL_BIT`, one set is allocated from one
  `UPDATE_AFTER_BIND` pool, writes are per-slot `vkUpdateDescriptorSets`
  calls, and draws/dispatches bind the set with `vkCmdBindDescriptorSets`
  through the same lock-free `TextureSetBinder` (a raw set handle) using the
  bound pipeline's layout. Legacy pipelines get no descriptor-buffer flag.
  If neither backend's features/limits hold, selection refuses by naming the
  missing feature or limiting field; nothing is approximated. Extended
  samplers, reduction and custom border colours are still properties of set 0
  and stay available on either backend where the device proves them.
- `VkHost` asks for 65,536 sampled-image slots, 2,049 sampler slots and 32,768
  storage-image slots (the floor of RFC 0013 OD-1, approved by the owner, `texture::SlotCounts::BINDLESS`).
  On the descriptor-buffer backend it takes what the device's non-UAB limits
  and descriptor-buffer ranges allow, each array on its own
  (`texture::layout_counts`); the three arrays share one set layout, so a
  larger image array moves the sampler binding along the buffer and an array
  the offsets leave no room for shrinks the arrays before it. On the legacy
  backend `texture::fit_counts_legacy` lowers each array by its per-stage and
  per-set update-after-bind limits, `maxSamplerAllocationCount` and
  `maxPerStageUpdateAfterBindResources`, and caps the total
  `images + samplers + storage_images` by
  `min(maxPerSetDescriptors, maxUpdateAfterBindDescriptorsInAllPools)`
  (`maxPerSetDescriptors` is queried from
  `VkPhysicalDeviceMaintenance3Properties`; MoltenVK 1.4.2 reports 1,212, so
  the legacy budget on Apple M3 Ultra is fitted to roughly 790 / 26 / 396
  rather than the full 65,536 / 2,049 / 32,768). Scaling keeps at least two
  slots per array when the total cap is at least six; selection requires at
  least two slots per array (sentinel plus one usable).
  `VkHost::texture_slot_counts` reads the answer and `probe` prints the
  capabilities, limits, `maxPerSetDescriptors` and shortfalls. The legacy
  layout does **not** preflight with `vkGetDescriptorSetLayoutSupport`:
  MoltenVK 1.4.2 returns `supported = VK_FALSE` when the total equals
  `maxPerSetDescriptors` (1,212) even though `vkCreateDescriptorSetLayout`
  succeeds cleanly. `fit_counts_legacy` enforces every reported limit, create
  is called directly and a failure is mapped to a named error with the binding
  counts and `VkResult`.
- Known MoltenVK 1.4.2 residual gaps outside the fallback binding (RFC 0023
  section 15): cube `image_gather4` returns 0 (`texsample --vkhost`, after cube
  sampling), storage-image `image_atomic_add` old-value semantics differ
  (`texstore`), `texsample --vkhost --heap --scrub` gets #17's named
  `unsupported: sampler lod bias` refusal because the portability subset gate
  reports `samplerMipLodBias = false` (not a fallback bug), `VK_EXT_mesh_shader`
  is absent (`visual_suite --all` mesh scene), and the descriptor-buffer-only
  `edge` case remains DB-only. Hardware validation with headroom passes
  `texload`, `formats --vkhost`, `gfxstage`, `raymarch`, `mubuf --tbuffer
  --vkhost` (39/39 formats), and `texsample --vkhost --heap/--static` with 0
  validation errors; those failures are not hidden or weakened.
- (RFC 0013 VH2) **Scrub on release.** A heap root reads the whole heap, so no
  bound range can be checked: instead the set indexes every heap record that
  holds a T# (`vkhost/scrub.rs`, written by `write_descriptors` and
  `copy_descriptors`, dropped on overwrite and on heap destruction) and, when
  an image or storage-image slot is released, zeroes every record that names
  it. A zero record is the null descriptor (slot 0). The index holds each
  shader-visible heap's mapping and writes it under the texture-set lock, the
  same lock every other write to a heap's records holds.
- A module with no image instruction declares no set at all. A module declares
  only the arrays it uses, but the host layout always holds all three.
- A draw or dispatch whose pipeline declares the set binds the host's selected
  backend (the descriptor-buffer heap at offset 0, or the legacy descriptor
  set with `vkCmdBindDescriptorSets`) before it records (`vkhost/mod.rs`,
  `record_draw`, `dispatch`, through `set_binding`).
- The slot methods are `VkHost` methods, not `HostGpu` ones: on the seam a
  caller reaches a slot only by writing a T# or S# into a descriptor heap, which
  takes the slot on the caller's behalf (`vkhost/records.rs`).

### 5.5 Workgroup memory

LDS is the one other piece of state a module declares: a single flat
`Workgroup` array of `u32`, sized by the console's allocation and capped at
64 KiB ([RFC 0007](rfc/0007-lds-dpp.md)). It has no binding and no descriptor.
Every access is guarded by an index bound and by EXEC.

## 6. `VkHost`

`vkhost::VkHost` implements `HostGpu` over one Vulkan device. It owns a
`Context` and an `Allocator` and has no shutdown call: its `Drop` waits for the
device to idle and releases whatever the caller leaked.

### 6.1 Two halves per feature

Every feature is split into a device-free file that holds the rules and a file
that holds the Vulkan calls. The device-free halves make no Vulkan call, so
their rules are unit-tested without a GPU.

| Feature | Rules (no Vulkan call) | Vulkan calls |
|---|---|---|
| Lists, fences, submission, copy and barrier checks | `commands.rs` | `mod.rs` |
| Textures, views, texture barriers and copies | `textures.rs` | `mod.rs` |
| Root signatures, root state, slot bookkeeping | `roots.rs` | `pipelines.rs` |
| Module scan and checks, the A8 export rewrite | `shaders.rs` | `pipelines.rs` |
| Mesh pipeline limit & subgroup checks | `mesh.rs` | `pipelines.rs`, `mod.rs` |
| Query heaps, occlusion & timestamp checks | `queries.rs` | `mod.rs` |
| Render passes, clears, draw state | `draws.rs` | `mod.rs` |
| Descriptor heaps and record encodings | `heaps.rs` | `records.rs` |
| Scrub index of heap records that name an image slot (RFC 0013 VH2) | `scrub.rs` | `pipelines.rs`, `records.rs` |
| Swapchain planning and image bookkeeping | `swapchain.rs` | `present.rs` |
| Global barriers | `execution.rs` | `mod.rs` |
| A8 path selection | `a8.rs` | `mod.rs`, `pipelines.rs` |

### 6.2 State and locks

`VkHost` shards its registries across a strict lock hierarchy (`vkhost/mod.rs`), always acquired in ascending order:

```mermaid
flowchart TB
    subgraph host["VkHost"]
        direction TB
        l0["0: swapchains (RwLock)<br/>registry; its write lock is each swapchain's external sync"]
        l1["1: lists (RwLock)<br/>registry lookup/insert/remove (dropped before 2)"]
        l2["2: per-list VkListEntry (Mutex)<br/>sorted by id.index() when multiple"]
        l3["3: submission (Mutex)<br/>host timeline, atomic fence planning, pending transitions, non-pool retirements"]
        l3a["3a: sparse (Mutex)<br/>reserved textures, tile pools, the mapping table"]
        l3b["3b: fences (RwLock) and queue_lock (Mutex)<br/>fence registry; vkQueue* and vkDeviceWaitIdle"]
        l4["4: roots (RwLock)<br/>signatures and pipelines"]
        l5["5: heaps (RwLock)<br/>descriptor heaps"]
        l6["6: queries (RwLock)<br/>occlusion and timestamp query pools"]
        l7["7: buffers (RwLock)<br/>BufferTable and GPU VA map"]
        l8["8: textures (RwLock)<br/>TextureTable and views"]
        l9["9: leaf locks (Mutex)<br/>texture_set / clamp_dispatch / pipeline_layouts / command_pools"]
        alloc["Allocator (own internal lock)"]
        ctx["Context (dropped last)"]
    end

    l0 --> l1 --> l2 --> l3 --> l3a --> l3b --> l4 --> l5 --> l6 --> l7 --> l8 --> l9
```

In addition, `timeline_semaphore` + `last_completed` allow lock-free completion polling where a command pool is taken (`begin_command_list` and the host's own lists), where `destroy_command_list` or `reset_command_list` finds a pool waiting, and in `submit`, `texture_binder` (`TextureSetBinder`) binds set 0 lock-free during recording, and atomic invalidation counters (`destroy_epoch`, `buf_destroy_epoch`, `range_epoch`) let `verify_used` skip redundant `O(used)` scans in `O(1)`.

| Level | Lock | Guards | Notes / Vulkan calls while held |
|---|---|---|---|
| 0 | `swapchains` (`RwLock`) | swapchain registry; the write lock is each swapchain's external synchronisation | `vkAcquireNextImageKHR`, `vkQueuePresentKHR` (taking `queue_lock`), `vkDeviceWaitIdle` on resize/destroy |
| 1 | `lists` (`RwLock`) | `CommandListId` -> `Arc<Mutex<VkListEntry>>` map | dropped before acquiring Level 2 |
| 2 | `VkListEntry` (`Mutex`) | per-list recording state, shadow roots, unsubmitted staging | all command buffer recording (`vkCmd*`); concurrent across distinct lists; above `submission` so `submit` validates lists outside `submission` |
| 3 | `submission` (`Mutex`) | host timeline ordering, atomic fence planning/commit, queued initial texture transitions, retired fences/staging/views | `vkQueueSubmit2` (taking `queue_lock`), and `vkDeviceWaitIdle` in `wait_idle`; never held across list validation, resets of the callers' pools, or object destruction. The host's own pool for initial transitions is allocated from and reset under it, keeping its memory |
| 3a | `sparse` (`Mutex`) | reserved textures, tile pools, the mapping table and what is recorded for the next bind | no `vk*` queue call; `fences` and the bind thread's job list are taken under it |
| 3b | `fences` (`RwLock`), `queue_lock` (`Mutex`) | the fence registry; the queue itself | `fences` is held for registry work only; `queue_lock` wraps each `vkQueue*` call and `vkDeviceWaitIdle` |
| 4 | `roots` (`RwLock`) | root signatures and graphics/compute/mesh pipelines | pipeline/layout creation (`create_*_pipeline*`) |
| 5 | `heaps` (`RwLock`) | descriptor heaps and slot records | read-locked on recording/submit, write-locked on create/write/copy/destroy |
| 6 | `queries` (`RwLock`) | occlusion and timestamp `VkQueryPool`s | `vkCreateQueryPool` / `vkDestroyQueryPool` |
| 7 | `buffers` (`RwLock`) | generational buffer table and address index | `import_host_buffer` / `map_buffer` / address lookups |
| 8 | `textures` (`RwLock`) | textures and their views | `vkCreateImageView` / `vkDestroyImageView` |
| 9 | `texture_set` / `clamp_dispatch` / `pipeline_layouts` / `command_pools` (`Mutex`) | set 0 backend, slot bookkeeping & scrub index; lazy GPU-counted indirect clamp pipeline; shared `VkPipelineLayout` cache; the shared `VkCommandPool` set | `command_pools` performs no Vulkan calls while held; a pool has one owner, which resets, reuses, and allocates its buffers |

Consequences worth knowing before changing this code:

- **Concurrent recording and command-pool reuse scale across lists.** `create_command_list`, `begin_command_list`, `end_command_list`, `reset_command_list`, `destroy_command_list`, and recording calls never take `submission`. A list takes a command pool of `(queue_family, CommandListKind)` from `command_pools` for as long as it records, and no two recording lists share one, so recording needs no lock. Idle pools are kept up to a small device-derived count; where one kind has all of it, it gives its oldest up to another. When all buffers of a pool are finished and completed, its next owner resets the pool and reuses those buffers as spares without allocating again (unless spares remain and the pool has not reached `POOL_DRAIN_BYTES` or `POOL_DISCARD_BYTES`). Lists that follow each other need never leave a pool ready to reset, so a pool that has charged `POOL_DRAIN_BYTES` since its last reset (at least `POOL_MIN_LIST_BYTES` per list) is taken by no list until the GPU has finished all of it. A pool is destroyed instead of reused after a very long list or beyond the idle count; device loss destroys the idle ones at once.
- **`submit` holds `submission` only around queue ordering and fence commit.** List lookup, sorted per-list locking, `Ready`/liveness validation, submit-info construction, fence counter pre-queries, `mark_submitted`, pool reclamation, and deferred release all run outside `submission`.
- **`queue_lock` is the queue lock; `submission` orders the host timeline.** Vulkan requires the queue (and `vkDeviceWaitIdle`) and each swapchain to be externally synchronised: `queue_lock` serialises every `vkQueue*` call, the `swapchains` write lock serialises a swapchain, and `submission` keeps host-timeline values reaching the queue in order. Present, resize and destroy drop `submission` around `vkQueuePresentKHR` and `vkDeviceWaitIdle`.
- **`swapchains` sits above `submission`.** An acquire holds the registry write lock across the driver wait and takes `submission` only for the host submission that waits on the acquire semaphore, so nothing that holds `submission` may take `swapchains`.
- **Fences are off the submission lock.** `fence_value` and `wait_fence` copy the semaphore out under the `fences` read lock and release it before they query or wait; `submit` plans and commits its fences under `submission` (`submission` above `fences`).
- **New textures batch their first transition.** `create_texture` and `create_placed_texture` queue `(texture, image, aspect, window, state)` in `Submission::pending_transitions` with a `u64::MAX` `ready`; `submit` records them into one internal command buffer prepended as element 0 of its `vkQueueSubmit2` batch, while `wait_idle`, `destroy_texture` and fenced sparse binds submit that command buffer standalone, then patch each `ready`. A failed record or submit leaves the queue untouched so a later call retries; `destroy_texture` then retires the image against the sentinel (a leak, never a use after free).
- **Pipeline layouts are shared.** `pipeline_layout()` keys on `(stages, push bytes, set layout)` and records `pipeline_layout_create_ns` only on a miss; pipelines never destroy their layout, and `Drop` destroys the cache after every root is released.
- **`wait_fence` waits outside every lock.** It copies the semaphore out under the `fences` read lock, drops it, and calls `vkWaitSemaphores`, so another thread can submit the signal it waits for.
- **An untimed `acquire_next_image` holds the `swapchains` write lock inside the driver** until the presentation engine releases an image; `submit`, `fence_value`, `wait_fence` and texture calls do not wait for it.
- **Deferred objects are released outside `submission`.** `release_due` checks `has_retired()` under shared read locks first (so empty retired queues never take exclusive write locks on `roots`/`heaps`/`queries`/`textures`), collects due objects and scrubs due fixed-set descriptor slots under `submission`, drops `submission`, and only then destroys Vulkan samplers, image views, images, tile pools, and other handles in that order. `destroy_texture` and `destroy_texture_view` retire the image (including a reserved texture's bind gate), its views, and its descriptor slots together at one timeline value under `submission` before calling `release_due`; swapchain resize/destroy detach their images under `submission` before waiting and release due views/slots via `release_due`.
- **Buffer destruction does not race an in-progress `vkQueueSubmit2`.** Buffers remain caller-managed after submission, so `VkHost` does not hold `buffers` across `vkQueueSubmit2`. Instead, a lock-free `SubmitBufferGate` (`vkhost/submit_gate.rs`) brackets `[verify_lists_still_live .. vkQueueSubmit2]` under `submission` with `SeqCst` atomic phase increments; `destroy_buffer` and `destroy_on_unmap` only wait if they actually collide with that window.
- **Device loss is reported once before cleanup touches the device.** Every Vulkan error path routes `VK_ERROR_DEVICE_LOST` through `DeviceLossGate` (`vkhost/loss.rs`), which queries `VK_EXT_device_fault` once before any device cleanup runs (falling back to a one-line report with call site and timeline values when the driver returns no fault info) and holds racing threads for a bounded wait so stderr flushes before they return `GpuError::DeviceLost`.
- **The loss report says what was in flight and what held a fault address.** Alongside the driver's own information:
  - Each submission of command lists is bracketed by `VK_AMD_buffer_marker` writes, with one after each of the first seven lists that is not the last (`vkhost/markers.rs`), so that the report names the submissions that started and did not end, and how many of their lists had. At most 512 submissions are marked at once: one whose place is still taken by an unfinished one goes unmarked, so the report may not name all that were in flight. The writes add no barrier or dependency. `GANTRY_SUBMIT_MARKERS=submits` keeps only the two marks around a submission, `GANTRY_SUBMIT_MARKERS=0` none; the first report line says `markers=on`, `off` or `not available`.
  - Opting in with `GANTRY_SUBMIT_MARKERS=calls` adds per-call markers inside each command list (`vkhost/call_marks.rs`) alongside submission and between-list marks (disabled when submission markers themselves are unavailable). Each recording list leases two 32-bit words from a bounded host-visible ring (`2048` slots, allocated only in this mode and freed at shutdown even after loss): `reached` is written at `TOP_OF_PIPE` before each draw, mesh draw, indirect draw, compute dispatch, or host-internal clamp dispatch with its 1-based call number (legal inside dynamic rendering under `VK_AMD_buffer_marker`'s `renderpass="both"` rule), and `finished` is written at `BOTTOM_OF_PIPE` after it; consecutive same-stage writes to each word are ordered by `vkCmdWriteBufferMarkerAMD`'s own execution and memory dependency on earlier same-stage marker writes with no extra barrier, while the host records `(kind, pipeline_id)` up to 65,536 entries per list. On device loss, each open list prints `[vk-marker]` lines and populates `OpenSubmission::open_lists` with `calls_recorded`, `reached`, `finished`, and up to 32 entries in `(finished + 1)..=reached`, or reports `ring full` / `unavailable` (and `ambiguous` defensively in the slot book if a recorded slot is ever submitted more than once while in flight; `VkHost` lists are one-time-submit); unset, the default path allocates nothing and pays at most one branch per call.
  - Released buffers, and memory blocks and placed heaps live or freed, are remembered in bounded stores (`retired.rs`), so the report can say that an address belonged to something that is gone.
  - Live buffer GPU address ranges — caller buffers, placed buffers, imported host buffers, and host-internal buffers allocated with a device address (descriptor heaps, static sampler tables, staging/scratch buffers, marker rings, and the descriptor-buffer fixed texture set) — are tracked in `buffer_addresses.rs` (a leaf lock with an atomic generation counter) from address query until `vkDestroyBuffer`, and read with `HostGpu::buffer_address_generation` (default `None`) and `HostGpu::buffer_address_ranges` (default generation `0`, empty).
  - Where the device has `VK_EXT_device_address_binding_report` and the loader has `VK_EXT_debug_utils`, every range the driver binds or unbinds is kept (`address_log.rs`), images and driver objects included. `GANTRY_ADDRESS_REPORT=0` turns this off.
  - A caller reads the fault addresses and the open submissions with `HostGpu::lost_device_report`, a default method that answers `None`. `VkHost` keeps the report when the call that found the loss has had its answer and the fault query is done, before it prints anything, so another thread can read it while the report is still being written. While the failing call is still inside the driver there is no report. Either list may be empty: a driver need not give addresses, and a host need not mark submissions.
- **Sparse binds have a thread of their own** (`vkhost/binder.rs`), on a device with sparse textures. It takes no host lock but its queue's, around `vkQueueBindSparse`: `queue_lock` where it binds on the submission queue, otherwise the bind queue's own lock, which `vkDeviceWaitIdle` takes after `queue_lock`. Between calls it holds only its job list. Whatever has to wait for the thread to hand a job over (`submit`, `wait_idle`, `destroy_texture`, a fenced mapping with transitions still queued) lets go of `submission` while it waits and then takes it again (`submission_after_binds`), so no other submission or present stands behind a driver that is slow to take a bind. The thread takes neither `submission` nor `sparse`.
- **A poisoned lock is recovered.** The tables are plain bookkeeping that a panic cannot leave half-updated, so each lock helper recovers the guard instead of propagating poison.

### 6.3 Liveness of what a list recorded

Vulkan invalidates a command buffer when a resource it names is destroyed. A
list therefore remembers what it recorded (`commands.rs`, `Used`):

| `Used` | Recorded by | Live while |
|---|---|---|
| `Buffer`, `Texture` | barriers, copies, indirect arguments, vertex/index buffers | the id resolves |
| `View` | a render pass attachment, a clear | the view exists |
| `Signature`, `Graphics`, `Compute` | a pipeline bind | the id resolves |
| `Range` | `set_descriptor_table` | the heap is alive, every slot in the range is written, and every T#'s view exists |
| `Heap` | `set_descriptor_heaps` | the heap is alive |
| `QueryHeap` | `reset_queries`, `begin_query`, `end_query`, `resolve_queries`, `write_timestamp` | the query heap is alive |

`verify_used` checks the atomic epochs (`destroy_epoch`, `buf_destroy_epoch`,
`range_epoch`) against the list's cached epochs on every recording call, at
`end_command_list`, and at `submit`, rescanning `Used` entries only when a
destroy or descriptor copy has bumped an epoch. A list that names a dead
resource answers `InvalidHandle` until it is reset or begun again.

`Range` is checked against the heap's **current** records, not the ones present
when the table was bound, because the shader reads the heap when the list runs.
A record rewritten to another live view is read as rewritten. A record rewritten
to a view that is then destroyed, a slot a copy emptied, or a destroyed heap
invalidates the recording.

### 6.4 Command list states

```mermaid
stateDiagram-v2
    [*] --> Closed: create_command_list
    Closed --> Recording: begin_command_list
    Recording --> Ready: end_command_list
    Recording --> Closed: end fails in Vulkan
    Ready --> Closed: submit succeeds
    Recording --> Closed: reset_command_list
    Ready --> Closed: reset_command_list
```

`destroy_command_list` is accepted in every state and is not drawn.

- A list is one primary command buffer of a shared command pool. It takes the
  pool when it begins and gives it back when it ends; the buffer is finished
  with once a submission runs it, or the list is reset or destroyed, and the
  pool's next user frees it after the GPU has.
- **`begin` never blocks.** It takes an idle pool, or creates one, and
  allocates a new buffer, so the list's last submission may still run. A
  finished buffer is marked with the host-timeline value of the submission that
  ran it. No buffer is freed, and no pool reset or destroyed, before the
  timeline has reached that value.
- `begin` on a list that is not `Closed` is
  `InvalidArgument("command list is already open")`.
- `end` is refused while a render pass is open.
- `submit` accepts only `Ready` lists and returns them to `Closed`. When a
  submission contains at least one command list, the host appends one
  pre-recorded `record_visible` command buffer at the tail of the submission
  (before `marks.end()` when submission markers are active), making every write
  available and visible to later commands and to the host so a fence wait is
  sufficient before a readback map.

### 6.5 Submission

```mermaid
sequenceDiagram
    participant C as caller
    participant H as VkHost
    participant Q as queue
    participant G as GPU

    C->>H: submit(desc)
    activate H
    Note over H: lock submission, lists (dropped), sorted per-list mutexes
    Note over H: read-lock roots/heaps/queries/buffers/textures; verify_used + plan_fences
    Note over H: any refusal returns here, nothing changed
    Note over H: drop table read locks
    H->>Q: vkQueueSubmit2
    Note over Q: waits and signals of the caller, plus host timeline value N
    H->>H: timeline commit(N), mark lists submitted, drop per-list locks
    H->>H: release_due(completed)
    deactivate H
    H-->>C: Ok
    G-->>Q: signals fence and host timeline
    C->>H: wait_fence(fence, value)
    Note over H: no lock held during the wait
    H-->>C: Ok
```

`Commands::plan` (`commands.rs`) checks the whole submission before anything
changes:

| Check | Refusal |
|---|---|
| no command lists | `InvalidArgument("empty submission")` |
| a list named twice | `InvalidArgument("duplicate command list in submission")` |
| a list that is not `Ready` | `InvalidArgument("command list is not closed")` |
| a list that names a dead resource | `InvalidHandle` |
| a wait for a value above the fence's scheduled value | `InvalidArgument("submission waits on a value that was never signalled")` |
| a signal at or below the fence's scheduled value | `InvalidArgument("fence signal does not advance the fence")` |
| a signal further than `maxTimelineSemaphoreValueDifference` ahead of the counter | `InvalidArgument("fence signal is too far ahead of the fence")` |

- **A fence is one timeline semaphore with the caller's values.** Its
  `scheduled` value is the highest value already promised: the initial value or
  a submitted signal. A wait above it could never return, and a signal at or
  below it would move a timeline semaphore backwards.
- **Each successful submission also signals the host's own timeline** with the
  next value `N`. That value is how the host knows when a pool, a fence or a
  destroyed object is no longer in use.
- **A timeline value is committed only after `vkQueueSubmit2` succeeds.**
  Committing first would leave later waits for a value nothing will ever signal.
- A wait for a value the fence has already reached is left out of the queue
  submission.

### 6.6 Deferred release

An object the host itself may still be using is not released when it is
destroyed; it is retired against a host-timeline value and released once the
timeline passes it.

| Retired object | Retired against |
|---|---|
| a list's pool, on destroy or on a `Fresh` begin | the list's last submission |
| a fence | the last submission that waited on or signalled it |
| a texture, its views and their image/storage slots | `entry.ready.max(last)` (plus the sparse bind gate for reserved textures); scrubbed before views and images are destroyed |
| a standalone texture view and its image/storage slots | the latest submission; scrubbed before the view is destroyed |
| a root signature or pipeline | the latest submission |
| a descriptor heap's buffer | the latest submission |
| a sampler slot or image slot let go | the last submission made before it was let go |
| a staging buffer of a cross-path A8 copy or counted indirect clamp | the submission that ran its list |
| a query pool | the latest submission |

Buffers are not in the table, and a texture is covered only for the host's own
initial transition: the trait's rule is that a caller waits on its fence before
it destroys a buffer or texture its own submission uses
(`gantry-host-api/src/host.rs`, "Lifecycle"). What the host adds is that a
*recorded but unsubmitted* list naming a destroyed resource is refused
([section 6.3](#63-liveness-of-what-a-list-recorded)).

`release_due` is the collector. It runs at the end of `submit` and `wait_idle`,
and on `destroy_texture`, `destroy_root_signature`,
`destroy_graphics_pipeline`, `destroy_compute_pipeline`,
`destroy_descriptor_heap`, `destroy_query_heap`, `resize_swapchain`, and
`destroy_swapchain`. `wait_fence` does not collect.

### 6.7 Swapchain

One image is acquired at a time. Acquire and present each make one small host
submission whose only job is to order the swapchain against the caller's work.

```mermaid
sequenceDiagram
    participant C as caller
    participant H as VkHost
    participant W as swapchain
    participant Q as queue

    C->>H: acquire_next_image
    H->>W: vkAcquireNextImageKHR(binary semaphore A)
    W-->>H: image index i
    H->>Q: vkQueueSubmit2 waiting on A
    Note over Q: first acquire of i also moves it UNDEFINED to PRESENT_SRC
    H-->>C: AcquiredImage, texture id of i

    C->>H: record and submit the frame
    Note over C,H: the caller's barriers move i Present to RenderTarget and back

    C->>H: present(i)
    H->>Q: vkQueueSubmit2 signalling semaphore R of image i
    H->>W: vkQueuePresentKHR waiting on R
    H-->>C: PresentResult
```

- **Why the acquire submission works.** A `vkQueueSubmit2` wait covers every
  command submitted after it on that queue, so the caller's next submission
  follows the acquire without naming the semaphore.
- **Why the present submission works.** A signal covers every command submitted
  before it, so the present waits for the frame's rendering.
- **A failed acquire submission strands nothing.** If Vulkan hands out an image
  and the host submission then fails, the image is kept as `Pending`, and the
  next acquire finishes it instead of asking the driver again. Vulkan never
  holds an image the caller has no id for.
- **A present that never enqueued spends its semaphore.** The slot stays empty
  until a replacement exists, so no retry signals one semaphore twice
  (`swapchain.rs`, `Rendered`).
- **An out-of-date or lost surface still consumes the image.** Only a failure to
  enqueue leaves it acquired.
- **Swapchain images are texture ids the swapchain owns.** Views, barriers,
  clears, passes and copies take them like any texture; `destroy_texture`
  leaves them alone. On them `Present` and `Common` both mean
  `PRESENT_SRC_KHR`. A view must use the image's exact format.
- **Resize and destroy detach images before waiting for the device to idle**,
  because presentation has no fence. Both remove the old swapchain images and
  views from the texture table under `submission` before calling
  `vkDeviceWaitIdle`, so no concurrent submit can validate against them during
  the wait, and check the wait's error (reporting `VK_ERROR_DEVICE_LOST` and
  deferring swapchain destruction to teardown instead of advancing completion
  when a destroy wait fails). A resize builds the new chain over the old one,
  bumps the generation, scrubs/destroys the detached views via `release_due`,
  and destroys the old chain. A resize to zero only marks the swapchain
  minimised.
- **Surface targets are platform-gated** (RFC 0022). `SurfaceTarget::Win32`
  creates its surface with `VK_KHR_win32_surface` on Windows; a Win32 window is
  alive while `IsWindow` says so. `SurfaceTarget::MetalLayer` creates its
  surface with `VK_EXT_metal_surface` (`vkCreateMetalSurfaceEXT`) on macOS; a
  layer is alive while its pointer bits are non-zero (a null layer answers
  `SurfaceLost`, a freed pointer is undefined). A target of another platform
  answers `Unsupported("surface target")`, on create and in `resize_now`.
- **One live swapchain per window or layer.** Each swapchain creates its own
  `VkSurfaceKHR` over the caller's target, as on Win32. MoltenVK retains the
  `CAMetalLayer` for the life of the surface and tracks one active swapchain
  per surface; the caller drops `VkHost`/`Context` (swapchains, surfaces,
  device, instance) before the `gantry_host::macos::Window` that owns the layer.
  `Context.surface` and per-swapchain surfaces are destroyed device-first.
- **macOS drawable sizes are backing pixels.** `macos::Window::pixel_size`
  syncs the layer's `frame`, `contentsScale` and `drawableSize` from the view
  bounds and `backingScaleFactor` on every query and returns `(0, 0)` while
  minimised or hidden. The macOS demos use the platform-neutral
  `display::{backing_pixels, points_for_pixels, frame_action}` rules:
  `Suspend` on zero pixels, `Resize` on an empty or mismatched swapchain, and
  otherwise `Draw`. A zero/minimised drawable never reaches
  `vkAcquireNextImageKHR`; an explicit `resize_swapchain(0, 0)` still marks the
  chain minimised and answers `OutOfDate` on acquire/present.
- A host whose context was opened without a window has no presentation
  extensions and answers `Unsupported("swapchain")`.

### 6.8 Resource states

`VkHost` keeps **no resource state**. As on D3D12, the caller tracks states and
names both sides of every transition; a layout guessed at record time would be
wrong whenever lists run in a different order from the one they were recorded
in.

- A texture barrier takes its old layout from the caller's `before`
  (`barriers.rs`, `Barriers::transition_window`).
- A new texture is moved from `UNDEFINED` into the layout of its
  `initial_state` by a host submission that nothing waits for, so the caller's
  first `before` is true on the queue.
- Copies expect `CopySource` and `CopyDest`; nothing is promoted. A sequence
  that needs a transition between two copies needs the caller's barrier there.
- A render pass is one dynamic-rendering instance. Its attachments must already
  be in `RenderTarget` or `DepthStencilWrite`. A barrier inside an open pass is
  refused by name.
- `global_barriers` ([RFC 0010](rfc/0010-hostgpu-execution.md) section 4) is one
  `vkCmdPipelineBarrier2` with one memory barrier per element that orders
  something. It changes no layout and remembers no resource.

### 6.9 Formats and the two A8 paths

A neutral format maps to exactly one Vulkan format; nothing is substituted. At
creation the format's optimal-tiling features are checked against each
requested usage, and the first usage the device lacks is refused as
`Unsupported("texture format usage: <Format> <usage>")` (`textures.rs`,
`check_format_usage`). A combination that
`vkGetPhysicalDeviceImageFormatProperties2` still rejects is
`Unsupported("texture format")`, and A8 has refusal names of its own.

One exception keeps D3D12's sRGB-with-UAV textures creatable (#328): in an
sRGB/linear pair a usage only a view exercises (sampled, render target,
storage) may come from the partner format
(`check_format_usage_via_partner`), and the image is then created
`MUTABLE_FORMAT | EXTENDED_USAGE` with a `VkImageFormatListCreateInfo` of the
pair (the query carries the same). Every pair image lists both formats. A view
keeps the usages its own format supports, so storage is on the linear view
only, and an sRGB view as a storage record is
`InvalidArgument("storage view in an sRGB format")` on both hosts. When the
query of such an extended image fails with `ERROR_FORMAT_NOT_SUPPORTED`, the
refusal is the named usage (`"texture format usage: R8G8B8A8UnormSrgb
storage"`), not `"texture format"` (`image_query_error`). A view whose own
format supports none of the image's usages (storage and copies only, viewed in
the sRGB format) is `Unsupported("view format")` on `VkHost`, as for a
copy-only texture; `MockHost` keeps no view usage and makes it.

`A8Unorm` is the one format with two representations
([RFC 0011](rfc/0011-neutral-formats-a8.md)). `A8Support::path` decides per
texture at creation, and everything about that texture follows the decision:

| | Native | Fallback |
|---|---|---|
| Image format | `VK_FORMAT_A8_UNORM` (needs `VK_KHR_maintenance5`) | `VK_FORMAT_R8_UNORM`; the byte is the alpha |
| Slot view | the view itself | a second view with components `(ZERO, ZERO, ZERO, R)` |
| Clear | as given | records `(c[3], 0, 0, 0)` |
| Fragment output | as written | the module is rewritten to export `(v.w, 0, 0, v.w)` at that location |
| Blending, storage, multisampling | as the device allows | refused by name |
| Colour write mask (`RenderTargetState::write_mask`) | `colorWriteMask` is every component when the mask has alpha, none when it has not (only the alpha bit has a channel) | the same: every component when the mask has alpha, none when it has not, so the two paths build the same state |

A graphics pipeline holds one Vulkan pipeline per allowed combination of
per-attachment paths (`a8.rs`, `variants`), and a draw binds the one matching
the open pass. A copy between a native and a fallback texture is two buffer
copies through a host-owned staging buffer, because `vkCmdCopyImage` forbids
pairing an alpha format with a colour one.

## 7. The concrete Vulkan layer

Under `vkhost/` sits the layer that predates the trait. `VkHost` is built from
it, and most demos still drive it directly.

| Module | Role |
|---|---|
| `context.rs` | instance, device selection, validation callback, and `Features`: the record of what was enabled |
| `platform.rs` | platform-isolated Vulkan loader discovery (macOS fallbacks beyond `Entry::load`), instance portability enumeration, and headless instance creation shared with `probe` |
| `diagnostics.rs` | device-free required-capability floor (`RequiredCapabilities`) and per-capability `Capability` lines shared by `Context` errors and `probe` |
| `resources.rs` | `Allocator`, `Buffer`, `Image`, and `Retired` |
| `sync.rs` | `Timeline` and the `Frames` ring |
| `barriers.rs` | D3D12 `ResourceState` pairs to stage, access and layout; one `vkCmdPipelineBarrier2` per batch |
| `command.rs` | `CommandList` over a frame slot, with range-checked copies, clears and draws |
| `pipeline.rs` | descriptor sets and `ComputePipeline` for the host's own test shaders |
| `descriptors.rs` | `VK_EXT_descriptor_buffer` heaps and `FixedTextureSet` (descriptor-buffer or legacy update-after-bind fixed set backend, RFC 0023) |
| `texture.rs` | the fixed texture set's layout, backend selection/fit/feature gate and T#/S# encoding |
| `graphics.rs` | a dynamic-rendering graphics pipeline for the demos |

Rules that hold across it:

- **Features are queried into one set of structs and enabled from fresh ones,
  flag by flag.** Passing the queried structs to `vkCreateDevice` would enable
  everything the device supports. A new optional feature gets an explicit enable
  line and a `Features` field, and callers check the field before using it.
- **No wrapper except `Context` and `VkHost` implements `Drop`.** Everything is
  released through an explicit `destroy`, before the context drops and only
  after the GPU is done with it.
- **Validation errors fail a run.** The debug callback counts every error typed
  `VALIDATION`; `Context::finish` returns an error when the count is non-zero.
  Loader messages typed `GENERAL` are not counted. Plain `resources` is the one
  demo that does not make the check ([`demos.md`](demos.md#what-counts-as-a-pass)).
- **Portability bootstrap (RFC 0019, #12).** On Windows and Linux the loader
  path is unchanged (`ash::Entry::load()`). On macOS a failed standard load
  falls back to `$VULKAN_SDK/lib/libvulkan.dylib`, Homebrew `/opt/homebrew`
  and `/usr/local` prefixes (including `opt`/`Cellar` `vulkan-loader` kegs,
  whose versioned Cellar directories are tried newest-first); when none loads,
  the error lists every path tried. When the loader offers
  `VK_KHR_portability_enumeration`, `Context::new` and `probe` enable it with
  `VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR`; loaders without it keep
  their previous instance info. When a device advertises
  `VK_KHR_portability_subset`, `Context::new` enables the extension and chains
  a fresh `VkPhysicalDevicePortabilitySubsetFeaturesKHR` containing only the
  queried supported bits, recorded in `Features::portability_subset`. The host
  fails closed by name for an unsupported portability bit it would rely on:
  multisampled array images, comparison samplers (static and heap descriptors,
  including the creation guard in the texture set), `CONSTANT_ALPHA`/
  `ONE_MINUS_CONSTANT_ALPHA` in colour source/destination blend factors
  (`VUID-VkPipelineColorBlendAttachmentState-constantAlphaColorBlendFactors-04454`
  and `-04455`; constant colour and alpha-slot factors remain permitted),
  image-view format reinterpretation, A8 fallback view swizzle, sampler mip
  LOD bias on both the legacy S# and `VkHost` paths, and minimum vertex stride
  alignment. Strict core requirements (`dynamicRendering`,
  `synchronization2`, `shaderIntegerDotProduct`, `timelineSemaphore`,
  `bufferDeviceAddress`, Vulkan 1.3 / SPIR-V 1.6) are unchanged, and a rejected candidate now names every missing
  required capability in the selection error; there is no fallback to
  `MockHost`.

### 7.1 Memory

`Allocator` suballocates `VkDeviceMemory` blocks so that thousands of small
resources do not run into `maxMemoryAllocationCount`.

| `MemoryKind` | Required properties | Largest shared block |
|---|---|---|
| `Device` | `DEVICE_LOCAL` | 64 MiB |
| `Upload` | `HOST_VISIBLE`, `HOST_COHERENT`; avoids `DEVICE_LOCAL` when another type qualifies | 64 MiB |
| `Readback` | `HOST_VISIBLE`, `HOST_COHERENT`, `HOST_CACHED` | 8 MiB |

- Blocks grow with demand up to the size in the table, and a request larger
  than that gets a block of its own.
- Blocks are kept per (kind, placement). `Placement::Linear` is for buffers and
  `Placement::Optimal` for images; an optimal allocation is padded to whole
  `bufferImageGranularity` pages, so no page ever holds a buffer and an image.
- Host-visible blocks stay mapped for their lifetime. That is why
  `HostGpu::map_buffer` returns a window into an existing mapping and
  `unmap_buffer` has nothing to flush.
- `Allocation` is deliberately not `Copy`: exactly one owner returns it.

### 7.2 The `Frames` ring

`sync::Frames` is N command pools on one timeline semaphore. It is the
submission path of the headless demos that drive this layer directly. Plain
`present` uses neither it nor `VkHost`: it records its own command buffer and
submits with per-image binary semaphores.

```mermaid
sequenceDiagram
    participant D as demo
    participant F as Frames
    participant Q as queue

    D->>F: begin
    Note over F: waits for this slot's last value, then resets its pool
    D->>F: record through CommandList
    D->>F: submit
    F->>Q: vkQueueSubmit2 signalling value N
    Note over F: commits N after the submit succeeds
    F-->>D: N
    D->>F: timeline wait(N)
    D->>D: read back and verify
```

The difference from `VkHost` is that `Frames::begin` **blocks** on the slot's
previous submission, where `VkHost`'s `begin_command_list` never does. A
`HostGpu` caller uses the `VkHost` path; `Frames` remains for the demos written
before it.

Plain `present` uses this raw `ash` loop only on Windows. On macOS both plain
`present` and `present --vkhost` present through `VkHost`'s swapchain over a
`CAMetalLayer` (RFC 0022), using `display::frame_action` for suspend/resize and
a FIFO fallback when a requested present mode (for example Mailbox) is refused
by name.

## 8. Verification

No single oracle can prove a translated shader correct, so each layer has the
check that can actually see its failure.

| Oracle | Where | Proves | Cannot prove | In CI |
|---|---|---|---|---|
| Unit tests | `cargo test --workspace` | decoding, IR, planning, range arithmetic, `MockHost`, every device-free `VkHost` rule | that an emitted module is legal Vulkan SPIR-V, or that a GPU computes the expected value | `linux-lavapipe` (`--release --workspace`) and `windows-check` (`--workspace`) |
| Interpreter tests | `gfx10-spv/src/spirv/tests/` (`scc.rs` is the pattern) | that an emitted module computes the values an ISA reference computes | driver behaviour | same jobs |
| `spirv-val --target-env vulkan1.3` | local, with `GANTRY_SPV_DIR` | that a module is structurally valid | values | no; CI does not require the Vulkan SDK |
| Demos with `--validation` | `crates/gantry-host/src/bin/` | pipeline creation, synchronisation and an exact readback on a real device | anything the demo does not read back | `scripts/linux-validation.sh` on lavapipe |
| Conformance | `gantry-host-api/src/conformance.rs` | that a host keeps the documented contract | that two hosts produce the same results | 24 active device-gated tests in `gantry-host/tests/conformance.rs` (plus `MockHost` in `cargo test`) |
| Trace | `gantry-host-api/src/trace/` | that two hosts produce the same outcomes and readbacks for one script | anything outside the schema, today the buffer path | the buffer-copy trace on `MockHost` and `VkHost`, through the same target |

Two rules follow from the table and are enforced by review:

- **A shader test asserts values, not shapes.** An instruction count or an
  opcode sequence pins one lowering, not the semantics. Refusals are asserted by
  their `Unsupported` name.
- **Where a change can run through the Vulkan host, the proof is a demo
  readback under `--validation`,** with unit tests in support.

### 8.1 The device-gated conformance target

`crates/gantry-host/tests/conformance.rs` needs a device, so a plain
`cargo test` prints `SKIPPED:` and returns. With
`GANTRY_VKHOST_CONFORMANCE=1` a missing device is a hard failure.

On macOS, plain `present` also runs through `VkHost` (RFC 0022), so the
windowed demos exercise the `VkHost` swapchain path in both `present` modes;
`raymarch --window` shares its render loop through a small `WindowOps` trait
between the Win32 and `CAMetalLayer` windows. `present --vkhost` adapts its
readback buffer to the larger of the initial and resized pixel extents.

The file defines 25 `#[test]` functions:

- **24 active device-gated tests** covering the `buffer_copy` trace on
  `MockHost` and `VkHost`, global barriers, neutral formats (RFC 0011),
  extended/BC formats, compressed/uncompressed copies, separate alpha
  blending, vertex formats, compute and graphics subgroup sizes, structured and
  typed buffer views, 3D/sampled/storage dimensions, indirect draws, queries and
  timestamps, selective depth/stencil clears, mirror-once, stencil reference,
  depth bounds, conservative rasterization, read-only depth concurrent
  sampling, fixed-function ex + pipeline cache, and multi/GPU-counted
  `dispatch_indirect_ex`.
- **1 `#[ignore]`d full-suite test** (`vkhost_runs_the_portable_hostgpu_conformance_suite`):
  `draws_match_the_bound_pipeline_sample_count` keeps recording after destroying
  a view an ended pass used, which `VkHost` answers with `InvalidHandle` until
  a destroy-while-recording policy is settled.

### 8.2 CI

`.github/workflows/ci.yml` runs four jobs on GitHub-hosted runners (`ubuntu-24.04`
and `windows-latest`):

| Job | Runner | Runs |
|---|---|---|
| `linux-lavapipe` | `ubuntu-24.04` (Mesa lavapipe) | `cargo test --release --workspace`, then `scripts/linux-validation.sh` |
| `linux-check` | `ubuntu-24.04` | `cargo fmt -p gantry-host -- --check`, `cargo check --workspace --all-targets` (+ `--features wgsl`), `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` |
| `windows-check` | `windows-latest` | `cargo check --workspace --all-targets` (+ `--features wgsl`), `cargo test --workspace` |
| `privacy` | `ubuntu-24.04` | `tools/privacy_scan.py --self-test` and `tools/privacy_scan.py .` |

## 9. Design records

| RFC | Topic | Code it governs |
|---|---|---|
| [0002](rfc/0002-vulkan-host-backend.md) | the Vulkan host plan and the V0-V8 milestones | `gantry-host` |
| [0003](rfc/0003-spirv-backend.md) | the SPIR-V backend and the S1-S8 slices | `gfx10-spv/src/spirv/` |
| [0004](rfc/0004-shader-memory-addressing.md) | addresses instead of bindings; V# decoding | `emit_stage/memory.rs`, `resources.rs` |
| [0005](rfc/0005-texture-binding.md) | the fixed texture set; T# and S# | `texture.rs`, `emit_stage/image.rs`, `vkhost/pipelines.rs` |
| [0006](rfc/0006-wave-state.md) | EXEC and VCC as wave decisions; subgroup size | `emit_stage/wave.rs`, `spirv/exec.rs` |
| [0007](rfc/0007-lds-dpp.md) | LDS, atomics, barriers and DPP | `emit_stage/lds.rs`, `emit_stage/wave.rs` |
| [0008](rfc/0008-root-signature-addressing.md) | root signatures as a push-constant block; heaps as memory | `vkhost/roots.rs`, `vkhost/heaps.rs`, `spirv/root.rs` |
| [0009](rfc/0009-hostgpu-api-growth.md) | growing `HostGpu` by default methods | `gantry-host-api/src/host.rs`, `tests/growth.rs` |
| [0010](rfc/0010-hostgpu-execution.md) | global barriers, memory commands, value waits | `gantry-host-api/src/execution.rs`, `vkhost/execution.rs` |
| [0011](rfc/0011-neutral-formats-a8.md) | exact formats and the two A8 paths | `gantry-host-api/src/resource.rs`, `vkhost/a8.rs`, `vkhost/textures.rs` |
| [0012](rfc/0012-typed-buffer-views-extended-samplers.md) | typed buffer views (TV1, TV2/TV4 shader forms, and TV3 host landed: #278, #374, #410) and extended samplers (SX1, SX2, SX3 landed: #281, #282, #283) | extended samplers: `gantry-host-api/src/descriptor.rs` (`SamplerDescEx`), `pipeline.rs` (`RootSignatureDescEx`), `vkhost/roots.rs` (`SamplerKey`, `check_sampler`), `vkhost/pipelines.rs` (`sampler_info`, `reduction_info`, `custom_border_info`), `vkhost/mod.rs` (`view_supports_reduction`, `custom_border_samplers`), `context.rs` (`sampler_filter_minmax`, `filter_minmax_image_component_mapping`, `custom_border_colors`, `border_color_swizzle_from_image`), `texture.rs` (S# `FILTER_MODE`); typed views: `gfx10-spv/src/spirv/typed_buffer.rs` and `emit_stage/typed.rs` (TV1/TV2/TV4), `gantry-host-api` (`Format::buffer_texel_bytes`, `Features::typed_buffer_views`, `BufferView::check_typed`, `MockHost`), and `gantry-host/src/vkhost/{mod,heaps}.rs` (`typed_buffer_views`, `buffer_record` V# encoding) (TV3) |
| [0013](rfc/0013-bindless-descriptor-heap-roots.md) | bindless descriptor-heap roots (proposed; owner decisions OD-1 and OD-2 approved; HR1 landed: the API; G1 landed: the `gfx10-spv` root field and the guarded SMEM read; VH1 landed: `VkHost`'s heap fields, `set_descriptor_heaps` and slot 0; G2 landed: heap-loaded T#/S#; VH2 landed: slot budgets and scrub on release): a heap base as a root field, a guarded SMEM record read, `set_descriptor_heaps` | `gantry-host-api/src/{pipeline,host,device}.rs`, `tests/heap_roots.rs` (HR1); `gfx10-spv/src/spirv/{root.rs,emit_stage/heap.rs}`, `spirv/tests/heap.rs` (G1); `gantry-host/src/vkhost/{roots,records,draws,commands,pipelines}.rs` (VH1); `gantry-host/src/{texture.rs,vkhost/scrub.rs}` (VH2) |
| [0014](rfc/0014-mesh-shaders.md) | mesh shaders (proposed; H1, H2, H3, S8a, S8b, S8c, S8d and the late election #362 landed): `MeshEXT` translation of GFX10.3 mesh programs, lane-local and wave-state, LDS and `s_barrier` in the mesh stage, and `VkHost` mesh pipelines, direct and indirect draws | H1 (#311) in `gantry-host-api`; H2 (#314): `context.rs` (`MeshLimits`, `Features::{mesh, mesh_shader, pipeline_stages}`), `vkhost/mesh.rs`, `vkhost/shaders.rs`; H3: `vkhost/pipelines.rs`, `vkhost/draws.rs`, `vkhost/mod.rs`; S8a, S8b, S8c, S8d: `gfx10-spv/src/spirv/emit_stage/mesh.rs` |
| [0015](rfc/0015-16-bit-shader-io.md) | 16-bit shader inputs, outputs and interpolation (F1, F2, F3, F4, mesh `ParamWidths`, split 16-bit rows, and mixed-width rows landed): packed-half parameter rows as 32-bit `Location`s with exact conversion, `v_interp_p1ll_f16`/`v_interp_p2_f16` with one rounding, flat `v_interp_mov_f32` repacking, `ParamWidths` | F1–F4, F3 (#512), mesh (#330), split (#363), mixed-width (#437, #471) in `gfx10-spv/src/spirv/emit_stage/{graphics,mesh}.rs` and `spirv/half*.rs`; F4 native measurement in `gfxstage --f16io --native` and `probe` |
| [0016](rfc/0016-gfx10-reference-interpreter.md) | GFX10 reference interpreter and differential harness (proposed, design only): a CPU interpreter over the decoder that owns the ISA semantics (EXEC/VCC/SCC, a byte-addressed memory with V#/T#/S# in memory, LDS, DPP, a sampler model), a neutral `case v1` text format, bit-exact comparison with stated ULP classes for transcendentals, and real hardware as a second oracle | none yet; planned sites are a new module in `gfx10-spv` and a `--oracle` flag on existing demo bins |
| [0017](rfc/0017-ray-node-test-lowering.md) | software lowering of the ray node-test instructions `image_bvh_intersect_ray` and `image_bvh64_intersect_ray` (BV0–BV4 implemented, `model_only=true`): default `BvhMode::Refuse`, explicit opt-in `BvhMode::StubMiss` and `BvhMode::Software(BvhSpec::rdna2_public_spec())` with `BvhAddressMode::{Direct, GuestVaHook}` and `BvhFloatMode::{CheckedPortable, NativeFloatPreserve}` | `gfx10-spv/src/spirv/emit_stage/bvh/`, `emit_options.rs`, `Features::shader_signed_zero_inf_nan_preserve_float32` in `gantry-host-api`/`VkHost`, `texload --bvh` (+ `--bvh-float-mode`, `--bvh-bench`), and `scripts/linux-validation.sh` |
| [0018](rfc/0018-api-stabilization-and-crates-io.md) | `0.1` -> `0.2` public API stabilization & `crates.io` publishing (proposed) | workspace |
| [0019](rfc/0019-cross-platform-surfaces-and-targets.md) | cross-platform surfaces & portable host targets (proposed) | `gantry-host-api`, `gantry-host` |
| [0020](rfc/0020-open-shader-conformance-suite.md) | open clean-room shader conformance & differential suite (proposed) | `gfx10-spv`, `gantry-host` |
| [0022](rfc/0022-macos-presentation.md) | macOS presentation: `SurfaceTarget::MetalLayer`, raw Objective-C `CAMetalLayer` window, `VK_EXT_metal_surface`, Retina/resize/suspend rules, macOS `present`/`raymarch --window` paths (implemented for issue #14, slices A+B) | `gantry-host-api/src/swapchain.rs`; `gantry-host/src/{display.rs,macos.rs,macos/objc.rs,context.rs,vkhost/present.rs}`; `gantry-host/src/bin/{present,raymarch}.rs` |
| [0023](rfc/0023-texture-binding-fallback.md) | RFC 0005 fixed set 0 without `VK_EXT_descriptor_buffer`: legacy update-after-bind descriptor-set fallback selected after the descriptor-buffer path, with update-after-bind limit fitting and probe/VkHost path diagnostics | `context.rs`, `texture.rs`, `pipeline.rs`, `descriptors.rs`, `vkhost/pipelines.rs`, `vkhost/mod.rs`, `probe.rs`, `bin/{texload,texsample}.rs` |
| [0024](rfc/0024-subgroup-default-width-fallback.md) | exact default-subgroup-width fallback for subgroup-size control (implemented): one pure predicate shared by `Context` and `VkHost`; exact reported default width only, never a different width | `context.rs` (`SubgroupSizeMode`, `SubgroupSizePlan`, `SubgroupSizeRefusal`, `plan_subgroup_size`), `pipeline.rs`, `vkhost/{mod,shaders,mesh,pipelines}.rs` |

Some RFC prose describes components that are not part of this repository: the
host replaced a D3D12 runtime, and the container parser and I/O raising live
outside this crate. RFC 0003 section 3.1 also describes one
`spirv::emit(program, io, stage, options)`; the code has the separate entry
points in [section 4.2](#42-entry-points).
