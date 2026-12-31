# Demos

The demo binaries in `crates/gantry-host/src/bin/` are the integration
tests for both the host and the shader backend. A unit test cannot tell you
that an emitted module is legal Vulkan SPIR-V or that a device computes the
expected value; a demo can, because it creates the pipeline under the
validation layer and reads the result back.

Every demo has the same shape: parse arguments, open a `Context`, build its
inputs, run one frame, read the result back, compare it with expected values
computed on the CPU, and destroy everything in reverse order. It then either
prints one `device: ... | ...` line and exits 0, or exits non-zero with an
error naming the mismatch.

For how the demos fit with the other verification layers, see
[`architecture.md`](architecture.md#8-verification) and
[`../CONTRIBUTING.md`](../CONTRIBUTING.md#vulkan-validation-gate).

## Running one

```
cargo run --release --bin probe
cargo run --release --bin <demo> -- --device N --validation [flags]
cargo run --release --features wgsl --bin <demo> -- --device N --validation
```

| Flag | Accepted by | Effect |
|---|---|---|
| `--device N` | every demo except `probe` | selects the physical device by the index `probe` prints; without it the context picks one |
| `--validation` | every demo except `probe` | enables `VK_LAYER_KHRONOS_validation` with synchronization validation |
| `--vkhost` | `resources`, `texsample`, `present`, `mubuf --tbuffer`; required by `formats` | runs through `VkHost` as a `Box<dyn HostGpu>` instead of the concrete layer |
| `--wave-state` | `gfxstage --mesh` | RFC 0014 S8c's wave-state mesh program (`gfxstage/meshwave.rs`) through `create_mesh_pipeline_ex` at subgroup size 64 with full subgroups; prints a named `SKIPPED` where the mesh stage cannot be pinned or its subgroup operations do not cover it |
| `--lds` | `gfxstage --mesh` | RFC 0014 S8d's LDS and `s_barrier` mesh programs (`gfxstage/meshlds.rs`): lane *n* writes its thread index to LDS slot *n*, the group barriers, and lane *n* reads slot *(n + 1) mod G* into its vertex colour; prints `SKIPPED` on a device without mesh shaders |
| `--mesh` | `gfxstage` | RFC 0014 S8a's one-wave mesh program, S8b's 128-lane join programs (`gfxstage/mesh.rs`), the 16-bit parameter rows of #330 (`gfxstage/meshhalf.rs`, called from `mesh.rs`) and #363's split half rows (`gfxstage/f16split.rs`) through `create_mesh_pipeline` instead of the stage pair; prints `SKIPPED` on a device without mesh shaders |
| `--dpp-pixel` | `gfxstage` | RFC 0007 section 6.5's `fi = 1` DPP in the pixel stage (`gfxstage/dppinactive.rs`) instead of the stage pair |
| `--masked-sample` | `gfxstage` | RFC 0007 section 6.6's implicit-LOD sample under a narrowed EXEC (`gfxstage/maskedsample.rs`), plus #406's loop-preserved WQM draw with scalar-loaded coordinates and #534's `ReadOnlyResource::SampledImagesDisjointFromStorageWrites` draw, instead of the stage pair; validates the lowering under the recorded assumption (the assumption itself is unverified) |
| `--nest-exit` | `gfxstage` | #369's pixel selection whose merge is the virtual exit (`gfxstage/nestexit.rs`) instead of the stage pair; prints a named `SKIPPED:` where the demote feature is missing |
| `--wqm-side` | `gfxstage` | #391/#406/#504/#521's exports and memory side effects under whole-quad mode (`gfxstage/wqmside.rs`, straight-line, loop-preserved, re-widened WQM + `s_cbranch_execz`, conditional WQM + dead-quad culling, and live-SCC `s_andn2_b64` + SGPR-const `s_cselect_b64` mask phi) instead of the stage pair; prints a named `SKIPPED:` where the demote feature is missing |
| `--f16io` | `gfxstage` | RFC 0015 F1's 16-bit vertex exports (`gfxstage/f16io.rs`), F2's f16 interpolation (`gfxstage/f16interp.rs`) and #363's split half rows (`gfxstage/f16split.rs`) instead of the stage pair |
| `--native` | `gfxstage --f16io` | RFC 0015 F4's measurement (`gfxstage/f16native.rs`): after F1 and F2, a hand-assembled `Float16` + `StorageInputOutput16` vertex/pixel pair on a device of its own with the two features enabled, printing `native_f16_io: matches_isa=...`; a named `SKIPPED:` where a feature is missing; no `Features` change |
| `--pos-outputs` | `gfxstage` | #455 and #456 opt-in `PositionOutputs` and Vertex / Mesh `exp pos1..pos3` (`ClipDistance`, `CullDistance`, `PointSize`, Vertex `Layer`/`ViewportIndex` via RDNA 2 side-bus, and Mesh `ClipDistance`/`CullDistance` via `draw_mesh_tasks`; `gfxstage/posoutputs.rs`) instead of the stage pair; prints a named `SKIPPED:` line for any missing optional device feature or limit |
| `--heap`, `--scrub` | `texsample --vkhost` (`--scrub` needs `--heap`); `resources --vkhost`, `smem` (`--heap`) | descriptor-heap roots (RFC 0013); `--scrub` adds VH2's slot budgets and scrub on release |
| `--rodata` | `smem` | #485 SW-C1 PC-relative `.rodata` SMEM loads (`smem/rodata.rs`): static folded `x1..x16` + bounded dynamic `soffset`/`s_add_u32` reads and pointer-isolation refusals |
| `--wave64` | `dpp`, `execwave`, `waveops` | builds the wave64 form and needs a 64-lane subgroup |
| `--descriptor-buffer` | `compute` | uses a descriptor buffer instead of a descriptor set |
| `--emitted` | `graphics` | replaces the fragment shader with one from `emit_io` |
| `--a8 native\|fallback\|both\|mixed` | `formats` | which A8 path or paths to run; the default is `both` |
| `--frames N` | `present`, `raymarch --window` | frames to present; default is 600 (`present`), 4 (`present --vkhost`), or 300 (`raymarch --window`, `0` runs until Esc/close) |
| `--present mailbox\|immediate\|fifo` | `present`, `raymarch --window` | present mode; anything else is FIFO. On macOS, Mailbox is refused by name by MoltenVK and the demos print a note and fall back to FIFO |
| `--width W`, `--height H` | `raymarch` | render extent in pixels (defaults: `256x144` headless, `1280x720` with `--window`; on macOS `--window` sizes are backing pixels, so 1280x720 is 640x360 points at 2x) |
| `--time T` | `raymarch` | initial scene time in seconds (default `0.75`) |
| `--dump-png PATH` | `raymarch`, `gfxstage` | write the rendered RGBA image as a PNG (headless) |
| `--all`, `--scene NAME`, `--list`, `--dump-dir DIR` | `visual_suite` | run all 6 capability scenes (`--all`, default) or selected scenes, list scenes (`--list`), and write `<dir>/<scene>.png` |
| `--bvh-float-mode checked\|native` | `texload --bvh` | selects `BvhFloatMode::CheckedPortable` (default) or opt-in `BvhFloatMode::NativeFloatPreserve`; prints a named `SKIPPED:` and falls back to `CheckedPortable` when `Features::shader_signed_zero_inf_nan_preserve_float32` is `false` |
| `--bvh-bench` | `texload --bvh` | runs warmup + repeated 2-level walk dispatches measured with `QueryKind::Timestamp` and `Features::timestamp_frequency`, printing median GPU microseconds per mode as information (never a CI gate; prints `SKIPPED:` if timestamps or native float preservation are unavailable) |
| `--bvh-telemetry` | `texload --bvh` | enables opt-in `BvhTelemetry::CountersAt` (`u32[16]` push-constant BDA counter block: `[box16_tests, box32_tests, tri_tests, tri_hits, box_hits, invalid_nodes, tri_bad_or_degenerate, translate_invalid_nodes, box_inverted_bounds_rejected, box_hit_child_box, box_hit_child_tri, box_hit_child_instance, box_hit_child_other, box_nan_bounds_rejected, box_ray_bad_rejected, box_miss_slab]`) and verifies exact readback counts for synthetic `box16`, `box32` (including inverted/NaN/degenerate bounds, negative and parallel rays, and all child-tag classes), triangle hit/miss/NaN, invalid tags `6`/`7`, OOB, wrong T# type, and zero-BDA no-op rays; the same rays then run with `CountersAndRaySamplesAt` disarmed, armed, re-armed without clearing and with a null address, checking the decoded ray samples against the ray and node buffers, then from sixteen workgroups at once, first come and on a stride over four dispatches |
| `--window` | `raymarch` | open a Win32 or macOS `CAMetalLayer` window and animate live via `VkHost` swapchain (Windows and macOS) |

**macOS windowed demos (RFC 0022).** On macOS, `present` (plain and `--vkhost`) and
`raymarch --window` open a native `NSWindow`/`NSView`/`CAMetalLayer` window through
`gantry_host::macos::Window` and MoltenVK's `VK_EXT_metal_surface`. Swapchain extents and
`present --vkhost`'s 320x200 initial and 400x250 resized drawables are backing pixels (logical
points are `pixels / backingScaleFactor`; the demos print drawable pixels, points and scale).
Both `present` modes use `VkHost`'s swapchain on macOS. Windowed demos require a logged-in
GUI session with a WindowServer connection (a plain SSH daemon context fails with a clear
error before touching Vulkan), and ESC, Cmd+Q, the red close button and `--frames N` share the
same clean teardown path (host and context dropped before the window; validation count read
after host drop). Headless demos are unchanged and need no window session.

`probe` takes no arguments. `texstore` and `raymarch` always run through `VkHost`
and have no `--vkhost` flag. The four demos that compile WGSL test shaders (`commands`,
`compute`, `edge`, `graphics`) are `required-features = ["wgsl"]`: without
`--features wgsl` cargo skips them.

### What counts as a pass

- **A validation error fails the run.** The debug callback counts every error
  whose type includes `VALIDATION`, and the demo returns an error when the count
  is non-zero. Messages typed `GENERAL` come from the loader and are not
  counted.
- A run without `--validation`, or on a machine where the layer is not
  installed, proves the readback only.
- One exception to know about: plain `resources`, without `--vkhost`, prints
  validation errors but does not check the count before it exits. Read its
  output when you rely on it. `resources --vkhost` does check.
- A demo that needs a device feature the device lacks either refuses by name or
  prints a `SKIPPED:` line for that part. A skip is not a pass for the skipped
  part.

### In CI

`scripts/linux-validation.sh` runs the headless demos on Mesa lavapipe with
`--validation`. A new headless demo must be added to that script in the same
change. Three things differ from a hardware run:

- The wave-state demos (`execguard`, `execwave`, `waveops`, `lds`,
  `ldsatomics`) run when the device can provide an exact 32-lane subgroup:
  either `subgroupSizeControl` with compute in `requiredSubgroupSizeStages`
  (lavapipe and RDNA3) or RFC 0024's exact default-width fallback where the
  reported default `subgroupSize` is already 32 and compute subgroup operations
  (including ballot and dynamic broadcast) are supported. A width other than
  the reported default is always refused by name. `dpp` also needs shuffle.
  On devices where creation succeeds but DPP/quad lane semantics differ (for
  example MoltenVK), `dpp` and `execwave` still fail on readback and remain
  documented residual failures, not skips.
- `mubuf` replaces its 48-bit address-carry case with a size-0 descriptor when
  the device is llvmpipe, whose JIT can fault on the real one; `cbuffer` has no
  such case on any device.
- `present` opens a window and is not run (`raymarch` runs headless without `--window`). Plain `compute` (descriptor sets) and
  plain `graphics` are not in the script; `compute --descriptor-buffer` and
  `graphics --emitted` are.

## Catalogue

Readback values below are the constants the demo compares against.
`FILL` is `0xCCCCCCCC`, the pattern a destination buffer starts with.

### Device and presentation

| Demo | What it runs | Readback or check |
|---|---|---|
| `probe` | lists every physical device | index and name, subgroup size, stages and operations, size-control range, `VK_KHR_maintenance5`, `A8_UNORM` optimal features and the resulting A8 rule, (RFC 0014 H2) the mesh line `mesh_extension=true maxMeshWorkGroupInvocations=256 maxMeshOutputVertices=256 maxMeshOutputPrimitives=256 maxPreferredMeshWorkGroupInvocations=256` (the values of `context::MeshLimits`, which `VkHost::mesh_limits()` returns; zeros and `mesh_extension=false` without the extension) with a second line of `meshShader`, the group size and count limits, the output memory and whether the floor `Context` enables the extension on is met, and (RFC 0013 A-9) the limits behind RFC 0005's three slot arrays: per-stage sampled images, samplers and storage images, `maxSamplerAllocationCount`, the descriptor sizes and buffer ranges, and the budget `VkHost` asks them for before binding offsets, with the arrays that fall short named; (RFC 0023) `texture indexing:` and `update-after-bind limits:` lines (including `maxPerSetDescriptors` from Maintenance3), the selected `texture binding:` path (`DescriptorBuffer`, `LegacyUpdateAfterBind` or the named refusal) and the legacy update-after-bind slot budget/shortfalls (fitted to `min(maxPerSetDescriptors, maxUpdateAfterBindDescriptorsInAllPools)`, e.g. 1,212 total on MoltenVK rather than the full 65,536 / 2,049 / 32,768 proposal); (RFC 0015 F4) `16-bit io: storageInputOutput16=true shaderFloat16=true` per device (all three evidence devices report both true); (#454) `vertex outputs:` line (`shaderClipDistance`, `shaderCullDistance`, `maxClipDistances`, `maxCullDistances`, `maxCombinedClipAndCullDistances`, `shaderOutputLayer`, `shaderOutputViewportIndex`, `multiViewport`, `largePoints`, `pointSizeRange`), and (#12) an `instance: portability_enumeration=...` line plus per-capability `capability <name> <required|optional>: <supported|unsupported> (detail)` lines (API/SPIR-V 1.6, the four required core features, descriptor indexing bits, descriptor buffer, shaderInt64, subgroup size/control/stages/operations, mesh shader, BC compression, maintenance5/A8, sampler features, depth/stencil/blend features, compute shared memory and buffer range limits, vertex outputs, multiview, image-format lists, and each `VK_KHR_portability_subset` flag; `maxSamplerLodBias` reports both the raw and portability-effective value) so hardware validation failures are attributable to one capability |
| `present` | a 1280x720 window (Win32 raw-`ash` swapchain loop; on macOS a `CAMetalLayer` window through `VkHost`'s swapchain); clears an animated colour and presents with per-image semaphores | exits by itself after `--frames`; on macOS prints the period FPS lines, `presented N frames` and `0 validation errors` |
| `present --vkhost` | a 320x200 window (backing pixels on macOS) through `VkHost`'s swapchain; each frame acquires, clears through a view, reads back and presents; the readback buffer is sized from the larger of the initial and resized pixel extents | every texel of every frame exact; halfway through, the window and swapchain resize to 400x250, the generation becomes 1 and an old image id is rejected; a minimise and the named refusals are checked; on macOS the stale target is a null Metal layer and the summary prints drawable pixels, logical points and scale |

### The concrete Vulkan layer

| Demo | What it runs | Readback or check |
|---|---|---|
| `resources` | the allocator, images, timeline retirement and barriers | block and byte counts before and after release |
| `pipebin` (wgsl) | generated compute, graphics and mesh pipelines created into a `VkPipelineCache`, with no cache, with `VK_KHR_pipeline_binary` capture, and from the captured bytes, each in its own process, then twice through `VkHost` with a store in memory; prints creation time and private memory per way, and `SKIPPED`-like `not supported` lines without the extension. The replay arm looks records up by the driver key alone, so under the validation layer, which gives a plain and a blended pipeline one key, it measures but proves nothing about which pipeline it got; the `host` arm is that proof. `--arm keys` prints what the driver answers for keys and creates nothing | every replayed pipeline key is found, the second host loads everything it captured, and 0 validation errors |
| `compute` (wgsl) | a naga-compiled kernel scaling 4096 floats by 3.0, through a descriptor set or `--descriptor-buffer` | every element equals `index * 3.0` |
| `graphics` (wgsl) | a 64x64 triangle; the vertex shader is always WGSL | every pixel `[64, 128, 255, 255]`, or `[255, 255, 255, 255]` with `--emitted` |
| `commands` (wgsl) | one command buffer: a compute dispatch over 64 `u32`s, a buffer copy, a barrier and an indexed quad | each element `i * 7 + 3`; every pixel `[64, 128, 255, 255]` |
| `edge` (wgsl) | command-list boundary cases: buffer and image copies, clears, dynamic rendering, indexed draws, barriers, descriptor buffers, dispatches | every accepted case read back; every refused case asserted by its message before anything is recorded |

### Shader backend: memory and addressing

| Demo | What it runs | Readback or check |
|---|---|---|
| `address` | `emit_address_probe`: a load and a store through a raw device address | 41 becomes 42 |
| `global` | `global_load_dword` and `global_store_dword` copying one word | `0xDEADBEEF` |
| `threads` | four threads each store their own id | `[0, 1, 2, 3]` |
| `descriptor` | reads a V# from a 32-byte record, then loads through it | `[10, 20, 30, 40]` |
| `smem` | `s_load_dwordx2/x4/x8` (offsets, a negative immediate, an unaligned base, `soffset`) and `s_buffer_load_dwordx8/x16` in bounds and straddling a 44-byte V#, plus an `s_buffer_load_*` soffset section (#359: checked offset = OFFSET + SOFFSET, so soffset 200 at imm 0 reads 0) | 78 dwords, then `[1003, 1004, 0, 0, 0, 0, 1003]` |
| `resources --vkhost --heap` | (RFC 0013 VH1) (the line starts with `device:` and the device's name) descriptor-heap roots through `HostGpu`: `[ResourceHeap, Constants { 2 }, Uav]` over a ten-slot heap of eight raw buffer views, a translated module loading record `idx` and `buffer_load`ing through its V# (the eight records `0xA001 + 0x100 * i`, an unwritten slot and index 10, one past the heap, both zero), heap switches in one list with a re-bind of the same pipeline and without one (`A, B, A, B`), a dispatch with no heap set (`"descriptor heap is not set"`), a heap destroyed while recording (`InvalidHandle`), (#326) a shader-visible heap of 1,245,184 slots (39,845,888 bytes, past D3D12's 1,000,000; `Features::max_descriptor_heap_size` is the device's largest buffer over 32 bytes, at most 2^22 = 4,194,304) read through the same program: records at slots 0, 999,999, 1,000,000, 1,245,182 and 1,245,183 read `0xA001 + 0x100 * i`, five slots between and past the end read zero, and a heap one slot past the limit is `OutOfMemory` (`SKIPPED` on a device whose limit is below 1,245,184), a non-uniform index through a waterfall loop (32 lanes of 8 records; `SKIPPED` without an exact 32-lane compute subgroup: explicit size control or RFC 0024 exact default-width fallback at 32, BALLOT and SHUFFLE), and slot 0 of RFC 0005's set: a zero T# and S# read from unwritten heap slots through `image_load` and `image_sample`, and a hand-written `OpImageRead` of the storage sentinel, all `(0, 0, 0, 0)` (the sentinels are cleared to zero, so this shows the read runs validation-clean). |
| `smem --heap` | (RFC 0013 G1) `s_load_dword{,x2,x4,x8,x16}` through a descriptor-heap root: a 256-byte heap of eight 32-byte records (record `i` dword `j` is `0xA000 + 16 * i + j`) behind a `uvec4` root field, 17 reads (indices 3, 7 `x8`, 7 `x16`, 8, 1000 and `0x07FF_FFFF`, negative immediates at `-4` against register offsets 0, 4, 8 and 256 and at `-2^20`, `soffset` `0x42`, a last-dword `x1` and a straddling `x2`) in both SGPR forms against five heap fields (backed sizes 256, 0 and 100 bytes, plus `{base=0, size=0}` and `{base=0, size=256}`) | 170 reads match an independent CPU model of the per-dword rule; index 3 reads `0xA030..0xA033`, index 7 `x16` eight dwords then eight zeros, index `0x07FF_FFFF` and both zero-base fields read zeros without faulting. On lavapipe it also runs under `GALLIUM_OVERRIDE_CPU_CAPS=avx` and `sse2`, five runs each |
| `smem --rodata` | (#485 SW-C1, #492 SW-C2, #513) embedded `.rodata` islands past `s_endpgm`: static folded `s_load_dword{,x2,x4,x8,x16}` (31 dwords, zero `Private` variables), dynamic `s_load_dwordx2` through `soffset`/`s_add_u32`/`s_addc_u32`, scaled `s_lshl2_add_u32` + `s_addc_u32`, `s_addk_i32`/`s_sub_i32`, `s_and_b32`/`s_andn2_b32`/`s_bitset1_b32` V# flag clearing, `Ty::U32` `vcc_lo` scratch, `s_cselect_b{32,64}`, PC V# raw & `s_or_b32`-strided `s_buffer_load_dword{,x2}`, per-lane `global_load_{dword,x2,ubyte,sbyte,ushort,sshort}` (including `v_add_co_u32`/`v_add_co_ci_u32` 64-bit VGPR pointers, cross-dword byte 3, narrowed EXEC sentinel preservation, OOB zero-fill), plus compile-time pointer-isolation refusals (`"pc pointer write"`, `"pc pointer read as data"`, `"pc pointer arithmetic"`, `"rodata aliases code"`) | 31 static dwords `[0xCA00_0000..=0xCA00_001E]` exact; dynamic pairs `[0xA000_0000, 0xA000_0001, 0xA000_0001, 0xA000_0002]`, `[0xA000_0006, 0xA000_0007, 0xA000_0007, 0]`, `[0xA000_0007, 0, 0, 0]`, and `[0, 0, 0, 0]`; 4-lane vector & `s_buffer_load` readbacks exact across all 4 lanes; 5 `#513` `(idx, cond)` cases exact |
| `cbuffer` | `s_buffer_load_dword/x2/x4` through raw and structured V#s | `[100, 101, 102, 103, 104, 105, 106, 0, 104, 0, 0, 100, 0]`; a dword at the size reads 0 |
| `mubuf` | raw and structured `buffer_load_dword/x2/x3/x4` and `buffer_store_dword/x2/x3/x4` bounds/edge cases, plus sub-dword `buffer_load_{ubyte,sbyte,ushort,sshort}`, race-free CAS `buffer_store_{byte,short}` (including cross-dword `short`), `buffer_atomic_{add,cmpswap}` (`glc=0/1`), `global_atomic_swap`, `global_store_byte`, a `soffset` section (#359: raw OOB_SELECT 3, loads `[1003, 0, 0, 0, 1003]`, the soffset-200 load reads 0 and its store is dropped, the imm-8 store lands), and an `llvmpipe`-compatible PC-relative `.rodata` V# section (#492 SW-C2, #513, #520: raw, constant `s_or_b32`-strided, and `low16_zero` dynamic-stride `s_or_b32` `buffer_load_{dword,x2,ubyte,sbyte,ushort,sshort}[_d16[_hi]]`, `OOB_SELECT=2` clamped to `.rodata`, reuse-overwriting narrowed EXEC + `v_lshl_add_u32` + `v_sub_co/co_ci_u32` + `v_cndmask_b32` + in-place `global_load_dwordx2` + dead-PC VGPR float VALU reuse, plus subgroup-32 gated `v_readfirstlane_b32` scalarization) | 40 loaded dwords and stored table + sub-dword/atomic sweep buffers + the soffset readback + 4-lane PC-rel `.rodata` readback (18 words/lane) + 4-lane `v_readfirstlane_b32` readback (or named `SKIPPED` without an exact 32-lane compute subgroup, explicit or RFC 0024 default-width fallback) |
| `mubuf --tbuffer` | `tbuffer_{store,load}_format_{x,xy,xyz,xyzw}` with a static `FORMAT` through a raw V#: 15 rows of one texel each (`8_UNORM`, `8_SNORM`, `8_8_UINT`, `16_FLOAT`, `16_16_SINT`, `32_FLOAT`, `8_8_8_8_UNORM`, `32_32_32_32_UINT`, RFC 0012 section 6.2's three worked `f16` cases, a 16-bit `UNORM` tie, `16_16_SNORM`/`16_16_USCALED`/`8_8_8_8_SSCALED` edges) stored into a table pre-filled with `0xA5`, loaded back, and the table read back raw | the stored bytes (and the untouched `0xA5` neighbours) equal an independent CPU reference of section 6 on every device; the loaded VGPR bits equal it bitwise on the AMD devices (a CPU-type device may be one ULP off for `UNORM`/`SNORM` when the value still round-trips) |
| `mubuf --tbuffer --vkhost` | RFC 0012 TV3 (#410): writes all 39 buffer-capable `Format` variants of section 7.4 through `VkHost::write_descriptors` into a UAV heap, runs hand-encoded `buffer_{store,load}_format_xyzw` shaders reading V#s from a descriptor table (in-range and OOB), runs 64-lane `buffer_atomic_add` on an `R32Uint` typed view, and asserts rows 1–3 and 5–9 (10 checks; row 4 is covered by the conformance case on a flag-`false` host) | stored bytes (and untouched `0xA5` neighbours after OOB stores) and loaded components (including in-range W=1 and OOB `SEL_1` on alpha-less formats) match an independent CPU reference (38/39 bit-exact on AMD RX 7900 XT/XTX (RDNA3), `R10G10B10A2Unorm[3]` within 1 `OpFDiv` ulp); 64-lane `R32Uint` `buffer_atomic_add` reads back `64` and OOB atomic drops |

### Shader backend: arithmetic

| Demo | What it runs | Readback or check |
|---|---|---|
| `alu` | `v_fmac_f32`, base-2 `v_exp_f32` and `v_log_f32`, `v_sin_f32` and `v_cos_f32` in revolutions, shifts by 33 (5-bit amounts), saturating float-to-int converts, `v_med3_f32` including NaN and signed-zero ordering, `v_fmaak_f32`, `v_lshl_add_u32`, `v_rcp_iflag_f32`, `v_add_lshl_u32`, `s_cselect_b64` mask selects and reciprocal denormal flushes (#358) | 53 dwords |
| `alu2` | `v_cvt_f32_ubyte0..3`, `v_bfe_u32` edges, `v_mad_u32_u24`, `v_fma_mix_f32` (with `clamp`, f16 constants), `v_subrev_nc_u32` (VOP2 and VOP3), `s_movk_i32`, `s_mulk_i32`, VOP3 `omod` before `clamp`, `v_mov_b32`/`v_cndmask_b32` float modifiers, SDWA (`src_sel`/`sext`/`abs`/`neg`, `dst_sel` + `PAD`/`SEXT`/`PRESERVE`, `omod`/`clamp`, `v_cmp`/`v_cndmask`/`v_fmac`, scalar 16-bit VOP1/VOP2 except `v_fmac_f16`, and `v_cmp_class_f16`), `opsel` on VOP3 `v_pack_b32_f16` and Table 21/VOP3P 16-bit ops, `v_cvt_f16_f32` high-half preserve & `clamp`, integer saturating `clamp`, #260 RDNA2 ALU/compare sweep (all 16 `f32` compares, `v_cmp_class_f32`/`v_cmpx_class_f32`, constant `i32`/`u32` compares, 3-op/literal float & int ops, 24-bit/high-multiply, bit/byte/permute ops, 32-bit f16/exponent converts), and #266/#381 pure-32-bit 16-bit/packed-16-bit VALU sweep (`v_pk_*_f16`, `v_fma_mix{lo,hi}_f16` with f16 constants, scalar `f16`/`i16`/`u16` half-preserving ops including `v_fmac_f16`/`v_rcp_f16`/`v_rsq_f16`, all 16 `f16` compares + `v_cmp[x]_class_f16`, VOP3P int ops, `v_mad_{u16,i16,u32_u16,i32_i16}`, `v_cvt_pk*`/`v_cvt_pknorm*`/`v_cvt_{f16,i16,u16}`), and #484 fresh-VGPR `half_live` pass (`v_add_f16`, `v_mul_f16`, `v_fma_mix{lo,hi}_f16`, `v_add_nc_u16`, `v_rcp_f16`, `v_cvt_f16_u16`, single-half `v_cvt_f32_f16`, and unwritten-arm `Phi` at both `s2=0` and `s2=1`) | 32 dwords (core) + 57 dwords (sweep) + 43 dwords (half sweep) + 8 dwords x 2 (`half_live`), compared by bits |
| `fidelity` | denormal flush in `v_mul_legacy_f32`, `v_mac_f32`, `v_mad_f32`, and `v_fma_legacy_f32`; unfused vs fused legacy multiply-add rounding (the fused legacy case accepts both, as Vulkan does not promise `Fma` to fuse); sin and cos at exact revolution turns; every pair of 26 edge operands through the legacy multiply and multiply-add in both denormal modes | 36 dwords, then 676 pairs of 22 results per mode |
| `inline_bench` | (#222, #228) synthetic factorial benchmark across `HelperInlinePolicy` (`DontInlineAll`, `InlineEligible`, `InlineAll`) x `F32DenormMode` (`Software`, `HardwareFtz32`) x `{small, medium, large}` (and opt-in divergent ladder tiers `--xl` / `--tier xl,xxl500k,xxl1m` at ~222K / ~442K / ~881K SPIR-V words, plus `--tier corpus_rep` calibrated on pre-SSA `5d6d8f1` to the real 213-shader corpus at ~745K words with 24 live VGPR accumulators and ~2,164 `OpPhi`, ~2,502 `OpSelect`, ~2,224 `OpBitcast`, ~1,089 `OpFunctionCall`, ~417 `OpCopyObject` per 100K words; ~711K words / ~1,152 `OpBitcast` per 100K after #227), recording SPIR-V words, `fn/DontInline`, per-100K-word densities (`phi/100k`, `sel/100k`, `bc/100k`, `call/100k`), salted cold empty-`VkPipelineCache` compile ms (`--runs N`), process commit/peak memory MB (or uncontaminated per-trial `PeakPagefileUsage`/`VmPeak` + `PeakWorkingSetSize`/`VmHWM` under interleaved `--isolate`), GPU `TIMESTAMP` µs, and truncated-V# OOB safety check; also accepts `--only-denorm`, `--only-policy`, and `--dump-isa` | every checked in-bounds lane (including live salt) bit-exact against CPU model, OOB lanes `30..32` untouched (`0xDEAD_BEEF`), `0` validation errors; prints `SKIPPED:` for `HardwareFtz32` where unsupported |
| `scc` | the scalar SCC opcodes (`s_add`/`s_sub`/`s_addc`/`s_subb`/`s_addk`, logical & negated logical ops, `s_min/max_u32`, `s_bfe_{u,i}32`, `s_bcnt1_i32_b32`, `s_lshl{1..4}_add_u32`, `s_cmpk_*_{i,u}32`, `s_bitcmp0/1_b32`), `s_movk_i32`/`s_mulk_i32` SCC preservation, `s_bfm`/`s_brev`/`s_flbit`/`s_ff1`/`s_mul_hi`/`s_bitset0/1`, four 96-bit add and subtract chains, SCC branches, and #266 64-bit carry/compare/scalar bit-scans (`v_{add,sub,subrev}_co[_ci]_u32`, `v_cmp[x]_*_{i64,u64}`, `s_{lshl,lshr,ashr}_*64`, `s_bfm_b64`, `s_{bcnt1,ff1,flbit}_i32_*64` on scalar pairs and wave masks), and #358 `s_xor_b64`/`s_cselect_b64` over integer pairs with their SCC sentinels | 76 dwords (core) + 50 dwords (sweep) + 41 dwords (lane-local wide) + 101 dwords (wave32 masks): `s_cselect_b32` sentinels, chains, branch arms, scalar sweep, and 64-bit carry/compare/bit-scan readbacks |

### Shader backend: control flow and wave state

| Demo | What it runs | Readback or check |
|---|---|---|
| `select` | `v_cmp_eq_u32` on the lane id, then `v_cndmask_b32` | `[22, 11, 11, 11]` |
| `branches` | a selection with a join phi, an SCC loop that runs five times, a non-dominated short-circuit/shared-tail selection DAG across all four branch outcomes, (#336) a three-iteration loop whose header is a diamond around a two-iteration loop whose header is an if-then, across the four `(s0, s1)` pairs, and (#342) a loop skipped by a branch before it, with two exits to the shared block after it, across the skip, break and full-run outcomes, and (#349) a loop with two outside successors dispatched from one synthetic merge, across its break and latch outcomes, and (#354) a selection ladder inside a synthetic loop (the after-block is also the skip target) across all four `(s0, s1)` pairs, and (#355) that multi-exit loop in front of a selection merging at a block also reached from before the loop, through a synthetic selection merge, across its direct, break-arm and latch outcomes, and (#368) a synthetic loop in a selection arm exiting straight to the shared merge (chained into the selection merge) and a synthetic loop wholly inside a selection arm exiting to a block in the arm, across their direct, loop, skipped-loop and other-arm outcomes, and (#375) two nested selections behind that multi-exit loop sharing the merge through chained synthetic merges, across their direct, break-arm and latch outcomes, and (#369) a selection whose arms never reconverge at a real block (a synthetic loop in one arm exits to a shared end also reached from the other arm), through a returning synthetic merge in front of the virtual exit, across its jump-arm, own-end and loop-exit outcomes, and (#389) a nested multi-exit synthetic loop inside a ladder loop step carrying a body value live past the ladder, a multi-exit loop carrying a body-defined value directly into the join and post-join across iterations, a multi-target ladder inside a multi-exit loop targeting both successors and `Continue`, and two sibling multi-exit dispatches sharing a join with phis across all four arms, and (#485) forward commuted `s_getpc_b64`/`s_add_u32`/`s_addc_u32`/`s_setpc_b64` over poison words followed by a backward `s_sub_u32`/`s_subb_u32` jump, and (#493) a 4-case `.rodata` displacement jump table guarded by `s_cmp_ge_u32` (with fallthrough, backward target, default arm, and merge) plus a 4-case fixed-stride inline jump sled masked by `s_and_b32` | `[5, 1]`, `[67, 13]`, `[28, 50]`, `[18, 60]`, `[18, 23]`, `[3, 0]`, `[3, 6]`, `[6, 0]`, `[6, 6]`, `[50, 0]`, `[52, 0]`, `[56, 0]`, `[100, 0]`, `[56, 0]`, `[3, 0]`, `[13, 0]`, `[0, 0]`, `[0, 0]`, `[50, 0]`, `[50, 0]`, `[57, 0]`, `[86, 0]`, `[50, 0]`, `[50, 0]`, `[56, 0]`, `[56, 0]`, `[80, 0]`, `[50, 0]`, `[50, 0]`, `[66, 0]`, `[60, 0]`, `[80, 0]`, `[80, 0]`, `[50, 0]`, `[50, 0]`, `[60, 0]`, `[60, 0]`, `[66, 0]`, `[76, 0]`, `[57, 0]`, `[57, 0]`, `[30, 0]`, `[56, 0]`, `[5, 0]`, `[8, 0]`, `[41, 0]`, `[69, 0]`, `[72, 0]`, `[42, 0]`, `[44, 0]`, `[46, 0]`, `[60, 0]`, `[31, 0]`, `[21, 0]`, `[24, 0]`, `[60, 0]`, `[74, 0]`, `[80, 0]`, `[96, 0]`, `[53, 0]`, `[61, 0]`, `[130, 11]`, `[120, 11]`, `[140, 11]`, `[170, 11]`, `[199, 11]`, `[199, 8]`, `[16, 5]`, `[27, 5]`, `[38, 5]`, `[49, 5]`, `[16, 5]`, `[49, 5]` |
| `execguard` | saves and restores EXEC around a `v_cmpx` guard | `[9, 7, 0, 0]` |
| `execmem` | stores under a narrowed mask, loads under a narrower one, restores and stores again | destination `[7, 7, FILL, FILL]`; output `[111, 0xDEAD, FILL, FILL]` |
| `execwave` | five wave-wide EXEC cases: restores, terminal and continuing arms, a nested restore, a reconverging diamond | `[9, 9, 9, 9]`, `[7, 7, FILL, FILL]`, `[9, 9, 9, 9]`, `[9, 9, 0, 0]`, `[9, FILL, FILL, FILL]`; the same in both wave widths |
| `waveops` | VCCNZ and VCCZ wave branches, `v_mbcnt`, `v_readfirstlane` under a full, narrowed and empty EXEC, `v_readlane`, `v_writelane`, scalar VCC ALU/mask, and an outlined four-site `v_readfirstlane` helper (`OpGroupNonUniformAny` + `Broadcast`) | `[9, 9, 9, 9]`, `[7, 7, 7, 7]`, `[0, 1, 2, 3]`, `[4, 4, 4, 4]`, `[8, 8, 8, 8]`, `[8, 8, 8, 8]`, `[4, 4, 4, 4]`, `[60, 33, 55, 63]`, `[35, 39, 43, 47]`, `[20, 10, 20, 10]`, `[28, 28, 28, 28]` |

### Shader backend: workgroup memory and cross-lane moves

| Demo | What it runs | Readback or check |
|---|---|---|
| `lds` | five programs: a 64-lane store and load of a `Workgroup` array; a 4x4 transpose across `s_barrier`; a 16-lane atomic reduction across `s_barrier`; a 4-lane #264 sweep (`ds_{write,read}_b128`, `st64_b64`, `ds_write_{b8,b16}` CAS, `ds_read_{i8,i16}`, `ds_rsub_rtn_u32`, `ds_wrxchg_rtn_b32`, `ds_cmpst_rtn_b32`, plus per-lane `scratch_{store,load}_{dwordx4,byte,short,ubyte,sshort}`); and a single-wave `ds_write_b32 -> s_waitcnt lgkmcnt(0) -> ds_max_u32 -> s_waitcnt lgkmcnt(0) -> ds_read_b32` reduction (no `s_barrier`; Wave32 `32x1x1` and Wave64 `8x8x1` when exact 64-lane subgroup is supported, `SKIPPED` otherwise) | `[tid, tid, tid + 64]` per lane; `[60, 64, 68, 72]`; `120`; sweep readbacks; max `31` (Wave32) / `63` (Wave64) |
| `ldsatomics` | 64 lanes of `ds_add_rtn_u32` on one cell; both add-tid directions | the 64 returned old values are 64 consecutive integers, 0..=63 once the base is subtracted; both add-tid readbacks are 0..=63 |
| `dpp` | wave-shuffle cases: DPP cases (`quad_perm`, `row_shr`, `row_ror`, `row_share`, `row_mask`, `bank_mask`, `bound_ctrl` 0 and 1, `fi` 0 and 1, and float `abs`/`neg` source modifiers on `v_mov_b32_dpp`, `v_add_f32_dpp`, `v_fmac_f32_dpp`, and `v_cndmask_b32_dpp`), `ds_swizzle_b32` (quad permute and XOR bit-mode), `ds_bpermute_b32` (narrowed EXEC and half-wave `[6:2]` wrapping), and `v_permlane16_b32` / `v_permlanex16_b32` (including #534 `op_sel = 0b1001` with unused `op_sel[3:2]` set) | per-lane values from a CPU model, over 32 lanes or 64 with `--wave64` |

### Shader backend: textures

| Demo | What it runs | Readback or check |
|---|---|---|
| `texload` | `image_load` of a 4x4 2D RGBA8 texture (48 invocations, `x` in -2..=5, `y` in -1..=4), 1D, 1DArray, 2DArray and 3D `image_load` proofs, plus `image_load_mip` (4/4 mips+OOB) and `image_get_resinfo` (`2D`, `Cube`, `1DArray`, `2DArray`, `3D`, `CubeArray`); direct and `--vkhost` paths use RFC 0005's selected backend (descriptor buffer or RFC 0023 legacy update-after-bind set) | 2D 16 in-bounds texels exact / 32 OOB zero, 1D/1DArray/2DArray/3D exact, `image_load_mip` 4/4 exact, `image_get_resinfo` dimensions and mip levels exact across all 6 shapes |
| `texload --bvh` | (RFC 0017 BV2–BV4, #218) opt-in `BvhMode::Software(BvhSpec::rdna2_public_spec())` single `DontInline` software BVH lowering over 64 rays on `VkHost`: `image_bvh_intersect_ray` (A32 across sorted/unsorted, growth `g=0`/`1`/`255`, triangle return modes `0` & `1`, and runtime bad T# type), `image_bvh_intersect_ray` (`A16 = 1`), `image_bvh64_intersect_ray` (absolute `base=0` 64-bit pointers + even-lane narrowed EXEC) over synthetic `box32`, `box16`, and watertight triangle (`0..=3`) nodes, plus a 2-level synthetic BVH stack-walk compute shader (5 `box32` + 16 triangle nodes) compared directly against the 16-triangle oracle (zero RT extensions, zero `Float16`, zero `OpFDiv`; zero float-control modes under default `CheckedPortable`, or SPIR-V 1.6 `SignedZeroInfNanPreserve 32` under `--bvh-float-mode native` when `shader_signed_zero_inf_nan_preserve_float32` holds); optional `--bvh-bench` reports informational GPU timestamp median microseconds for both modes; optional `--bvh-telemetry` verifies opt-in `BvhTelemetry::CountersAt` atomic `u32[16]` counts including inverted/NaN/degenerate bounds, child-tag breakdown, and zero-BDA no-op, then `CountersAndRaySamplesAt` ray samples (arming, re-arming, decoded records, contended and strided slot claims) | `exact=64/64 a16=64/64 wide=64/64 walk=64/64 model_only=true` bit-exact against the RFC 0017 §5 pure-Rust oracle (plus `bvh_bench` median µs under `--bvh-bench`, `bvh_telemetry` exact counts and `bvh_ray_samples steps=6 rearm=ok stride=ok asked=4096` under `--bvh-telemetry`, or named `SKIPPED:` where optional features are absent), `0` validation errors |
| `texsample` | `image_sample` of the same texture through five S#s (nearest and bilinear clamp-to-edge, repeat, mirror, clamp-to-border), plus a two-mip check that `mip_filter` nearest and linear differ at LOD 0.25; direct path uses RFC 0005's selected backend | each sample against a CPU model |
| `texload --waterfall` | (RFC 0013 G3, #483) two non-uniform image index waterfall loops in one 32-lane wave: (1) `v_readfirstlane_b32`, `v_cmpx_eq_u32` (writes EXEC), `s_load_dwordx8` of the T# from a resource heap, `image_load`, `s_andn2_wrexec_b32`, `s_cbranch_execnz` (lane `l` takes heap index `l & 7` and texel `(l & 3, l >> 2)`; four 4x4 textures in slots 0-3, two unwritten slots, indices 6-7 past heap); (2) `s_ff1_i32_b64` + `v_readlane_b32` + `image_get_resinfo` at `mip = l & 1` over four multi-mip textures (`4x2` 1 mip, `8x4` 2 mips, `12x6` 3 mips, `16x8` 1 mip), two unwritten slots, and indices 6-7 past heap. Also asserts `"masked image load"` when a T# holds a lane mask in two dwords for both `image_load` and `image_get_resinfo`. Needs an exact 32-lane compute subgroup (explicit size control or RFC 0024 exact default-width fallback at 32), BALLOT and SHUFFLE (`SKIPPED` otherwise, as `waveops`) | 8 lanes read their own texture's texel exactly, 8 lanes outside the 4x4 extent and 16 lanes at unwritten or past-heap indices read zero (slot 0); 32/32 `resinfo` lanes exact (valid mips, OOB mip `[0, 0, 0, levels]`, null slot 0 `[0, 0, 0, 0]`); `spirv/tests/heap_waterfall.rs` runs both loops on an interpreter |
| `texsample --vkhost --heap` | (RFC 0013 G2, #483) a T#, an S# and a V# read from descriptor heaps by index: `[ResourceHeap, SamplerHeap, Constants { 5 }, Uav]` over a six-slot `ShaderResourceView` heap (two V#s, two sampled textures, a storage texture, one never written) and a four-slot sampler heap (nearest/clamp, bilinear/clamp, nearest/repeat, one never written); four translated programs (`image_sample`, narrowed-EXEC Compute `image_sample` `[4, 1, 1]` with lanes 0..2 active and lanes 2..4 masked off, `image_load`, `image_store` with a `buffer_load_dwordx4` texel) | exact point samples, bilinear within one 8-bit step, a repeat sampler against sampler indices one past, unwritten and far past the heap (all slot 0's clamp), narrowed-EXEC Compute `image_sample` exact on lanes 0..2 with sentinel VGPRs preserved on lanes 2..4, loads past a record's extent, three stores plus three zero-T# stores that write nothing, a zero T# reading slot 0's sentinel (zeros, printed; the zero-V# store row is skipped on lavapipe, named in the output), and `"masked image load"` / `"masked image sample"` refusals of lane-varying descriptors under a narrowed EXEC |
| `texsample --vkhost --heap --scrub` | (RFC 0013 VH2) slot budgets and scrub on release: a sampled view V written as a T# into a shader-visible heap, copied within it and through a staging heap, and a storage view S, all read back through a raw `peek` of the record and an `image_load`; V, S and a heap-held view are destroyed, the GPU is waited for, and a new view W takes V's slot: the records of V (three) and S read zero bytes and a zero load where an unscrubbed record would read W's texel, a copy of a scrubbed record and of the stale staging record is zero, and a live view's record and W's own are untouched. Then every usable sampler slot (`counts.samplers - 1`, 2,048 on the RX 7900 XT) is filled with a distinct description through one sampler heap, the next is `"sampler slots exhausted"`, and a sample through the last record wraps where slot 0 clamps. The line prints the device's slot counts against the proposal (16,384 / 2,049 / 16,384) and names the arrays that fall short. Its first check is on the release: with the scrub disabled the run fails at the first record of V. |
| `texsample --vkhost --static` | (#372) two static samplers (nearest/clamp-to-edge, bilinear/repeat) in a `[ResourceHeap, Constants { 4 }, Uav]` signature: the program has no S# loads, its two `image_sample` groups bound as `SgprBinding::StaticSampler` entries 0 and 1, and the emitter loads each slot from the signature's S# table | texel centres and wrapped outside coordinates exact for both samplers, one fractional interior point's bilinear result within one 8-bit step of the CPU model |
| `texsample --vkhost` | the same program through `VkHost`, then graphics draws, including RFC 0012 SX1's separate min/mag filters, SX2's min/max reduction and SX3's custom border colours (and the A8 border of both paths) | see [below](#texsample---vkhost) |
| `texstore` | `image_store` and the root-signature ABI through `VkHost` | see [below](#texstore) |

### `HostGpu` on `VkHost`

| Demo | What it runs | Readback or check |
|---|---|---|
| `resources --vkhost` | every required `HostGpu` group except the swapchain, end to end | see [below](#resources---vkhost) |
| `placed_resources` | (RFC 0021) explicit `MemoryHeapDesc` heaps (`Device`, `Upload`, `Readback`), `buffer_memory_requirements` / `texture_memory_requirements`, placed compute buffer + aliased `R8G8B8A8Unorm` 2D render target at offset `0` of the same `Device` heap, and destroy-heap-before-resource `Arc` lifetime safety through `VkHost` | 64/64 compute dwords (`tid + 16`), 64x64 aliased RGBA8 clear (`[64, 128, 191, 255]`), `InvalidHandle` after `destroy_heap`, and `0` validation errors |
| `formats --vkhost` | RFC 0011's exact formats and both A8 paths | see [below](#formats---vkhost) |
| `raymarch` | hand-assembled GFX10 SDF raymarcher compiled via `emit_compute_root`, reading a structured `BufferView` (`stride = 16`) via both `s_buffer_load_dwordx4` and divergent `buffer_load_dwordx4(idxen=true)` and writing a 2D `StorageTexture` (`image_store`); optional `--window` live swapchain mode on Windows (Win32) and macOS (`CAMetalLayer`, sharing the `WindowOps` render loop) | pixel-by-pixel match against a CPU reference (`max_channel_delta <= 2`), non-trivial sky/checkerboard/shadow/diffuse/specular coverage, and 0 validation errors |
| `gfxstage` | hand-assembled GFX10 Vertex + Fragment pair compiled via `emit_vertex_root` (`flip_y: true`, `VertexId`, attributes) and `emit_fragment_root` (`v_interp_p1/p2_f32`, discard-before-WQM `OpDemoteToHelperInvocation`, WQM-bracketed `image_sample` implicit LOD, `image_sample_b`, `image_get_lod`, divergent `v_cmpx_lt_f32` + `v_log_f32`/`v_exp_f32` sRGB, `exp mrt0 done`) on `VkHost`; optional `--dump-png` zlib-compressed PNG | exact pixel readback against CPU reference (`center=[211, 211, 143, 255]`, `clear=[20, 28, 42, 255]`, discarded holes stay clear colour; `Bias=3.0` mip 1 + `image_get_lod` exact), `0` validation errors |
| `visual_suite` | unified headless visual regression suite (`crates/gantry-host/src/bin/visual_suite.rs` + `visual_suite/*.rs`) running 6 deterministic GFX10.3 capability scenes through `VkHost` (`raymarch` `320x180`, `gfxstage` `256x256`, `mesh_shader` `256x256`, `textures_formats` `256x256`, `wave_lds` `256x256`, `depth_blend` `256x256`) and dumping zlib-compressed PNGs to `--dump-dir` for `tools/visual_check.py` comparison against `tests/golden/*.png` | per-scene non-blank/landmark CPU assertions, `0` validation errors, and `tools/visual_check.py` golden PNG delta check (`max_channel_delta <= 4`, `mean_abs_delta <= 0.5`; writes `<scene>-actual.png` and `<scene>-diff.png` to `target/visual-diffs/` on mismatch) |
| `gfxstage --barycentric` | (#373, #448) Pass 1: `emit_fragment_root_with` + `ParamWidths::with_raw_barycentrics(true)` reading raw perspective-centre `(i, j)` via `BaryCoordKHR.y`/`.z` alongside `v_interp_mov_f32` (`p0`) flat `(P0, P1-P0, P2-P0)` and comparing manual `P0 + i*(P1-P0) + j*(P2-P0)` (`mrt0`) against hardware `v_interp_p1_f32`/`v_interp_p2_f32` (`mrt1`) across `TriangleList` (CCW, CW, rotated), `TriangleStrip` (even & odd triangles), `LineList`, `LineStrip`, and `PointList` (where `maintenance5` is present). Pass 2: `PerVertexKHR` lowering with `ParamWidths::with_half_rows([1]).with_raw_barycentrics(true)` drawing `R` = direct `v_interp_p1_f32`, `G` = `p1 -> v_add_f32(+0.25) -> p2`, and `B` = `v_interp_p1lv_f16` (`src2 = 0.5h`) `-> v_interp_p2_f16 -> v_cvt_f32_f16` across all 4,096 pixels (`per_vertex_demo_shaders_match_interpreter` mirrors both Pass 2 shaders word for word in `spirv/tests/barycentric.rs`); asserts default-off refusals (`"raw barycentric read"`, unpaired/`"interp p1lv"`) and skips by name where `VK_KHR_fragment_shader_barycentric` is absent | exact `(i, j)` weight match (`0.00e0` diff on `TriangleList` and `PointList`), manual vs hardware attribute match (`<= 1e-6` across all 3,030 Pass 1 pixels), Pass 2 `PerVertexKHR` match (`<= 1e-4` across 4,096 pixels) on AMD RX 7900 XT/XTX (RDNA3), `0` validation errors |
| `gfxstage --pos-outputs` | (#455, #456) `emit_vertex_root_with` and `emit_mesh_root_with` + `ParamWidths::with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(...))`: (1) compacted Vertex `pos1` `ClipDistance[0]` + `CullDistance[0]` (`PA_CL_VS_OUT_CNTL = 0x0040_0201`) clipping left half `x < 0` and culling the lower-left triangle; (2) `PointList` `PointSize = 4.0` (`pos1.x`, `0x0021_0000`) verifying rasterized point footprint; (3) 2-layer `D2Array` + 2-viewport RDNA 2 side-bus `pos1.z = (vp << 16) \| layer` (`0x012C_0000`) with masked reserved-bit noise (`0x00A0_0800`); (4) compacted Mesh `pos1` `ClipDistance[0]` + `CullDistance[0]` (`0x0040_0201`, `draw_mesh_tasks`) repeating the half-clip + whole-triangle-cull proof; plus compile-time refusal checks (`"vertex export target"`, `"compressed export"`, `"vertex output semantic"`, `"mesh export target"`, `"mesh compressed export"`, `"mesh output semantic"`); skips by name where a device lacks an optional feature/limit; all 6 shaders mirrored word for word in `spirv/tests/pos_outputs.rs` | clipped/culled half and culled triangle match clear `[20, 28, 42, 255]`, unclipped triangle reads `[255, 0, 0, 255]` (for both Vertex and Mesh draws), `PointSize = 4.0` covers `16` centered pixels (`>= 9`), layer 0 left half reads red / right clear and layer 1 left clear / right green, `0` validation errors |
| `gfxstage --mesh --wave-state` | (RFC 0014 S8c) `emit_mesh_root` in wave-state mode: S8b's two-wave64 group (the 128-vertex strip, the allocation request under `s_cmp_eq_u32 wave_index, c` for `c = 0` and `1`) with an EXEC region before the exports: `v_cmp_le_u32 vcc, s7, v1` (the thread index against a root constant `T`), `s_and_saveexec_b64 s[12:13], vcc`, `s_cbranch_execz` over `v_readfirstlane_b32 s5, v1`, `s_mov_b64 exec, s[12:13]`, and the value as the green channel of `param0`; two pipelines created through `create_mesh_pipeline_ex` with the module's `required_subgroup_size` (asserted `Some(64)`) and full subgroups, each drawn six times (`T` = 0, 16, 40, 70 (wave 0 takes the EXEC branch, wave 1 does not), 128 (both do) and `T` = 40 with `V100`); a width of 128 is asserted refused as `"mesh subgroup size"` and a 100-lane group as `"mesh group size"`; where the host answers `Unsupported("mesh subgroup size")` or the device's subgroup operations do not cover the mesh stage it prints a named `SKIPPED:` line | each of the 12 128x16 images equals a CPU edge-function reference at every pixel clear of an edge (21,648 pixels): the triangle of lane `t` is red `2 t / 255` and green `max(T, 64 w)` for `t >= T`, `w = t / 64`, else 0 (a per-invocation lowering would show `t`), 1,340 covered pixels per full draw (659, 1,170, 915, 593 and 0 of them carry a green value) and 1,042 for `V100` (617 with green); `0` validation errors; `spirv/tests/mesh.rs` runs the same program word for word on an interpreter with real subgroups, in order and reversed (`the_wave_state_demo_program_matches_a_model_of_the_strip`) |
| `gfxstage --mesh` | (RFC 0014 S8a, S8b, #330) `emit_mesh_root`: one wave32 program of 32 threads (`s_mov_b32 m0, s0`, `s_sendmsg` message 9, `v_mbcnt_lo_u32_b32` lane index, `exp pos0`/`param0` of a six-vertex zig-zag strip, `v_cmp_eq_u32` + `v_cndmask_b32` for bit 31, `v_cmpx_ne_u32` for a lane that exports no primitive, `exp prim`) with `flip_y: true`, and a pixel program that reads `param0` with a flat `v_interp_mov_f32` into `R8G8B8A8Unorm`, drawn through `create_mesh_pipeline` and `draw_mesh_tasks` seven times with three root constants (M0, a lane that culls, a lane that stays silent); S8b then draws a 128-lane group of two wave64s (the same strip at 128 vertices and 126 triangles, `x = 2 n / 127 - 1`, colour `2 n / 255`, thread index `wave_index * 64 + lane` from `s3` bits 27:24 and `v_mbcnt_lo`/`hi`) whose allocation request sits under `s_cmp_eq_u32 wave_index, c`, as two pipelines (`c = 0` and `c = 1`: the latter proves the publisher is the sending wave's lane 0, not thread zero), each drawn seven times on a 128x16 target (`V128 P128`, `V0 P128`, bit 31 on lane 100, lane 70 silent, `V100 P128`, `V128 P60`, `V3000 P3000` clamped); it also asserts five refusals by name (`"mesh alloc request placement"` for an unconditional two-wave send, a range `s_cmp_lt_u32` guard and a wave the group does not have, `"mesh output topology"`, `"mesh output counts"`) | each of the seven 32x16 images equals a CPU edge-function reference at every pixel whose centre is more than 1e-3 from an edge (3,584 pixels): `V6 P4` draws the four triangles (308 covered pixels, each its provoking vertex's colour `51 t`), `V0 P4` draws nothing, bit 31 on lane 2, an index at the vertex count (`V5`) and a silent lane 1 each leave one triangle clear (231), `V6 P2` draws two (154), `V100 P99` clamps to the declared 6 and 4 and equals `V6 P4`; `0` validation errors; `spirv/tests/mesh.rs` runs the program word for word on an interpreter (`the_demo_program_matches_a_model_of_the_strip`); S8b: each of the 14 128x16 images equals the reference at every pixel clear of an edge (25,256 pixels): `V128 P128` draws all 126 triangles (1,340 covered pixels, 670 of them in the half the lanes 64 to 127 draw, in both polarities), `V0` nothing, bit 31 on lane 100 and a silent lane 70 leave one triangle clear (1,329), `V100` stops at triangle 97 (1,042), `P60` draws 60 (637) and `V3000 P3000` equals `V128 P128`; `spirv/tests/mesh.rs` runs both programs word for word on an interpreter (`the_join_demo_program_matches_a_model_of_the_wide_strip`); #362 then draws the late-elected form (RFC 0014 section 5.4): after a thread-index prefix diamond against the runtime threshold in `s1` (200 in some draws, leaving a whole wave's EXEC empty there and taking the execz arm, both arms reconverging upstream of the guard with EXEC restored) the guard block compares the thread index equal to 0 and to 70 into EXEC and branches on empty EXEC to the join, the elected wave alone sends, and the arm's channel-less `pos0` and single-dword `prim` between the send and the join are replayed at the join by the elected lane alone; with no primitive export after the join only triangle `elected` can draw, five draws each (`V128 P128 T200`, `V70 P128 T10`, `V128 P70 T10`, `V0 P128 T10`, counts clamped above the maxima at `V3000 P3000 T200`), 18,040 pixels equal to the reference at every pixel clear of an edge (10 covered pixels per full draw at `elected = 0`, 11 at `70`), two further refusals by name (`"mesh alloc request placement"` for a lane-only late guard, `"mesh arm export"` for a channelled arm position export), `0` validation errors; `spirv/tests/mesh.rs` runs the same shape on the group interpreter at `c = 0, 64, 70` with scalar, EXEC-greater and lane-mask-chain prefixes (`a_late_guard_elects_exactly_one_wave_whichever_constant_it_tests`); #378 then draws the B form: the send block branches on VCC to the join or falls through to an arm block holding its `s_barrier`, a channel-less `pos0` and the single-dword `prim`, the join holding the program's own `s_barrier`, with the arm primitive replayed at the join under `valid && thread == c && c < P'` only when the gate wave in `s1` is the elected thread's wave; two pipelines (`c = 0` and `c = 70`), each in both gate polarities (`V128 P128`, `V128 P70`, `V70 P128`, no-gate, `V0 P128`), 18,040 pixels equal to the reference at every pixel clear of an edge (10 covered pixels per drawn frame at `elected = 0`, 11 at `70`), `0` validation errors; `spirv/tests/mesh.rs` runs the full synthetic shader shape (G's insts 0-25 with the saved-pair phi, gate by wave, both thread-index forms) on the group interpreter at `c = 0, 63, 64, 70, 127` (`a_bform_arm_barrier_replays_only_under_the_gate_for_each_elected_thread`) and pins the CFG ladder G/S/B to J (`bform_cfg_plan_pins_j_as_the_exit_every_invocation_reaches`); #330 then draws two disjoint triangles from a six-vertex wave32 mesh program through `emit_mesh_root_with` and `ParamWidths::with_half_rows([1, 2])`: `param0` a 32-bit row `(t, 0.5, 2.0, 1.0)`, `param1` a compressed export and `param2` one plain export of two packed dwords, the halves `0x0001`, `0x7BFF`, `0xFBFF`, `0x03FF` (triangle 0) and `0x3C00`, `0xBC00`, `0x3555`, `0x4000` (triangle 1), read by `v_interp_p1ll_f16`/`v_interp_p2_f16` pairs (`emit_fragment_root_with`, widths from the same row list, `check_param_link`) into two `R16G16B16A16Float` targets and by a flat `v_interp_mov_f32` into an `R32G32B32A32Float` one; the three draws (`V6 P2`, `V3 P1`, `V0 P2`) equal the halves bit for bit at every pixel more than 1e-3 from an edge (1,536 pixels), seven refusals and width checks by name, `0` validation errors; `the_half_row_demo_pair_carries_each_triangles_halves_to_the_pixel_program` runs both programs word for word on an interpreter, and (#363, `gfxstage/f16split.rs`'s mesh half) a plain 4-dword export of `param1` split into rows 1 and 2 (row 1 per-triangle dwords, row 2 constant `0x00013C00`/`0x4000FBFF`), read by `attr1` channels 0 to 3 into two `R16G16B16A16Float` targets, three draws (`V6 P2`, `V3 P1`, `V0 P2`) equal bit for bit outside the 1e-3 edge band, its refusals asserted by the shared checker under `--f16io`, run word for word by `the_mesh_split_demo_pair_carries_eight_halves_through_both_rows` |
| `gfxstage --dpp-pixel` | (RFC 0007 section 6.5, #338, #466, #539, #544) hand-encoded pixel programs: Draw 1 (`v_cmpx_eq_u32` even-x pixels on a 32x32 target reading switched-off quad neighbours via `quad_perm:[3,2,1,0]` and `[1,1,1,1]` `fi:1`, while `fi:0` keeps `7.0`); Draw 2 (one-pixel triangle under `s_wqm` reading helper quad lane 1 via `quad_perm:[1,1,1,1] fi:1`); Draw 3 (#466 EFEM: 1-pixel right-triangle at `(12, 8)` running an entry-`EXEC` `global_load_dword` with poisoned addresses on helpers plus a helper-only `s_cbranch_execz` inside WQM entered via `quad_any` and read via `quad_perm:[1,1,1,1]`, mirrored word for word in `spirv/tests/efem.rs::demo_lone_right_triangle_words`); Draws 4–8 (#468/#345/#469/#505 diamond `v_cndmask_b32`/`f16`/`ds_swizzle_b32`, `Input::{Position,FrontFace,BaryCoordKHR}`, `fi:0` `QuadBroadcast`, `GetLod` + `image_atomic_umin`, `HalfLive` `LO`/`HI`); Draw 9 (#539: 1-pixel right-triangle at `(12, 8)` proving WQM waterfall `v_readfirstlane_b32` with helper-only second iteration, waterfall partition invariant read via `quad_perm`, `s_not_b64` + disjoint-scoped `v_cndmask_b32`, and `HelperOff` `v_readfirstlane_b32`, mirrored word for word in `spirv/tests/dpp_partial.rs::demo_waterfall_readfirstlane_words`); Draw 10 (#544: 2-covered-pixel quad at `(12, 8)`/`(13, 8)` proving Case A1 `HelperOff` `v_min_u32` and Case A2 `WqmWide` `v_or_b32` whole-wave reductions via `OpGroupNonUniform*` + `QuadSwap` with `uses_subgroup_arithmetic && !uses_subgroup_shuffle && !uses_subgroup_ballot`, mirrored word for word in `spirv/tests/dpp_partial.rs::demo_wave_reduce_words`). Also checks named refusals (`dpp unlaunched lane`, `dpp helper lane`, `unlaunched lane side effect`) and prints a named `SKIPPED:` line if `shaderDemoteToHelperInvocation`, subgroup arithmetic, or pixel subgroup ops are missing | Draw 1 (`512` even-x pixels exact), Draw 2 (`pixel (13,9) read 269`), Draw 3 (`113.5` helper-computed value + `42` guarded entry-`EXEC` `global_load`, zero GPU faults), Draw 9 (`[21.5, 22.5, 121.5, 20.5]` at `(12, 8)`), Draw 10 (`(12, 8) = [22.0, 23.0, 20.0, 12.0]`, `(13, 8) = [22.0, 23.0, 21.0, 13.0]`), named refusals, `0` validation errors |
| `gfxstage --nest-exit` | (#369) a hand-encoded pixel program whose selection merge is the virtual exit: block 0 branches to a jump arm (`v0 = 0.0` -> shared end) or to block 1, whose other successor is the own end; a synthetic loop in between exits to the shared end (`exp mrt0 v0 done`); the own end narrows EXEC to nothing and discards (`exp null done`). The shared end branches to a returning synthetic merge; the own end, in block 1's arm, keeps its own return after the demote. Four draws at root constants `(s0, s1)` = `(0, 0)`, `(0, 1)`, `(1, 0)`, `(1, 1)` on an 8x8 `R8G8B8A8Unorm` target cleared blue; a named `SKIPPED:` where `shaderDemoteToHelperInvocation` is missing | 256 pixels exact: `(0, *)` exports 0.0 black `[0, 0, 0, 0]` from the shared end, `(1, 1)` loops to it and exports 1.0 white `[255, 255, 255, 255]`, `(1, 0)` discards and the clear `[0, 0, 255, 255]` survives; `0` validation errors; `spirv/tests/graphics.rs` runs the same words on the stage interpreter for the export paths |
| `gfxstage --masked-sample` | (RFC 0007 section 6.6, #380, #406, #534) hand-encoded pixel draws on a 32x32 `R32G32B32A32Float` target cleared to `-5.0`: draw 1 computes coordinates `(0.5, px * 0.25)` inside an `s_wqm` bracket, restores EXEC and narrows to even-x lanes (`v_cmpx_eq_u32`); draw 2 (#406) enters WQM, runs a loop whose body loads the `0.25` scale via `s_load_dword` + `s_add_u32` in a no-EXEC-phi block and brackets the narrowing + implicit `image_sample` with `s_mov_b64` save/restore back to the loop header before restoring saved entry EXEC (`s_and_b64`) at exit; draw 6 (#534) runs a sampled image read (`s[0:7]`, `s[8:11]`) whose result feeds a subsequent masked `image_sample` alongside a 2D `image_store` (`s[20:27]`) writing `1` to an `R32Uint` storage image on even-`x` lanes, asserting default `"masked image sample helper lane"` refusal vs `EmitOptions::with_readonly_resources([ReadOnlyResource::SampledImagesDisjointFromStorageWrites])` compilation | even-x pixels read mip 1 green `[0, 1, 0, 1]` through derivatives over masked odd-x lanes while odd-x pixels keep `-5.0`, draw 6 storage image reads `1` on even-`x` / `0` on odd-`x` in `x = 0..32`, printing `masked implicit sample + loop WQM (#406) + Slice 4 (#468) + PS-4 (#506) + SampledImagesDisjointFromStorageWrites (#534) PASS`, `0` validation errors (or `SKIPPED:` if a feature is missing); `spirv/tests/maskedsample.rs` runs the loop, readonly-disjoint draw, and refusal shapes on the stage interpreter |
| `gfxstage --wqm-side` | (#391, #406, #436, #504, #521) hand-encoded pixel draws on an 8x8 `R8G8B8A8Unorm` target cleared blue (`FragCoord.x` predicates): draw 1 saves exact EXEC, widens with `s_wqm` and runs `global_store_dword`, `global_atomic_add` and `exp mrt0 done`; draw 2 (#406) runs the store and atomic inside a loop under the loop-header WQM EXEC phi while bracketing an inner `v_cmpx` narrowing with `s_mov_b64` save/restore, then restores saved exact EXEC with `s_and_b64` before `exp mrt0 done`; plus #436 narrowed-WQM `if/else`, `SIWholeQuadMode` `s_andn2_b64` discard + exact restore, wave32 `s_wqm_b32`, #504 draws 6–7 (`pre-WQM -> 2x mid-WQM discard -> s_wqm re-widen -> s_cbranch_execz exp null done vm -> exact restore` and `conditional WQM + s_or join + dead-quad culling`), and #521 draw 8 (`SGPR-const s_cselect_b64 mask phi + live-SCC s_andn2_b64 under WQM + s_cmp_lg_u64`); a named `SKIPPED:` where `shaderDemoteToHelperInvocation` is missing | 64 pixels exact and storage/atomic readbacks exact across draws 1–8 (`0` validation errors); `spirv/tests/wqm_side.rs` runs all demo shaders word-for-word alongside sequential re-widening, `quad_uniform`, `sub_of`, `s_cbranch_execz`/`execnz`, live-SCC WQM/`Unsafe`/`quad_any` checks, SGPR-const `s_cselect_b64` + `s_cmp_{eq,lg}_u64` checks, and demote-refusal shapes on the stage interpreter |
| `gfxstage --f16io` | (RFC 0015 F1, F2) `emit_vertex_root_with` and `ParamWidths`: a vertex program exports `0x7BFF_0001` and `0x03FF_FBFF` (halves `0x0001`, `0x7BFF`, `0xFBFF`, `0x03FF`) with a compressed export to row 0 and as two plain packed exports to row 1, `+inf`/`-inf`/`-0`/`1.0` compressed to row 2, and four 32-bit floats to row 3 (not a half row); a pixel program with the default `ParamWidths` reads every component flat (`v_interp_mov_f32`) into four `R32G32B32A32Float` targets. It also asserts the refusals `"16-bit export on a 32-bit row"`, `"16-bit row dword"`, `"compressed export enable"`, `"compressed export"` (position) and `check_param_link`'s `"param width mismatch"`; then F2: a vertex program writes a four-half row (vertex values `(P0, P1 = P2)` of `0x3C00/0x3C08`, `0x3555/0x3555`, `0x3C00/0x3C02`, `0xC000/0xC008`) of one right triangle with 8-pixel legs through a compressed export, and a pixel program built with `emit_fragment_root_with` (half row 0) reads it with four `v_interp_p1ll_f16`/`v_interp_p2_f16` pairs (`op_sel[3]` writes the high half) and exports the two result dwords, plus two kept-half dwords (a p2 into a register that is not its source 2), with compressed exports to two `R16G16B16A16Float` targets; it also asserts the F2 refusals by name (`"interp f16 on a 32-bit row"`, `"interp f32 on a 16-bit row"`, `"interp mov on a 16-bit row"`, `"interp f16 channel"`, `"interp p1lv"`, `"interp f16 modifier"`, `"interp f16 round mode"`, `"unpaired interp p2"`, `"interp attribute mismatch"`) | all 4,096 components of the 16x16 targets equal the exact f32 of their half bit for bit (`0x33800000`, `0x477fe000`, `0xc77fe000`, `0x387fc000`, the infinities, `-0`), `0` validation errors; `spirv/tests/half_export.rs` runs the demo's two programs word for word on an interpreter, and the compressed form over all 65,536 half patterns; F2: pixel (1,1) of the four halves is the oracle's single rounding `0x3c03,0x3555,0x3c01,0xc003` (per-step rounding would give `0x3c04,0x3555,0x3c00,0xc004`), the constant half `0x3555` and the kept halves `0x4400` are exact at all 28 pixels with `x + y <= 6`, and all 112 halves are within one f16 ulp of the oracle (the exact count is printed), `0` validation errors; `spirv/tests/half_interp.rs` runs the F2 pair word for word on an interpreter at those 28 pixels and the rounding over about 20,000 f32 values (every midpoint of a sampled half pair and its neighbours, the overflow threshold, subnormals, NaNs and a pseudo-random sweep) against a table-driven nearest-even oracle; with `--native` (F4, `gfxstage/f16native.rs`): a hand-assembled `Float16` + `StorageInputOutput16` pair (an `f16vec4` at `Location 0` over the same triangle, widened by `OpFConvert` into an `R32G32B32A32Sfloat` target) on a second logical device with the two features enabled, so `Features` is unchanged; prints `native_f16_io: matches_isa=true value=0x3C03` for the section 5.3 vector on AMD RX 7900 XT/XTX (RDNA3), pixel (1,1) halves `0x3C03,0x3555,0x3C00,0xC003` against one rounding `0x3C03,0x3555,0x3C01,0xC003`, `all_four_halves_match_isa=false`, and over 112 values 96 equal nearest even and all 112 the exact value rounded toward zero (a measurement: only the constant half and a 4-ulp sanity bound fail the run); a named `SKIPPED: native_f16_io: the device lacks ...` where a feature is missing; and (#363, `gfxstage/f16split.rs`'s vertex half) a plain 4-dword export of `param0` split into rows 0 and 1 (the eight halves `0x0001, 0x7BFF, 0xFBFF, 0x03FF, 0x3C00, 0xC000, 0x3555, 0x4000`) read by `attr0` channels 0 to 3 into two `R16G16B16A16Float` targets, all 256 pixels exact (2,048 halves), ten split refusals and width checks by name in the shared checker, run word for word by `the_vertex_split_demo_pair_carries_eight_halves_through_both_rows`; and (#484 `gfxstage/f16interp.rs` Draw 4, `compile_fresh_vgpr_half_live_fragment` under `with_hardware_vgprs(4)`) packs `p1ll -> p2` into fresh scratch `v5` (`.lo` + `.hi`), writes fresh `v8.lo` with `v_add_f16` read single-half by `v_fma_mixlo_f16` into `v7.lo` + `v_fma_mixhi_f16` into `v7.hi`, all 28 interior pixels exact (mirrored word-for-word by `gfxstage_f16interp_fresh_vgpr_half_live_matches_gpu_demo`) |

## The four large demos

### `resources --vkhost`

One run boxes a `VkHost` as `Box<dyn HostGpu>` and walks the trait in the order
it was implemented. Every stage compares its readback byte for byte and checks
that group's named refusals and stale ids.

1. **Device.** The adapter, device and feature reports agree with the physical
   device.
2. **Buffers.** A 4 KiB pattern round-trips through upload and readback buffers.
   Checks: the named buffer refusals, a stale id after its slot is reused, and
   the release of a buffer destroyed while mapped. When
   `Features::device_host_coherent_buffers` is `true`, also allocates
   `MemoryClass::DeviceHostCoherent` buffers with all usage flags, writes inputs
   directly via `buffer_host_ptr`, verifies `map_buffer` sees the same bytes,
   dispatches a BDA compute shader, waits on the fence, and reads the 64/64
   GPU-written `u32` words back directly through `buffer_host_ptr` (otherwise
   asserts the fail-closed `Unsupported` refusal and prints `SKIPPED`).
3. **Command lists and fences.** The pattern is copied upload to device to
   readback on a command list, submitted with a fence signal, waited for and
   compared. A second submission chains on the fence. Checks: a wait timeout, a
   wait satisfied from another thread, the recording and submission refusals,
   stale list and fence ids, and a replay of the canonical `buffer_copy` trace.
4. **Textures.** A mipmapped array texture with sRGB, cube and volume views.
   Copies go buffer to texture to buffer through padded pitches, and texture to
   texture with two mips in one call. A depth plane round-trips. A barrier chain
   whose batch splits on an overlapping window is walked.
5. **Root signatures and pipelines.** RFC 0008 signatures, including one with
   registers `b1` and `s1` and a static sampler; a hand-written compute module,
   an emitted one, and a graphics pair whose fragment stage declares set 0. Each
   is bound on its list kind with root constants and a root V#.
6. **Render passes.** A 16x16 RGBA8 target with a D32 depth plane: a triangle, a
   covering triangle through two scissors (one clamped at `x = 0`) and an
   indexed quad behind them in one pass; a clear load bounded by a render area
   in another; clears inside an open pass. Then a dispatch that reads root
   constants and a root SRV and writes a root UAV. Every colour, depth and
   result word is compared with a CPU model.
   (#331) Colour write masks: an RGBA8 target cleared to a known colour is
   drawn through `ColorWriteMask`s, the full mask as the control, red+blue,
   green, alpha, rgb and the empty mask, and a blend into rgb only and into
   alpha only. Every channel outside the mask keeps the clear colour, the empty
   mask writes nothing, and a mask gates the blended result, all read back
   exactly.
   (#344) Stencil test state (`resources/stencil.rs`): an 8x4 RGBA8 target and
   a depth/stencil attachment cleared to stencil 0 take a script of scissored
   full-screen draws through eleven pipelines (`DepthState::stencil`), with
   `set_stencil_reference` between draws, some before the pipeline bind and
   some after. Marking draws write the stencil plane only (an empty colour
   mask): `Replace` at references 1, 2 and 3 over overlapping regions through
   one pipeline, a write mask of `0xf0`, `Invert`, `IncrementClamp`,
   `DecrementWrap` and `IncrementWrap`, the fail op of a `Never` compare and
   the depth-fail op of a stencil test that passes under a `Never` depth test
   (neither the pass op), and the second draw of the list (the first
   `Replace`, the first draw that reads the reference) reading the initial
   reference 0, no reference ever having been set (the `Invert` before it
   does not read the reference).
   Testing draws (`Equal`, seven references and two read masks) colour the
   pixels whose stencil matches. A CPU model of D3D12's rules runs the same
   script and the colour target must equal it byte for byte, so every
   pixel's colour says which stencil value it held. Checks: a stencil state on
   a pipeline with no depth attachment and on one with a depth-only format are
   refused (`"stencil state without a stencil format"`), as is a reference on
   a compute list and on a list that is not recording. A device with no
   depth/stencil attachment format prints `stencil: SKIPPED: ...`.
   (#360) Depth bounds and conservative rasterization
   (`resources/hoststate.rs`, plus the mesh variants in `resources/mesh.rs`):
   an 8x2 target over a depth plane prepared column by column (stored depths
   0, 1/8, ..., 1) is drawn through one bounds pipeline with the range set
   between draws (`[1/4, 3/4]`, `[1/2, 1]`, `[0, 0]`, endpoints included, the
   first draw reading the unset default `[0, 1]`), read back exactly against
   the CPU model; a bounds test with no depth attachment, an inverted or NaN
   range, a compute list and a closed list are refused by name. A thin 16x16
   triangle is drawn with conservative rasterization off (the exact centre
   rule) and on: on draws every pixel whose square the triangle touches and
   no pixel past the documented bound (the device's base overestimation size
   plus a pixel half diagonal and half a pixel), inside which the exact set
   is the implementation's; the counts and the farthest centre drawn are
   printed. The mesh variants repeat both over a `D32Float` plane cleared to
   0.5 (outside range draws nothing, `[0.5, 0.5]` draws, the default draws)
   and one mesh triangle. A device without `depthBounds` or without
   `VK_EXT_conservative_rasterization` prints a named `SKIPPED:` line and
   refuses by name instead.
7. **Descriptor heaps and tables.** Raw and structured V#s written into heaps,
   one copied from a staging heap, plus a T# where the device has set 0, and a
   structured V# dispatch covering `s_buffer_load` plus `MUBUF` `idxen`/`offen`
   with `OOB_SELECT=0` and `OOB_SELECT=1`. `SamplerDesc` anisotropy,
   border, compare and `mip_filter` values are accepted or refused by name; an
   extended sampler (`Descriptor::SamplerEx`, RFC 0012 SX1) is accepted in a
   sampler heap and refused by its kind row in an SRV heap, and a custom colour
   (and, SX2, a min/max reduction; each when its `Features` flag is false, and
   accepted where it is true, SX3 for the colour) is refused by
   name there and in `create_root_signature_ex`'s static samplers (an `extended_samplers` host only; otherwise the one refusal
   is `Unsupported("extended samplers")`). A
   table is bound over the heaps and a dispatch reads its inputs and writes its
   result through the table's range addresses. Checks include a heap destroyed
   under a recorded table.
   (RFC 0013 VH1) `Features::descriptor_heap_roots` reads true, and a
   signature with one `ResourceHeap` and/or `SamplerHeap` (alone, both, after
   constants) is created, while two of one class (`"duplicate heap root"`) and
   `set_descriptor_heaps` with two heaps of one class
   (`"descriptor heaps of one kind"`) are refused and leave the list
   recording. `resources --vkhost --heap` runs them end to end (below).
8. **Global barriers.** A dispatch's root-UAV write is ordered before a copy
   with `GlobalBarrier::new(COMPUTE_SHADING, SHADER_WRITE, COPY, COPY_READ)`,
   and a copy before a dispatch that reads it with `GlobalBarrier::FULL`. Both
   read back exactly under synchronization validation. Checks: a list that is
   not recording, a barrier inside a render pass, a compute stage on a copy
   list, an access outside its stages.
9. **Indirect execution, queries/timestamps, and selective depth/stencil
   clears.** Compute-generated `DrawArgs`, `DrawIndexedArgs`, and `DispatchArgs`
   drive `dispatch_indirect`, `draw_indirect`, and `draw_indexed_indirect`
   (including counted draws where `drawIndirectCount` is supported) with exact
   8x8 pixel and UAV readback; occlusion queries distinguish visible vs
   depth-culled draws (`occ=(16, 0)`), timestamps read back monotonically with
   `timestamp_frequency > 0`, and `clear_depth_stencil_planes` clears depth or
   stencil independently while preserving the other plane.

10. **Mesh bring-up, checks and draws (RFC 0014 H2 and H3, `resources/mesh.rs`).** Run on the
    concrete `VkHost` before it is boxed: `VkHost::mesh_limits()` equals a fresh
    query of the physical device (the value `probe` prints), the device was
    created with `VK_EXT_mesh_shader` exactly when `MeshLimits::meets_floor()`
    holds and its stage sets (`Features::pipeline_stages()`) carry the mesh bit
    exactly then, and `Features::mesh_shaders` equals the floor (what `probe`
    reports).
    `VkHost::check_mesh_pipeline` runs RFC 0014 section 7.3's rows 1 to 8 over the
    conformance suite's minimal mesh module and edits of it, each refusal
    named from the device's own limits: a task stage (`"task shaders"`), a
    DXIL module (`"mesh shader module"`), `OutputVertices` one above the
    device's limit (`"mesh output counts"`), a `LocalSize` one above its group
    width (`"mesh workgroup size"`), a pinned size of 3 and the device's largest
    (`"mesh subgroup size"` unless the device can pin the mesh stage with
    explicit size control or RFC 0024's exact default-width fallback, which
    keeps `REQUIRE_FULL_SUBGROUPS`). On a device below the floor every refusal
    is `"mesh shaders"`.
    H3 then draws a hand-assembled `MeshEXT` module (a 64-invocation group, 64
    declared vertices and primitives, `SetMeshOutputsEXT(12, P)`; invocation
    *n* writes vertex *n* and primitive *n*, four solid triangles, workgroup
    *g* drawing row *g*) through `create_mesh_pipeline` into a 32x16 target and
    compares every pixel with a CPU edge-function reference: direct draws of
    one group with `P` = 4, three groups with `P` = 2 and two with `P` = 0 (the
    count, not the declared maximum, bounds the draw); a task stage,
    `OutputVertices` one above the limit, a group count of `u32::MAX`, a zero
    count and a vertex draw on the mesh pipeline are refused by name and leave
    the following draw intact. The indirect draws read records a compute list
    wrote in the same submission, ordered by a global barrier: a count buffer
    holding 2 of a maximum of 4 draws only the first two records, 5 of 4 draws
    four, 0 draws nothing, and a plain multi-draw reads records 16 bytes apart;
    a stride of 8, a misaligned address and a count above
    `maxDrawIndirectCount` are refused by name. A device below the floor has
    the flag false and every mesh entry point answers
    `Unsupported("mesh shaders")`.

It also checks that a host opened without a window answers
`Unsupported("swapchain")`.

### `texsample --vkhost`

1. The base `image_sample` program runs through `VkHost`: the texture's view
   takes an image slot with `image_slot`, and `acquire_sampler_slot` returns
   slot 1, shared with an equal static sampler.
2. Graphics draws then sample with `BorderColor::OpaqueWhite` and
   `OpaqueBlack`, each with mixed `filter` and `mip_filter`.
3. A `CompareOp::Less` shadow-sampling draw runs when `R32_SFLOAT` has the
   features it needs, and prints `SKIPPED` otherwise.
4. Anisotropy is not drawn with. A static sampler with `max_anisotropy` is
   created when the device supports it, and a zero and an over-limit value are
   refused as `Unsupported("sampler anisotropy")`.
5. Mixed 1D, 1DArray, 2D (`4x4`), 2DArray and 3D (`4x4x4` volume)
   `Descriptor::Texture` SRV heap proofs compiled with `emit_compute_root`
   sample exact texels, array layers and linear-interpolated Z midpoints across
   invocations, followed by cube ALU (`v_cubeid/sc/tc/ma_f32`), 6-face
   `Cube`/`CubeArray` `image_sample_l`, `image_gather4` (green channel, 4
   corners), and `D32Float` `image_sample_c_lz` depth comparison.
6. Mirror-once (#274): when the device reports `Features::sampler_mirror_once`
   (Vulkan 1.2 `samplerMirrorClampToEdge`), a 16x16 target samples the 4x4
   image at `uv = FragCoord / 4 - 2`, so each pixel is the centre of texel cell
   `(x - 8, y - 8)` and the draw covers normalized coordinates `[-2, 2]` on both
   axes. Three nearest samplers (`MirrorOnce` on every axis, on U with V
   repeating, on V with U repeating) read back 256 pixels each, exactly: the
   cells `-4..=-1` mirror once, the cells `-8..=-5` and `4..=7` take the edge
   texel, and the image itself sits in `0..=3`. A static sampler with the mode
   is accepted too. Without the feature the demo reports
   `samplerMirrorClampToEdge ABSENT` and checks that a sampler slot and a
   static sampler are refused as `Unsupported("sampler mirror once")`. On
   lavapipe, `scripts/linux-validation.sh` states which of the two branches
   it ran.
7. Extended samplers (RFC 0012 SX1, #281): a 4x4 image is drawn to a 4x4
   target at `uv = FragCoord / 4 - 1/16`, a quarter texel before each texel
   centre, where a nearest and a bilinear filter differ (15 of the 16 pixels).
   The sampler's filter follows the LOD, so each of eight draws samples at LOD 0
   (magnified) or LOD 1 (minified, on the one-level image): a legacy nearest and
   a legacy linear sampler, a `SamplerDescEx` with nearest min and linear mag
   (the bilinear image at LOD 0, the nearest one at LOD 1) and one with linear
   min and nearest mag (the reverse). Nearest images are compared exactly with a
   CPU model, bilinear ones within one 8-bit step (the run prints the worst step
   observed; 0 on the RX 7900 XT). One slot is asserted for a legacy sampler and
   its `from_legacy` form, for min and mag both nearest, and for a white custom
   colour against opaque white; four distinct samplers take four slots. A
   custom colour where `Features::sampler_custom_border_colors` is false
   (`Unsupported("sampler custom border colour")`), a reduction
   with a comparison (`InvalidArgument("sampler reduction with compare")`), a NaN
   colour (`InvalidArgument("sampler border colour")`) and, where
   `Features::sampler_reduction` is false, a `Min` or `Max` reduction
   (`Unsupported("sampler reduction")`) are refused by name by
   `acquire_sampler_slot_ex` and `create_root_signature_ex` alike.
8. Sampler min/max reduction (RFC 0012 SX2, #282): a 2x2 `R8G8B8A8Unorm`
   image whose four texels are distinct in every channel
   (`[10,200,90,40]`, `[250,20,60,120]`, `[70,140,220,200]`, `[130,80,10,248]`)
   is drawn to a 4x4 target at `uv = FragCoord / 4 + 3/8`, so pixel (0, 0)
   samples the image centre with a bilinear sampler. The same sampler runs with
   `WeightedAverage`, `Min` and `Max` at LOD 0 and LOD 1; the readback is the
   per-channel average `[115,110,95,152]` (within one 8-bit step; 0 on the
   RX 7900 XT), minimum `[10,20,10,40]` and maximum `[250,200,220,248]`
   (exact), three different colours, in three different slots (the
   weighted-average extended sampler shares its legacy slot). A `compare` plus
   `Min` is `InvalidArgument("sampler reduction with compare")` for a slot and a
   static sampler (P1). Where the device lacks `samplerFilterMinmax` or
   `filterMinmaxImageComponentMapping` the run prints `sampler reduction
   ABSENT` with both values and checks `Unsupported("sampler reduction")` for a
   slot, a static sampler and a heap write (P3). Either way it asks
   `VkHost::view_supports_reduction` of a 4x4 sampled texture of each neutral
   format and prints the formats that lack `SAMPLED_IMAGE_FILTER_MINMAX` (P6;
   the 14 BC formats on the RX 7900 XT, 47 of 61 creatable formats supporting
   it). The non-`--vkhost` run builds `VkSampler`s from S#s with `FILTER_MODE` 1
   and 2 where the device reports reduction and checks `"sampler min/max
   filter"` otherwise. On lavapipe, `scripts/linux-validation.sh` states which
   branch it ran.
9. Custom border colours (RFC 0012 SX3, #283): the same 4x4 draw as the
   reduction's, but every coordinate is two image widths past the far edge on
   both axes (`uv = FragCoord / 4 + 2`) through a nearest sampler with
   `AddressMode::Border`, so every pixel is the sampler's border colour. The
   colours `(0.25, 0.5, 0.75, 0.125)` and `(0.5, 0.25, 0.125, 0.75)` come back
   bit for bit from a 32-bit float image into a 32-bit float target at all 16
   pixels, in two slots; the same draws from an `R8G8B8A8Unorm` image read the
   colour within half an 8-bit step (the RX 7900 XT stores a custom colour with
   the sampled image's precision and reads 0.50 steps off, which the run
   prints; lavapipe reads 0.00). A custom colour equal by value to opaque white
   shares the built-in's slot and `VkHost::custom_border_samplers()` stays 0;
   the first real colour makes it 1, a signature's static sampler of the same
   description shares its slot and sampler, the second colour makes it 2, and
   after the holds go, the signature goes and a later acquire collects the
   retirements it is 0 again (the count of section 14.2). The sampler array
   is the RFC 0005 set 0 backend of the device (descriptor buffer, or the
   RFC 0023 legacy update-after-bind descriptor set), so each run is also the
   descriptor-buffer/set validation run of section 14.4: a custom-border sampler
   written into it and sampled with is validation-clean on the RX 7900 XT and on
   lavapipe (O-8). `Features::max_custom_border_colors` is the device's
   `maxCustomBorderColorSamplers` capped at the sampler array's slot count (2,049 asked for since RFC 0013 VH2; device
   limit 4096 on the RX 7900 XT, 32768 on lavapipe). Where the device lacks
   `customBorderColors` or `customBorderColorWithoutFormat` the run prints
   `custom border colours ABSENT` and checks `Unsupported("sampler custom
   border colour")` for a slot and a heap write, and that a colour equal to
   opaque white is still accepted.

   After the main host is gone the run opens one `VkHost` per A8 path
   (`A8Hook::Auto` and `A8Hook::Fallback`) and samples an `A8Unorm` texture
   outside `[0, 1]` with the custom colour `(0.25, 0.5, 0.75, 0.125)`
   (section 14.3, P8). Native A8 reads `(0, 0, 0, 0.125)` and the fallback
   `R8_UNORM` view read through `(ZERO, ZERO, ZERO, R)` reads
   `(0, 0, 0, 0.25)`: the border's alpha on one path, its red on the other,
   printed as observed (each within half an 8-bit step) and asserted to differ.
   The fallback half runs only where the device
   enables `borderColorSwizzleFromImage` (true on the RX 7900 XT and on
   lavapipe); elsewhere that pairing is undefined, so the run names it
   `SKIPPED` and does not draw it, as the reduction draws never use an invalid
   pairing. A device with no native A8 skips the native half by name. `scripts/linux-validation.sh`
   states which branch lavapipe took.
10. The named slot refusals are checked (the mirror-once row only when the
   feature is absent).

Known MoltenVK 1.4.2 gaps (documented in RFC 0023 section 15, not masked):
cube `gather4` returns zero so `texsample --vkhost` fails at
`gather4 face=0 corner=0`, `texstore` sees a different `image_atomic_add`
old value (`old[0]`), `texsample --vkhost --heap --scrub` hits #17's named
`unsupported: sampler lod bias` refusal from the portability subset gate
(`samplerMipLodBias = false`, not a fallback bug), `VK_EXT_mesh_shader` is
absent for `visual_suite --all`, and the descriptor-buffer-only `edge` case is
out of this fallback's scope. The legacy-binding paths that pass hardware
validation with 0 validation errors include `texsample --vkhost --heap`/`--static`,
`texload`, `formats --vkhost`, `gfxstage`, `raymarch` and
`mubuf --tbuffer --vkhost`.

### `texstore`

Always through `VkHost`.

1. A 4x4 `R8G8B8A8Unorm` 2D texture and a 4x4x3 `R16G16B16A16Float` 3D texture,
   both `STORAGE | COPY_SRC`, are written as T#s into a shader-visible UAV heap.
2. Compute dispatches write them with `OpImageWrite`, reading the storage slot
   from the heap record through an RFC 0008 table address.
3. After `UnorderedAccess` to `CopySource`, every texel is read back: 16 of 16
   exact, and 48 of 48 exact across 3 slices.
4. Checks: a view holding a sampled slot and a storage slot independently, slot
   reuse, UAV copies and stale ids, and the named storage-slot refusals.
5. Multi-workgroup translated shaders from `emit_compute` and
   `emit_compute_root`, using `Input::GroupId(0..2)` and
   `Input::ThreadIdInGroup(0..2)`: `image_load` with `unorm` and `a16`, an
   `image_store` to sentinel slot 0 that must write nothing, and EXEC-masked 2D
   and 3D stores.
6. The `emit_compute_root` case is the end-to-end proof of the root ABI: a
   signature of three root constants, a table over SRV, UAV and CBV ranges and a
   static sampler; `TablePtr32` bindings; `s_load_dwordx8/x4` and
   `s_buffer_load_dwordx4`.
7. A mixed SRV heap holding `Descriptor::Texture`, `Descriptor::StorageTexture`
   and `Descriptor::Buffer` behind one `TablePtr32`.
8. 1D, 1DArray and 2DArray `image_store` dispatches through `emit_compute_root`
   and `VkHost` (`Image1D`, aliased set 0 binding 2) read back exact texels
   across all layers.
9. `R32Uint` storage `image_store`, `image_atomic_add`, `image_atomic_cmpswap`
   (with `glc=1` old-value readback) and `image_store_mip` (`mip=0`) on `VkHost`.
10. (#328) A 4x4 `R8G8B8A8UnormSrgb` texture with `SAMPLED | STORAGE | COPY_SRC |
    COPY_DEST`, as a D3D12 title creates one (Vulkan has no storage on sRGB
    formats, so the image is mutable-format and extended-usage with both formats
    listed). It is written through its `R8G8B8A8Unorm` storage view (binding 2);
    the raw bytes copied back are exact (16 of 16 texels, 64 of 64 bytes); the
    same texels are fetched (`OpImageFetch`, binding 0) through the sRGB view
    (colour channels decoded: each re-encodes to its byte within the hardware's
    decode precision, alpha stays linear) and through the `R8G8B8A8Unorm` view
    (`byte / 255`, bit for bit on hardware), the two differ on every colour
    channel that is neither 0 nor 255, and bytes of 0 and 255 uploaded in every
    combination read bit-exact through both views. An sRGB view as a UAV or
    storage record is refused as `"storage view in an sRGB format"`. On a device
    where neither format has storage the texture keeps its named refusal and the
    case prints `SKIPPED:`.

### `formats --vkhost`

Requires `--vkhost`; without it the demo exits with a message saying so.

**Ordinary formats** (`R32G32Float`, `R16G16Unorm`, `R16Uint`, `R8Uint`):

- 13x7 buffer to texture to buffer round trips at a 256-byte pitch.
  `R32G32Float` carries NaN, infinity, negative zero and denormals.
- `image_load` of `R32G32Float`, bit for bit, and of `R16G16Unorm`, as the
  `f32` nearest `c / 65535`.
- Draws: `(1.5, -2.25)`; the unorm clamp; `R8Uint` 0, 7, 255; `R16Uint` 0, 256,
  65535.
- Integer clears, each outside a pass, inside one and as a pass's clear load:

  | Format | Clear values | Stored |
  |---|---|---|
  | `R8Uint` | `0.0, 7.0, 255.0, 256.0, 3.7, -2.0, NaN, +inf` | `0, 7, 255, 255, 3, 0, 0, 255` |
  | `R16Uint` | `0.0, 0.9, 42.7, 65535.0, 70000.0, -1.0, NaN, +inf, -inf` | `0, 0, 42, 65535, 65535, 0, 0, 65535, 0` |

- The typeless copy groups byte for byte: `R8Unorm` and `R8Uint`, `R16Float`
  and `R16Uint`, `R16G16Float` and `R16G16Unorm`.
- Size-compatible compressed <-> uncompressed block copies (#509, gated on
  `texture_compression_bc`): 128-bit `R32G32B32A32Uint` <-> `Bc3Unorm` /
  `Bc3UnormSrgb` (direct `vkCmdCopyImage` fast path plus hardware BC3
  `image_load` verification), 64-bit `R32G32Uint` <-> `Bc1Unorm` (with subrect
  copy) and `R16G16B16A16Uint` <-> `Bc4Unorm`, partial-block tail mips (`1x1` <->
  `2x2` / `1x1`) and `6x6` edge blocks via the device-local staging fallback, and
  named refusals (mismatched byte widths, unaligned offsets/extents, OOB
  destinations, and cross-compression views).
- Every mapped format (`62` total, including standard 8/16/32-bit uncompressed,
  packed, and `BC1`–`BC7` block-compressed formats) with every usage on its own:
  created exactly where the device has the format feature, refused by name
  otherwise. Since #328 an sRGB/linear pair also counts a view usage (sampled,
  render target, storage) its partner has, so `R8G8B8A8UnormSrgb` with storage is
  created wherever `R8G8B8A8Unorm` has storage; copy usages stay the format's
  own.
- Extended uncompressed & `BC1`–`BC7` sweep: `image_load` verification of
  `R16Unorm`, `R8G8Snorm`, `R10G10B10A2Unorm`, `R9G9B9E5Ufloat`, and
  `R16G16B16A16Unorm`; `R32Sint` 13x7 round-trip and negative/positive clears;
  all 14 `BC1`–`BC7` formats uploaded across a `6x6 -> 3x3 -> 1x1` mip tail,
  read back byte-exact per mip, decoded via `image_load`, and aliased through
  `Bc1Unorm` / `Bc1UnormSrgb` views.
- Named refusals: integer-format blend, image slot and output class; a
  one-component output into `R32G32Float`.

**A8.** The demo recomputes the A8 rule from `maintenance5` and the device's
own `A8_UNORM` features and holds `VkHost` to it, then creates or refuses every
A8 usage by name as the rule says. Where the rule carries them, native A8 is
read back exactly: bytes 0..=255 through buffer and texture copies,
`image_load` and point `image_sample` reading `(0, 0, 0, k / 255)` for every
`k`, draws and clears that store the alpha byte and nothing of the colour,
blends exact in 8 bits, and multisampled targets.

**The dual-path oracle** (`--a8`). One script (copies between every pair of
usage classes, clears to six alphas in three places, `image_load`, point and
bilinear `image_sample`, draws read back by a copy and through the slot, draws
through four colour write masks (#331: the full and the alpha-only mask store
the alpha, one without alpha and the empty mask keep the clear, on both
paths), and two-target draws) runs on more than one host, and every readback
is compared byte for byte with the native host's.

| `--a8` | Hosts the script runs on |
|---|---|
| `native` | one where every scripted texture is native |
| `fallback` | one where every texture is `R8_UNORM` with a swizzled slot view |
| `both` (default) | both of the above, compared |
| `mixed` | also one whose native A8 has only render-target and copy usage, so sampled textures fall back; this reaches the cross-path copy and every path combination of a two-target pipeline |

A device with no native A8 prints
`SKIPPED: a8 cross-check: device has no native A8` and checks the fallback
against the documented values alone; `--a8 mixed` prints
`SKIPPED: a8 mixed: device has no native A8`.

On a CPU-type device the demo accepts a one-ulp difference in A8's unorm8 to
float conversion, and only when the value still converts back to the same byte.
Nothing else is relaxed.
