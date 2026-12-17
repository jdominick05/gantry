# RFC 0024 — Exact Default-Subgroup-Width Fallback for Subgroup Size Control

- **Status:** Implemented (issue #18); additive plan API: `Context::require_compute_subgroup_size[_ops]` keep their `Result<()>` signatures and delegate to new `Context::compute_subgroup_size_plan[_ops] -> Result<SubgroupSizePlan>`
- **Crates:** `gantry-host` (`context`, `pipeline`, `vkhost::{mod,pipelines,shaders,mesh}`)
- **Baseline:** `main` at `2ecf0a2`
- **Related:** [RFC 0006](0006-wave-state.md) §4.6–4.7, [RFC 0014](0014-mesh-shaders.md) row 8, issue #18, PR #17 (`feat/macos-bootstrap`, overlap noted below)

## 1. Summary

Add one device-free subgroup-size strategy decision shared by `Context::require_compute_subgroup_size[_ops]` and `VkHost`:

- **Explicit**: when the device enables `subgroupSizeControl` and the stage is in
  `requiredSubgroupSizeStages`, keep chaining
  `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo { requiredSubgroupSize: width }`
  exactly as today. All existing validation and error names are unchanged.
- **Default-width fallback**: only when explicit stage size control is unavailable for that
  stage (MoltenVK reports `requiredSubgroupSizeStages = 0`), accept the request **only** if
  `width` is a power of two, `width == VkPhysicalDeviceSubgroupProperties::subgroupSize`
  (the reported default width), the stage is in `supportedStages`, and the module's required
  subgroup operations (including `subgroupBroadcastDynamicId` where applicable) are supported.
  Create the pipeline **without** chaining the required-size struct and without
  `ALLOW_VARYING_SUBGROUP_SIZE_BIT`. Requested widths that differ from the reported default
  (16, 64 on a 32-wide device, etc.) are still refused by name.
- Everywhere else, refuse with a specific reason: missing size control, unsupported width,
  stage missing from `requiredSubgroupSizeStages` with a non-default width, missing stage,
  or missing subgroup operations.

The fallback keeps one module per program (no recompile, no layout change) and is exact-width
only: it never asks a device to run a width other than its reported default.

## 2. Problem and hardware evidence

`Context::require_compute_subgroup_size_ops`, `check_compute_subgroup_size`,
`check_graphics_subgroup_size`, `vkhost::mesh::check_subgroup_size`, and every creator
(`ComputePipeline`, `vkhost::create_compute`, `create_graphics` / `create_variant`,
`FirstStage::Mesh`) currently require the stage bit in `requiredSubgroupSizeStages` and always
chain the required-size struct when a width is requested. On Apple M3 Ultra / macOS 27.2.1
arm64 / MoltenVK 1.4.2 / loader 1.4.363:

- `VkPhysicalDeviceSubgroupProperties`: `subgroupSize = 32`, supported stages include
  `COMPUTE` and `FRAGMENT` (not `VERTEX`), supported operations include `BASIC`, `VOTE`,
  `ARITHMETIC`, `BALLOT`, `SHUFFLE`, `SHUFFLE_RELATIVE`, `CLUSTERED`, `QUAD`, `ROTATE*`.
- `VkPhysicalDeviceSubgroupSizeControlProperties`: `minSubgroupSize = 4`,
  `maxSubgroupSize = 32`, `requiredSubgroupSizeStages = 0` (empty).
- Current `main` fails `execguard --validation`, `waveops --validation`,
  `ldsatomics --validation`, `dpp --validation`, and `execwave --validation` with
  `Error: device '<name>' does not accept a required subgroup size for the compute stage`.
- The scratch experiment (skip the chain when requested width == reported default 32 and
  ops/stages are supported) made `execguard`, `waveops`, and `ldsatomics` pass on the same
  hardware with 0 validation errors. `dpp` and `execwave` still fail later on genuine
  semantic differences (DPP/quad lane behavior); those are separate follow-ups and must stay
  documented as residual failures, not hidden or skipped.

### 2.1 Exact Vulkan 1.3 semantics when the struct is omitted

Verified against the public Khronos Vulkan specification (`VkPipelineShaderStageCreateInfo`,
`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`, `VkPhysicalDeviceSubgroupProperties`,
`VkPhysicalDeviceSubgroupSizeControlProperties`, `VkPhysicalDeviceSubgroupSizeControlFeatures`,
and the Shaders "Varying Subgroup Size", "Full Subgroups", and "Required Subgroup Size"
sections; latest/1.3-extensions text):

1. **VUIDs conditioned on the required-size struct.** VUIDs `02754`–`02757` and `02760`–`02762`
   apply only when `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` is in the stage
   `pNext` chain. Omitting the struct removes the obligations to enable `subgroupSizeControl`,
   to have the stage in `requiredSubgroupSizeStages`, to keep the width in
   `[minSubgroupSize, maxSubgroupSize]`, and to bound the workgroup by
   `requiredSubgroupSize * maxComputeWorkgroupSubgroups` (`02756`).
2. **`ALLOW_VARYING_SUBGROUP_SIZE_BIT`.** Gantry never sets it. If set, VUID `02784` requires
   `subgroupSizeControl` enabled, and `02754` forbids combining it with the required-size struct.
3. **`REQUIRE_FULL_SUBGROUPS_BIT`.** Gantry sets it only for the mesh first stage when a width
   is requested. Without the chain and without `ALLOW_VARYING`, VUID `02759` requires the
   workgroup X dimension to be a multiple of the default `subgroupSize`; `02785` requires
   `computeFullSubgroups` enabled; `08988` restricts the flag to compute/mesh/task. With an
   explicit chain, `02757` instead requires X to be a multiple of `requiredSubgroupSize`.
   Thus keeping `REQUIRE_FULL_SUBGROUPS` for mesh fallback is valid and uses `02759`'s
   default-width multiple.
4. **Is the default subgroup size guaranteed?** Not unconditionally for Gantry modules.
   The spec says `SubgroupSize` equals the device's `subgroupSize` only when varying subgroup
   sizes are **not** allowed. Varying subgroups are allowed if a stage is created from SPIR-V
   with version number **1.6 or higher**, or with `ALLOW_VARYING_SUBGROUP_SIZE_BIT`. Gantry's
   emitter writes SPIR-V 1.6 (`gfx10-spv/src/spirv/mod.rs`). Therefore, with no required-size
   struct, a Gantry module still permits varying subgroup sizes: `SubgroupSize` must be a
   power of two in `[minSubgroupSize, maxSubgroupSize]`, uniform at subgroup scope; for
   compute/mesh/task all subgroups in a command scope share the same size. The fallback is
   spec-exact when `minSubgroupSize == maxSubgroupSize` (the range is the singleton width);
   on MoltenVK (`4..=32`, default `32`) exactness relies on the implementation using its
   advertised default width, which MoltenVK does on Apple GPUs (Metal SIMD width 32). We accept
   the fallback for `width == subgroupSize` as required by issue #18, verify it on hardware,
   and document this residual assumption rather than claiming general Vulkan pinning without
   `requiredSubgroupSizeStages`.

## 3. Capability/strategy predicate and enum design

Put the pure decision in `context.rs` (or a small crate-private helper re-exported to `vkhost`)
so `Context`, `vkhost::shaders`, `vkhost::mesh`, `vkhost::pipelines`, and `pipeline.rs` share
one implementation. No Vulkan calls, fully unit-testable.

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubgroupSizeMode {
    /// Chain VkPipelineShaderStageRequiredSubgroupSizeCreateInfo(width).
    Explicit,
    /// Omit the required-size struct; device default width must equal width.
    DefaultWidthFallback,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubgroupSizePlan {
    pub width: u32,
    pub mode: SubgroupSizeMode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubgroupSizeRefusal {
    InvalidWidth,              // 0 or not a power of two (InvalidArgument at API edge)
    UnsupportedWidth,          // explicit available: width outside min..=max
    MissingSizeControl,        // explicit unavailable; width != default, no size control
    MissingStage,              // stage not in supportedStages
    MissingStageControl,       // stage not in requiredSubgroupSizeStages; width != default
    MissingOperations,         // required subgroup ops / broadcastDynamicId unsupported
    MissingFullSubgroups,      // REQUIRE_FULL_SUBGROUPS needs computeFullSubgroups
    WorkgroupSize,             // 02756/02757/02759 workgroup constraints
}
```

Decision inputs: `requested: u32`, `stage: vk::ShaderStageFlags`,
`required_ops` (`SubgroupOps` for `Context`; scanned `Module::subgroup_ops` for `VkHost`),
`require_full_subgroups: bool` (true only for mesh), `local_size: Option<[u32; 3]>`, and a
small capability snapshot copied from `Features` / `SubgroupCaps`: `subgroup_size_control`,
`compute_full_subgroups`, `min_subgroup_size`, `max_subgroup_size`,
`max_compute_workgroup_subgroups`, `required_subgroup_size_stages`,
`default_subgroup_size` (`Features::subgroup_size`), `supported_stages`,
`supported_operations`, `subgroup_broadcast_dynamic_id`. Workgroup constraints are enforced
only when `local_size` is `Some`; `Context` passes `None` (it has no module `LocalSize`) and
`Features::subgroup_size_plan` uses `local_size.is_some()`, while `VkHost` and the mesh checks
always pass `Some` and enforce them.

Algorithm (order preserves existing explicit behavior):

1. If `requested == 0 || !requested.is_power_of_two()` -> `InvalidWidth`.
2. If `subgroup_size_control && required_subgroup_size_stages.contains(stage)`:
   - If `requested < min_subgroup_size || requested > max_subgroup_size` ->
     `UnsupportedWidth`.
   - Check ops and, when the module requires any subgroup operation or dynamic broadcast
     (empty scanned module ops on `VkHost` keep the prior no-op exception), stage support:
     `supported_stages` contains stage; required operations subset;
     `subgroupBroadcastDynamicId` if required -> `MissingStage` / `MissingOperations`.
   - If `require_full_subgroups` and `!compute_full_subgroups` -> `MissingFullSubgroups`.
   - Workgroup checks when `local_size` is `Some`, exactly as today:
     - compute: `local_size` must resolve and `threads <= width * max_compute_workgroup_subgroups`
       (`VUID-...-pNext-02756`);
     - mesh: `local[x] % width == 0` (`02757`) and group bound (`02756`);
     - vertex/fragment: no workgroup checks (`REQUIRE_FULL_SUBGROUPS` is forbidden, `08988`).
   - Return `Explicit(requested)`.
3. Otherwise explicit stage control is unavailable, so try default-width fallback:
   - If `requested != default_subgroup_size` (including `default_subgroup_size == 0`) ->
     refuse: `MissingStageControl` if `subgroup_size_control` is enabled (stage absent), else
     `MissingSizeControl`.
   - If `!supported_stages.contains(stage)` -> `MissingStage` (fallback always requires the
     stage for subgroup operations, even for a module with no declared operations).
   - If required operations are not contained in `supported_operations`, or required
     `subgroupBroadcastDynamicId` is disabled -> `MissingOperations`.
   - If `require_full_subgroups`:
     - `!compute_full_subgroups` -> `MissingFullSubgroups`;
     - when `local_size` is `Some`, it must resolve and `local[0] % requested == 0` (`02759`;
       the stage's `REQUIRE_FULL_SUBGROUPS` flag stays set because a width is still requested).
       The explicit-only `02756` product bound is not a VUID without the struct; keep it only
       if desired as a conservative bound (it is not required for spec validity).
   - Return `SubgroupSizePlan { width: requested, mode: DefaultWidthFallback }`.

`SubgroupCaps` gains `subgroup_size: u32` (from `context.features.subgroup_size`; existing
unit-test literals default it to 0 unless set, so all current explicit-path tests stay on the
explicit branch). `Features` already records `subgroup_size`, `subgroup_supported_stages`, and
`subgroup_supported_operations`; no new Vulkan queries are needed.

## 4. File-touch matrix

| File | Change |
|---|---|
| `crates/gantry-host/src/context.rs` | Add `SubgroupSizeMode`, `SubgroupSizePlan`, refusal enum, pure predicate; additive `compute_subgroup_size_plan[_ops]` return `Result<SubgroupSizePlan>` and `require_compute_subgroup_size[_ops]` stay `Result<()>` wrappers; shared op/stage checks feed the predicate. Update/add device-free unit tests. |
| `crates/gantry-host/src/pipeline.rs` | `ComputePipeline::new[_with_subgroup_ops]` call `require_compute_subgroup_size_ops` and chain the struct only for `Explicit`; omit for `DefaultWidthFallback`. Update docs. |
| `crates/gantry-host/src/vkhost/shaders.rs` | Add `subgroup_size` to `SubgroupCaps`; route `check_graphics_subgroup_size` and `check_compute_subgroup_size` (and their `*_arg` helpers) through the pure predicate returning `SubgroupSizePlan`; keep public `GpuError` names. |
| `crates/gantry-host/src/vkhost/mod.rs` | Populate `SubgroupCaps::subgroup_size` from `context.features.subgroup_size`; validate vertex/fragment/compute/mesh widths with the predicate; carry `SubgroupSizePlan` into `FirstStage`, `graphics_payload`, `create_compute`. |
| `crates/gantry-host/src/vkhost/pipelines.rs` | `create_compute`: chain struct only for `Explicit`. `FirstStage::{Vertex,Mesh}`, `create_graphics`, `create_variant`: carry `Option<SubgroupSizePlan>` for first/fragment stages; chain only in `Explicit`; mesh `REQUIRE_FULL_SUBGROUPS` stays set for either mode when a width is requested. |
| `crates/gantry-host/src/vkhost/mesh.rs` | Row 8 uses predicate with `require_full_subgroups = true`, `local_size = Some(local)`, module ops; accepts fallback at exact default width with `computeFullSubgroups` and `local[0] % width == 0`; otherwise `Unsupported("mesh subgroup size")`. |
| `crates/gantry-host/src/vkhost/tests_roots.rs`, `tests_mesh.rs` | Extend `full_subgroup_caps`/`subgroup` with `subgroup_size`; add explicit-vs-fallback unit tests; adjust any test that previously expected fallback-width refusal on a default-width device. |
| `crates/gantry-host/src/bin/{execguard,waveops,ldsatomics,dpp,execwave}.rs` | No call-site change: they pass `spirv.required_subgroup_size` to `ComputePipeline::new[_with_subgroup_ops]`, which now selects the mode. `dpp`/`execwave` remain expected residual semantic failures. |
| `crates/gantry-host/src/bin/{mubuf/tbuffer,scc,dpp,resources}.rs` | Compile updates for the new `Result<SubgroupSizePlan>` return where matched as `Ok(())`; demos using `require_compute_subgroup_size` now proceed on fallback devices; update duplicated capability gates (`gfxstage/subgroupsize.rs`, `gfxstage/intmask.rs`, `texload/waterfall.rs`, `resources/heap.rs`, `resources/mesh.rs`, `resources.rs` ballot test) to expect fallback only at default width. |
| `crates/gantry-host/src/bin/gfxstage/subgroupsize.rs`, `gfxstage/intmask.rs` | Their local `stage_supports` predicates must include default-width fallback or they will expect refusal while `VkHost` accepts 32 on MoltenVK. |
| `docs/architecture.md`, `docs/platforms/macos-compatibility-matrix.md`, `docs/platforms/macos-hardware-report.md`, `docs/rfc/0006-wave-state.md` | Document fallback, exact-default-width rule and SPIR-V 1.6 varying caveat; update macOS subgroup row/validation evidence; mark RFC 0024 implementation state when landed. |
| `crates/gantry-host-api` | No change. `MockHost`, conformance contracts, and trait signatures untouched. |

### Overlap with PR #17 (`feat/macos-bootstrap`)

PR #17 is based before `2ecf0a2` and modifies `context.rs` (`Features`,
`PortabilitySubset`, tests, device creation), `vkhost/mod.rs` (`SubgroupCaps` literal,
`VkHost::new`), `vkhost/shaders.rs` (`GraphicsCaps`), `vkhost/draws.rs`, `vkhost/records.rs`,
`vkhost/tests_*.rs`, `lib.rs` (`diagnostics`/`platform`), `bin/probe.rs`, and
`docs/architecture.md`. RFC 0024's implementation will conflict textually most likely in
`context.rs` (near `Features`/`require_compute_subgroup_size*`/tests), `vkhost/mod.rs`
(`SubgroupCaps` construction and create paths), `vkhost/shaders.rs` (`SubgroupCaps` and
checks), and `docs/architecture.md`; rebase after PR #17 and merge additively. If PR #17
adds capability lines to `probe`, consider printing the selected subgroup plan/default width
only if PR #17's diagnostics format allows it (optional; do not disturb its required lines).

## 5. Public and observed contract changes

- **`Context::compute_subgroup_size_plan(size)` and
  `compute_subgroup_size_plan_ops(size, ops)`** are additive public API in
  `gantry_host::context` returning `Result<SubgroupSizePlan>`.
  `require_compute_subgroup_size(size)` and `require_compute_subgroup_size_ops(size, ops)`
  keep their existing `Result<()>` signatures as wrappers, so existing callers compile
  unchanged. `Ok(plan)` reports `plan.mode == Explicit` (caller chains the struct) or
  `DefaultWidthFallback` (caller omits it). `plan.width == size` always; a non-default width
  is never accepted. Error text keeps naming the device and the specific refusal; existing
  refusal cases keep their meaning.
- **`ComputePipeline::new` / `new_with_subgroup_ops`** keep their signatures; they use the
  plan's mode to chain or omit the struct. Callers still pass `required_subgroup_size:
  Option<u32>`.
- **`VkHost` (`HostGpu`)** signatures and `GpuError` variants are unchanged. Creation behavior
  changes only on devices where explicit stage control is unavailable and the request equals
  the reported default width: such pipelines now succeed instead of returning
  `Unsupported("subgroup size")` / `Unsupported("mesh subgroup size")`. Invalid widths stay
  `InvalidArgument("subgroup size")` (mesh keeps `Unsupported("mesh subgroup size")` for row 8);
  missing ops/stages/varying constraints and non-default widths stay refused by the existing
  names. `check_mesh_pipeline` row order and refusal names are preserved.
- **`Features`** already exposes `subgroup_size`; no new public fields are required. If a
  public helper enum is exported from `context`, document it as additive.
- **MockHost / conformance / trace**: unchanged; no device caps in `MockHost`.

## 6. Invariants and failure modes

- **Exact width only.** `DefaultWidthFallback` is returned only when
  `requested == reported_default_subgroup_size`; never for a different width, never a split
  into smaller subgroups.
- **Explicit path unchanged.** Any pipeline that currently succeeds on a device with
  `subgroupSizeControl` and the stage bit set takes the same explicit branch with the same
  struct and same VUID checks; Windows/Linux outcomes do not change for those devices.
- **No silent acceptance.** All refusals name the reason category; caller/demos may decide
  whether to chain based on the returned mode, and no silent fallback occurs without the
  capability predicate passing.
- **Mesh full-subgroup consistency.** `REQUIRE_FULL_SUBGROUPS` is set exactly when a mesh
  width is requested, in both modes; fallback requires `computeFullSubgroups`, a supported
  mesh stage/ops, and X divisible by the default width (`VUID-...-flags-02759`).
- **Residual risk (documented).** Because Gantry emits SPIR-V 1.6, the spec permits varying
  subgroup sizes in `[min, max]` when no required-size struct is chained. On a device with
  `min != max` such as MoltenVK the fallback relies on the implementation honoring its
  advertised default width; hardware validation of `waveops`, `execguard`, and `ldsatomics`
  is the evidence. If a future device reports a default width but executes another permitted
  width, Gantry cannot detect it at pipeline creation; docs must state the limitation and
  never claim general subgroup-size control.
- **Residual semantic demos.** `dpp` and `execwave` are expected to still fail on MoltenVK
  after pipeline creation succeeds, due to DPP/quad lane semantics; keep them as documented
  failures/follow-ups, not hidden by skips or acceptance edits.

## 7. Effect on existing tests and demos

- Pure/unit tests in `context.rs`/`vkhost::tests_roots`/`tests_mesh.rs` that construct
  `SubgroupCaps` keep default `subgroup_size = 0`, so all explicit-path assertions remain
  identical; explicit tests explicitly set `subgroup_size` only where testing fallback.
- `resources` `subgroup_ballot` test (`fits_limits` predicate) and demos with duplicated
  capability gates (`gfxstage/subgroupsize`, `gfxstage/intmask`, `texload/waterfall`,
  `resources/heap`, `resources/mesh`) need updating so their expected-accept predicate
  matches the host: width 32/64 accepted on MoltenVK only when it equals the default width
  (32) and stage/ops permit; 8/64 remain refused there. `gfxstage/subgroupsize` fragment
  width 32 and `resources` compute width 32 would otherwise fail because the demo expects a
  refusal while the host now accepts.
- `mubuf --tbuffer`, `scc`, `mubuf` rodata `v_readfirstlane` skip on `Err` from
  `Context::require_compute_subgroup_size`: on MoltenVK they will now attempt those sections;
  their readbacks should be validated on hardware, and if any genuine semantic mismatch
  appears, document it as residual rather than teaching the predicate to refuse.
- `gfxstage --mesh --wave-state` and `gfxstage/meshwave`: unchanged on devices with explicit
  mesh size control (AMD) or whose default width != 64 (lavapipe default 8); fallback only
  triggers on a mesh-capable device whose default width is 64/32 and stage ops are present.
- `conformance` `compute_subgroup_size_is_validated_and_optional` /
  `graphics_subgroup_size_is_validated_and_optional`: `MockHost` unchanged; on `VkHost`
  MoltenVK, compute `with_subgroup_size(32)` and graphics fragment size 32 (if test shaders
  are valid and stage/ops supported) may now succeed via fallback where previously refused;
  the conformance contract allows either success or named `Unsupported`, so it stays valid.
  The graphics test's `stage_supports` gate uses the shared
  `Features::subgroup_size_plan` predicate so its live/refused expectations match the host
  on default-width fallback devices.

## 8. Needed unit tests (device-free)

1. **Explicit unchanged:** `subgroup_size_control=true`, stage in
   `requiredSubgroupSizeStages`, width in range -> `Explicit(width)` for compute, vertex,
   fragment, mesh; all current explicit refusal tests remain.
2. **Fallback accepted only at exact default:** explicit stage control absent
   (`requiredSubgroupSizeStages = empty` or `subgroup_size_control=false`), default
   `subgroup_size = 32`, stage supported, ops supported -> `DefaultWidthFallback` for width
   32; widths 8, 16, 64 -> refusal with the specific reason; default 64/request 64 similarly.
3. **Stage/ops refusals:** fallback fails with `MissingStage` when stage not in
   `supportedStages` (e.g., vertex on MoltenVK), `MissingOperations` when BALLOT/SHUFFLE/
   ARITHMETIC or `subgroupBroadcastDynamicId` missing, `MissingFullSubgroups` for mesh when
   `compute_full_subgroups=false`, `WorkgroupSize` for mesh X not a multiple of default width
   (and explicit compute product bound / missing local size on the `VkHost` path; `Context`
   and `Features::subgroup_size_plan(..., None)` skip workgroup constraints when no module
   `LocalSize` is supplied).
4. **Default mismatch:** width != default with no stage size control -> named
   `MissingStageControl`/`MissingSizeControl` (not accepted); default 0 never falls back.
5. **Mesh flag semantics:** fallback plan still requests `REQUIRE_FULL_SUBGROUPS`; explicit
   plan chains struct; verify creator helper (`required_size_struct(plan) -> Option<...>` or
   equivalent pure helper) returns `None` for fallback and `Some(width)` for explicit for
   compute/vertex/fragment/mesh, so tests can assert chaining without a GPU.
6. **Context error mapping:** pure refusal maps to messages naming device/reason; verify
   `compute_subgroup_size_plan_ops` and `Features::subgroup_size_plan` return
   `SubgroupSizePlan` with the correct mode for a device-free capability struct.
7. **VkHost caps plumbing:** `SubgroupCaps` copies `context.features.subgroup_size` (unit
   test on policy conversion); `MockHost` conformance unchanged.

## 9. Documentation updates

- `docs/architecture.md`: explain explicit vs default-width fallback, exact-width rule, the
  SPIR-V 1.6 varying-subgroup caveat, where the predicate lives, and that `Context` reports
  the mode. Link RFC 0024 and update the RFC table.
- `docs/platforms/macos-compatibility-matrix.md` and `macos-hardware-report.md`: replace the
  "wave-state pipelines refused" caveat with the implemented fallback and hardware results
  (record waveops/execguard/ldsatomics pass, 0 validation errors; dpp/execwave residual
  semantic failures); keep it privacy-safe/model-level.
- `docs/rfc/0006-wave-state.md`: update §4.6/§7 refusal text to reference the exact
  default-width fallback; `CONTRIBUTING.md` if any subgroup wording is present;
  `docs/demos.md` where subgroup skip/pass descriptions mention exact size control.
- Do not claim general subgroup-size control where `requiredSubgroupSizeStages` lacks the
  stage; state that fallback is exact to the reported default width only.

## 10. Hardware validation matrix (Apple M3 Ultra / MoltenVK, plus regression hosts)

| Demo / test | Expected on M3 Ultra fallback | Notes |
|---|---|---|
| `waveops --validation` | PASS, 4-thread readbacks `[9,9,9,9]`, `[7,7,7,7]`, `[0,1,2,3]`, `[4,4,4,4]`, `[8,8,8,8]`, `[8,8,8,8]`, `[4,4,4,4]`; 0 validation errors | Compute fallback width 32 == default 32; `subgroup_size=Some(32)` accepted, 64 still refused by name. |
| `execguard --validation` | PASS `[9, 7, 0, 0]`, 0 validation errors | Compute fallback. |
| `ldsatomics --validation` | PASS 64 returned-old and add-tid readbacks, 0 validation errors | Compute fallback; LDS add-tid exact width. |
| `dpp --validation` | Pipeline creation succeeds; **residual semantic failures documented, not hidden** | Expected later DPP lane mismatches; separate follow-up. |
| `execwave --validation` | Pipeline creation succeeds; **residual semantic failures documented, not hidden** | Expected later quad/EXEC semantic differences; separate follow-up. |
| Wrong-width request on M3 Ultra | FAIL by name (`Unsupported("subgroup size")`) for 16/64 compute (or 8/64), not fallback | Acceptance check; record refusal. |
| `resources` subgroup ballot / `gfxstage --subgroupsize` | Validate accept/refuse matrix matches default 32 fallback; no validation errors | Update local gates before run. |
| Windows AMD RX 7900 XT/XTX (RDNA3) & Linux RADV/lavapipe | Unchanged: explicit struct chained wherever stage bit present; existing passes/refusals unchanged (`cargo test --workspace`, `probe`, demos) | On lavapipe/other devices where fallback predicate happens to match (default width + missing stage bit), previously refused widths now accepted only if exact default; verify documented. |
| Local CPU gates | `cargo test --workspace`, `cargo check --workspace --all-targets` and `--features wgsl`, `cargo fmt -p gantry-host -- --check` (never `--all` or `-p gfx10-spv`), `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`, `python -I tools/privacy_scan.py .` 0 hits | Per issue acceptance. |

## 11. Windows/Linux unchanged guarantees

- Devices that advertise explicit stage size control (`subgroupSizeControl=true` and the
  stage in `requiredSubgroupSizeStages`, including the measured RDNA3 Windows/Linux devices
  and lavapipe compute) keep the exact current explicit branch: same checks, same VUIDs, same
  `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` chain, same error names. Stage/ops
  support gates apply only when the shader/user requirement actually needs subgroup
  operations (`Context` always requires `BASIC`; `VkHost` passes the scanned module's exact
  operations, which may be empty for a pinned module that performs no subgroup operations),
  matching `Module::check`'s prior behavior.
- All lane-local pipelines (`required_subgroup_size == None`) are untouched; no new Vulkan
  calls, extensions, features, or device-selection requirements are added.
- The only behavior change on any platform is for a request that current `main` already
  refuses because the stage is absent from `requiredSubgroupSizeStages` (or
  `subgroupSizeControl` is off) and that now meets the exact-default-width predicate. No
  currently accepted pipeline can start failing; no explicit pipeline changes its chain.

## 12. Formal-soundness checklist

- [ ] Pure predicate returns `Explicit` or `DefaultWidthFallback` with `width == requested`;
  fallback requires power-of-two, `requested == reported_default_subgroup_size`,
  stage supported, required ops + broadcast feature supported.
- [ ] Explicit path preserves every current VUID check and error variant/name.
- [ ] Fallback creators omit `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`; never
  set `ALLOW_VARYING_SUBGROUP_SIZE_BIT`; compute/vertex/fragment never set
  `REQUIRE_FULL_SUBGROUPS_BIT`.
- [ ] Mesh fallback keeps `REQUIRE_FULL_SUBGROUPS_BIT`, requires `computeFullSubgroups`,
  and enforces X multiple of default width (`02759`); explicit mesh uses `02757` and `02756`
  unchanged.
- [ ] No silent acceptance of non-default width; wrong widths fail by name; Context reports
  selected mode; `ComputePipeline` and `VkHost` creators agree via the shared plan.
- [ ] **Spec soundness:** record that SPIR-V 1.6 permits varying subgroup size when
  `min != max`; fallback is guaranteed by the singleton range when `min == max`, and
  otherwise relies on the implementation using its advertised default (MoltenVK Apple
  Silicon: 32), validated on hardware; documentation states this limitation.
- [ ] Hardware evidence: waveops/execguard/ldsatomics pass with 0 validation errors; wrong
  width refused by name; dpp/execwave residual semantic failures recorded, not hidden.
- [ ] Windows/Linux explicit path and MockHost unchanged; CPU/doc/fmt/privacy gates pass.

## 13. Clean-room provenance

Derived only from the public Khronos Vulkan 1.3 specification text (public refpages/spec
sections for subgroup properties, subgroup size control features, pipeline shader stage
create info/VUIDs, varying subgroup size, full subgroups, and required subgroup size),
public MoltenVK 1.4.2 capability reporting and sanitized Apple M3 Ultra evidence recorded
in `docs/platforms/macos-hardware-report.md`, the sanitized issue #18 description and
scratch-experiment result, and Gantry source on `main` at `2ecf0a2`. No title/archive data,
proprietary code, machine paths, raw logs, or copied third-party implementations were used.
