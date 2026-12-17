# RFC 0023 - Fixed texture-binding fallback without `VK_EXT_descriptor_buffer`

- **Status:** Proposed (planner output; 0-CPU, read-only)
- **Issue:** [#16](https://github.com/jdominick05/gantry/issues/16)
- **Base:** `main` at `067f3d9`
- **Worktree branch:** `feat/macos-texture-binding`
- **Scope:** `gantry-host` host layer only; no shader ABI change, no `gfx10-spv` change, no neutral `gantry-host-api` change.

## 1. Summary

RFC 0005's fixed set 0 (binding 0 sampled images, binding 1 samplers, binding 2 storage images; all `OpTypeRuntimeArray`, all `PARTIALLY_BOUND`) is currently built only on `VK_EXT_descriptor_buffer`. MoltenVK on Apple M3 Ultra / MoltenVK 1.4.2 does not offer `VK_EXT_descriptor_buffer`, so every module that declares set 0 is refused before a pipeline or descriptor set exists.

This RFC adds a second, capability-selected backend for the **same** fixed set:

1. **`DescriptorBuffer`** - the existing descriptor-buffer heap path, selected whenever `VK_EXT_descriptor_buffer` and its feature are enabled. Windows, Linux/AMD and lavapipe behavior is bit-for-bit unchanged.
2. **`LegacyUpdateAfterBind`** - an ordinary `VkDescriptorSetLayout` + `VkDescriptorSet` using Vulkan 1.2 descriptor indexing:
   - all three bindings have `VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT`;
   - the layout is created with `VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT`;
   - one set is allocated from one descriptor pool created with `VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT`;
   - slot writes use `vkUpdateDescriptorSets` (one `VkWriteDescriptorSet` for one array element);
   - set 0 is bound with `vkCmdBindDescriptorSets` using the bound pipeline's layout, and no pipeline gets `VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT`.

The shader module, T#/S# word layouts, slot numbering, slot 0 sentinels, slot retirement, sampler sharing, scrub-on-release, extended samplers, sampler reduction, custom border colours and all refusal names are unchanged. Only the host's storage/binding of set 0, capability gating and diagnostics change.

The legacy backend is selected from advertised features and limits, with no platform or device-name checks. When neither backend is usable, or the legacy limits cannot hold a usable set, selection fails with a named feature/limit refusal and no set is built; no approximation is made.

## 2. Hardware evidence and current failure

From issue #16, on Apple M3 Ultra / MoltenVK 1.4.2:

- `VK_EXT_descriptor_buffer` is absent.
- `descriptorIndexing`, `runtimeDescriptorArray`, `descriptorBindingPartiallyBound`, `shaderSampledImageArrayNonUniformIndexing`, `shaderStorageImageArrayNonUniformIndexing`, `shaderStorageImageWriteWithoutFormat` are present.
- Update-after-bind features are present (`descriptorBindingSampledImageUpdateAfterBind`, `descriptorBindingStorageImageUpdateAfterBind`, and the storage/uniform buffer update-after-bind features).
- Update-after-bind limits: `maxPerStageDescriptorUpdateAfterBindSamplers = 500000`, `maxPerStageDescriptorUpdateAfterBindSampledImages = 1000000`, `maxPerStageDescriptorUpdateAfterBindStorageImages = 1000000`; `maxDescriptorSetUpdateAfterBindSamplers = 500000`, `maxDescriptorSetUpdateAfterBindSampledImages = 1000000`, `maxDescriptorSetUpdateAfterBindStorageImages = 1000000`; `maxUpdateAfterBindDescriptorsInAllPools = 1073741824`.
- Without update-after-bind, the per-stage limits are only `16` samplers, `256` sampled images and `256` storage images - so the legacy layout **must** be created with the update-after-bind layout flag and must be sized against the update-after-bind limits, not `VkPhysicalDeviceLimits::maxPerStageDescriptor*`.
- Base compute/graphics/placed-resources demos pass with 0 validation errors on Apple GPU. Every RFC 0005 texture-set demo fails at `texture::check_features` (`"texture binding needs VK_EXT_descriptor_buffer, which Apple M3 Ultra does not offer"`), `TextureSet::new` / `texture_binder` / `set_binding`.

Vulkan 1.2 feature naming note: the current Ash 0.38 / Vulkan 1.3 headers have no separate `descriptorBindingSamplerUpdateAfterBind` member. `VkDescriptorSetLayoutBindingFlagsCreateInfo` VUID 03006 places `SAMPLER`, `COMBINED_IMAGE_SAMPLER` and `SAMPLED_IMAGE` under `descriptorBindingSampledImageUpdateAfterBind`; VUID 03007 places `STORAGE_IMAGE` under `descriptorBindingStorageImageUpdateAfterBind`. The legacy gate therefore requires those two features, not a non-existent third field.

## 3. Decisions

| # | Decision |
|---:|---|
| D1 | Backend selection is capability-based and ordered: `DescriptorBuffer` first (when `VK_EXT_descriptor_buffer` + `descriptorBuffer` are enabled), else `LegacyUpdateAfterBind` (when all indexing/UAB features and limits fit), else a named refusal. No platform name checks, no filename checks. |
| D2 | `Context::features.descriptor_buffer` keeps its exact meaning (`VK_EXT_descriptor_buffer` is enabled). New internal `Features` flags record the two legacy UAB features actually enabled on this device. `Context` gains a public `update_after_bind` limit struct queried from `VkPhysicalDeviceVulkan12Properties`. |
| D3 | The two UAB feature bits are enabled in `enabled12` **only when `descriptor_buffer` is not supported/enabled**. This keeps Windows/Linux/lavapipe device creation exactly as before while letting MoltenVK (and any non-DB device) use the fallback. The already-enabled descriptor-indexing flags (`descriptorIndexing`, `runtimeDescriptorArray`, `descriptorBindingPartiallyBound`, non-uniform sampled/storage image indexing, `shaderStorageImageWriteWithoutFormat`) remain unchanged. |
| D4 | The legacy layout uses fixed descriptor counts (`descriptorCount = chosen slot counts`, never zero), binding flags `PARTIALLY_BOUND | UPDATE_AFTER_BIND`, layout flag `UPDATE_AFTER_BIND_POOL_BIT`, and one pool created with `UPDATE_AFTER_BIND` containing exactly one set. The SPIR-V side stays `OpTypeRuntimeArray`; no shader change. |
| D5 | Legacy writes are per-element `vkUpdateDescriptorSets` calls under the existing Level-9 `texture_set` mutex. Slot 0 sentinels are written at set creation; unwritten entries are legal because the binding is `PARTIALLY_BOUND` and the shader only indexes slot 0 or a slot the host has written. Existing retirement/scrub/dedup logic is reused unchanged. |
| D6 | Legacy binding uses `vkCmdBindDescriptorSets` with the bound pipeline's layout and set 0, through an immutable lock-free binder (raw `vk::DescriptorSet` handle). Descriptor-buffer binding is unchanged. `DESCRIPTOR_BUFFER_EXT` is set on a pipeline iff the descriptor-buffer backend is active; `create_compute`/`create_graphics` no longer force it from `set.is_some()`. |
| D7 | A shared `descriptors::FixedTextureSet` (or equivalently named wrapper in `descriptors.rs`) owns the selected backend, layout and counts. `vkhost::TextureSet` composes it and adds RFC 0005 slot bookkeeping/sentinels/scrub/custom-border accounting. Direct demos `texload` and `texsample` use the same wrapper for their non-`VkHost` paths. |
| D8 | Legacy slot counts are fitted by a new pure `texture::fit_counts_legacy` against update-after-bind per-stage/per-set limits, `maxSamplerAllocationCount`, `maxPerStageUpdateAfterBindResources`, and the total cap `min(maxPerSetDescriptors, maxUpdateAfterBindDescriptorsInAllPools)` (`maxPerSetDescriptors` from `VkPhysicalDeviceMaintenance3Properties`; see section 14). `SlotCounts::BINDLESS` (65,536 / 2,049 / 32,768 as landed in code) is not changed; shortfalls remain reported by `SlotCounts::shortfalls`. The existing descriptor-buffer `fit_counts`/`slot_budget`/`layout_counts` math and tests stay unchanged. |
| D9 | If the legacy path is chosen, at least two slots (sentinel + one usable) must fit in every array; otherwise selection fails with a named limit refusal. `probe` prints raw indexing/UAB features and limits, the selected path, and the fitted budget/shortfalls. `VkHost` exposes `texture_binding_path()` for tests/demos. |
| D10 | Extended samplers, reduction and custom border colours stay tied to "RFC 0005 set exists", not to the descriptor-buffer extension. The legacy backend writes ordinary `VkSampler` descriptors with the same `VkSamplerCreateInfo` chains and has no immutable samplers, so all three capabilities remain honest on the legacy path wherever the device proves them. |

## 4. Capability model, feature enablement and diagnostics

### 4.1 `Context` and `Features` (`crates/gantry-host/src/context.rs`)

Add to `Features` (all `false` by default, like every optional flag):

- `descriptor_binding_sampled_image_update_after_bind: bool` - docs must state it gates `SAMPLED_IMAGE`, `SAMPLER` and `COMBINED_IMAGE_SAMPLER` update-after-bind bindings (VUID 03006).
- `descriptor_binding_storage_image_update_after_bind: bool` - gates `STORAGE_IMAGE` update-after-bind bindings (VUID 03007).

Do not add a separate sampler UAB field; none exists in the pinned Ash/Vulkan 1.2 feature struct. Do not require or enable `descriptorBindingUpdateUnusedWhilePending`: `UPDATE_AFTER_BIND` is strictly stronger and sufficient for the host's "update while bound/pending" pattern.

Add a `#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)] pub struct UpdateAfterBindLimits` near `MeshLimits`/`ConservativeRasterLimits`, with fields read from `VkPhysicalDeviceVulkan12Properties` (which contains the promoted `VkPhysicalDeviceDescriptorIndexingProperties` fields):

- `max_per_stage_descriptor_samplers`
- `max_per_stage_descriptor_sampled_images`
- `max_per_stage_descriptor_storage_images`
- `max_per_stage_resources` (from `maxPerStageUpdateAfterBindResources`)
- `max_descriptor_set_samplers`
- `max_descriptor_set_sampled_images`
- `max_descriptor_set_storage_images`
- `max_descriptors_in_all_pools`
- `max_per_set_descriptors` (from `VkPhysicalDeviceMaintenance3Properties::maxPerSetDescriptors`, queried in the same `VkPhysicalDeviceProperties2` chain; this is the per-set total descriptor limit, not an update-after-bind field, stored beside the other legacy-backend limits)

Store `pub update_after_bind: UpdateAfterBindLimits` on `Context`, populated in `Context::new` from a `vk::PhysicalDeviceVulkan12Properties` pushed in the existing `PhysicalDeviceProperties2` chain (the chain already used for subgroup/minmax/custom-border properties). The candidate enumeration uses `Vulkan12Features` already; no extra device enumeration is needed.

Feature enablement in `Context::new`:

- `enabled12` is currently constructed from `s12` in the block before the descriptor-buffer query. After `db_supported` is determined, set:
  - `enabled12.descriptor_binding_sampled_image_update_after_bind = if !db_supported { s12.descriptor_binding_sampled_image_update_after_bind } else { vk::FALSE };`
  - `enabled12.descriptor_binding_storage_image_update_after_bind = if !db_supported { s12.descriptor_binding_storage_image_update_after_bind } else { vk::FALSE };`
  and populate the two `Features` fields from `enabled12` (`== vk::TRUE`). Because `enabled12` is already on the `pNext` chain passed to `vkCreateDevice`, mutating its fields before the call is sufficient; alternatively move the `db_supported` query above the `enabled12` block and keep the conditional at construction time.
- Keep `descriptor_buffer: db_supported` and all existing feature fields as they are. On Windows/Linux where descriptor buffer is enabled, `enabled12` and the resulting device are unchanged.
- If a future device has the descriptor buffer extension listed but `descriptorBuffer == FALSE`, `db_supported` is false and the fallback may be enabled if the indexing features are present.

Composition note: the open macOS bootstrap work (PR #17 / issue #12; docs PR #15 is merged, and issue #14 is presentation) may also edit `context.rs`/`probe.rs`. This plan assumes rebasing onto the bootstrap branch before implementation and confines `context.rs` changes to: (a) the two `Features` fields, (b) `UpdateAfterBindLimits` and its `Context` field, (c) the `Vulkan12Properties` query, and (d) the conditional `enabled12` assignments. It does not touch loader/portability enumeration or surface creation, so those changes compose.

### 4.2 Selection API (`crates/gantry-host/src/texture.rs`)

Introduce:

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureBindingPath {
    DescriptorBuffer,
    LegacyUpdateAfterBind,
}
```

and a device-free selection function (name/shape is illustrative; exact Rust signature may be adjusted while keeping one shared function):

```rust
pub struct TextureBindingCaps {
    pub descriptor_buffer: bool,
    pub descriptor_indexing: bool,
    pub runtime_descriptor_array: bool,
    pub descriptor_binding_partially_bound: bool,
    pub shader_sampled_image_array_non_uniform_indexing: bool,
    pub shader_storage_image_array_non_uniform_indexing: bool,
    pub shader_storage_image_write_without_format: bool,
    pub descriptor_binding_sampled_image_update_after_bind: bool,
    pub descriptor_binding_storage_image_update_after_bind: bool,
}

pub enum TextureBindingRefusal { /* MissingCommon/MissingLegacy/InsufficientLimits with fields */ }

pub fn select_binding(
    caps: &TextureBindingCaps,
    limits: &vk::PhysicalDeviceLimits,
    uab: &UpdateAfterBindLimits,
    wanted: SlotCounts,
) -> Result<(TextureBindingPath, SlotCounts), TextureBindingRefusal>
```

`TextureBindingCaps::from_context(&Context)` builds it from `Context::features`; `probe` builds it from its raw queries so both use the same decision function. `texture::check_features(context: &Context) -> Result<()>` keeps its existing public signature and becomes `select_binding(...wanted = SlotCounts::BINDLESS).map(|_| ())` with a human-readable error (including the device name `context.name` and named missing features/limits). This makes existing demo calls `texture::check_features(&context)?` accept the legacy path automatically.

Selection order:

1. Common requirements (must hold for either path): `descriptor_indexing`, `runtime_descriptor_array`, `descriptor_binding_partially_bound`, `shader_sampled_image_array_non_uniform_indexing`, `shader_storage_image_array_non_uniform_indexing`, `shader_storage_image_write_without_format`.
2. If `descriptor_buffer` is true: return `DescriptorBuffer` with the requested budget (existing `layout_counts`/`fit_counts` will lower it once binding offsets are known; selection does not reject on descriptor-buffer limits - preserve existing behavior).
3. Else require `descriptor_binding_sampled_image_update_after_bind` and `descriptor_binding_storage_image_update_after_bind`; if either is false report each missing feature by its Vulkan name (`descriptorBindingSampledImageUpdateAfterBind`, `descriptorBindingStorageImageUpdateAfterBind`), together with the descriptor-buffer alternative so the error is honest on devices with neither path.
4. Fit the legacy counts with `fit_counts_legacy` (section 6). If any array has fewer than 2 slots (sentinel + one usable slot), return an `InsufficientLimits` refusal naming the limiting fields/values (`maxPerStageDescriptorUpdateAfterBind*`, `maxDescriptorSetUpdateAfterBind*`, `maxUpdateAfterBindDescriptorsInAllPools`, `maxPerSetDescriptors`, `maxSamplerAllocationCount`, `maxPerStageUpdateAfterBindResources`) and the requested `SlotCounts`; do not return a path with no usable slot.
5. Otherwise return `LegacyUpdateAfterBind` and the fitted counts.

`TextureSet::new` keeps the existing contract: if `texture::check_features(context).is_err()` it returns `Ok(None)` (the host still constructs for non-texture work, and texture-specific methods answer `Unsupported("texture binding features")`). If selection succeeds but actual Vulkan layout/pool/set creation fails, that error propagates (existing behavior of `VkHost::new`), with a message naming the device and failing object; no silent count reduction is performed.

### 4.3 External/neutral feature honesty

- `Context::features.descriptor_buffer` remains `false` on MoltenVK. It is internal to `Context` and used by pipeline flags and the descriptor-buffer loader.
- Neutral `gantry-host-api::device::Features::descriptor_buffers` is unrelated: in `vkhost/mod.rs::host_features` it means "descriptor heaps may live in buffer memory and be addressed by GPU address" (RFC 0013 heaps are plain memory, not `VK_EXT_descriptor_buffer`). It stays `true`, as documented in `docs/architecture.md` section 5.2 and `vkhost/heaps.rs`. Do not repurpose it for `VK_EXT_descriptor_buffer`; no neutral API changes.
- `VkHost::with_options` keeps:
  - `features.extended_samplers = texture_set.is_some();`
  - `features.sampler_reduction = features.extended_samplers && context.features.sampler_reduction();`
  - `features.max_custom_border_colors = texture_set.map_or(0, |set| set.max_custom_border_colors());`
  - `features.sampler_custom_border_colors = features.max_custom_border_colors > 0;`
  Because the legacy set is a real descriptor set with dynamic samplers (no immutable samplers), these are true exactly where the device proves them and the set exists. On MoltenVK, whether `sampler_reduction` / `sampler_custom_border_colors` are true depends on MoltenVK's `samplerFilterMinmax`+`filterMinmaxImageComponentMapping` / `VK_EXT_custom_border_color` features; the existing refusal branches stay in force if unsupported.
- Update docs comments that currently say `extended_samplers` / `sampler_reduction` exist "where set 0 (`VK_EXT_descriptor_buffer`) is enabled" (`vkhost/mod.rs`, `vkhost/pipelines.rs`, `docs/architecture.md`) to "where RFC 0005's set 0 exists (either backend)".

Add host-specific `pub fn texture_binding_path(&self) -> Option<TextureBindingPath>` on `VkHost` (beside `texture_slot_counts`), returning the backend actually in use, or `None` when no set was built. Keep `texture_slot_counts()` returning the counts the selected backend fitted, with updated documentation (per-stage UAB limits/pool total for legacy; per-stage limits/`maxSamplerAllocationCount`/descriptor-buffer ranges for descriptor buffer).

## 5. Legacy descriptor-set backend

### 5.1 Layout and flags (`crates/gantry-host/src/pipeline.rs`, `texture.rs`)

Extend `Binding` in `pipeline.rs` with `pub update_after_bind: bool` (default `false`) and a `.update_after_bind()` builder method. In `DescriptorLayout::with_flags`:

- binding flags array maps `partially_bound` to `PARTIALLY_BOUND`, `update_after_bind` to `UPDATE_AFTER_BIND` (both when both set);
- attach `VkDescriptorSetLayoutBindingFlagsCreateInfo` whenever any binding has either flag (currently only checks `partially_bound`);
- add `DescriptorLayout::new_update_after_bind(device, bindings)` (or `new_legacy`) using `VkDescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL_BIT`; existing `DescriptorLayout::new` (empty flags) and `new_descriptor_buffer` (`DESCRIPTOR_BUFFER_EXT`) keep their behavior. Note VUID `VkDescriptorSetLayoutCreateInfo-flags-08002`: the descriptor-buffer flag must not be combined with the update-after-bind-pool flag; the two constructors are separate, as required.

Add a pure helper in `texture.rs` (unit-testable without a device) that produces the three `Binding` values for the fixed set:

- binding 0 `BindingKind::SampledImage`, count `counts.images`, stages given, `.partially_bound().update_after_bind()`;
- binding 1 `BindingKind::Sampler`, count `counts.samplers`, stages given, `.partially_bound().update_after_bind()`;
- binding 2 `BindingKind::StorageImage`, count `counts.storage_images`, stages given, `.partially_bound().update_after_bind()`.

`fixed_layout_legacy(device, stages, counts)` builds these bindings and calls `DescriptorLayout::new_update_after_bind`. The layout is **not** preflighted with `vkGetDescriptorSetLayoutSupport`: MoltenVK 1.4.2 returns `supported = VK_FALSE` when the total descriptor count equals `maxPerSetDescriptors` (1,212 on Apple M3 Ultra), even though `vkCreateDescriptorSetLayout` succeeds and validation is clean (section 15). `fit_counts_legacy` keeps the layout within every reported limit, so VUID `vkCreateDescriptorSetLayout-support-09582`'s preflight condition does not apply; `with_flags` calls `vkCreateDescriptorSetLayout` directly and maps an update-after-bind failure to `"update-after-bind descriptor set layout unsupported by the device (<bindings>): <VkResult>"`. `stages` is `context.features.pipeline_stages()` as today, so vertex/fragment/compute (and mesh where enabled) see set 0.

### 5.2 Pool, allocation and lifetime (`pipeline.rs`, `descriptors.rs`)

Add a legacy construction path to `DescriptorPool`:

- `DescriptorPool::new_update_after_bind(device, layout, max_sets)` creates the pool with `VkDescriptorPoolCreateFlags::UPDATE_AFTER_BIND` (no `FREE_DESCRIPTOR_SET_BIT`; one set lives for the host's lifetime) and `max_sets = 1`, `pPoolSizes` exactly `{SAMPLED_IMAGE: counts.images, SAMPLER: counts.samplers, STORAGE_IMAGE: counts.storage_images}`. Reject descriptor-buffer layouts and zero counts as today.
- Factor the existing allocation into `DescriptorPool::allocate_raw(device, layout) -> Result<vk::DescriptorSet>` (and have `DescriptorPool::allocate` call it to preserve its `DescriptorSet` wrapper for existing callers). Use `allocate_raw` for the fixed set; the fixed set does not need `DescriptorSet`'s "every binding written" wrapper because the fixed set tracks slots itself and writes slot 0 sentinels immediately.
- `DescriptorPool::destroy(self, device)` destroys the pool, which frees its allocated set. Destroy order on teardown is: backend (pool for legacy; heap buffer for descriptor buffer) **then** `DescriptorLayout::destroy`. Layouts must outlive the sets allocated from them.

`FixedTextureSet` in `descriptors.rs` (shared by `VkHost` and direct demos):

```rust
pub enum FixedSetBackend {
    DescriptorBuffer { loader: DescriptorBuffer, heap: Heap, offset: u64 },
    Legacy { pool: DescriptorPool, set: vk::DescriptorSet },
}

pub struct FixedTextureSet {
    backend: FixedSetBackend,
    layout: DescriptorLayout,
    counts: texture::SlotCounts,
    uses_descriptor_buffer: bool,
}
```

Methods needed by both `VkHost` and direct demos:

- `new(context, allocator, wanted, stages) -> Result<Self>`: call `texture::select_binding` (with `SlotCounts::BINDLESS` for `VkHost` or `wanted` for direct demos); on `DescriptorBuffer`, construct `DescriptorBuffer::new`, `texture::layout_counts` (keeping existing offset-settle behavior), `Heap::new`, `heap.set_offset(0)`/`check_offset`, and record `offset`; on `Legacy`, use the fitted counts directly (no offsets), build `fixed_layout_legacy`, check support, create UAB pool, allocate raw set. Return `Result` with cleanup of already-created objects on error.
- `counts() -> SlotCounts`, `layout_handle() -> vk::DescriptorSetLayout`, `uses_descriptor_buffer() -> bool`, `descriptor_buffer_loader()/binding_info()/offset()` or a `binding_snapshot` for `TextureSetBinder`.
- `write_sampled_image(slot, view, image_layout)`, `write_storage_image(slot, view, image_layout)`, `write_sampler(slot, sampler)`: validate slot against the binding's count and non-null view/sampler using the **same** validation/error strings as `Heap` (share a helper in `descriptors.rs`: `image slot {slot} is outside the {count}-entry binding 0`, `sampler slot ... binding 1`, `storage image slot ... binding 2`, `sampled image slot {slot} needs an image view`, etc.). For descriptor buffer, delegate to `Heap::write_sampled_image`/`write_storage_image`/`write_sampler` with set 0 and `TextureReflection` bindings; for legacy, issue `vkUpdateDescriptorSets` (section 5.3).
- `bind(&self, device: &ash::Device, cmd, bind_point, pipeline_layout)`: descriptor buffer calls `loader.bind(cmd, address, usage)` then `loader.set_offsets(cmd, bind_point, pipeline_layout, TextureReflection::SET, 0, &[offset])`; legacy calls `device.cmd_bind_descriptor_sets(cmd, bind_point, pipeline_layout, TextureReflection::SET, &[set], &[])` with no dynamic offsets.
- `destroy(self, device, allocator)`: destroy backend (pool or heap) then layout.
- `pipeline_create_flags(&self) -> vk::PipelineCreateFlags`: `DESCRIPTOR_BUFFER_EXT` iff descriptor-buffer backend, else empty (optional convenience for direct pipelines).

Keep existing public `DescriptorBuffer`/`Heap` APIs and `texture::layout`/`layout_counts` for descriptor-buffer callers and existing tests; add no fallback inside `DescriptorBuffer::new` itself (it still refuses when descriptor buffer was not enabled).

### 5.3 Writes (`descriptors.rs` / `pipeline.rs`)

Add small helpers in `descriptors.rs` (or `pipeline.rs`) that perform one-element descriptor writes on a legacy set:

- sampled image: `VkWriteDescriptorSet { dst_set, dst_binding: 0, dst_array_element: slot, descriptor_count: 1, descriptor_type: SAMPLED_IMAGE, image_info: &[DescriptorImageInfo { image_view: view, image_layout: layout, sampler: null }] }`;
- storage image: same with binding 2 / `STORAGE_IMAGE`;
- sampler: binding 1 / `SAMPLER`, `DescriptorImageInfo { sampler, image_view: null, image_layout: UNDEFINED }` (only `sampler` is accessed for `DESCRIPTOR_TYPE_SAMPLER`, per Vulkan `vkUpdateDescriptorSets` rules); validate `sampler != null`.

Call `device.update_descriptor_sets(&[write], &[])` once per slot write. The temporary `VkDescriptorImageInfo` stays on the stack for the call (Vulkan copies descriptors during the call). `vkUpdateDescriptorSets` returns no `VkResult`; logical errors (out-of-range slot, null handle) must be checked **before** the call. Because all bindings carry `UPDATE_AFTER_BIND` and the pool/layout carry the UAB flags, these updates are legal while the set is bound in recording or pending command buffers (VUID `vkUpdateDescriptorSets-None-03047` exempts UAB bindings), and they do not invalidate command buffers. Update-after-bind does not permit a thread to update the same descriptor concurrently with another thread; the host's `texture_set` mutex serializes every write, so that cannot happen.

Detailed semantics by operation:

- **Sentinels (slot 0)** (`vkhost/pipelines.rs::Sentinels`): create the 1x1 RGBA8 sampled image, 1x1 RGBA8 storage image, clear them and create the point/clamp sampler as today, then write slot 0 of bindings 0, 2 and 1 through the backend instead of through `Heap` directly. This happens before `TextureSet` is published, so every shader reading a zero record sees defined descriptors. All other slots are unwritten but `PARTIALLY_BOUND` makes that legal as long as no shader dynamically uses them; slot allocation writes a slot before returning it and before any T#/S# record names it.
- **New image/storage view slot** (`TextureSet::write_image` / `write_storage_image`): existing `TextureSlots::acquire_*` chooses a free slot after `due(completed)`; backend writes descriptor into that slot; only then is the slot marked taken/returned. A failed write returns the same named error as today (`Unsupported("image slots exhausted")` / `"storage slots exhausted"` mapping in `TextureSet`) and leaves the slot free.
- **Sampler slot** (`TextureSet::acquire_sampler` / `hold_sampler`): existing `SamplerSlots` dedup/reference logic creates the `VkSampler` via the one `write_sampler` path with reduction/custom-border `pNext` chains and custom-border admission accounting; backend then writes the `SAMPLER` descriptor at the chosen slot. If the backend write fails, destroy the created sampler and return `Unsupported("sampler slots exhausted")` exactly as now.
- **Retire / reuse**: unchanged. A slot retired at host-timeline value `v` is not freed or reused until `due(completed)` sees `completed >= v`; `scrub_freed` zeroes all RFC 0013 heap records naming a freed image/storage slot before reuse. Thus overwriting a legacy descriptor on reuse can never change a descriptor an in-flight submission is reading for an old view; UPDATE_AFTER_BIND is still required so updates concurrent with other lists' recording/pending submissions are valid and do not invalidate those command buffers. Sampler objects are destroyed only after their last hold/submission completes, as today.
- **Slot 0** is never handed out or overwritten after creation; scrubbed/zero records name slot 0 and read the sentinels.

`TextureSet` refactor in `crates/gantry-host/src/vkhost/pipelines.rs`:

- Replace `loader: DescriptorBuffer`, `heap: Heap`, `offset: u64`, `layout: DescriptorLayout` with `fixed: FixedTextureSet` (or keep `layout` via `self.fixed.layout_handle()`); keep `slots: TextureSlots<vk::Sampler>`, `counts`, `scrub`, `sentinels`, `custom`.
- `TextureSet::new` calls `texture::check_features` (returns `Ok(None)` on refusal) then `FixedTextureSet::new(context, allocator, TEXTURE_SLOTS, context.features.pipeline_stages())`; create sentinels via `Sentinels::write(context, allocator, &mut fixed)`; construct `TextureSet`.
- `TextureSet::write_image` / `write_storage_image` / `acquire_sampler` / `hold_sampler` / `write_sampler` closure call `self.fixed.write_*` instead of `heap.write_*`.
- `TextureSet::binder(&self, context)` returns `TextureSetBinder` snapshot (section 5.4).
- `TextureSet::destroy` drains samplers, destroys sentinels, then `fixed.destroy(device, allocator)` (which destroys pool/heap then layout). No changes to `records.rs`, `roots.rs`, `scrub.rs`, `heaps.rs` logic; `records.rs` keeps calling the same `TextureSet` slot methods.

### 5.4 Lock-free binder and command binding

Replace `vkhost/pipelines.rs::TextureSetBinder` with an enum:

```rust
pub(crate) struct TextureSetBinder {
    backend: TextureSetBinderBackend,
}
enum TextureSetBinderBackend {
    DescriptorBuffer { loader: DescriptorBuffer, address: u64, usage: vk::BufferUsageFlags, offset: u64 },
    Legacy { set: vk::DescriptorSet },
}
impl TextureSetBinder {
    pub(crate) fn bind(&self, device: &ash::Device, cmd: vk::CommandBuffer,
                       bind_point: vk::PipelineBindPoint, layout: vk::PipelineLayout) {
        match &self.backend {
            DescriptorBuffer { loader, address, usage, offset } => {
                loader.bind(cmd, *address, *usage);
                loader.set_offsets(cmd, bind_point, layout, TextureReflection::SET, 0, &[*offset]);
            }
            Legacy { set } => unsafe {
                device.cmd_bind_descriptor_sets(cmd, bind_point, layout,
                    TextureReflection::SET, &[*set], &[]);
            },
        }
    }
}
```

The binder holds only immutable handles/values; it takes no `texture_set` lock, so concurrent command recording on distinct lists remains lock-free as today (Level 9 `texture_set` is only taken for writes/retirement). `VkHost` still owns the pool/set/layout for its whole lifetime; `Drop` calls `device_wait_idle()` before destroying lists/pipelines/set, so no binder outlives the set. `VkHost::set_binding` keeps returning `Option<(&TextureSetBinder, vk::PipelineLayout)>`; call sites pass `&self.context.device` to `bind`.

Bind orders and call sites to update/check:

- `vkhost/mod.rs::bind_draw_state`: currently calls `binder.bind` before `cmd_bind_pipeline`. Reorder to bind the variant pipeline (when `variant` is `Some`; single-variant pipelines were already bound by `bind_pipeline`) first, then call `binder.bind(&self.context.device, cmd, GRAPHICS, layout)`, then stencil/depth/blend/vertex/index state. This makes both backends bind descriptor sets with the pipeline already bound and is valid for descriptor buffers too (validate on lavapipe CI).
- `record_draw` and `record_draw_indirect` (mesh/plain/indexed, plain/count indirect) use `bind_draw_state`.
- Compute dispatch paths: `dispatch` (mod.rs ~4620), `dispatch_indirect` (~4892), `dispatch_indirect_ex` (~4932; after clamp pass it rebinds caller pipeline, pushes shadow, then binds set), and `dispatch_indirect_ex`'s no-count branch (~5030). All call `binder.bind(&self.context.device, cmd, COMPUTE, layout)` after the caller pipeline is bound; for `dispatch`/`dispatch_indirect` the pipeline was bound by an earlier `bind_pipeline`.
- `TextureSet::bind` (currently `#[allow(dead_code)]`) delegates to `FixedTextureSet::bind`.

Pipeline creation flags (`vkhost/pipelines.rs`, `vkhost/mod.rs`):

- `flags(descriptor_buffer: bool)` remains as is (`DESCRIPTOR_BUFFER_EXT` iff true).
- **Fix** `create_compute`: `.flags(flags(descriptor_buffer))` (remove `|| set.is_some()`).
- **Fix** `create_graphics`: pass `descriptor_buffer` to `create_variant` (remove `descriptor_buffer || set.is_some()` at the call).
- `create_graphics_pipeline_ex`, `create_mesh_pipeline_ex`, `create_compute_pipeline` keep passing `self.context.features.descriptor_buffer`; since selection chooses `DescriptorBuffer` first whenever that flag is true, this is true iff the selected backend is `DescriptorBuffer` (and on DB devices with no set it preserves existing behavior exactly). On legacy devices it is false for all pipelines, so no pipeline gets `DESCRIPTOR_BUFFER_EXT`, matching the empty-flags legacy layout.
- `ClampDispatchPipeline::create` keeps receiving `context.features.descriptor_buffer` (no set layout, no descriptor binding; false on MoltenVK -> empty flags).
- Pipeline layout: `pipeline_layout(device, stages, push_bytes, set)` is unchanged; it accepts the legacy or descriptor-buffer set layout. Only set 0 exists, so VUID 08008 (all layouts in a pipeline layout must agree on DB flag) is trivially satisfied. Push constant ranges and pipeline layouts are otherwise unchanged.

### 5.5 Direct demo paths (`texload`, `texsample`)

Both `crates/gantry-host/src/bin/texload.rs` (`run`) and `crates/gantry-host/src/bin/texsample.rs` (`run` and its helper functions) bypass `VkHost` and use `DescriptorBuffer`/`Heap`/`texture::layout`/`ComputePipeline::new(..., descriptor_buffer = true)` directly. `texload --validation` is required acceptance, and plain `texsample --validation` would otherwise fail after `check_features` starts accepting the legacy path. Adapt them with the shared wrapper:

- Replace `DescriptorBuffer::new` + `texture::layout` + `Heap::new` with `texture::FixedTextureSet::new(&context, &allocator, SlotCounts::uniform(SLOTS_or_IMAGE_SLOTS), context.features.pipeline_stages())` (export `FixedTextureSet` from `descriptors.rs`/`texture.rs` as appropriate).
- Replace helper parameters `(&DescriptorBuffer, &mut Heap)` with `&mut FixedTextureSet`; slot writes become `fixed.write_sampled_image(slot, view, layout)`, `fixed.write_sampler(slot, sampler)`, `fixed.write_storage_image(slot, view, layout)`. The one-past tests compare the same error strings; get the array's count from `fixed.counts().images` / `.samplers` (using the uniform request they remain equal on current devices; adapt assertions to use the fitted per-array count).
- Pass `fixed.uses_descriptor_buffer()` to `ComputePipeline::new` instead of literal `true`; after `pipeline.bind_only(...)`, call `fixed.bind(device, cmd, vk::PipelineBindPoint::COMPUTE, pipeline.layout)?` in place of `heap.bind` + `heap.bind_set`.
- The `--vkhost` paths of both demos already use `VkHost` and need no logic change; their `texture::check_features(&context)?` check now accepts legacy. `texsample --vkhost --heap/--scrub/--static` use `VkHost` only and inherit the new backend automatically.
- Descriptor-buffer-specific demos/tests (`compute --descriptor-buffer`, `edge` descriptor-buffer section) remain DB-only and are out of scope for the fallback; they will continue to refuse on MoltenVK.

## 6. Slot counts and limit math

`SlotCounts::BINDLESS` stays `{ images: 65_536, samplers: 2_049, storage_images: 32_768 }` (the code's request; some comments/probe text mentioning 16,384 are historical/OD-1 floor wording and should not drive arithmetic). Existing descriptor-buffer math (`slot_budget`, `fitting_slots`, `fit_counts`, `shrink`, `settle`, `layout`, `layout_counts`) stays unchanged and keeps using `VkPhysicalDeviceLimits` non-UAB limits and descriptor-buffer ranges.

Add pure `fit_counts_legacy(limits: &vk::PhysicalDeviceLimits, uab: &UpdateAfterBindLimits, wanted: SlotCounts) -> SlotCounts` in `texture.rs`:

1. Clamp each array independently:
   - images: `min(wanted.images, uab.max_per_stage_descriptor_sampled_images, uab.max_descriptor_set_sampled_images)`;
   - samplers: `min(wanted.samplers, uab.max_per_stage_descriptor_samplers, uab.max_descriptor_set_samplers, limits.max_sampler_allocation_count)` - one live `VkSampler` per slot, same reason as the descriptor-buffer fit;
   - storage images: `min(wanted.storage_images, uab.max_per_stage_descriptor_storage_images, uab.max_descriptor_set_storage_images)`.
2. Cap `images + storage_images` by `uab.max_per_stage_resources` when `> 0`, using the same proportional scaling helper as `fit_counts`'s `max_per_stage_resources` rule (both keep `>= 1` when the cap is `>= 2`; this mirrors the existing rule that counts sampled/storage images against the per-stage resource limit and does not count standalone samplers).
3. Cap the total `images + samplers + storage_images` by `min(maxPerSetDescriptors, maxUpdateAfterBindDescriptorsInAllPools)`, scaling the three counts down proportionally while keeping each `>= 2` when the total cap is `>= 6` and each array's own count is `>= 2` (otherwise floor `1`; a cap `< 3`, or a zero per-array count, yields zeros so selection refuses). This both keeps the layout under Maintenance3's per-set total (`maxPerSetDescriptors`, 1,212 on MoltenVK 1.4.2 - see section 14) and prevents `vkCreateDescriptorPool` from exceeding `maxUpdateAfterBindDescriptorsInAllPools`, which can fail with `VK_ERROR_FRAGMENTATION`.
4. Never raise a count; the result may contain zero if a limit was zero.

Selection requires every fitted count `>= 2` (slot 0 sentinel + at least one usable slot) for the legacy path; otherwise it returns the named limit refusal. `fit_counts_legacy` itself stays total and unit-testable (returns clamped counts; `shortfalls` reports names for probe/`texture_slot_counts`).

Expected result on Apple M3 Ultra with the evidence above and `wanted = SlotCounts::BINDLESS`:

- images `65_536 <= 1_000_000`, samplers `2_049 <= min(500_000, maxSamplerAllocationCount)` (if MoltenVK's `maxSamplerAllocationCount` is lower than 2,049, samplers lower accordingly and `shortfalls` names `"sampler slots exhausted"`; probe shows the number), storage `32_768 <= 1_000_000`;
- `images + storage_images = 98_304 <= maxPerStageUpdateAfterBindResources` (Vulkan minimum 500,000; actual value read from MoltenVK and printed by probe);
- total `100_353 <= 1_073_741_824`;
- descriptor memory estimate for a legacy set is modest (roughly 32 B/sampled image + 16 B/sampler + 32 B/storage image ≈ 3.2 MiB of descriptor payload at the requested counts, plus driver/MoltenVK bookkeeping; not assumed for correctness).

- `maxUpdateAfterBindDescriptorsInAllPools` only bounds the pool, not the per-set total; on a real device `maxPerSetDescriptors` (section 14) can be much smaller and lowers the fitted counts (still reported honestly through `texture_slot_counts`/`probe`).

Also add pure `legacy_bindings(stages, counts) -> [Binding; 3]` (tested for binding numbers/kinds/counts/partial+UAB flags given to `DescriptorLayout::new_update_after_bind`) and keep a single `cap_images_and_storage` helper shared by `fit_counts` and `fit_counts_legacy` if cleanly possible without changing descriptor-buffer outputs.

## 7. Diagnostics (`probe.rs`, `VkHost`)

`crates/gantry-host/src/bin/probe.rs` additions:

- Query `VkPhysicalDeviceVulkan12Features` (already partially queried for 16-bit IO; reuse/extend) and `VkPhysicalDeviceVulkan12Properties`; when `VK_EXT_descriptor_buffer` is in the extension list, also query `VkPhysicalDeviceDescriptorBufferFeaturesEXT::descriptor_buffer` rather than treating the extension name as sufficient.
- Print raw feature diagnostics, e.g.:
  - `   texture indexing: descriptorIndexing=... runtimeDescriptorArray=... partiallyBound=... nonUniformSampled=... nonUniformStorage=... writeWithoutFormat=... sampledImageUpdateAfterBind=... storageImageUpdateAfterBind=...`
  - `   update-after-bind limits: per-stage samplers ... sampled images ... storage images ... resources ... | per-set samplers ... sampled ... storage ... | all-pools ...`
- Preserve existing lines whose labels scripts or callers may rely on: `"   texture slots: ..."`, `"   descriptor buffer: ..."` (when supported), `"   slot budget before binding offsets: ..."` (descriptor-buffer budget). When `VK_EXT_descriptor_buffer` is absent, keep a `slot budget:` line but make it truthful (e.g., print the legacy fitted budget and shortfalls instead of the old "RFC 0005's set is not built" text). No CI grep depends on the old absent-DB sentence; verify `scripts/linux-validation.sh` only greps `mesh_extension=true` from probe.
- Call the shared `texture::select_binding` with a `TextureBindingCaps` built from those raw values and `SlotCounts::BINDLESS`, and print `   texture binding: <DescriptorBuffer|LegacyUpdateAfterBind|none: named missing feature/limit(s)>`. For the legacy path also print the fitted counts and `SlotCounts::shortfalls(BINDLESS)` status.
- `probe` does not create a VkDevice, so its selection is the pre-device capability/budget decision; it must use the same `select_binding`/`fit_counts_legacy` code as `Context`/`VkHost`.

`VkHost` diagnostics: `texture_binding_path()` inherent method returns `Option<TextureBindingPath>` (in addition to existing `texture_slot_counts()`), and error/refusal names remain the existing `Unsupported("texture binding features")` for host methods on devices with no set, with `texture::check_features` returning the detailed named feature/limit message to direct callers/demos. `custom_border_samplers`, `texture_slot_counts` docs updated for both backends. Keep all existing refusal strings unchanged.

## 8. Test and validation plan

### 8.1 Pure/unit tests (no GPU, run in `cargo test --workspace`)

In `texture.rs` tests:

- `select_binding` prefers `DescriptorBuffer` when `descriptor_buffer` and common features hold, even if UAB features/limits also hold.
- MoltenVK-shaped caps (descriptor_buffer false, six common features true, two UAB features true; limits 500000/1000000/1000000, per-set same, pool 1073741824, `maxSamplerAllocationCount` large, max-per-stage-UAB-resources 500000) selects `LegacyUpdateAfterBind` and keeps `SlotCounts::BINDLESS` (or clamps only where a test lowers a field).
- Missing each common feature (descriptorIndexing, runtimeDescriptorArray, partiallyBound, non-uniform sampled/storage, writeWithoutFormat) returns an error naming that feature; missing either UAB feature returns an error naming `descriptorBindingSampledImageUpdateAfterBind` / `descriptorBindingStorageImageUpdateAfterBind`; device with neither path names both alternatives/required features.
- Missing/zero/tiny limits: each limit lowered in turn clamps only its array (`maxPerStageDescriptorUpdateAfterBind*`, `maxDescriptorSetUpdateAfterBind*`, `maxSamplerAllocationCount`, `maxPerStageUpdateAfterBindResources`, `maxUpdateAfterBindDescriptorsInAllPools`); counts never exceed wanted; each array `>= 2` result accepted, any array `< 2` refused with named limit; pool-cap proportional fit keeps total `<=` cap and counts `>= 1`; `shortfalls(BINDLESS)` names only short arrays.
- `legacy_bindings` produces bindings 0/1/2 with kinds `SampledImage`/`Sampler`/`StorageImage`, requested counts, given stages, `partially_bound == true` and `update_after_bind == true`.

In `pipeline.rs` tests:

- Pure binding-flags helper (extract if needed) maps `partially_bound`/`update_after_bind` to `PARTIALLY_BOUND`/`UPDATE_AFTER_BIND` and returns the right `VkDescriptorSetLayoutCreateFlags` for legacy vs descriptor-buffer vs plain layout.
- `DescriptorSet` existing tests unchanged; `DescriptorPool` sizing/overflow helper if factored.

In `descriptors.rs` tests:

- Slot-range validation helper returns the exact existing one-past error strings for bindings 0/1/2 and kind mismatch/null-view checks shared by both backends (pure part).
- Existing `Heap`/`offset` tests remain unchanged.

In `vkhost/tests.rs` / `tests_slots.rs` / `tests_samplers.rs`:

- Keep `features_report_limits_and_only_implemented_capabilities` asserting neutral `HostFeatures` unchanged (`descriptor_buffers` true, `extended_samplers` etc owned by constructor); update comments if they say descriptor-buffer-only.
- Existing `host_features` literal tests must compile after adding the two `Context::features` fields (they use `Features::default()` / struct update; no signature changes to `host_features`).
- Add/keep pure tests for `Features::pipeline_stages` etc; existing `TextureSlots`/sampler tests unchanged.

### 8.2 Hardware validation on Apple M3 Ultra / MoltenVK 1.4.2 (author via guest SSH; planner does not run)

Run with `--validation` and require exit 0 / 0 validation errors:

- `probe`: confirm `texture binding: LegacyUpdateAfterBind`, raw features/limits as evidenced, fitted budget and shortfalls (expected full BINDLESS unless `maxSamplerAllocationCount`/`maxPerStageUpdateAfterBindResources` lowers it; record exact numbers).
- `texsample --vkhost --validation`, `texsample --vkhost --heap --validation`, `texsample --vkhost --heap --scrub --validation`, `texsample --vkhost --static --validation` (plus plain `texsample --validation` now that its direct path uses `FixedTextureSet`).
- `texload --validation` (runs direct path + VkHost path; also `texload --vkhost` path is inside), `texstore --validation`.
- `raymarch --validation`, `formats --vkhost --validation` (and `--a8 fallback` / `--a8 mixed` if part of the Mac matrix), `gfxstage --validation`, `visual_suite --all --validation --dump-dir target/visual-actual` followed by the same `tools/visual_check.py --self-test` and golden comparison from `scripts/linux-validation.sh`; goldens must not change.
- Existing baseline checks from issue #16: `compute --validation`, `graphics --emitted --validation`, `commands --validation`, `resources --vkhost --validation`, `resources --vkhost --heap --validation` (sentinel reads), `placed_resources --validation`, `edge --validation` (if its DB-only subcase reports a named DB refusal on MoltenVK, document that as expected DB-only behavior, not a regression of the fallback).
- `GANTRY_VKHOST_CONFORMANCE=1 cargo test --release -p gantry-host --test conformance` on the Mac (existing suite includes `image_slot`/storage/extended sampler cases; verify they now run instead of skipping/refusing).
- Unit tests on Mac as well (`cargo test --workspace`), `cargo fmt -p gantry-host -- --check`, privacy scan 0.

### 8.3 Windows/Linux regression

- Keep descriptor-buffer path selected whenever `VK_EXT_descriptor_buffer` is enabled; UAB feature bits are not enabled there (D3), so device creation is unchanged.
- Run the full gate (`cargo test --workspace`, `cargo check --workspace --all-targets [--features wgsl]`, docs, privacy) and `scripts/linux-validation.sh` on lavapipe (and Windows GPU if available); all existing descriptor-buffer demos must pass with unchanged results. Because `bind_draw_state` reorders descriptor buffer binding after pipeline bind, lavapipe validation must be checked; if any backend objects to that order, keep descriptor-buffer order and issue legacy bind after pipeline via a backend-aware helper instead.

### 8.4 MoltenVK-specific risks to look for during validation

- `vkCreateDescriptorSetLayout`/`vkAllocateDescriptorSets` at 65,536 sampled + 2,049 sampler + 32,768 storage images may still hit an internal MoltenVK/Metal argument-buffer/descriptor-memory limit despite advertised UAB limits. Check `vkGetDescriptorSetLayoutSupport`, pool creation result (`VK_ERROR_FRAGMENTATION`/OOM), and validation messages. First implementation returns a named failure if support/creation fails; see section 12 for the owner-approved fallback boundary.
- MoltenVK validation/driver handling of `UPDATE_AFTER_BIND` + runtime arrays + `PARTIALLY_BOUND` + `vkUpdateDescriptorSets` while bound/pending may produce validation errors or require `UPDATE_UNUSED_WHILE_PENDING`/different update timing; investigate legally (flags/VUIDs), do not silence validation.
- Sampler descriptor writes with `image_view = null` may be questioned by an older VVL; spec says only `sampler` is accessed for `DESCRIPTOR_TYPE_SAMPLER`; verify on Mac and lavapipe, adjust only if validation proves a real requirement.
- `texsample --vkhost --heap --scrub` fills `counts.samplers - 1` distinct samplers (up to 2,048); check runtime/memory and `maxSamplerAllocationCount`; it adapts because `counts` comes from `texture_slot_counts()`.
- Extended samplers/reduction/custom-border under legacy descriptor sets: verify `texsample --vkhost` branches and validation; if MoltenVK lacks the feature, existing named refusal/SKIPPED branch must run; `sampler_custom_border_colors` must stay an honest capability.
- Pipeline bind order and `vkCmdBindDescriptorSets` layout compatibility on MoltenVK (draws, indirect draws, mesh draws if available, dispatches, `dispatch_indirect_ex` clamp path).
- Destroy order on host drop (`pool` then `layout`, device idle first); validation object-lifetime errors.

## 9. Staged implementation and file-touch matrix

Stage 1 - capability, limits and pure rules:
- modify `crates/gantry-host/src/context.rs` (Features fields, `UpdateAfterBindLimits`, v12 properties query, conditional `enabled12` UAB enablement).
- modify `crates/gantry-host/src/texture.rs` (`TextureBindingPath`, caps/selection/refusal, `check_features`, `fit_counts_legacy`, `legacy_bindings`, `fixed_layout_legacy`/`layout_counts_legacy`, tests).
- modify `crates/gantry-host/src/pipeline.rs` (`Binding.update_after_bind`, layout flags/constructors, UAB `DescriptorPool`, raw allocate, write helpers if placed here, tests).
- Run pure unit tests and `cargo check` (no new Vulkan object used yet outside tests).

Stage 2 - shared backend and `VkHost`:
- modify `crates/gantry-host/src/descriptors.rs` (`FixedTextureSet`/backend enum, shared slot validation, legacy `vkUpdateDescriptorSets` writes, tests).
- modify `crates/gantry-host/src/vkhost/pipelines.rs` (`TextureSet` composition, sentinels via backend, sampler write via backend, binder enum with device-aware bind, fixed pipeline flags).
- modify `crates/gantry-host/src/vkhost/mod.rs` (path accessor, binder call sites/device argument, bind order, docs comments; drop unchanged).
- modify `crates/gantry-host/src/bin/probe.rs` (raw UAB features/limits, shared selection, legacy budget line).
- Run `cargo test --workspace`, Windows/Linux/lavapipe validation to prove DB path unchanged and legacy compiles.

Stage 3 - direct demos and docs:
- modify `crates/gantry-host/src/bin/texload.rs`, `crates/gantry-host/src/bin/texsample.rs` (use `FixedTextureSet`, pipeline flag from backend, bind via fixed set, counts/error strings).
- modify `docs/architecture.md` (5.4 fixed texture set, 6.2 locking/binder note, capability table wording), optionally `docs/demos.md` and a short amendment note in `docs/rfc/0005-texture-binding.md` per repo RFC convention; `README.md` only if a user-visible capability statement changes.

Stage 4 - hardware validation and fixes:
- Author runs Apple M3 Ultra guest SSH validation (section 8.2), records probe/demo evidence, fixes any MoltenVK/VVL issues within the same files, runs Windows/Linux CI gate and privacy scan.

Matrix:

| Path | Status | Notes |
|---|---|---|
| `crates/gantry-host/src/context.rs` | modified | Features fields, UAB limit struct/query, conditional `enabled12`; compose with #12. |
| `crates/gantry-host/src/texture.rs` | modified | Selection, refusals, legacy fit/layout/binding helpers, tests. |
| `crates/gantry-host/src/pipeline.rs` | modified | Binding flag, layout/pool constructors, legacy write helpers if placed here. |
| `crates/gantry-host/src/descriptors.rs` | modified | Shared `FixedTextureSet` backend + validation/write helpers; existing DB Heap API preserved. |
| `crates/gantry-host/src/vkhost/pipelines.rs` | modified | TextureSet/Binder/sentinels/pipeline flags. |
| `crates/gantry-host/src/vkhost/mod.rs` | modified | Path accessor, bind call sites/order, docs. |
| `crates/gantry-host/src/bin/probe.rs` | modified | Diagnostics and selected-path budget. |
| `crates/gantry-host/src/bin/texload.rs` | modified | Direct path uses `FixedTextureSet`. |
| `crates/gantry-host/src/bin/texsample.rs` | modified | Direct path uses `FixedTextureSet`; `--vkhost` path unchanged. |
| `docs/architecture.md` (+ `docs/demos.md`, `docs/rfc/0005-texture-binding.md` note) | modified | Docs sync (not in planner's write scope; implementation slice). |
| `crates/gantry-host/src/vkhost/{records.rs,roots.rs,scrub.rs,heaps.rs,commands.rs,shaders.rs,...}` | untouched | Slot/refcount/scrub/heap-logic reuse; RFC 0013 heaps are plain memory. (`records.rs` only if a method signature change forces it; design keeps `TextureSet` method signatures.) |
| `crates/gantry-host/src/bin/{compute.rs,edge.rs}` | untouched | DB-specific demos remain DB-only. |
| `crates/gfx10-spv/**` | untouched | SPIR-V already emits runtime arrays; no verified shader bug. |
| `crates/gantry-host-api/**` | untouched | Neutral `Features`/`HostGpu` frozen. |
| `crates/gantry-host/tests/conformance.rs` | untouched (run on Mac) unless a new explicit assertion is added | Existing GPU tests exercise slots; no API change. |
| `tests/golden/**`, `tools/**`, `scripts/**`, `Cargo.toml`, `Cargo.lock` | untouched | Goldens and CI script unchanged. |

## 10. Invariants and failure table

### 10.1 Invariants

1. **One path, one layout per host.** `select_binding` is a total deterministic function of advertised capabilities/limits; a host has at most one `FixedTextureSet` with either a descriptor-buffer layout or a legacy UAB layout, never a mix. All pipelines whose module declares set 0 use that one `VkDescriptorSetLayout` and its one set.
2. **Fixed set ABI unchanged.** Bindings 0/1/2, types, runtime arrays, stages, `PARTIALLY_BOUND`, T#/S# words, slot numbering, slot 0 sentinel behavior, slot exhaustion names and refusal strings are identical to RFC 0005/0013.
3. **Slot validity.** `0 < slot < counts.<array>` for every returned slot; slot 0 is never returned/overwritten; every returned slot has a valid descriptor written before a T#/S# can name it; unwritten slots are never dynamically used and are legal only because of `PARTIALLY_BOUND`.
4. **Reuse safety.** A slot is reused only after the host timeline passes the retirement value and scrub has zeroed records naming it; a legacy descriptor overwrite therefore cannot race an in-flight reader of an old view. All descriptor writes are serialized by the Level-9 `texture_set` mutex; no descriptor is updated concurrently by two threads; `UPDATE_AFTER_BIND` legally permits recording/queue concurrency with updates.
5. **Binding safety.** Binders are immutable, lock-free handles; set/pool/layout live until host teardown after `device_wait_idle`; `vkCmdBindDescriptorSets` uses set 0 and the bound pipeline's compatible layout; descriptor-buffer offset binding keeps its existing checks/behavior.
6. **Flag/Limit exactness.** Legacy bindings carry both `PARTIALLY_BOUND` and `UPDATE_AFTER_BIND`; layout carries `UPDATE_AFTER_BIND_POOL_BIT`; pool carries `UPDATE_AFTER_BIND` and holds exactly `counts` of each type for 1 set; UAB limits and pool cap are respected; `DESCRIPTOR_BUFFER_EXT` appears on pipelines only for the descriptor-buffer backend and descriptor-buffer layout flags never mix with UAB flags or ordinary sets.
7. **Windows/Linux unchanged.** DB path selection, feature enable bits on DB devices, neutral flags, and descriptor-buffer bind/write/offset sequences behave as on base `067f3d9`.
8. **Honest capabilities/refusals.** Every missing feature/limit refusal names the feature/limit; probe/VkHost report the selected path; sampler capability flags remain derived from the actual set and device proofs; no silent approximation.

### 10.2 Failure/refusal table

| Condition | Detection/owner | Result |
|---|---|---|
| `VK_EXT_descriptor_buffer` enabled with common features | `select_binding` | `DescriptorBuffer`; existing layout/budget/bind path; no UAB bits enabled on device. |
| DB absent, all common + UAB features present, `fit_counts_legacy` has `>= 2` each | `select_binding` + `fit_counts_legacy` | `LegacyUpdateAfterBind`; build layout/pool/set; writes via `vkUpdateDescriptorSets`; bind via `vkCmdBindDescriptorSets`. |
| DB absent, any common feature false | `select_binding` | Error names each missing feature (descriptorIndexing/runtimeDescriptorArray/descriptorBindingPartiallyBound/non-uniform sampled/storage/`shaderStorageImageWriteWithoutFormat`); `check_features` Err; `TextureSet::new` returns `Ok(None)`; host texture ops answer `Unsupported("texture binding features")`; probe prints `none` + missing names. |
| DB absent, common ok, either UAB feature false | `select_binding` | Error names `descriptorBindingSampledImageUpdateAfterBind` / `descriptorBindingStorageImageUpdateAfterBind` and notes the absent `VK_EXT_descriptor_buffer` alternative; no set built. |
| DB absent, UAB features true, any fitted array `< 2` or pool cap `< 3` | `select_binding` | Named limit refusal with the limiting limit field(s), reported value(s), and requested/result counts; no set built; no silent reduction. |
| DB absent, features/limits pass, `vkCreateDescriptorSetLayout` fails | `FixedTextureSet::new` legacy creation | Named error `"update-after-bind descriptor set layout unsupported by the device (<bindings>): <VkResult>"`; clean up; `VkHost::new` returns error. No `vkGetDescriptorSetLayoutSupport` preflight (section 15). |
| Legacy layout create / UAB pool create / set allocate returns `VK_ERROR_OUT_OF_*_MEMORY` / `VK_ERROR_FRAGMENTATION` / other `VkResult` | `FixedTextureSet::new` | Propagate mapped error naming device + counts; clean up any created pool/layout; no leak. |
| Slot array exhausted | `TextureSlots::acquire_*` | Existing `Unsupported("image slots exhausted")`, `"sampler slots exhausted"`, `"storage slots exhausted"`; completed retirements collected first. |
| Slot write out of range / wrong binding / null view or sampler | shared validation in `descriptors.rs` | Exact existing errors (e.g., `"image slot N is outside the M-entry binding 0"`, `"sampled image slot N needs an image view"`); no Vulkan write call. |
| Sampler custom-border budget exceeded / reduction or custom-border unsupported | existing `SamplerSlots`/`CustomBorders`/`check_sampler` rows | Existing named refusals (`"custom border colour samplers exhausted"`, `"sampler reduction"`, `"sampler custom border colour"`, `"sampler mirror once"`, etc.). |
| Pipeline declares no set 0 | `set_layout(false)` | No set layout, no bind, pipeline flags follow device DB flag only. |
| Validation error from MoltenVK/VVL (e.g., UAB/partial-bound update misuse, pipeline flag mismatch) | `--validation` `Context::finish` | Failed run; fix flags/order/writes legally; never weaken validation or goldens. |
| DB-only demos on a no-DB device (`compute --descriptor-buffer`, `edge` DB case) | existing `DescriptorBuffer::new` | Existing named/ash failure; explicitly out of fallback scope. |

## 11. Formal-soundness checklist

- [ ] **Selection total and deterministic:** `select_binding` handles every combination of the nine feature booleans and limit values; priority DB > legacy > refusal; DB devices never enter legacy; refusals name all missing requirements; unit tests cover each missing feature and MoltenVK-shaped success.
- [ ] **Fit arithmetic:** `fit_counts_legacy` never raises a count; each clamp maps to the named Vulkan 1.2 limit; `images + storage_images` respects UAB per-stage resource cap; total respects all-pools cap; result `< 2` triggers named refusal in selection; unit tests at boundaries (0/1/2/cap/cap-1, MoltenVK values).
- [ ] **VUID preconditions:** UAB binding flag ⇒ layout UAB flag (03000); sampled/sampler UAB flag ⇒ `descriptorBindingSampledImageUpdateAfterBind` enabled (03006); storage UAB ⇒ `descriptorBindingStorageImageUpdateAfterBind` enabled (03007); partially bound ⇒ feature enabled (03013); UAB layout ⇒ UAB pool (03044); DB layout flag never combines with UAB layout flag (08002); pipeline layout set layouts agree on DB flag (08008); pipeline layout descriptor totals fit max(non-UAB, UAB) limits (03016-03043); legacy layout stays within all reported limits and a create failure is mapped to the named error with binding counts and VkResult (no preflight; MoltenVK 1.4.2's query rejects equality — section 15).
- [ ] **Write-before-use:** slot 0 written at set creation; each allocated slot written before publication; no unwritten descriptor dynamically used; UAB writes occur only under `texture_set` mutex and never concurrently for the same descriptor; slot reuse only after retirement completion + scrub; no update of a slot still named/read by an in-flight view.
- [ ] **Lifetime/lock safety:** `FixedTextureSet`/pool/set/layout destroyed only after `device_wait_idle`; pool destroyed before layout; binder holds no borrow into mutable `TextureSet`; Level 9 lock hierarchy unchanged; command recording remains lock-free; `TextureSetBinder` is `Send + Sync`.
- [ ] **Pipeline correctness:** `DESCRIPTOR_BUFFER_EXT` iff DB backend (all creation paths: compute, graphics variants, mesh, clamp); legacy layouts never get DB flag; `vkCmdBindDescriptorSets` uses set 0 and bound pipeline's layout; descriptor-buffer bind commands unchanged on DB path.
- [ ] **Semantic parity:** writes use identical view/layout/sampler values and sentinels; sampler dedup/reduction/custom-border behavior identical; error/refusal strings identical for direct demos and host API; extended/reduction/custom flags derived from set existence + device proofs.
- [ ] **Diagnostics accuracy:** probe and VkHost use the same selection/fit functions; probe reports raw features/limits and selected path/refusal; `texture_slot_counts` reports fitted counts and shortfalls; neutral `HostFeatures` unchanged.
- [ ] **Regression and provenance:** Windows/Linux/lavapipe DB path and CI green; Apple M3 Ultra validation demos and goldens pass; privacy scan reports 0; RFC/source paths repo-relative; no third-party emulator content; no `gfx10-spv` or neutral API edits.

## 12. Performance notes, risks and fallback

**Performance.** Descriptor-buffer writes are direct mapped-memory stores; legacy writes are `vkUpdateDescriptorSets` calls only when a view/sampler slot is allocated, replaced, or a custom sampler is created — never per draw/dispatch. Binding adds one `vkCmdBindDescriptorSets` per draw/dispatch instead of `vkCmdBindDescriptorBuffersEXT` + `vkCmdSetDescriptorBufferOffsetsEXT` (two commands today), so command CPU cost is comparable; no per-draw lock is introduced (binder is immutable). `texture_set` mutex contention is limited to slot allocation/retirement/sampler creation, as today. Host memory overhead of the legacy set is modest (see section 6), but MoltenVK/Metal may add driver bookkeeping; verify on hardware.

**Risks and fallback.**

- **R1 - MoltenVK rejects the full BINDLESS counts.** Hardware validation resolved this in two steps: Maintenance3 `maxPerSetDescriptors` (1,212 on MoltenVK 1.4.2) lowered the legacy total (section 14), and the strict `vkGetDescriptorSetLayoutSupport` query at equality was found and removed in favour of direct creation with named failure mapping (section 15). Advertised UAB limits are huge, but Metal argument-buffer/descriptor-set memory can still reject a fitted layout; `vkCreateDescriptorSetLayout` is now the authority and returns a named error with binding counts and VkResult, never a silent shrink. Do not change `SlotCounts::BINDLESS` or weaken demos/goldens.
- **R2 - MoltenVK UAB/runtime-array behavior differs from VVL expectations.** Test `vkUpdateDescriptorSets` while bound/pending, `PARTIALLY_BOUND` runtime arrays with large counts, pipeline bind order, and indirect dispatch paths. Only legal fixes (feature flags such as `UPDATE_UNUSED_WHILE_PENDING` if present, correct bind/update ordering, or explicit pre-writing of slots). If MoltenVK fundamentally cannot support a validation-clean legacy set, record the named hardware gap; do not disable validation or fake results.
- **R3 - Resource limits hidden in MoltenVK.** `maxSamplerAllocationCount`, `maxPerStageUpdateAfterBindResources`, `maxPerStageResources`, `maxPerSetDescriptors` (with direct layout creation as the authority; MoltenVK 1.4.2's `vkGetDescriptorSetLayoutSupport` rejects equality — section 15), and pool fragmentation may lower counts; probe must print them and demos must pass with whatever `texture_slot_counts` reports (especially `--scrub`, which fills the sampler array). If `maxSamplerAllocationCount` or resource limit makes an array `< 2`, selection refuses by name and the fallback cannot run on that device; report as hardware gap.
- **R4 - Extended/custom-border sampler validation.** If MoltenVK/VVL rejects custom-border or reduction samplers in a legacy set (not expected: they are ordinary dynamic sampler descriptors), investigate create-info chains; if a real device gap exists, existing feature flags (`sampler_reduction`/`sampler_custom_border_colors`) must honestly report false on that path with existing named refusals, and `texsample --vkhost` will exercise those refusal branches; document rather than claim support.
- **R5 - `--scrub` cost.** Creating up to 2,048 samplers and filling the legacy sampler array may be slower on MoltenVK; it is a one-time test/initialization cost, not per-draw. If it is prohibitively slow but correct, report timing; do not change the test's assertion semantics.
- **R6 - Rebase/composition.** Issue #12's context/probe changes may conflict textually; keep both feature/limit fields and portability logic. Issue #14 presentation is independent; mesh extension availability on Mac depends on MoltenVK and must retain its existing floor/named-SKIPPED behavior.
- **R7 - Windows/Linux ordering change.** Reordering descriptor-buffer bind after pipeline bind in `bind_draw_state` must pass lavapipe/AMD validation; if any driver objects, keep the original order for the DB backend and bind legacy after pipeline via backend-specific code.

## 13. Provenance and clean-room

Sources used to write this plan:

- Repository source and docs at base `067f3d9`: `CONTRIBUTING.md`, `docs/architecture.md`, `docs/rfc/0005-texture-binding.md`, `docs/rfc/0012-typed-buffer-views-extended-samplers.md`, `docs/rfc/0013-bindless-descriptor-heap-roots.md`, `docs/rfc/0021-placed-resources.md`, `crates/gantry-host/src/{texture.rs,descriptors.rs,pipeline.rs,context.rs}`, `crates/gantry-host/src/vkhost/{mod.rs,pipelines.rs,records.rs,roots.rs,scrub.rs,heaps.rs}`, `crates/gantry-host/src/bin/{probe.rs,texload.rs,texsample.rs,texsample/*.rs}`, `crates/gantry-host-api/src/device.rs`, `crates/gantry-host/tests/conformance.rs`, `scripts/linux-validation.sh`, and issue #16's Apple M3 Ultra / MoltenVK 1.4.2 hardware evidence. Line references are to base `067f3d9`.
- Public Khronos Vulkan specification pages/AsciiDoc (`chapters/descriptorsets.adoc`, `chapters/features.adoc`, `chapters/limits.adoc`) for descriptor indexing, update-after-bind binding/layout/pool flags, runtime descriptor arrays, VUIDs 03000/03006/03007/03013/03044/04787/08002/08008/03016-03043, and update-after-bind limits. Public MoltenVK/Vulkan evidence from the issue only; no MoltenVK source was copied.
- No third-party emulator/runtime code, no title-specific identifiers or assets, no machine paths; all paths in this document are repository-relative. Clean-room and privacy-scan expectations are unchanged: `python3 -I tools/privacy_scan.py .` must report 0.

## 14. Addendum - Apple M3 Ultra hardware validation and `maxPerSetDescriptors`

Hardware validation of the first implementation on Apple M3 Ultra / MoltenVK 1.4.2 found a real missing limit: the selected legacy path passed the probe's UAB limits/budget check, but every legacy texture demo failed at layout creation with:

```
Error: update-after-bind descriptor set layout unsupported by the device
(binding 0: 65536, binding 1: 2049, binding 2: 32768)
```

A scratch bypass of the `vkGetDescriptorSetLayoutSupport` preflight exposed the validation-layer reason: `vkCreateDescriptorSetLayout()` was passed a layout that had been reported unsupported because `100353 total descriptors` exceeds `maxPerSetDescriptors = 1212` (MoltenVK's `VkPhysicalDeviceMaintenance3Properties::maxPerSetDescriptors`). The probe's UAB limits and budget were otherwise large and the selected path was correct; the Maintenance3 per-set total had not been queried or fitted.

Resolution (RFC 0023 addendum, same PR):

1. `Context` and `probe` query `VkPhysicalDeviceMaintenance3Properties` in their existing `VkPhysicalDeviceProperties2` chains and record `maxPerSetDescriptors` in `UpdateAfterBindLimits::max_per_set_descriptors`.
2. `fit_counts_legacy` caps the total `images + samplers + storage_images` by `min(maxPerSetDescriptors, maxUpdateAfterBindDescriptorsInAllPools)`, in addition to the per-array limits, `maxSamplerAllocationCount`, `maxPerStageUpdateAfterBindResources`, and the existing proportional scaling. It keeps at least 2 slots per array whenever the total cap is at least 6 and each array's own limits allow 2, never raises a count, and never returns a total above the cap; selection still refuses by name if any array ends below 2.
3. On the M3 Ultra with the `SlotCounts::BINDLESS` request and `maxPerSetDescriptors = 1212`, the fitted legacy budget is `790 images / 26 samplers / 396 storage images` (total `1212`), not the full `65,536 / 2,049 / 32,768`. `probe` prints `maxPerSetDescriptors 1212` and the reduced legacy budget with `NOT reached (["image slots exhausted", "sampler slots exhausted", "storage slots exhausted"])`; `texture_slot_counts` reports the same fitted counts. Demos that need only a few slots (e.g. 2-6 total per array) still fit comfortably; the 1,212 budget bounds the total across all three arrays.
4. Descriptor-buffer devices are unchanged: the descriptor-buffer path ignores `maxPerSetDescriptors` as before, and its existing budget math remains intact. The first version of this fix kept the `vkGetDescriptorSetLayoutSupport` preflight; the next hardware run found that query itself rejects a layout whose total equals `maxPerSetDescriptors` (see section 15), so the preflight was removed in favour of direct creation with named failure mapping.

Tests added for the MoltenVK-shaped `maxPerSetDescriptors = 1212` case (total `<= 1212`, each `>= 2`, selection succeeds, shortfalls reported), the `min(maxPerSetDescriptors, maxUpdateAfterBindDescriptorsInAllPools)` interaction, skewed requests preserving `>= 2` for small arrays when the cap allows, the exact `6`-descriptor boundary succeeding with `2/2/2`, and `5`/`2`/`0`-descriptor caps refusing by name. Apple hardware validation is re-run by the coordinator on the updated head.

## 15. Addendum - second Apple M3 Ultra run: layout-support query at equality and residual MoltenVK gaps

Hardware validation of head `3656dfb` on Apple M3 Ultra / MoltenVK 1.4.2 confirmed `probe` reports `maxPerSetDescriptors=1212` and the fitted legacy budget `790 / 26 / 396` (total `1,212`), but every legacy texture demo still failed with:

```
Error: update-after-bind descriptor set layout unsupported by the device
(binding 0: 790, binding 1: 26, binding 2: 396)
```

Root cause: MoltenVK 1.4.2's `vkGetDescriptorSetLayoutSupport` returns `supported = VK_FALSE` when the total descriptor count equals `maxPerSetDescriptors` (`1212`). A threshold experiment showed the same preflight passes when the total is capped at `1211` (`maxPerSetDescriptors - 1`) and also at `1196` (`- 16`). Calling `vkCreateDescriptorSetLayout` directly with total `1212` succeeds, and Vulkan validation layers 1.4.363 are clean (scratch bypass) — the support query is strict/off-by-one at equality, not a real creation limit.

**Resolution.** `DescriptorLayout::with_flags` no longer calls `vkGetDescriptorSetLayoutSupport` for update-after-bind layouts. `fit_counts_legacy` already keeps the layout within every reported limit (including `maxPerSetDescriptors`, inclusive), so VUID `vkCreateDescriptorSetLayout-support-09582`'s preflight condition does not apply. Creation calls `vkCreateDescriptorSetLayout` directly; a failure is mapped to the existing named error with the binding counts and the `VkResult`:

```
update-after-bind descriptor set layout unsupported by the device (binding ...): <VkResult>
```

This preserves the full `1,212`-descriptor legacy budget (`790 / 26 / 396`) instead of imposing a magic one-descriptor headroom, leaves the descriptor-buffer layout path untouched, and keeps cleanup/error propagation on every failed creation. The MoltenVK behavior and the choice are recorded here and in `docs/architecture.md`.

**Hardware results observed with a scratch headroom cap (`maxPerSetDescriptors - 16`, preflight kept), Apple M3 Ultra / MoltenVK 1.4.2.** The following pass with 0 validation errors: `texload --validation`, `formats --vkhost --validation` (exit 0; check warnings), `gfxstage --validation`, `raymarch --validation`, `mubuf --tbuffer --vkhost --validation` (39/39 formats), `texsample --vkhost --heap --validation`, `texsample --vkhost --static --validation`.

**Residual MoltenVK 1.4.2 failures (documented honestly, not masked or addressed in this slice).** These occur after the legacy fixed set is created and bound, and are MoltenVK semantic/device gaps rather than fallback binding failures; no shader/MoltenVK emulation changes are made for them here:

- `texsample --vkhost`: gets past cube-face sampling, then fails `gather4 face=0 corner=0: got 0, expected 159` — cube `image_gather4` returns zero on MoltenVK 1.4.2.
- `texstore`: fails `image_atomic_add old[0]: got 1, expected 10` — storage-image atomic return/old-value semantics differ on MoltenVK 1.4.2.
- `texsample --vkhost --heap --scrub`: fails with the named refusal `unsupported: sampler lod bias` — #17's portability subset gate reports `samplerMipLodBias = false` on this MoltenVK, so a sampler description with a non-zero LOD bias is refused by name before the legacy set is at fault. This is the portability gate working as designed, not a fallback binding bug.
- `edge`: still fails with the descriptor-buffer error plus a leak on early-error cleanup — descriptor-buffer-only path, out of scope for the legacy fallback.
- `visual_suite --all`: fails because the device lacks `VK_EXT_mesh_shader` — device extension gap, not texture binding.

The coordinator re-runs Apple hardware validation on the final head after this second fix; the residual list above remains a named limitation of MoltenVK 1.4.2, not a claim of full demo coverage.
