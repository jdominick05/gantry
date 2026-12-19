# RFC 0025 — `resolve_texture`, `fill_buffer`, and `clear_color_texture` on `HostGpu`

- **Status:** Implemented (Issue #27)
- **Issue:** [#27](https://github.com/jdominick05/gantry/issues/27)
- **Related RFCs:** [RFC 0009](0009-hostgpu-api-growth.md) (API growth rules), [RFC 0011](0011-neutral-formats-a8.md) (`A8Unorm` fallback clear remap), [RFC 0021](0021-placed-resources.md) (recent `HostGpu` growth example)

## 1. Summary

Adds three core non-render-pass transfer/clear operations to `HostGpu` as a strictly backwards-compatible [RFC 0009](0009-hostgpu-api-growth.md) extension gated by a single feature flag, `Features::transfer_clears_and_resolve`:

1. `resolve_texture(&self, list: CommandListId, resolve: &TextureResolve) -> GpuResult<()>` — lowers to `vkCmdResolveImage`.
2. `fill_buffer(&self, list: CommandListId, fill: &BufferFill) -> GpuResult<()>` — lowers to `vkCmdFillBuffer`.
3. `clear_color_texture(&self, list: CommandListId, texture: TextureId, subresource: SubresourceRange, color: ClearColor) -> GpuResult<()>` — lowers to `vkCmdClearColorImage` with exact float, unsigned-integer, or signed-integer clear values.

All three operations are core Vulkan 1.0 (and core synchronization2-compatible in Vulkan 1.3), require no device extensions or optional device features, and leave the 63 frozen required `HostGpu` methods untouched.

## 2. Neutral API (`crates/gantry-host-api`)

### 2.1 Feature Flag & Capability Name (RFC 0009)

In `crates/gantry-host-api/src/device.rs`, append one field to `Features` (after `placed_resources`):

```rust
/// Whether [`HostGpu::resolve_texture`](crate::HostGpu::resolve_texture),
/// [`HostGpu::fill_buffer`](crate::HostGpu::fill_buffer), and
/// [`HostGpu::clear_color_texture`](crate::HostGpu::clear_color_texture) are
/// supported ("transfer clears and resolve"). `false` in both presets and on
/// `MockHost` until a host opts in.
pub transfer_clears_and_resolve: bool,
```

- `Features::default()` and `Features::minimal()`: `false`.
- `MockHost::new()`: `false` (RFC 0009 section 2.5: `MockHost` opts in to no growth capability and inherits all three default `Unsupported` bodies).
- Stable capability string: `"transfer clears and resolve"`.
- Grouping rationale: matches RFC 0009's existing cohesive groups (`indirect_draws`, `memory_commands`, `placed_resources`). All three operations share transfer-stage barriers (`CopySource`/`CopyDest`), run outside render passes, and are unconditionally available on Vulkan 1.3.

### 2.2 POD Argument Types (`crates/gantry-host-api/src/command.rs`)

Follow the exact style of `TextureCopy`, `BufferCopy`, and `ColorAttachment` in `command.rs`. Every public type, field, variant, and constructor must carry doc comments to satisfy `#![deny(missing_docs)]`.

```rust
/// A multisample-to-single-sample colour texture resolve.
///
/// Mirrors [`TextureCopy`], with single-mip source and destination windows of
/// identical layer count and matching colour format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureResolve {
    /// The multisampled source texture, subresource window, and origin offset.
    pub src: TextureSubresource,
    /// The single-sampled destination texture, subresource window, and origin offset.
    pub dst: TextureSubresource,
    /// The texel extent to resolve from `src.offset` into `dst.offset`.
    pub extent: Extent3,
}

impl TextureResolve {
    /// Resolve `extent` texels from `src` into `dst`.
    pub const fn new(src: TextureSubresource, dst: TextureSubresource, extent: Extent3) -> Self {
        Self { src, dst, extent }
    }
}

/// A repeating 32-bit dword fill over a byte range of a buffer.
///
/// `offset` and `size` are explicit byte counts (no sentinel "whole size"):
/// both must be multiples of 4, `size` must be non-zero, and `offset + size`
/// must fit within the destination buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferFill {
    /// The destination buffer.
    pub buffer: BufferId,
    /// First byte to write; must be a multiple of 4.
    pub offset: u64,
    /// Number of bytes to write; must be non-zero and a multiple of 4.
    pub size: u64,
    /// The 32-bit value repeated across the range.
    pub data: u32,
}

impl BufferFill {
    /// Fill `size` bytes of `buffer` starting at `offset` with repeated `data`.
    pub const fn new(buffer: BufferId, offset: u64, size: u64, data: u32) -> Self {
        Self {
            buffer,
            offset,
            size,
            data,
        }
    }

    /// Fill the entire `size` bytes of `buffer` from offset 0 with repeated `data`.
    pub const fn whole(buffer: BufferId, size: u64, data: u32) -> Self {
        Self::new(buffer, 0, size, data)
    }

    /// The exclusive end offset, saturating instead of wrapping.
    pub const fn end(&self) -> u64 {
        self.offset.saturating_add(self.size)
    }
}

/// Exact colour value for [`HostGpu::clear_color_texture`](crate::HostGpu::clear_color_texture).
///
/// Separating float, unsigned-integer, and signed-integer payloads allows
/// integer textures (including `R32Uint` and `R32Sint`) to clear bit-accurately
/// without `f32` precision loss above `2^24`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClearColor {
    /// Clear value for float, unorm, snorm, or sRGB colour formats.
    Float([f32; 4]),
    /// Clear value for unsigned integer (`Uint`) colour formats.
    Uint([u32; 4]),
    /// Clear value for signed integer (`Sint`) colour formats.
    Int([i32; 4]),
}
```

Re-export `BufferFill`, `ClearColor`, and `TextureResolve` from `crates/gantry-host-api/src/lib.rs` (alongside `RenderPassDescEx`).

Notes on type choices:
- `TextureResolve` reuses `TextureSubresource` and `Extent3`, matching `TextureCopy` verbatim.
- `BufferFill` avoids magic sentinel values like `VK_WHOLE_SIZE` (matching `SubresourceRange::whole`, which explicitly rejects sentinel maximums in the neutral API).
- `ClearColor` is a closed 3-variant enum matching `VkClearColorValue` (`float32`/`uint32`/`int32`) and D3D12's float/uint/int formats (same closed-enum convention as `execution::MemoryValue`). It derives `PartialEq` but not `Eq`/`Hash` because of `[f32; 4]` (matching `ColorAttachment`).

### 2.3 Default Methods on `HostGpu` (`crates/gantry-host-api/src/host.rs`)

Append three default methods to `HostGpu` (after `create_placed_texture`), keeping the 63 required methods frozen and growing `DEFAULTED` in `crates/gantry-host-api/tests/growth.rs` from 40 to 43:

```rust
// ── transfer clears and resolve ──────────────────────────────────────────

/// Resolve a multisampled colour texture into a single-sampled colour texture
/// outside a render pass.
///
/// Source must be in [`ResourceState::CopySource`](crate::resource::ResourceState::CopySource)
/// and destination in [`ResourceState::CopyDest`](crate::resource::ResourceState::CopyDest).
/// Both windows must address a single mip level with matching layer counts,
/// matching colour format, and `src.sample_count > 1` / `dst.sample_count == 1`.
///
/// Requires [`Features::transfer_clears_and_resolve`]; default answers
/// `Unsupported("transfer clears and resolve")`.
fn resolve_texture(&self, list: CommandListId, resolve: &TextureResolve) -> GpuResult<()> {
    let _ = (list, resolve);
    Err(crate::GpuError::Unsupported("transfer clears and resolve"))
}

/// Fill a 4-byte-aligned range of a buffer with a repeating 32-bit `data` word
/// outside a render pass.
///
/// The buffer must carry [`BufferUsage::copy_dest`](crate::resource::BufferUsage::copy_dest)
/// and be in [`ResourceState::CopyDest`](crate::resource::ResourceState::CopyDest).
/// `fill.offset` and `fill.size` must be multiples of 4, `fill.size` must be
/// non-zero, and `fill.offset + fill.size` must not exceed the buffer's size.
///
/// Requires [`Features::transfer_clears_and_resolve`]; default answers
/// `Unsupported("transfer clears and resolve")`.
fn fill_buffer(&self, list: CommandListId, fill: &BufferFill) -> GpuResult<()> {
    let _ = (list, fill);
    Err(crate::GpuError::Unsupported("transfer clears and resolve"))
}

/// Clear a colour texture subresource window to an exact [`ClearColor`] outside
/// a render pass.
///
/// The texture must carry [`TextureUsage::copy_dest`](crate::resource::TextureUsage::copy_dest),
/// be in [`ResourceState::CopyDest`](crate::resource::ResourceState::CopyDest),
/// and have an uncompressed colour format. [`ClearColor`] variant must match
/// the format class (`Float` for non-integer, `Uint` for unsigned integer,
/// `Int` for signed integer).
///
/// Requires [`Features::transfer_clears_and_resolve`]; default answers
/// `Unsupported("transfer clears and resolve")`.
fn clear_color_texture(
    &self,
    list: CommandListId,
    texture: TextureId,
    subresource: SubresourceRange,
    color: ClearColor,
) -> GpuResult<()> {
    let _ = (list, texture, subresource, color);
    Err(crate::GpuError::Unsupported("transfer clears and resolve"))
}
```

## 3. Validation Contract

Every validation failure leaves the command list recording and emits no Vulkan command. Checks run in the order shown below (matching `copy_buffer`, `copy_texture`, and `clear` in `VkHost`).

### 3.1 `resolve_texture`

| # | Condition | Error | Vulkan 1.3 Grounding |
|---|---|---|---|
| 1 | `list` invalid or not recording | `InvalidHandle` / `NOT_RECORDING` | Command buffer must be recording |
| 2 | `list.kind != CommandListKind::Graphics` | `WRONG_KIND` (`InvalidArgument("command list kind does not allow this")`) | `vkCmdResolveImage` requires a graphics queue |
| 3 | Render pass currently open | `TRANSFER_IN_PASS` (`InvalidArgument("transfer inside a render pass")`) | `VUID-vkCmdResolveImage-renderpass` |
| 4 | `src.texture` or `dst.texture` invalid/destroyed | `InvalidHandle` | Live `VkImage` handles |
| 5 | `src.subresource.aspect != Color` or `dst.subresource.aspect != Color` | `InvalidArgument("resolve requires color aspect")` | `VUID-VkImageResolve-aspectMask-00266` |
| 6 | `src` or `dst` format is depth/stencil or block-compressed | `InvalidArgument("resolve requires uncompressed color format")` | `vkCmdResolveImage` forbids depth/stencil and compressed formats |
| 7 | `src.subresource.mip_count != 1` or `dst.subresource.mip_count != 1` | `InvalidArgument("resolve requires single mip level")` | `VkImageSubresourceLayers` names one `mip_level` |
| 8 | `src.subresource.layer_count == 0` or `dst.subresource.layer_count == 0` | `InvalidArgument("empty subresource window")` | `VUID-VkImageSubresourceLayers-layerCount-01700` |
| 9 | `src.subresource.layer_count != dst.subresource.layer_count` | `InvalidArgument("resolve layer counts differ")` | `VUID-VkImageResolve-layerCount-00267` |
| 10 | `extent.width == 0 \|\| extent.height == 0 \|\| extent.depth == 0` | `InvalidArgument("zero resolve extent")` | Non-empty resolve region |
| 11 | `src` or `dst` mip/layer range exceeds `mip_levels`/`array_layers` (checked add) | `OutOfRange` | Subresource bounds |
| 12 | `src.offset + extent` exceeds `src.mip_extent(src.base_mip)` or `dst.offset + extent` exceeds `dst.mip_extent(dst.base_mip)` (checked add) | `OutOfRange` | `VUID-vkCmdResolveImage-srcOffset-00269` / `-00271` |
| 13 | `src.sample_count <= 1` | `InvalidArgument("resolve source must be multisampled")` | `VUID-vkCmdResolveImage-srcImage-00257` |
| 14 | `dst.sample_count != 1` | `InvalidArgument("resolve destination must be single-sampled")` | `VUID-vkCmdResolveImage-dstImage-00259` |
| 15 | `src.texture == dst.texture` (already implied by rules 13–14) | `InvalidArgument("resolve source and destination must differ")` | No self-resolve |
| 16 | `src.dimension != dst.dimension` | `InvalidArgument("resolve dimensions differ")` | Matching image dimensions (multisampled textures are 2D) |
| 17 | `src.format != dst.format` | `InvalidArgument("resolve formats must match")` | `VUID-vkCmdResolveImage-srcImage-01386` (exact `VkFormat` match; sRGB/linear mismatch rejected) |
| 18 | `src.format == Format::A8Unorm` and `a8_path(src) != a8_path(dst)` (`VkHost` check) | `Unsupported("a8 cross-path resolve")` | Both `VkImage`s must share the exact same `VkFormat` (`FALLBACK_USAGE` only accepts `sample_count == 1`, so multisampled `A8Unorm` is always `Native`) |
| 19 | `!src.usage.copy_source` | `InvalidArgument("source texture is not a copy source")` | `VUID-vkCmdResolveImage-srcImage-00258` |
| 20 | `!dst.usage.copy_dest` | `InvalidArgument("destination texture is not a copy destination")` | `VUID-vkCmdResolveImage-dstImage-00260` |

Note: `check_copy_window` in `crates/gantry-host/src/vkhost/textures.rs` already implements the exact aspect, non-empty window, non-zero extent, `inside(...)`, and `offset + extent <= mip_extent(level)` checks; a focused `check_texture_resolve` helper can share the same bounds helpers (`inside`, `layers`, `offset`, `extent`).

### 3.2 `fill_buffer`

| # | Condition | Error | Vulkan 1.3 Grounding |
|---|---|---|---|
| 1 | `list` invalid or not recording | `InvalidHandle` / `NOT_RECORDING` | Command buffer must be recording |
| 2 | Render pass currently open | `TRANSFER_IN_PASS` | `VUID-vkCmdFillBuffer-renderpass` |
| 3 | `fill.buffer` invalid/destroyed | `InvalidHandle` | Live `VkBuffer` handle |
| 4 | `!dst.usage.copy_dest` | `InvalidArgument("destination buffer is not a copy destination")` | `VUID-vkCmdFillBuffer-dstBuffer-00029` |
| 5 | `fill.offset % 4 != 0` | `InvalidArgument("fill offset must be 4-byte aligned")` | `VUID-vkCmdFillBuffer-dstOffset-00025` |
| 6 | `fill.size == 0 \|\| fill.size % 4 != 0` | `InvalidArgument("fill size must be non-zero and 4-byte aligned")` | `VUID-vkCmdFillBuffer-size-00026` / `-00028` |
| 7 | `fill.offset >= dst.size` or `fill.offset.checked_add(fill.size).is_none_or(\|end\| end > dst.size)` | `OutOfRange` | `VUID-vkCmdFillBuffer-dstOffset-00024` / `-00027` |

`CommandListKind`: allowed on `Graphics`, `Compute`, and `Copy` (Vulkan 1.1+ permits `vkCmdFillBuffer` on `TRANSFER`, `GRAPHICS`, and `COMPUTE` queues).

### 3.3 `clear_color_texture`

| # | Condition | Error | Vulkan 1.3 Grounding |
|---|---|---|---|
| 1 | `list` invalid or not recording | `InvalidHandle` / `NOT_RECORDING` | Command buffer must be recording |
| 2 | `list.kind == CommandListKind::Copy` | `WRONG_KIND` | `vkCmdClearColorImage` requires `GRAPHICS` or `COMPUTE` queue (matches `VkHost::clear`) |
| 3 | Render pass currently open | `TRANSFER_IN_PASS` | `VUID-vkCmdClearColorImage-renderpass` |
| 4 | `texture` invalid/destroyed | `InvalidHandle` | Live `VkImage` handle |
| 5 | `!tex.usage.copy_dest` | `InvalidArgument("destination texture is not a copy destination")` | `VUID-vkCmdClearColorImage-image-00002` |
| 6 | `tex.format.is_depth() \|\| tex.format.is_block_compressed()` | `InvalidArgument("clear color texture requires uncompressed color format")` | `VUID-vkCmdClearColorImage-image-00007` |
| 7 | `subresource.aspect != TextureAspect::Color` | `InvalidArgument("clear color texture requires color aspect")` | `VUID-vkCmdClearColorImage-pRanges-01692` |
| 8 | `subresource.mip_count == 0 \|\| subresource.layer_count == 0` | `InvalidArgument("empty subresource window")` | `VUID-VkImageSubresourceRange-levelCount-01720` / `layerCount-01721` |
| 9 | `base_mip + mip_count > tex.mip_levels` or `base_layer + layer_count > tex.array_layers` (checked add) | `OutOfRange` | Subresource bounds |
| 10 | `ClearColor` variant mismatches format class: `Float` on integer format, `Uint` on non-unsigned-integer format, or `Int` on non-signed-integer format | `InvalidArgument("clear color type does not match texture format")` | `VkClearColorValue` union active member must match format numeric class |

Notes:
- Vulkan does **not** forbid `vkCmdClearColorImage` on multisampled color images (`sample_count > 1`); all samples are cleared, so no `sample_count == 1` restriction is imposed.
- For `Uint` and `Int` clears, the exact `[u32; 4]` / `[i32; 4]` values are forwarded to `vk::ClearColorValue { uint32 }` / `{ int32 }` without float conversion or rounding, so `R32Uint` / `R32Sint` preserve all 32 bits (including values above `2^24`).

## 4. `VkHost` Lowering (`crates/gantry-host`)

### 4.1 Feature Opt-In

In `host_features(...)` (`crates/gantry-host/src/vkhost/mod.rs:3062`), set:

```rust
transfer_clears_and_resolve: true,
```

All three operations are core Vulkan 1.0 and execute on `VkHost`'s single graphics+compute+transfer queue (`self.context.family`). No `Context` extension or feature flag changes are needed.

### 4.2 Existing Internal Helpers & Barrier Semantics

- `crates/gantry-host/src/command.rs` already has `CommandList::resolve_image` (line 608) and `CommandList::clear_color_image` (line 645) for the lower-level frame-ring wrapper. Note that `check_clear_range` in `command.rs:428` is restricted to one-level images (`base_mip_level == 0`, `level_count == 1`), so `VkHost` should **not** reuse `check_clear_range`; instead, add pure device-free helpers in `vkhost/textures.rs` (`check_texture_resolve`, `check_clear_color_texture`) and `vkhost/commands.rs` (`check_fill_buffer`), following the exact pattern of `check_texture_copy` and `check_copy`.
- `crates/gantry-host/src/barriers.rs` already maps:
  - `ResourceState::CopySource` / `ResolveSource` → `VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL`, stage `S::TRANSFER`, access `A::TRANSFER_READ`.
  - `ResourceState::CopyDest` / `ResolveDest` → `VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL`, stage `S::TRANSFER`, access `A::TRANSFER_WRITE`.
  - Under Vulkan 1.3 synchronization2, `VK_PIPELINE_STAGE_2_TRANSFER_BIT` covers `COPY`, `RESOLVE`, `BLIT`, and `CLEAR`, so no changes to `barriers.rs` are required.

### 4.3 Command Recording

1. **`resolve_texture`:**
   - Acquire `self.list_entry(list)?`, `lock_list_live(&entry_arc)?`, `self.recording_live(&entry.list)?`.
   - Enforce `entry.list.kind == CommandListKind::Graphics` (`WRONG_KIND`) and `!entry.list.in_pass()` (`TRANSFER_IN_PASS`).
   - Lock `self.textures_read()`. Run `check_texture_resolve(resolve, &self.features.a8, |id| textures.desc(id))?` returning a `vk::ImageResolve`.
   - Look up `src = textures.get(resolve.src.texture)?.payload.image` and `dst = textures.get(resolve.dst.texture)?.payload.image`.
   - Record:
     ```rust
     unsafe {
         self.context.device.cmd_resolve_image(
             vk_list.cmd,
             src,
             vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
             dst,
             vk::ImageLayout::TRANSFER_DST_OPTIMAL,
             &[region],
         );
     }
     ```
   - Track liveness: `entry.list.uses(&[resolve.src.texture.into(), resolve.dst.texture.into()])`.

2. **`fill_buffer`:**
   - Acquire `self.list_entry(list)?`, `lock_list_live(&entry_arc)?`, `self.recording_live(&entry.list)?`.
   - Enforce `!entry.list.in_pass()` (`TRANSFER_IN_PASS`). (All three `CommandListKind`s allowed.)
   - Lock `self.buffers_read()`. Run `check_fill_buffer(fill, |id| buffers.desc(id))?`.
   - Look up `buffer = buffers.payload(fill.buffer)?.buffer`.
   - Record:
     ```rust
     unsafe {
         self.context.device.cmd_fill_buffer(
             vk_list.cmd,
             buffer,
             fill.offset,
             fill.size,
             fill.data,
         );
     }
     ```
   - Track liveness: `entry.list.uses(&[fill.buffer.into()])`.

3. **`clear_color_texture`:**
   - Acquire `self.list_entry(list)?`, `lock_list_live(&entry_arc)?`, `self.recording_live(&entry.list)?`.
   - Enforce `entry.list.kind != CommandListKind::Copy` (`WRONG_KIND`) and `!entry.list.in_pass()` (`TRANSFER_IN_PASS`).
   - Lock `self.textures_read()`. Run `check_clear_color_texture(texture, subresource, color, &self.features.a8, |id| textures.desc(id))?` returning `(vk::ImageSubresourceRange, vk::ClearColorValue)`.
   - For `ClearColor::Float(rgba)` on a fallback `A8Unorm` texture (RFC 0011 section 7.2), remap `rgba` through `a8::fallback_clear(path, rgba)` so `rgba[3]` clears the `R8_UNORM` red channel.
   - For `ClearColor::Uint(v)`, construct `vk::ClearColorValue { uint32: v }`.
   - For `ClearColor::Int(v)`, construct `vk::ClearColorValue { int32: v }`.
   - Look up `image = textures.get(texture)?.payload.image`.
   - Record:
     ```rust
     unsafe {
         self.context.device.cmd_clear_color_image(
             vk_list.cmd,
             image,
             vk::ImageLayout::TRANSFER_DST_OPTIMAL,
             &vk_color,
             &[range],
         );
     }
     ```
   - Track liveness: `entry.list.uses(&[texture.into()])`.

## 5. File-Touch Matrix

| File | Change |
|---|---|
| `crates/gantry-host-api/src/device.rs` | Add `Features::transfer_clears_and_resolve: bool` (default `false` in `default()` and `minimal()`); extend `no_growth_capability_is_reported_by_default`. |
| `crates/gantry-host-api/src/command.rs` | Add `TextureResolve`, `BufferFill`, `ClearColor` (with `const fn` constructors and unit tests). |
| `crates/gantry-host-api/src/host.rs` | Add default methods `resolve_texture`, `fill_buffer`, `clear_color_texture` returning `Unsupported("transfer clears and resolve")`. |
| `crates/gantry-host-api/src/lib.rs` | Re-export `BufferFill`, `ClearColor`, `TextureResolve`; add row to the `# Growth` doc table. |
| `crates/gantry-host-api/src/mock.rs` | Explicitly set `transfer_clears_and_resolve: false` in `MockHost::new()` (no method overrides). |
| `crates/gantry-host-api/tests/growth.rs` | Assert `!features.transfer_clears_and_resolve`, call all 3 new methods in `every_default_answers_its_capability`, append them to `DEFAULTED` (40 → 43). `FROZEN_REQUIRED` (63) unchanged. |
| `crates/gantry-host-api/src/conformance.rs` | Add `Contract` case `transfer_clears_and_resolve_follow_their_flag` to `CASES`, `EVERY_CASE` (48 → 49), and `PORTABLE` (36 → 37). |
| `crates/gantry-host/src/vkhost/textures.rs` | Add pure helpers `check_texture_resolve` and `check_clear_color_texture` (plus device-free unit tests in `tests_textures.rs`). |
| `crates/gantry-host/src/vkhost/commands.rs` | Add pure helper `check_fill_buffer`. |
| `crates/gantry-host/src/vkhost/mod.rs` | Set `transfer_clears_and_resolve: true` in `host_features(...)`; implement `resolve_texture`, `fill_buffer`, `clear_color_texture` on `impl HostGpu for VkHost`. |
| `crates/gantry-host/src/vkhost/tests.rs` | Add device-free unit tests for `check_fill_buffer`. |
| `crates/gantry-host/src/vkhost/tests_textures.rs` | Add device-free unit tests for `check_texture_resolve` and `check_clear_color_texture` (including `A8Unorm` fallback remap and exact `u32`/`i32` values above `2^24`). |
| `crates/gantry-host/tests/conformance.rs` | Add live `VkHost` GPU test (with `VK_LAYER_KHRONOS_validation`, zero errors, `linux-lavapipe` compatible) verifying readback for all three operations and key validation refusals. |
| `docs/rfc/0009-hostgpu-api-growth.md` | Append row for `"transfer clears and resolve"` to the section 3 table. |

No changes to `crates/gantry-host-api/tests/forwarding_host.rs` (must keep compiling unchanged, proving RFC 0009 compatibility).

## 6. Test Matrix

### 6.1 `gantry-host-api` (device-free)

- **Unit tests (`command.rs`):** `TextureResolve::new`, `BufferFill::new`/`whole`/`end` (including saturation), `ClearColor` variant equality.
- **Growth (`tests/growth.rs`):**
  - `the_required_methods_are_frozen`: 63 required unchanged, 43 defaulted.
  - `a_boxed_host_answers_every_growth_method_with_its_named_unsupported` and `the_mock_inherits_every_default_without_implementing_one`: all 3 methods answer `Unsupported("transfer clears and resolve")` on `Graphics`, `Compute`, and `Copy` lists and leave lists recording.
- **Conformance (`src/conformance.rs`, `transfer_clears_and_resolve_follow_their_flag`):**
  - Flag `false`: all 3 methods answer `Err(GpuError::Unsupported("transfer clears and resolve"))` without poisoning recording lists.
  - Flag `true`: exercises valid `fill_buffer`, `clear_color_texture` (float + integer formats where supported), and `resolve_texture`, plus key refusals (misaligned/zero `fill_buffer`, wrong `ClearColor` variant, depth aspect on `clear_color_texture` / `resolve_texture`, single-sampled `src` / multisampled `dst` on `resolve_texture`, format mismatch, `Copy` list for `clear_color_texture` and `resolve_texture`, open render pass).

### 6.2 `gantry-host` unit tests (device-free)

- `check_fill_buffer`: valid whole/subrange, unaligned offset, zero size, unaligned size, `offset >= size`, overflow/OOB, missing `copy_dest`.
- `check_texture_resolve`: valid 4× MSAA → 1× resolve (single & multi-layer), non-color aspect, depth/compressed format, `mip_count != 1`, `layer_count == 0`, layer mismatch, zero extent, OOB offset/extent, `src.sample_count == 1`, `dst.sample_count > 1`, dimension mismatch, format mismatch (including `R8G8B8A8Unorm` vs `R8G8B8A8UnormSrgb`), missing `copy_source`/`copy_dest`, `A8Unorm` cross-path refusal.
- `check_clear_color_texture`: valid `Float` (RGBA8Unorm, R32Float), `Uint` (R32Uint with `0x1234_5679` > `2^24`), `Int` (R32Sint with `-0x1234_5679`), multi-mip/multi-layer subresource, `A8Unorm` fallback clear remap (`rgba[3]` → red channel), missing `copy_dest`, depth/compressed format, non-color aspect, empty/OOB range, mismatched `ClearColor` variant for all 3 classes, multisampled color texture accepted.

### 6.3 Live `VkHost` GPU test (`crates/gantry-host/tests/conformance.rs`)

Add `transfer_clears_and_resolve_on_vkhost` (runs under `VK_LAYER_KHRONOS_validation` with 0 errors and on `linux-lavapipe`):
1. **`fill_buffer`:** Fill subrange `[16, 48)` of a 64-byte `copy_dest | copy_source` buffer with `0xDEAD_BEEF`, verify sentinel bytes outside `[16, 48)` remain untouched and bytes inside equal `0xDEAD_BEEF`. Also exercise `fill_buffer` on a `CommandListKind::Copy` list.
2. **`clear_color_texture` (float):** Clear mip 1 / layer 1 of a 2-mip, 2-layer `R8G8B8A8Unorm` texture to `[1.0, 0.5, 0.25, 1.0]`, verify cleared subresource matches within 1 LSB while mip 0 / layer 0 stays untouched.
3. **`clear_color_texture` (exact `Uint` & `Int`):** Clear `R32Uint` to `ClearColor::Uint([0x0100_0001, 0, 0, 0])` (`16_777_217`, unrepresentable in `f32`) and `R32Sint` to `ClearColor::Int([-0x0100_0001, 0, 0, 0])`, read back via `copy_texture_to_buffer`, and assert exact bit equality.
4. **`clear_color_texture` + `resolve_texture`:** Create a 4× multisampled `R8G8B8A8Unorm` texture (`render_target | copy_source | copy_dest`) and a single-sampled `R8G8B8A8Unorm` texture (`copy_dest | copy_source`), clear the MSAA texture to `[0.0, 1.0, 0.0, 1.0]` with `clear_color_texture` (or render pass clear), transition `CopySource`/`CopyDest`, record `resolve_texture`, copy to readback buffer, and verify resolved texels are `[0, 255, 0, 255]`.
5. **Validation refusals & liveness:** Verify `TRANSFER_IN_PASS`, `WRONG_KIND` (`Copy` list for `clear_color_texture`/`resolve_texture`, `Compute` list for `resolve_texture`), destroyed-resource `InvalidHandle` at submit time, and zero Vulkan validation messages.

## 7. Formatting & Verification Gates

For the implementation PR:
- **NEVER run `cargo fmt --all` or `cargo fmt -p gfx10-spv`** (they rewrite imported files).
- Run only:
  - `cargo fmt -p gantry-host-api -- --check`
  - `cargo fmt -p gantry-host -- --check`
  - `cargo test -p gantry-host-api`
  - `cargo test -p gantry-host` (including live `VkHost` tests with `--validation` / `VK_LAYER_KHRONOS_validation`, zero errors)
  - Headless Linux / `lavapipe` check (all three operations use core Vulkan 1.0 commands supported natively by `lavapipe`).
