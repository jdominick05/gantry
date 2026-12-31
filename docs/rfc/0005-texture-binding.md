# RFC 0005 - Image and sampler binding for translated shaders

Status: S5e1 (T# and `image_load`), S5e2 (S# and `image_sample`), `VkHost`
binding 2 (`STORAGE_IMAGE`, `VK_IMAGE_LAYOUT_GENERAL`, #210), `gfx10-spv`
`image_store` (`exec && (slot != 0)` guard) + `unorm`/`a16` on
`image_load`/`image_store` (#212), 3D `image_sample` (#244), 1D / 1DArray /
2DArray / 3D `image_load`/`image_sample*`/`image_store` with `Sampled1D` /
`Image1D` plus `VkHost` `D1`/`D1Array`/`D2Array`/`Cube`/`CubeArray` views
(#254), and #262 (`Cube`/`CubeArray` sampling, multi-mip sampled views,
depth-only `D32Float`/`D16Unorm` sampled slots for `image_sample_c*` /
`image_gather4*`, `image_load_mip`, `image_get_resinfo`, `image_get_lod`, and
`R32Uint` storage `image_atomic_*`) implemented; `VkHost` binds and fills the
set for draws and dispatches (#168, section 4.7). Amends the descriptor decision in
[RFC 0004](0004-shader-memory-addressing.md) section 3 and the matching
invariant in [CONTRIBUTING.md](../../CONTRIBUTING.md).

## 1. The problem

RFC 0004 settles buffers: a V# is memory, its base is a console GPU
address, and the emitted shader turns that address into a
`PhysicalStorageBuffer` pointer with `OpConvertUToPtr`. Addresses arrive in
push constants; there is no set and no binding.

Images and samplers do not fit that shape. A T# is 32 bytes and an S# is
16 bytes, but a Vulkan image is a `VkImageView` and a sampler is a
`VkSampler`. SPIR-V has no instruction that turns descriptor bytes into an
image or a sampler: `OpTypeImage`, `OpTypeSampler` and `OpSampledImage` are
opaque types that can only be loaded from a descriptor variable, and
`OpConvertUToPtr` cannot produce one. Images and samplers therefore need
one descriptor binding mechanism while buffers keep addresses.

That mechanism must not become a per-shader set layout. A console shader is
bindless: it loads a T# or S# from a table in memory, and the entry can
change per dispatch, per draw or per invocation. The host cannot enumerate
the T#s a shader will use, so "reflect the shader and bind one image per
binding" is not available. The binding must be identical for every
translated shader and must let the shader select the descriptor at run
time.

## 2. Invariants that must survive

- **Buffers stay addresses.** A V# is copied byte for byte; the shader
  dereferences its base with `OpConvertUToPtr`; `Buffer.address` is always
  valid. No buffer access gains a set, a binding or a slot.
- **One runtime-owned layout, not a per-shader layout.** Every translated
  module that uses images declares the same fixed set and bindings. A
  module with no image instruction declares no set.
- **One module per program.** No per-draw recompile, no per-descriptor
  specialization, no shader-ABI rewrite.
- **Descriptor tables stay memory.** The shader still loads T#/S# values
  from GPU memory; a table copy is still a byte copy, and the copied entry
  still names the same image or sampler.
- **Validation-clean on Windows (AMD LLPC) and Linux (RADV and lavapipe).**
  The module must pass the validation layer at pipeline creation and
  `spirv-val --target-env vulkan1.3`.
- **Never a partly translated module.** An unsupported image, sampler or
  descriptor shape is `ShaderError::Unsupported { what }` by name, so the
  caller can fall back.

## 3. Options

| Option | Shape | Why not |
|---|---|---|
| One reserved set/binding selected per draw | The host points the set, or the descriptor-buffer offset, at the one image and one sampler the shader will use; the shader uses fixed bindings | The host must know which T# the shader will use, and a bindless shader decides that at run time. It is a per-shader layout in disguise and rules out descriptor tables. |
| Descriptor buffer with a bindless index in push constants | One image/sampler array in a descriptor buffer; the push block carries the array index | A per-dispatch index names one image. A bindless shader chooses its T# from memory and can use different T#s in one dispatch, so the host cannot supply the index. A table-base variant only moves the problem. |
| Runtime-owned descriptor heap with `OpImageRead` | Storage-image descriptors plus `OpImageRead` | `OpImageRead` requires an image whose `Sampled` operand is 0 or 2; a sampled T# is `Sampled=1` and must use `OpImageFetch`. A storage view also needs `StorageImageReadWithoutFormat`, a `GENERAL` layout and a different format path, and it still needs a sampler for `image_sample`. This is not the sampled-image shape. |
| Image-as-buffer | Copy the image to a buffer; use `buffer_load` and filter in the shader | No sampler state, no format conversion, no address modes or LOD; the shader would reimplement the texture unit. Tiled console data is not linear. |
| Combined image sampler array | One `COMBINED_IMAGE_SAMPLER` descriptor per T#/S# pair | T# and S# are independent on the console: one image can be sampled with several samplers and `image_load` has no sampler. Pairing at table-write time would duplicate descriptors and break copies that change only one half. |
| Per-shader specialization | Re-emit the module with one binding per T# | A recompile per resource or draw, a cache keyed by descriptors, and still no bindless. |
| Descriptor address as the index | Use the T#'s device address to select a descriptor | SPIR-V has no "load an image descriptor from an address" instruction. Descriptor buffers still select a descriptor by set/binding and an array index; the address cannot be the index. |
| **Chosen: fixed texture set + descriptor-buffer arrays + slot in the T#/S#** | One reserved set with two runtime arrays, written through `VK_EXT_descriptor_buffer`; the runtime writes the array slot into the descriptor's address (T#) or clamp (S#) word | Keeps bindless selection, one layout, no per-draw host knowledge, and buffers unchanged. |

The chosen shape uses a runtime-owned descriptor heap (the third option's
storage) but the index reaches the shader through the descriptor value
itself, not a push constant, so it survives bindless loads and table copies.
It does not use `OpImageRead`.

## 4. Decision

- **4.1 The fixed texture ABI** (extended in `#254`/`#262` across `1D`, `1DArray`, `2D`, `2DArray`, `3D`, `Cube`, `CubeArray` and `R32ui` storage images via aliased bindings 0 and 2):

One reserved descriptor set:

| Set | Binding | Descriptor type | SPIR-V type |
|---:|---:|---|---|
| 0 | 0 | `VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE` | `OpTypeRuntimeArray` of `OpTypeImage %float 2D 0 0 0 1 Unknown` |
| 0 | 1 | `VK_DESCRIPTOR_TYPE_SAMPLER` | `OpTypeRuntimeArray` of `OpTypeSampler` |
| 0 | 2 | `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE` | `OpTypeRuntimeArray` of `OpTypeImage %float 2D/3D 0 0 0 2 Unknown` |

All three are `UniformConstant` variables decorated `DescriptorSet 0` and
`Binding 0`/`1`/`2`. All three bindings are `PARTIALLY_BOUND` and are written
through one `VK_EXT_descriptor_buffer` heap. The set is runtime-owned: every
translated module that uses images declares these numbers and types. A
module with no image instruction declares no descriptor variable and no
set, and its pipeline layout is unchanged.

Set 0 is not a per-shader layout. The host builds the layout once, and the
module's reflection record names the same constants. There is no reflection
of individual T#/S# values, because a bindless shader has no static list.

The heap uses `VK_EXT_descriptor_buffer` because that is the host's
existing console-descriptor path (V3a). A normal descriptor set with the
same fixed layout would work, but it adds pool allocation and a second
binding path; the extension is present on the Windows AMD target, RADV and
lavapipe, and `compute --descriptor-buffer` already proves the path.

### 4.2 How the slot reaches the shader

The runtime translates image and sampler entries in the table it mirrors for
the GPU, not the title's own copy of the table, instead of mirroring them
byte for byte:

- **Translated T# (32 bytes).** Word 0 becomes the image-array slot; word 1
  bits 7:0 (the base address high byte) become zero. Every other word is
  the console T#: `MIN_LOD`, `FORMAT`, the width/height fields, `DST_SEL`,
  the level/layer fields, `SW_MODE` and `TYPE` stay as the title wrote
  them.
- **Translated S# (16 bytes).** Word 0 becomes the sampler-array slot; words
  1-3 stay as the title wrote them. The runtime decodes word 0 (clamp
  modes, filter mode, compare function, unnormalized flag) into the
  `VkSampler` before it overwrites it.

The shader reads the slot from the first dword of the T#/S# it already
loads. No new push constant, no per-draw binding and no reflection of the
descriptor is involved. A GPU or CPU copy of the translated descriptor
copies the slot, so tables can still be copied and indirected. The runtime
keeps the original 32/16 bytes in its slot table for view and sampler
creation and for the copy check. The same translation applies to a T#/S# the
title passes in the dispatch's user data (SGPRs): the runtime writes that
block, so it translates those entries before the dispatch.

The base address is the only T# field that is replaced because it is the
only field a Vulkan shader cannot use: the `VkImageView` owns the memory
and the view's extent and format are authoritative. The console address is
not a Vulkan address. Every field the hardware decodes for extent, type,
format and tiling survives, so the shader can still bounds-check
`image_load` and the runtime can validate the descriptor. For an S# no
field is meaningful to the shader; sampler state is host state, so the
first word is free once the `VkSampler` exists.

A descriptor that did not pass through the runtime's writer (for example a
T# built by a shader store) has an address, not a slot, and is unsupported;
section 6 lists the refusal. A null T# is unsupported as well, but slot 0
is kept as a safe black 1x1 image and point/clamp sampler so an
untranslated zero descriptor cannot fault.

### 4.3 SPIR-V shape

```text
OpCapability Shader
OpCapability ShaderNonUniform
OpCapability SampledImageArrayNonUniformIndexing
OpCapability RuntimeDescriptorArray
OpCapability Int64
OpCapability PhysicalStorageBufferAddresses
OpExtension "SPV_KHR_physical_storage_buffer"
OpMemoryModel PhysicalStorageBuffer64 GLSL450
OpEntryPoint GLCompute %main "main" %push %local %images %samplers

OpDecorate %images DescriptorSet 0
OpDecorate %images Binding 0
OpDecorate %samplers DescriptorSet 0
OpDecorate %samplers Binding 1

%image_ty = OpTypeImage %float 2D 0 0 0 1 Unknown
%image_elem_ptr = OpTypePointer UniformConstant %image_ty
%image_array = OpTypeRuntimeArray %image_ty
%image_ptr = OpTypePointer UniformConstant %image_array
%images = OpVariable %image_ptr UniformConstant
%sampled_ty = OpTypeSampledImage %image_ty

%sampler_ty = OpTypeSampler
%sampler_elem_ptr = OpTypePointer UniformConstant %sampler_ty
%sampler_array = OpTypeRuntimeArray %sampler_ty
%sampler_ptr = OpTypePointer UniformConstant %sampler_array
%samplers = OpVariable %sampler_ptr UniformConstant
```

The `NonUniform` decoration goes on the descriptor object consumed by the
instruction, not only on the index: `%image` for `OpImageFetch` and
`%sampled` for `OpImageSample*`. SPIR-V defines the decoration for the final
argument of the load/sample, and a driver may otherwise treat the descriptor
selection as dynamically uniform. Decorating `%slot`/`%sslot` as well is
redundant for the specification but is kept because older drivers relied on
it. All four decorations sit in the annotation section.

`image_load` (no sampler):

```text
; OpDecorate %image NonUniform  (required; %slot is also decorated)
%slot = <T# word 0>                       ; u32
%element = OpAccessChain %image_elem_ptr %images %slot
%image = OpLoad %image_ty %element
%coord = OpCompositeConstruct %v2uint %x %y
%cx = OpUMin %uint %x %width_minus_1
%cy = OpUMin %uint %y %height_minus_1
%clamped = OpCompositeConstruct %v2uint %cx %cy
%texel = OpImageFetch %v4float %image %clamped
%in = <x < width && y < height>
%zero = OpConstantComposite %v4float 0 0 0 0
%result = OpSelect %v4float %in %texel %zero
```

`image_sample` (with sampler):

```text
; OpDecorate %sampled NonUniform  (required; %sslot is also decorated)
%sslot = <S# word 0>                      ; u32
%selement = OpAccessChain %sampler_elem_ptr %samplers %sslot
%sampler = OpLoad %sampler_ty %selement
%sampled = OpSampledImage %sampled_ty %image %sampler
%uv = OpCompositeConstruct %v2float %u %v
%color = OpImageSampleExplicitLod %v4float %sampled %uv Lod %f0
```

`image_load` is `OpImageFetch`, not `OpImageRead`: `OpImageRead` requires
`Sampled` 0 or 2, while a sampled T# is `Sampled=1`. The clamp and select
give the ISA's out-of-bounds result (zero) without `robustImageAccess`:
`OpUMin` keeps the fetch in bounds and the select discards it.
`image_sample` uses an explicit LOD 0 because S5e2 supports one mip; that is
the same texel the hardware reads with one level, and it avoids implicit
derivatives in a compute shader.

The image and sampler variables are listed in `OpEntryPoint` (SPIR-V 1.6
lists every interface global). The module keeps the physical-storage
capability and memory model because the same shader still writes its result
through a buffer address.

### 4.4 T# and S# decode

> [!NOTE]
> The tables below record the initial S5e1/S5e2 subset. Later slices widened T#/S# support: `#210`/`#216` added binding-2 storage T#s; `#254`/`#262` added `TYPE` 8–13 (`1D`, `2D`, `3D`, `Cube`, `1DArray`, `2DArray`/`CubeArray`), `FORMAT = 0x14` (`R32Uint` storage), multi-mip sampled views, depth-only shadow views (`D32Float`/`D16Unorm`), and `VkHost` sampler anisotropy (`max_anisotropy`), `compare`, and `BorderColor` (`AddressMode::Border`); `#274` added mirror-once (`AddressMode::MirrorOnce`) wherever the device has `samplerMirrorClampToEdge`.

The field positions are the GFX10 `SQ_IMG_RSRC_WORD*` and
`SQ_IMG_SAMP_WORD*` register fields. S5e reads only what the first two
slices need; the runtime validates the rest.

T# (8 dwords):

| Field | Use |
|---|---|
| word 0 | image-array slot (runtime writes it; shader reads it) |
| word 1 [7:0] `BASE_ADDRESS_HI` | zero in the translated T# |
| word 1 [19:8] `MIN_LOD` | validated 0; not read by S5e |
| word 1 [28:20] `FORMAT` | runtime maps it to `VkFormat`; float class only (`0x38` is `IMG_FORMAT_8_8_8_8_UNORM` on GFX10) |
| word 1 [31:30] + word 2 [13:0] `WIDTH_LO`/`WIDTH_HI` | `width - 1`; shader reads it for the clamp |
| word 2 [29:14] `HEIGHT` | `height - 1`; shader reads it for the clamp |
| word 2 [31] `RESOURCE_LEVEL` | must be 1 on GFX10 |
| word 3 [11:0] `DST_SEL_X/Y/Z/W` | must be identity (4, 5, 6, 7) |
| word 3 [15:12] `BASE_LEVEL`, [19:16] `LAST_LEVEL` | both 0 (one mip) |
| word 3 [24:20] `SW_MODE` | 0 (linear source); tiled modes refused |
| word 3 [31:28] `TYPE` | 9 (2D) |
| word 4 [12:0] `DEPTH`/last layer, [13] `PITCH_MSB`, [28:16] `BASE_ARRAY` | 0: one layer, no custom pitch |
| word 5 [7:4] `MAX_MIP` | 0 |
| words 6-7 | compression metadata and metadata address; must be zero (S5e does not decode compression) |

Width is `((word1 >> 30) & 3) | ((word2 & 0x3FFF) << 2)`, plus one; height is
`((word2 >> 14) & 0xFFFF)`, plus one. S5e supports extents up to 16384.

S# (4 dwords):

| Field | Use |
|---|---|
| word 0 [2:0]/[5:3]/[8:6] `CLAMP_X/Y/Z` | address modes |
| word 0 [11:9] `MAX_ANISO_RATIO` | must be 0 (no anisotropy) |
| word 0 [14:12] `DEPTH_COMPARE_FUNC` | must be 0 (no compare) |
| word 0 [15] `FORCE_UNNORMALIZED` | must be 0 (normalized only) |
| word 0 [30:29] `FILTER_MODE` | 0 blend, 1 min, 2 max (RFC 0012 SX2; 1 and 2 need `Features::sampler_reduction`); 3 refused |
| word 1 [11:0] `MIN_LOD`, [23:12] `MAX_LOD` | mapped to `minLod`/`maxLod`; 0 for one mip |
| word 2 [13:0] `LOD_BIAS` | mapped to `mipLodBias`; 0 in the first demo |
| word 2 [21:20] `XY_MAG_FILTER`, [23:22] `XY_MIN_FILTER` | point or bilinear |
| word 2 [27:26] `MIP_FILTER` | none/point/linear; one mip |
| word 3 [31:30] `BORDER_COLOR_TYPE` | transparent/opaque black/white |
| word 3 [11:0] `BORDER_COLOR_PTR` | ignored for the built-in colors; table colors refused |

A field that changes behavior and is not in the supported set must be
zero, or the runtime refuses the S# by name. This is how the slice avoids
silently dropping, for example, anisotropy or a min/max reduction filter.

> [RFC 0012](0012-typed-buffer-views-extended-samplers.md) section 18 lists the changes it makes here when its slices land: separate min/mag filters, `FILTER_MODE` 1/2 as `SamplerReduction`, and custom float border colours in the host's sampler. None of it changes this table until then.

> RFC 0012 SX1 (#281): `XY_MAG_FILTER` and `XY_MIN_FILTER` already map to the separate `magFilter` and `minFilter` of the `VkSampler` in `TranslatedSamplerDescriptor`; the host's `SamplerDescEx` (`min_filter`, `mag_filter`) says the same through the neutral API. `FILTER_MODE` stays 0 (SX2) and `BORDER_COLOR_TYPE` 3 stays refused.

> RFC 0012 SX2 (#282): `FILTER_MODE` [30:29] is read as 0 blend (`WEIGHTED_AVERAGE`), 1 min (`MIN`), 2 max (`MAX`) into `SamplerState::reduction_mode`; 3 is reserved and still `"sampler min/max filter"`. `TranslatedSamplerDescriptor::create_sampler` chains a `VkSamplerReductionModeCreateInfo` for 1 and 2 and refuses them by the same name on a device without `Features::sampler_reduction` (`samplerFilterMinmax` and `filterMinmaxImageComponentMapping`). `texsample` builds a `VkSampler` from each.

> RFC 0012 SX3 (#283): `BORDER_COLOR_TYPE` 3 (table colour) stays refused, as section 18 of that RFC says: the table's contents are not in the S#. A custom float colour reaches `VkHost` only through the neutral `SamplerBorder::CustomFloat` of a `SamplerDescEx`.

### 4.5 Host shape

- **Layout.** `DescriptorLayout::new_descriptor_buffer` with three bindings,
  counts `N_images`, `N_samplers` and `N_storage_images`, `PARTIALLY_BOUND` on
  all three (through a `VkDescriptorSetLayoutBindingFlagsCreateInfo` chain),
  and the descriptor-buffer flag. `N` is a runtime budget clamped by the
  sampled image, sampler and storage image per-stage limits and by
  `maxResourceDescriptorBufferRange` and `maxSamplerDescriptorBufferRange`;
  the runtime refuses a new slot when the budget is full.
  > (RFC 0013 VH2, #295) The three arrays have separate budgets, not one `N`:
  > `VkHost` asks for 16,384 sampled-image slots, 2,049 sampler slots (slot 0 plus
  > D3D12's 2,048-sampler heap) and 16,384 storage-image slots, and each array
  > takes what its own limits hold (`texture::layout_counts`; `fit_counts` gives
  > the arithmetic): per-stage sampled images, samplers or storage images, for
  > samplers also `maxSamplerAllocationCount` (every slot is one live
  > `VkSampler`), and the descriptor-buffer range measured from the binding's own
  > offset. `VkHost::texture_slot_counts` reads the answer; the refusal names
  > (`"image slots exhausted"`, `"sampler slots exhausted"`, `"storage slots
  > exhausted"`) are unchanged. The devices measured are in RFC 0013 section 15.5.
- **Heap.** One `DescriptorBuffer`/`Heap` with the combined
  `RESOURCE_DESCRIPTOR_BUFFER_EXT` and `SAMPLER_DESCRIPTOR_BUFFER_EXT` usage.
  `DescriptorSizes` gains `sampled_image` and `storage_image` (the existing
  `sampler` size is reused); a writer writes element `slot` at
  `binding_offset + slot * descriptor_size` after checking `slot < count`
  and the end against the layout size. The descriptor-buffer specification
  guarantees that packing: `location = bufferAddress + setOffset +
  descriptorOffset + arrayElement * descriptorSize`. Binding 0 writes
  `SAMPLED_IMAGE` in `SHADER_READ_ONLY_OPTIMAL`, binding 1 writes `SAMPLER`,
  and binding 2 writes `STORAGE_IMAGE` in `VK_IMAGE_LAYOUT_GENERAL`.
- **View.** A `VkImageView` for the translated T#: `TYPE_2D`, the T# format,
  one mip, one layer, `SAMPLED` usage, `SHADER_READ_ONLY_OPTIMAL`. The image
  is uploaded from linear data and transitioned with the existing
  `Barriers` path. The T# extent must equal the view extent.
- **Sampler.** A `VkSampler` built from the S# fields above. It is created
  before word 0 is overwritten and cached by the original S# bytes. The
  sampler and view must outlive every descriptor that names them; the
  existing timeline/`Retired` rule covers destruction.
- **Pipeline.** `ComputePipeline::new(.., Some(texture_layout), .., true)`:
  the descriptor-buffer pipeline flag and the fixed set layout. Push
  constants are unchanged. The command buffer calls `Heap::bind` once and
  `Heap::bind_set` with the frame's offset, as `compute
  --descriptor-buffer` does for its set.
- **Features.** The host checks and records, flag by flag, the Vulkan
  features `descriptorBuffer`, `descriptorIndexing`,
  `runtimeDescriptorArray`, `descriptorBindingPartiallyBound`,
  `shaderSampledImageArrayNonUniformIndexing`,
  `shaderStorageImageArrayNonUniformIndexing` and
  `shaderStorageImageWriteWithoutFormat` (the `Features` fields are
  snake_case). The current `Features` keeps only the aggregate
  `descriptor_indexing`; S5e adds the individual fields, as the existing
  feature rule requires. A device without all seven refuses a texture module
  by name; the module itself needs the `RuntimeDescriptorArray`,
  `ShaderNonUniform` and `SampledImageArrayNonUniformIndexing` (or
  `StorageImageArrayNonUniformIndexing` / `StorageImageWriteWithoutFormat`
  for binding 2) capabilities.
- **Reflection.** The emitter returns a small `TextureReflection`: set 0,
  image binding 0, sampler binding 1, storage image binding 2, the image and
  sampler types, and whether the module uses sampled images, samplers, and
  storage images. The host uses it to choose the layout and the
  descriptor-buffer flag. It is a fixed ABI record, not a list of the
  shader's descriptors: the T#/S# values are runtime data.

`PARTIALLY_BOUND` lets the arrays be larger than the live set and lets
`image_load`-only modules leave the sampler array unwritten. The runtime
never lets a shader see an unwritten slot: it writes slot 0 (the null
sentinel) and every slot it translates, and refuses a T#/S# it cannot
translate.

### 4.6 Sampler pairing

The image and sampler arrays are separate, so a sampler is paired with an
image at the `OpSampledImage` instruction, not at table-write time. This is
the console's shape: the T# and S# are independent descriptors, a T# can be
sampled with different S#s in one shader, and `image_load` uses the T# with
no S# at all. The runtime creates one `VkSampler` per distinct S# and one
`VkImageView` per distinct T#; the slot tables deduplicate by the original
descriptor bytes, so a copied S# reuses its sampler.

> RFC 0012 SX2 (#282): a pairing's validity can also depend on the view's format (P6): a reduction sampler needs `SAMPLED_IMAGE_FILTER_MINMAX` on the Vulkan format the view is stored in, which only the caller that sees both can check, with `VkHost::view_supports_reduction(view)`; the host cannot refuse the pair at creation.

> RFC 0012 SX3 (#283): it can also depend on the A8 path (P8): a custom border colour whose red and alpha differ by bits samples differently on a native `A8Unorm` view (`(0, 0, 0, Ba)`) and a fallback one (`(0, 0, 0, Br)` where the device enables `borderColorSwizzleFromImage`), so the check belongs to the caller that sees both (RFC 0011 section 8.4). `texsample --vkhost` observes both on the RX 7900 XT and on lavapipe.

> RFC 0012 SX1 (#281): on `VkHost` the slot key of a sampler made from a `SamplerDesc` or a `SamplerDescEx` is the canonical extended description, so a legacy sampler and its `from_legacy` form share one slot and one `VkSampler`. RFC 0012 section 14 adds that a pairing's validity can depend on the view's format (P6) and the A8 path (P8), owned by the caller; no rule of this section changes.

### 4.7 On `VkHost` (#168)

> [!NOTE]
> Updated in `#210`, `#216`, `#254`, and `#262`: `image_slot(view)` now accepts single-sampled `1D`/`1DArray`/`2D`/`2DArray`/`3D`/`Cube`/`CubeArray`, multi-mip views, and depth-only `D32Float`/`D16Unorm` (non-3D); `storage_image_slot(view)` accepts single-mip single-sampled `1D`/`1DArray`/`2D`/`2DArray`/`3D` float/unorm/snorm and `R32Uint`; and `SamplerDesc` accepts `compare`, `BorderColor` (`AddressMode::Border`), `max_anisotropy` within `maxSamplerAnisotropy`, and (#274) `AddressMode::MirrorOnce` when `Features::sampler_mirror_once` (Vulkan 1.2 `samplerMirrorClampToEdge`) is true.

`HostGpu` carries no slot: the set is this RFC's exception to the neutral
descriptor model, so `VkHost` fills it through host-specific methods that
the runtime calls when it translates a T# or an S#.

- **Binding.** The host owns one layout and one single-set heap of it. A
  pipeline whose module declares set 0 gets that layout; its draw or
  dispatch records `vkCmdBindDescriptorBuffersEXT` of the heap and
  `vkCmdSetDescriptorBufferOffsetsEXT` of set 0 at offset 0 for the bound
  pipeline's layout, every time, because a pipeline on another signature has
  an incompatible layout. The bindings are visible to the vertex, fragment
  and compute stages, the stages of every `VkHost` pipeline. (#177) A
  `HostGpu` heap's T# takes its view's image slot below, and its S# one use
  of a sampler slot shared with equal descriptions (RFC 0008 section 4).
- **Image slots.** `VkHost::image_slot(view)` writes a view into a free slot
  of binding 0 in the `SHADER_READ_ONLY_OPTIMAL` layout of the
  `ShaderResource` state, and answers the same slot for the same view after
  that. The slot belongs to the view: destroying the view, or its texture,
  lets it go. Only one mip of one layer of a single-sampled 2D view with the
  sampled usage and a float-class format is accepted, as section 4.5's view
  requires; the rest is refused by name.
- **Storage image slots (#210).** `VkHost::storage_image_slot(view)` writes a
  view into a free slot of binding 2 in `VK_IMAGE_LAYOUT_GENERAL` (the
  layout of `UnorderedAccess`), and answers the same slot for the same view
  after that. Storage slots are tracked independently from binding-0 image
  slots (`storage_slot` vs `slot`), so a view with both `SAMPLED` and
  `STORAGE` usage may occupy both at once; destroying the view or its
  texture retires both. One mip of one layer of a single-sampled 2D or 3D
  view with `STORAGE` usage and a float/unorm/snorm format is accepted (no
  `SAMPLED_IMAGE_FILTER_LINEAR` required); integer/depth formats, arrays,
  cubes, multi-mip and multisampled views are refused by name. Writing a
  `Descriptor::Texture` into a `DescriptorKind::UnorderedAccessView` heap, or
  writing a `Descriptor::StorageTexture` (#216) into either a
  `DescriptorKind::ShaderResourceView` (mixed CBV/SRV/UAV) or
  `DescriptorKind::UnorderedAccessView` heap, allocates and encodes
  `storage_image_slot` in word 0 of the T# record, with the same
  view-liveness tracking as SRV T#s.
- **Sampler slots.** `VkHost::acquire_sampler_slot(desc)` takes a hold on the
  slot of a `VkSampler` for a `SamplerDesc`, and `release_sampler_slot(slot)`
  gives one hold back. Equal descriptions share one slot and one sampler
  (section 4.6), whether a caller or a root signature's static sampler
  (RFC 0008 section 5) asked first, and a slot is freed with its last user.
  The rows are a static sampler's, so both paths accept the same
  descriptions. (#274) `AddressMode::MirrorOnce` is one of them whenever
  the device has `samplerMirrorClampToEdge`, which `Context` queries from
  the Vulkan 1.2 features and enables from a fresh struct; `VkHost`
  reports it as `Features::sampler_mirror_once` (RFC 0009 section 2.3) and
  maps the mode to `VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE`: the
  negative side mirrors once about zero and everything past that, and past
  the far edge, takes the edge texel. Without the feature it is refused as
  `Unsupported("sampler mirror once")`, in a sampler slot, a descriptor
  write and a static sampler alike. A release of a slot the caller holds no
  hold on is ignored.
- **Reuse.** A slot let go is retired against the last submission made
  before it was let go and is reused, or its sampler destroyed, only once
  that submission has completed. Slot 0 is never handed out. (RFC 0013 VH1) The
  sentinel image and sampler of section 4.2 are written when the host creates the
  set (a 1x1 `R8G8B8A8_UNORM` image of zeros at bindings 0 and 2 and a point/clamp
  sampler at binding 1), so a zero T#/S# a shader reads from a heap names a defined
  descriptor; the runtime still refuses the null T#/S# it is handed to translate.
  (RFC 0013 VH2, #295) A slot released here is also scrubbed from every heap
  record that names it before it is described again (RFC 0013 section 8.4), so a
  heap a shader indexes whole never reads another view's image through a stale
  T#. In addition, slots `1..count` of every binding are filled at creation and
  overwritten whenever a slot leaves use (after its retirement completes and
  before its view, image, or sampler is destroyed or the slot is reallocated)
  with a cached harmless descriptor: a null image view when optional
  `nullDescriptor` (`VK_EXT_robustness2` / `VK_KHR_robustness2`) is enabled, or
  the sentinel image view otherwise, and the sentinel sampler for binding 1. On
  `VK_EXT_descriptor_buffer` this is a single 16–64 byte copy from cached bytes
  with no Vulkan call; on the legacy descriptor-set backend it is one
  `vkUpdateDescriptorSets` call. Slot 0 stays the sentinel.

## 5. The exception, and why it cannot leak into buffers

**The amended invariant.** RFC 0004 section 3 and
[CONTRIBUTING.md](../../CONTRIBUTING.md) reject a per-shader set/binding ABI for
translated shaders. RFC 0005 makes one exception: **a translated module that
uses image or sampler instructions declares the fixed texture set above.**
The exception is a runtime-owned ABI, identical for every translated
shader, not a per-shader layout, and it covers only `SAMPLED_IMAGE`,
`SAMPLER` and `STORAGE_IMAGE` descriptors. Buffers do not use it.

Why it cannot leak:

1. **The types are disjoint.** A buffer is reached by a physical address
   and `OpConvertUToPtr`; an image is an `OpTypeImage` loaded from a
   `UniformConstant` descriptor. No SPIR-V value can be both, and no buffer
   instruction reads the image array.
2. **The emitter's arms are disjoint.** The buffer arms (`global_*`,
   `s_load_*`, `s_buffer_*`, `buffer_*`) never emit a `DescriptorSet` or
   `Binding` decoration, and the image arm is keyed on the `image_` opcode
   prefix. A module with no image instruction emits no set; its pipeline
   layout and descriptor-buffer flag are unchanged.
3. **The host paths are disjoint.** The V# path is a byte copy into memory
   and a `Buffer.address`; it never calls the slot allocator. The texture
   heap contains only `SAMPLED_IMAGE`, `SAMPLER` and `STORAGE_IMAGE`
   descriptors, and the heap's kind checks reject a buffer write to those
   bindings. The runtime's image translation is entered only for a table
   entry the root metadata marks as a T#/S#, never for a V#.
4. **The slot rewrite is on the image/sampler entry only.** A V# is never
   rewritten; its base is still a device address. A shader that reads a
   translated T# as a V# would dereference a slot as an address; that is a
   malformed shader, not a supported path, and the existing physical-address
   robustness is the boundary.

The one thing the exception changes for tables is that an image/sampler
entry is no longer a byte-for-byte copy of the console descriptor: its
address (T#) or clamp/filter word (S#) carries the slot. The entry is still
32/16 bytes at the same table address, copies still work, and the shader
still loads it from memory. Buffers keep the exact RFC 0004 model.

> [RFC 0013](0013-bindless-descriptor-heap-roots.md) reads a T# or S# from a heap by an index the shader computes, and lists the changes it makes here when its slices land (its section 17): slot 0 as what a zero, scrubbed or out-of-range record reads, and separate budgets for the three arrays.
>
> (RFC 0013 G2, #294) The first half has landed: a T# or S# a shader loads from a heap is the same record as a table's, and a zero T# or S# is slot 0 of its array. The emitter returns zero for a zero T# without indexing the array (the same value as the sentinel image) and no longer special-cases a zero S#, which samples through slot 0's point/clamp sampler.

## 6. Refusal cases

> [!NOTE]
> This section records the initial S5e1/S5e2 refusal boundary. As summarized in [section 7](#7-slice-plan) ("After S5e"), `#210`, `#212`, `#244`, `#248`, `#254`, and `#262` subsequently lifted the single-mip/2D-only/compute-only/LOD-0/plain-sample/anisotropy/compare/storage restrictions. What **remains refused** post-Sweep-2: MSAA dimensions (`6`/`7`), non-identity `DST_SEL`, `SW_MODE != 0` (console detile), non-`R32Uint`/non-depth-shadow integer sampled textures, format reinterpretation, `MirrorOnce` on a device without `samplerMirrorClampToEdge` (`#274` accepts it where the feature exists), `min`/`max` reduction filters, unnormalized sampler coordinates, dynamic `image_gather4` offsets, Fragment implicit-LOD `image_gather4`, non-zero `image_store_mip`, and sampler feedback.

**Formats.**

- Integer (`*_UINT`, `*_SINT`) and depth/stencil formats: the SPIR-V image
  type would need a different sampled type, and a bindless array cannot mix
  sampled types without a format-class branch. S5e is float-class only.
- Compressed/BC, sRGB, YUV, and any GFX10 format with no exact `VkFormat`:
  refuse; do not approximate the conversion.
- Non-identity `DST_SEL` swizzles: refuse; the view returns channels in the
  image's order and S5e does not insert `OpCompositeExtract` swizzles.

**Layouts.**

- `TYPE` other than 9 (2D): 1D, 3D, cube, 1D/2D arrays and MSAA are refused.
- Mips: `BASE_LEVEL`, `LAST_LEVEL` or `MAX_MIP` other than 0, and
  `image_load_mip` or `image_sample_l`, are refused.
- Layers: `DEPTH`/`BASE_ARRAY` other than the one-layer form; cube faces and
  array slices are refused.
- `SW_MODE` other than 0: console tiled/swizzled layouts need a detile path
  (V6), which S5e does not have. The demo's source is linear and the Vulkan
  image is `OPTIMAL`, uploaded by `vkCmdCopyBufferToImage`.
- `RESOURCE_LEVEL` 0, a nonzero word 4 (a custom pitch or an extra layer),
  a nonzero `ARRAY_PITCH`, or a T# extent that differs from the view: refuse.
  A custom linear pitch is the later linear-image slice, not S5e.
- Mutable formats: the view format is fixed at translation; no aliasing of
  one image with two formats, no format reinterpretation. On `VkHost`
  (#210), a view over a `SAMPLED | STORAGE` texture may simultaneously hold
  a sampled slot at binding 0 and a storage slot at binding 2.

**Image and sampler instructions.**

- `image_store`, `image_atomic_*`, `image_load_mip*`, `image_load_pck*`,
  `image_get_resinfo`, `image_get_lod`, `image_gather4*`, and the
  `image_sample_l/lz/c/d/b/o` forms: refused by name. S5e is `image_load`
  and plain `image_sample` only.
- `dmask` other than `0xF`, `unorm`, `a16`, `d16`, `r128`, `tfe`, `lwe`, and
  a non-2D MIMG `dim`: refused.
- A narrowed EXEC at `image_load`: the descriptor load and the fetch run for
  the whole wave, and S5e1 does not lower a guarded image access, so a masked
  `image_load` is refused (`masked image load`). A program whose EXEC is still
  its entry value at the load is accepted.
  > Note (RFC 0013 G3, #296): a narrowed EXEC is accepted at `image_load` and at an
  > explicit-LOD `image_sample*` when every dword of the T# and S# is wave-uniform
  > (a waterfall loop's `v_readfirstlane_b32` index); other masked image forms keep
  > their refusal.
- Sampler fields outside section 4.4: anisotropy, depth compare, min/max
  reduction (`FILTER_MODE` 1/2) on a device without `Features::sampler_reduction`
  (RFC 0012 SX2 maps them otherwise), unnormalized coordinates, mirror-once
  address modes without `samplerMirrorClampToEdge` (`VkHost` reports the
  feature as `Features::sampler_mirror_once` and refuses `"sampler mirror
  once"` only when it is false, #274), half-border modes,
  table border colors, and any nonzero tuning field that changes
  behavior: refused.
- Null descriptors: a zero T# has `TYPE` 0 and no slot, and a zero S# has
  no slot; the runtime refuses both. Slot 0 is only a safety sentinel.
- Untranslated descriptors: a T#/S# written by a shader or by a path the
  runtime did not translate is refused; the runtime cannot know its image.
- Sampler feedback: `VK_EXT_sampler_feedback` is not enabled; feedback
  fields and feedback image instructions are refused.
- Stages: S5e1/S5e2 are compute-only, because `emit_compute` is the only
  emitter with memory. Fragment and vertex image support follows with the
  graphics emitter.
- Devices without the seven features in section 4.5: refused with a named
  error; no fallback path is built in S5e.

## 7. Slice plan

**S5e1: T# and `image_load` (landed).**

- Decode the T# from the 8 SGPRs at `rsrc`: slot, width and height; require
  the 2D MIMG `dim` (field value 1), `dmask == 0xF`, `unorm == 0`, and the
  no-`a16`/`d16`/`r128`/`tfe`/`lwe` form. Read no other T# field in the
  shader; the runtime validates it.
- Emit the image array variable, `OpImageFetch`, the clamp/select
  out-of-bounds path, the `NonUniform` decoration on the loaded image, and
  the image half of `TextureReflection`.
- Host: the `SAMPLED_IMAGE` descriptor size and type,
  `Heap::write_sampled_image`, the `PARTIALLY_BOUND` layout, the fixed set,
  and the `Features` fields.
- Oracle: the 2D texture demo below; read-back exact; `--validation`;
  `spirv-val`. The code PR adds the demo to `scripts/linux-validation.sh`.
- Unit tests: the emitted decorations, types and `OpImageFetch`; every
  refusal string; the out-of-bounds clamp; a module with no images has no
  set or binding.

**S5e2: S# and `image_sample`, with reflection (landed).**

- Decode the S# from the 4 SGPRs at `sampler`: slot; the runtime maps the
  state to `VkSampler`.
- Emit the sampler array variable, `OpAccessChain`/`OpLoad`,
  `OpSampledImage`, and `OpImageSampleExplicitLod` with LOD 0; decorate the
  sampled image `NonUniform`; extend `TextureReflection` with the sampler
  half.
- Host: the `SAMPLER` descriptor size and type, `Heap::write_sampler`, the
  `VkSampler` mapping table, and a cache keyed by the S# bytes.
- Oracle: the sampled version of the demo; nearest/clamp first, then
  bilinear at texel centers; read-back exact; `--validation`; `spirv-val`.
- Unit tests: the sampler access chain and `OpSampledImage`; each sampler
  field mapping; refused sampler fields; a copy of a translated S# reuses
  the slot.

**After S5e.** `VkHost` binding 2 (`STORAGE_IMAGE`, `VK_IMAGE_LAYOUT_GENERAL`,
2D and 3D) and UAV heap T# records are implemented (#210), and `gfx10-spv`
`image_store` (2D/3D, `exec && (slot != 0)` guard) plus `unorm`/`a16` on
`image_load`/`image_store` are implemented (#212). #254 and #262 extend
bindings 0 and 2 across 1D/1DArray/2D/2DArray/3D/Cube/CubeArray, multi-mip
sampled views, depth-only sampled shadow views (`D32Float`/`D16Unorm`),
`image_load_mip`, `image_get_resinfo` (Cube/CubeArray face counts `6` / `cubes * 6`), `image_get_lod`, `image_gather4*` (level-0 `_lz` / static `-8..=7` `ConstOffset` `_o` / `_c*` on `2D`/`2DArray`/`Cube`/`CubeArray`, plus base/`_o`/`_c` outside Fragment; `_l`/`_b`/`_cl`, dynamic gather offsets, non-`2D`/`Cube` gather dims, and Fragment non-`_lz` gather refused),
`image_sample*` (`_c`/`_d`/`_b`/`_l`/`_lz`/`_cl`, static `ConstOffset` `_o` within `-8..=7`), `CubeArray` stride-8 `face_id` (`slice * 8 + face`), signed `v_cubema_f32`, `R32Uint` storage `image_store` (via T# `WORD1[28:20] = 0x14` + aliased `R32ui` binding 2), and `R32Uint` storage
`image_atomic_*`. Integer sampled types, format reinterpretation, console
detile, and sampler feedback remain later slices, not a widening of S5e.

When S5e1/S5e2 land, mark them in [RFC 0003](0003-spirv-backend.md)
section 4 and the README status table, as the conventions require.

## 8. Oracle

A 4x4 `VK_FORMAT_R8G8B8A8_UNORM` image with known colors:

```text
row 0: red, green, blue, white
row 1: yellow, cyan, magenta, black
row 2: 25% grey, 50% grey, 75% grey, white
row 3: red, red, red, red
```

The demo:

1. uploads the 16 texels as a linear buffer and copies them into the image;
2. barriers to `SHADER_READ_ONLY_OPTIMAL`;
3. writes a translated T# for the view into a 32-byte descriptor buffer.
   For the 4x4 image, `width - 1 = 3` splits as width bits 1:0 = 3 in
   word 1 [31:30] and width bits 13:2 = 0 in word 2 [11:0]: word 0 = slot 1,
   word 1 = `(3 << 30) | (FORMAT << 20)` (base high cleared; `FORMAT` is
   `0x38` for RGBA8 UNORM), word 2 =
   `(height - 1) << 14 | RESOURCE_LEVEL`, word 3 = `0x9000_0FAC` (identity
   `DST_SEL`, one mip, `SW_MODE` 0, type 9), words 4-7 = 0;
4. writes the `SAMPLED_IMAGE` descriptor at image slot 1 and, for S5e2, the
   `VkSampler` at sampler slot 1 (nearest, clamp-to-edge, one mip); slot 0
   is the black sentinel;
5. runs a compute shader with one invocation per texel that loads the T#,
   fetches `(x, y)` and stores the four floats to an output buffer through
   the existing address path; the S5e2 variant samples at the texel centers
   `((x+0.5)/4, (y+0.5)/4)` and at `(1, 1)` to exercise clamp;
6. reads the output back and compares exactly with the known colors.

The run is validation-clean and exits 0:
`cargo run --release --bin texload -- --device <N> --validation`. S5e2's
sampler variant is the `texsample` demo: it writes both sampler slots
(nearest and bilinear, clamp-to-edge) and samples the same centers through
each, plus rows 4-5 to exercise the clamp, and reads back
`cargo run --release --bin texsample -- --device <N> --validation`. Both code
PRs add the demo to `scripts/linux-validation.sh` for lavapipe. The emitted
module is dumped with `GANTRY_SPV_DIR` and checked with
`spirv-val --target-env vulkan1.3 <file>`; the unit test asserts the
`DescriptorSet`/`Binding` decorations, `NonUniform` on the consumed image
and sampled image, `OpImageFetch` (not `OpImageRead`), `OpSampledImage` and
the sampler access chain.

## 9. Risks

- **The runtime translation is outside this repository.** The demo stands
  in for it with hand-written translated descriptors. A title that builds a
  T#/S# on the GPU, or copies one through a path the runtime does not see,
  is unsupported; this is the same boundary RFC 0004 already has for
  descriptor tables.
- **The slot is in the address field.** Title code that inspects a T#'s base
  address sees the slot. Such code is out of scope; the field is the only
  one the shader does not need.
- **Lavapipe.** Descriptor buffers are already required by CI, but the
  runtime-array + `PARTIALLY_BOUND` + non-uniform combination is new.
  S5e1's first job is to prove it on lavapipe; if a device lacks one of the
  five features, the demo exits with the named error rather than falling
  back.
- **Sampler state coverage.** S5e2 maps only the fields it can express
  exactly; a title using anisotropy, compare, min/max filtering or a table
  border is refused until those mappings are measured.
- **Integer formats.** They need a typed image array (or a module per format
  class) and are the next texture slice, not part of S5e.
