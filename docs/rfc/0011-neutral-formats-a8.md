# RFC 0011 - Exact neutral formats and `A8_UNORM`

Status: decided by the owner (section 12). F1 (#194), F2a (#199) and F2b (#198)
are all landed in Gantry; F3 (external runtime integration) lives outside
this repository. This RFC landed with issue #191 as a design record adding four
`Format` variants to the neutral API under [RFC 0009](0009-hostgpu-api-growth.md)'s
rules, defining their D3D12 semantics as the contract every host implements, and
giving `VkHost`'s Vulkan mapping for each.

Three of the formats map to exact Vulkan formats or are refused by name.
`A8_UNORM` is the only format with a semantic fallback. Each A8 texture takes
one of two paths, chosen from its usage:

- **native:** Vulkan's own `VK_FORMAT_A8_UNORM`, where the device supports
  that usage;
- **fallback:** otherwise, an `R8_UNORM` container with a swizzled sampled
  view, a clear remap and an export remap. The host refuses by name the
  shapes an identity-swizzled `R8_UNORM` image cannot express. The one
  shape the host cannot see, a fallback view sampled with an opaque-black
  border, is refused by the route that pairs them (section 8.4).

A texture neither path covers is refused by name. The host reports the rule
(`Features::a8`, section 4.5), so no texture falls back silently. Native A8
is the fallback's independent oracle on a device that has both
(section 10.3). Section 9 lists the slices and the single pin bump after
F2b, section 11 the refusals, and section 12 the owner's decisions and the
tests that hold each one.

## 1. The problem

G6-c3, an external host runtime's `HostGpu` route, stops at
`CreateResourceAtAddress: unsupported: texture formats the
neutral API has no format for`. A second thread of the title creates render
targets in four DXGI formats the neutral `Format` enum at `0fd16f7` has no
variant for:

| DXGI | Name | Observed |
|---:|---|---|
| 65 | `A8_UNORM` | three textures, one of them 3840x2160 |
| 16 | `R32G32_FLOAT` | a render target |
| 35 | `R16G16_UNORM` | a render target |
| 62 | `R8_UINT` | a render target that also allows unordered access |

The issue's context lists 62 as `R8_SNORM`; DXGI 62 is `R8_UINT` (`R8_SNORM`
is 63). The run's log names format 62, and this RFC designs `R8_UINT`. It
does not add `R8_SNORM` or any other format: the four are what the title
created before its first draw, so the list may be incomplete, and a format
a later run meets is a later change under the same rules (section 2).

An experimental run that took every unmapped format as `R8Unorm` presented
the first frame exactly (2,072,490 of 2,072,490 texels equal to the clear)
and stopped at #67, the first draw. That bypass is lossy: an `A8_UNORM`
texture taken as `R8Unorm` samples as `(a, 0, 0, 1)` instead of
`(0, 0, 0, a)` and stores a render target's red instead of its alpha. The
first frame only clears and presents, so it did not touch those paths. The
formats are the remaining first-frame blocker, and the owner rejected
record-and-refuse at first use in favour of exact support.

The issue and this design's first draft assumed that Vulkan has no A8
format. That premise is wrong (section 5.1), and this RFC replaces it.

This RFC uses no title name, game data or capture; the sizes and counts above
are the run's own reports.

## 2. Rules

- **The neutral semantics are D3D12's.** A `Format` variant means what the
  DXGI format means to a D3D12 shader, render target, clear, blend and copy.
- **Exact or refused; A8 is the one semantic fallback.**
  - `R32G32Float`, `R16G16Unorm` and `R8Uint` map to one exact Vulkan
    format each. If the device lacks a usage the texture asks for (sampled,
    render target, storage, copy), `create_texture` refuses with a name that
    carries the format and the usage (section 6.3). No lossy or wider format
    is ever substituted.
  - `A8Unorm` has exactly two paths, chosen per texture: native if the
    native format supports the texture's usage, else the fallback if
    `R8_UNORM` and the fallback contract support it, else a named refusal.
    There is no third path and no fallback of the fallback.
  - A format added later follows the same exact-or-refuse rule, or gets its
    own design. It never gets an ad-hoc fallback.
- **One path per image.** A native A8 texture is an `A8_UNORM` image and a
  fallback one is an `R8_UNORM` image. No image ever carries views of both
  paths: Vulkan puts the two formats in different compatibility classes
  (section 5.2).
- **Never a silent fallback.** The host reports the A8 rule, and the path of
  every A8 texture follows from it (section 4.5). Every shape the fallback
  cannot express exactly is refused by name before anything is recorded.
  The host refuses the shapes it can see. A fallback view sampled with an
  opaque-black border is a pairing only the route sees, so the route refuses
  it (section 8.4), and the host documents the difference that a pairing
  the route misses would produce (section 7.5).
- **Semantics live in Gantry.** The neutral API states the contract and
  `VkHost` implements both A8 paths, including every remap. The external host
  route maps a DXGI number to a variant, reads the reported rule, owns the border
  pairing check, and carries no host convention (section 5.3).
- **RFC 0009 holds.** No required `HostGpu` method changes and none is
  added. `Features` gains one field (section 4.7).

## 3. D3D12 semantics

### 3.1 The three ordinary formats

| | `R32G32_FLOAT` (16) | `R16G16_UNORM` (35) | `R8_UINT` (62) |
|---|---|---|---|
| Texel | 8 bytes: two little-endian `f32` | 4 bytes: two `u16` | 1 byte |
| Shader read (load, sample) | `(r, g, 0, 1)` as floats | `(r / 65535, g / 65535, 0, 1)` | `(r, 0, 0, 1)` as unsigned integers; never filtered |
| Render-target write | output components 0 and 1, stored as `f32` | components 0 and 1, clamped to `[0, 1]` and converted to unorm16 | component 0 of an unsigned-integer output |
| Clear (`ClearRenderTargetView`) | `ColorRGBA[0..2]` | `ColorRGBA[0..2]`, converted | four floats converted to integers (section 4.3) |
| Blend | where the device reports it blendable | yes | never: an integer target cannot blend |
| Views | SRV, RTV and UAV in the resource's format; another member of the typeless group only for a resource created typeless (a cast, section 11) | as left | as left |
| Copies | within `R32G32_TYPELESS` (15-18) | within `R16G16_TYPELESS` (33-38) | within `R8_TYPELESS` (60-64) |
| Multisampling | as the device reports per format | as left | as left |

`CopyTextureRegion` and `CopyResource` move bytes between two formats of one
typeless group: the texel layout is the same and only the interpretation
differs. A copy between groups is invalid.

A render-target output outside an integer format's range has no one result
that D3D12's and Vulkan's documents state in the same words, so the
evidence writes values inside the range (section 10) and records the
device's answer for one value outside it.

### 3.2 `A8_UNORM`

`A8_UNORM` is one 8-bit unorm channel that is alpha. It has no typeless
group: no other DXGI format is in its family.

- **Shader reads.** Load and sample return `(0, 0, 0, a)`, with
  `a = byte / 255`: missing colour channels are 0 and the only channel is
  alpha. Filtering is per channel, so a bilinear sample is the filtered
  alpha in component 3. An SRV's `Shader4ComponentMapping` applies after
  that, to `(0, 0, 0, a)`; the default mapping is the identity.
- **Border colour.** A clamp-to-border sample outside the texture returns
  the border colour for an alpha-only format. Vulkan states the rule as
  `[0, 0, 0, Ba]` (section 5.1). The neutral `SamplerDesc` has no border
  colour, and `VkHost` refuses every border address mode
  (`"sampler border colour"`), so no `HostGpu` caller reaches this shape
  today. Sections 7.5 and 8.4 bind the growth that adds border colours.

  > Since this section was written the neutral `SamplerDesc` has gained the
  > three built-in border colours and `AddressMode::Border` (RFC 0005, #254 and
  > #262), so an opaque-black border pairing is reachable today.
  > [RFC 0012](0012-typed-buffer-views-extended-samplers.md) sections 12 and
  > 14.3 record this and generalise the route's pairing check from
  > "opaque-black" to any border whose red and alpha differ.
  >
  > RFC 0012 SX3 (#283) has landed the custom colour and the device run:
  > `texsample --vkhost` samples an `A8Unorm` texture outside `[0, 1]` with the
  > custom colour `(0.25, 0.5, 0.75, 0.125)` on each path and reads the native
  > view's border as `(0, 0, 0, 0.125)` (`Ba`) and the fallback view's as
  > `(0, 0, 0, 0.25)` (`Br`), on the RX 7900 XT and on lavapipe, both with
  > `borderColorSwizzleFromImage` enabled. (An 8-bit image stores a custom
  > colour with its own precision on the RX 7900 XT, so the readbacks are
  > within half an 8-bit step of the colours quoted.)
- **Render-target writes.** The target stores the pixel shader output's
  component 3 (`SV_Target.a`). Components 0-2 are discarded.
- **Clears.** `ClearRenderTargetView` stores `ColorRGBA[3]`.
- **Blending.** The target blends its alpha channel only, with the alpha
  blend state (`SrcBlendAlpha`, `DestBlendAlpha`, `BlendOpAlpha`). The colour
  factors have no channel to apply to and have no effect.
- **Copies.** One byte per texel. `A8_UNORM` copies only to `A8_UNORM`,
  because it has no typeless group.
- **Views.** SRV, RTV and UAV views name `A8_UNORM` or inherit it. There is
  no A8/R8 cast without D3D12's relaxed format casting (section 11).
- **The console descriptor.** GFX10's image formats have no alpha-only
  entry. A driver builds an A8 view's T# from the 8-bit one-channel format
  with `DST_SEL` `(0, 0, 0, X)`, and its colour buffer takes the export's W
  component. The hardware's own A8 is therefore a one-channel container plus
  a swizzle, the same shape as section 7's fallback. On the `HostGpu` route
  `VkHost` builds the T# from the neutral view (RFC 0008 section 4: slot,
  extent, identity `DST_SEL`, `FORMAT` 0). The image slot's view itself
  returns `(0, 0, 0, a)` on both paths, so the T# carries no A8 field, and
  the translated shader never decodes `DST_SEL` (RFC 0005 section 6 refuses
  a non-identity one).

## 4. Neutral API

### 4.1 Four `Format` variants

`Format` gains, with the existing enum's naming (channel layout and
interpretation, never an API enum value):

| Variant | DXGI | `bytes_per_pixel` | Aspect | `is_integer` |
|---|---:|---:|---|---|
| `R32G32Float` | 16 | 8 | colour | no |
| `R16G16Unorm` | 35 | 4 | colour | no |
| `R8Uint` | 62 | 1 | colour | yes |
| `A8Unorm` | 65 | 1 | colour | no |

`row_bytes` and `texel_size(TextureAspect::Color)` follow `bytes_per_pixel`.
No variant has depth, stencil or an sRGB encoding.

Each variant's documentation states section 3's semantics, because that
text is the contract every host implements. `A8Unorm`'s reads: "Reads
return `(0, 0, 0, a)`. A render target stores the output's fourth
component, a clear stores the colour's fourth component, blending computes
the alpha channel with each factor's alpha form (section 4.4), and copies
move one byte per texel to another `A8Unorm` texture. `Features::a8` says
which textures carry all of this and which carry the reduced fallback
contract."

`Format::is_integer()` (`R32Uint` and `R8Uint`) moves into the API crate as
a `const fn`. Today it is `vkhost::draws::is_integer`; `MockHost`, `VkHost`
and the route all need the class.

### 4.2 Copies follow D3D12's typeless groups and size-compatible block pairs

`MockHost` and `VkHost` share one `format_compatible` for views and copies:
the formats must be identical or the linear and sRGB encodings of one 8-bit
layout (and the sRGB `BC1`/`BC2`/`BC3`/`BC7` pairs). That rule stays for
views. A copy gets its own rule, `copy_compatible`, which also accepts:

- two formats of one D3D12 typeless group (`R8Unorm`/`R8Uint`/`R8Snorm`/
  `R8Sint`, `R16G16Float`/`R16G16Unorm`, `Bc4Unorm`/`Bc4Snorm`,
  `Bc5Unorm`/`Bc5Snorm`, `Bc6hUfloat`/`Bc6hSfloat`, etc.);
- **32-bit shared-exponent copy pair (#532):** `R32Uint` <-> `R9G9B9E5Ufloat`
  (equal 4-byte texel size; `format_compatible` remains `false`).
- a size-compatible 4×4 block-compressed <-> 1×1 uncompressed colour pair of
  equal block/texel byte width (#509):
  - **64-bit (8 B):** `Bc1Unorm`, `Bc1UnormSrgb`, `Bc4Unorm`, `Bc4Snorm` <->
    `R16G16B16A16{Unorm,Snorm,Float,Uint,Sint}`, `R32G32{Float,Uint,Sint}`;
  - **128-bit (16 B):** `Bc2Unorm`, `Bc2UnormSrgb`, `Bc3Unorm`, `Bc3UnormSrgb`,
    `Bc5Unorm`, `Bc5Snorm`, `Bc6hUfloat`, `Bc6hSfloat`, `Bc7Unorm`,
    `Bc7UnormSrgb` <-> `R32G32B32A32{Float,Uint,Sint}`.

The conformance case's comment already states the reason: "a raw texture
copy cannot change the texel layout". These pairs share the byte width per
block/texel, and Vulkan copies between size-compatible formats with no
`MUTABLE_FORMAT` flag, so the byte copy is exact. Cross-layout uncompressed
copies (`R32G32Float` <-> `R16G16Float`, `R32G32Uint` <-> `R16G16B16A16Uint`),
cross-family BC copies (`Bc1Unorm` <-> `Bc4Unorm`), `A8Unorm`, `R11G11B10Float`,
`R9G9B9E5Ufloat` with non-`R32Uint` targets, and depth/stencil formats
(including 8-byte `D32FloatS8Uint`) stay refused. A fallback A8 texture is an `R8_UNORM` image, but a copy between
it and an `R8Unorm` texture is still refused, as D3D12 refuses it.

For `TextureCopy`, `src.offset` is in source texels (block-aligned when `src`
is compressed), `dst.offset` is in destination texels (block-aligned when `dst`
is compressed), and `extent` is always in **source** texels:

- **Compressed `src` (4×4) -> Uncompressed `dst` (1×1):** `dst` receives
  `(extent.width.div_ceil(4), extent.height.div_ceil(4), extent.depth)` texels.
- **Uncompressed `src` (1×1) -> Compressed `dst` (4×4):** `dst` receives
  `(extent.width, extent.height, extent.depth)` blocks starting at
  `(dst.offset.x / 4, dst.offset.y / 4, dst.offset.z)` within
  `(dst_mip.width.div_ceil(4), dst_mip.height.div_ceil(4), dst_mip.depth)`,
  admitting partial-block tail mips (`2×2`, `1×1`) and non-multiple-of-4 edge
  blocks (`6×6`).

### 4.3 Integer clears

`clear_render_target` and a `ColorAttachment` clear take four `f32`s for
every format. For an integer format the neutral contract converts each
component as the D3D11.1 `ClearView` documentation states for integer
formats. `ClearRenderTargetView`'s own page only warns that a float may not
hold an integer's bit pattern. The value is read as an integral float and
rounded toward zero, NaN becomes 0, and out-of-range values and infinities
clamp to the format's range (`0..=255` for `R8Uint`, `0..=u32::MAX` for
`R32Uint`). F1 writes the rule into both methods' documentation. The owner
adopted it, and F3 checks it against `ClearRenderTargetView` on the D3D12
path (12.3).

This replaces `VkHost`'s `"integer colour clear"` refusal for both integer
formats: a float clear has one integer meaning once the rule is written
down.

### 4.4 Blend factors have alpha forms

`BlendState` has one factor pair and one operation, and its documentation
names only the colour channels. `VkHost` already passes the same factor as
the alpha factor (`vkhost/pipelines.rs`). F1 makes the rule part of the
contract by documenting it: the alpha channel uses each factor's alpha
form. `SrcColor` and `SrcAlpha` read the source alpha, `DstColor` reads the
destination alpha, and each `OneMinus*` is one minus that. This is Vulkan's
alpha-factor rule, and it is D3D12's once a `*_COLOR` factor is written as
its `*_ALPHA` form, as D3D12 requires for `SrcBlendAlpha`/`DestBlendAlpha`.
A PC `D3d12Host` maps `SrcColor` to `D3D12_BLEND_SRC_ALPHA` in the alpha
slot.

On a native `A8Unorm` target the alpha channel is the only channel, so every
neutral factor and operation is exact there (section 6.6). The fallback
refuses blending (section 7.5).

### 4.5 The A8 rule is a reported host property

`Features` gains one field, and the API gains the function that applies it:

```rust
/// Which `A8Unorm` textures a host stores natively and which take the
/// fallback contract (RFC 0011).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct A8Support {
    /// The usages an `A8Unorm` texture may ask for and still be stored as a
    /// native alpha-only format. `TextureUsage::NONE` when there is none.
    pub native: TextureUsage,
    /// Whether a texture outside `native` takes the fallback contract when
    /// its usage is within `A8Support::FALLBACK_USAGE` and it has one sample.
    pub fallback: bool,
}

/// The storage one `A8Unorm` texture gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum A8Path {
    /// Every behaviour of `A8Unorm`'s documentation.
    Native,
    /// Reads, clears, render-target writes and copies are exact; blending,
    /// storage, input attachments and multisampling are refused. Sampled
    /// with an opaque-black border, it returns `(0, 0, 0, 0)` where `Native`
    /// returns `(0, 0, 0, 1)`: the caller must not make that pairing
    /// (RFC 0011 section 8.4).
    Fallback,
}

impl A8Support {
    /// No `A8Unorm` texture is accepted; both presets.
    pub const NONE: Self = Self { native: TextureUsage::NONE, fallback: false };
    /// What the fallback contract can carry: `sampled`, `render_target`,
    /// `copy_source` and `copy_dest`; nothing else.
    pub const FALLBACK_USAGE: TextureUsage = /* those four flags */;
    /// The path `desc` gets, or `None` when the host refuses it:
    /// `Native` when `desc.usage` is within `native`; else `Fallback` when
    /// `fallback` is set, `desc.usage` is within `FALLBACK_USAGE` and
    /// `desc.sample_count` is 1; else `None`. A description with no usage
    /// is `None` too: there is nothing to store it for.
    pub const fn path(&self, desc: &TextureDesc) -> Option<A8Path>;
}

pub struct Features {
    // ... existing fields ...
    /// The host's `A8Unorm` rule. `A8Support::NONE` in both presets.
    pub a8: A8Support,
}
```

- **Per texture, from its usage.** The path depends on the texture's
  declared usage, not on the host, as section 2 requires. `path` is a pure
  `const fn` of the description and the reported rule, so a caller computes
  every texture's path before it creates the texture. Hosts implement
  exactly that function: `VkHost` calls it in `create_texture`. After the
  path is chosen, an image limit the device refuses (an extent, or a native
  sample count) is refused by name. It never moves the texture to the other
  path.
- **No usage is no texture.** `path` returns `None` for a description whose
  usage is empty, even though an empty mask is vacuously within `native`.
  There is nothing to store, every host refuses the description before it
  asks, and `A8Support::NONE` must accept no texture.
- **No format-support query.** Per-usage support for the other formats is
  answered by `create_texture` and `create_graphics_pipeline` from the
  device's own format properties, with the texture's exact usage, dimension
  and sample count, and their refusals name the format and the usage
  (section 6.3). A separate query would repeat those answers with less
  information. The A8 rule is the one thing a caller needs in advance, and
  the field carries it. A general query in D3D12's
  `CheckFeatureSupport(FORMAT_SUPPORT)` shape stays available as a later
  RFC 0009 group if a consumer needs one.
- **`MockHost`** reports `native` as every colour usage and `fallback` as
  false. It is the device-free reference for D3D12's rows, it stores no
  texels, and it has no storage convention. A PC `D3d12Host` reports the
  same once it maps the variant to `DXGI_FORMAT_A8_UNORM`, and `NONE` until
  then.

### 4.6 What the API does not add

- **No implementation variant of `Format`.** There is no
  `A8UnormFallback`. The format is the D3D12 format, and the storage path is
  a host property (4.5).
- **No substitute formats.** No variant stands in for another. A device
  that lacks a usage of `R32G32Float`, `R16G16Unorm` or `R8Uint` refuses it
  (section 2).
- **No component mapping and no A8 convention in the API.** How a host
  stores A8 is the host's business: a convention in the neutral API would
  make every host, including a PC `D3d12Host` with a native
  `DXGI_FORMAT_A8_UNORM`, emulate one. An RTV has no component mapping in
  D3D12 either, so a view-level mapping could not express the render-target
  half anyway. D3D12's SRV `Shader4ComponentMapping` is a separate, general
  feature (section 8.6); if it is added, it composes after the format: a
  host applies the view's mapping to the format's `(0, 0, 0, a)`.
- **No new `Unsupported` name in the API.** Hosts use their own named rows
  (sections 6 and 7.5).

### 4.7 RFC 0009 classification

| Change | Kind | Why no implementor breaks |
|---|---|---|
| Four `Format` variants | variants of a `#[non_exhaustive]` enum | Code outside the crate already matches `Format` with a wildcard. A host that does not know a variant answers `Unsupported`, as `VkHost`'s `vk_format` already does for an unmapped format (`"texture format"`). Inside the crate, `bytes_per_pixel` and `MockHost` gain their arms in the same change. RFC 0009 section 2.4 names `#[non_exhaustive]` enums as the growth path. |
| `Features::a8: A8Support`, `A8Path` | a field with a `Default`, after RFC 0010's flags; new types | Every host builds `Features` with `..Features::default()` or `..Features::minimal()` (RFC 0009 section 2.3), and both presets give `A8Support::NONE`. `Features` stays a plain struct. `A8Support` has public fields and `const` constructors, so a later field would be a signature change under RFC 0009 section 2.4; its two fields are the whole rule. `A8Path` is `#[non_exhaustive]`. |
| `Format::is_integer`, `A8Support::path` | new `const fn`s | New inherent functions change no existing signature. |
| `copy_compatible` | `MockHost`/`VkHost` rule | It accepts copies the old rule refused, and refuses nothing the old rule accepted. |
| Integer clear and blend alpha forms | documentation of existing methods and types | No signature changes. `VkHost`'s `"integer colour clear"` row goes; the conversion replaces it. |
| `HostGpu` | unchanged | `FROZEN_REQUIRED` stays at 63 and the 21 defaults are unchanged. `tests/growth.rs` gains one assertion: both presets report `A8Support::NONE`. |
| Trace schema | unchanged | Texture calls are outside the schema (`RecordingHost` answers `Unrecordable`); no record names a format. |
| Conformance | one new contract case (F1), A8 rows later (F2a, F2b) | Row sizing, copy groups and named usage refusals for the new formats. The A8 rows take each texture's expected path from `features().a8.path(desc)`, as RFC 0009's oracle takes a group's behaviour from its flag. |

## 5. `A8_UNORM` on Vulkan

### 5.1 Native A8: Vulkan 1.4 core, or `VK_KHR_maintenance5`

Vulkan has an alpha-only format. From the Vulkan specification and
reference pages (latest registry):

- `VkFormat`: "`VK_FORMAT_A8_UNORM` specifies a one-component, 8-bit
  unsigned normalized format that has a single 8-bit A component."
  `VK_FORMAT_A8_UNORM` (1000470001) is provided by `VK_VERSION_1_4`, and
  `VK_FORMAT_A8_UNORM_KHR` is its alias.
- `VK_KHR_maintenance5` lists "A new `VK_FORMAT_A8_UNORM_KHR` format", and
  under Promotion to Vulkan 1.4: "Functionality in this extension is
  included in core Vulkan 1.4 with the KHR suffix omitted."
- `VkPhysicalDeviceMaintenance5Features`: "`maintenance5` indicates that
  the implementation supports ... The ability to expose support for the
  optional format `VK_FORMAT_A8_UNORM`."

The format is therefore gated twice: by the `maintenance5` feature (through
the extension on a 1.3 device, or core on 1.4), and by the format's own
properties for each usage (`vkGetPhysicalDeviceFormatProperties` for the
features, `vkGetPhysicalDeviceImageFormatProperties` for an image's usage,
type and sample count). Its semantics are D3D12's in every path this RFC
needs:

- **Reads.** Conversion to RGBA fills the missing R, G and B with 0, so a
  fetch or sample returns `(0, 0, 0, a)`.
- **Border colour.** The sampling chapter's Border Replacement table has a
  "Single component alpha format" row: `[0, 0, 0, Ba]`. The view's swizzle
  is the identity, so the opaque-black poison rule (section 5.2) does not
  apply.
- **Attachment.** The attachment stores the fragment output's alpha.
  Blending uses the alpha factors and operation.
- **Clear.** A `VkClearColorValue` maps its four elements to R, G, B and A in
  order, so an A8 clear stores `float32[3]`.
- **Copies.** One byte per texel, to and from buffers and to other
  `A8_UNORM` images (section 5.2: not to `R8_UNORM`).

At design time `vulkaninfo --show-formats` (Vulkan SDK 1.4.363) was run on
this workstation. On all three AMD devices (RX 7900 XTX and RX 7900 XT on
driver 26.11.2, the integrated GPU on 26.7.1), it listed
`VK_KHR_maintenance5` with `maintenance5 = true`, plus `borderColorSwizzle`
and `borderColorSwizzleFromImage`. The optimal-tiling features of
`FORMAT_A8_UNORM` on both RX 7900 cards are:

```
SAMPLED_IMAGE, STORAGE_IMAGE, COLOR_ATTACHMENT, COLOR_ATTACHMENT_BLEND,
BLIT_SRC, BLIT_DST, SAMPLED_IMAGE_FILTER_LINEAR, TRANSFER_SRC, TRANSFER_DST,
SAMPLED_IMAGE_FILTER_MINMAX, STORAGE_READ_WITHOUT_FORMAT,
STORAGE_WRITE_WITHOUT_FORMAT, HOST_IMAGE_TRANSFER, COPY_IMAGE_INDIRECT_DST
```

That is the same set as `R8_UNORM`'s on those devices. This is a design
input, not evidence. F2a's evidence queries each device through `VkHost`
and prints the rule it reports (section 10.2), so nothing assumes the
result. Lavapipe (CI) and RADV (V8) are unverified. `ash` 0.38, the
workspace's version, has `vk::Format::A8_UNORM_KHR` and
`PhysicalDeviceMaintenance5FeaturesKHR`, so no Cargo change is needed.

### 5.2 The fallback, the identity-swizzle rule and the alpha class

Where a texture cannot be native, `R8_UNORM` stores the alpha byte, and a
component mapping of `(ZERO, ZERO, ZERO, R)` turns it into `(0, 0, 0, a)`.
Vulkan allows that mapping only on sampled views. The specification
requires the identity swizzle everywhere else this RFC would need it:

- `VUID-VkRenderingInfo-colorAttachmentCount-09479` (dynamic rendering,
  `VkHost`'s render path): "If `colorAttachmentCount` is not 0 and the
  `imageView` member of an element of `pColorAttachments` is not
  `VK_NULL_HANDLE`, that `imageView` must have been created with the
  identity swizzle."
- `VUID-VkFramebufferCreateInfo-pAttachments-00884` (render-pass
  framebuffers): "each element of `pAttachments` must have been created
  with the identity swizzle".
- `VUID-VkWriteDescriptorSet-descriptorType-00336`: "If `descriptorType` is
  `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE` or
  `VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT`, the `imageView` member of each
  element of `pImageInfo` must have been created with the identity
  swizzle." `VkHost` holds every storage or input-attachment descriptor it
  writes, through any mechanism, to the same rule.
- The sampling chapter's Component Swizzle section: "If the border color is
  one of the `VK_BORDER_COLOR_*_OPAQUE_BLACK` enums and the
  `VkComponentSwizzle` is not the identity swizzle for all components, the
  value of the texel after swizzle is poison." Its Instruction/Sampler/Image
  View Validation list makes the same case poison unless
  `borderColorSwizzleFromImage` is enabled or a sampler names the view's
  mapping.

A8 and R8 also cannot share an image or a copy:

- **Format Compatibility Classes:** "Uncompressed color formats are
  compatible with each other if they occupy the same number of bits per
  texel block as long as neither or both are alpha formats (e.g.,
  `VK_FORMAT_A8_UNORM`)". `VK_FORMAT_A8_UNORM` is alone in the "8-bit alpha"
  class. A mutable `R8_UNORM` image therefore cannot have an A8 view, or
  the reverse (`VUID-VkImageViewCreateInfo-image-01761`).
- **Size Compatibility:** "Color formats with the same texel block size are
  considered size-compatible as long as neither or both are alpha formats".
  `vkCmdCopyImage` requires size-compatible formats
  (`VUID-vkCmdCopyImage-srcImage-01548`), so an `A8_UNORM` image and an
  `R8_UNORM` image cannot be copied into each other directly. Conversely,
  non-alpha 64-bit (8 B) and 128-bit (16 B) 4×4 BC formats and 1×1 colour
  formats are size-compatible under Vulkan 1.3 and require no new
  `VkImageCreateFlags` for `vkCmdCopyImage` (though partial-block tail mips
  route through staging to satisfy `VUID-vkCmdCopyImage-dstOffset-00150`/`00151`,
  section 6.7).

So the fallback keeps the identity view for attachments and clears, uses the
swizzled view only for sampled reads, moves alpha into R itself for clears
and render-target writes, and refuses what an identity `R8_UNORM` cannot
express (section 7). A copy between a native and a fallback A8 texture goes
through a buffer (section 6.7).

### 5.3 Where the semantics live

A route-only workaround, whether record and refuse or a private A8 emulation in
the route, would leave Gantry stale. Its `Format` and `VkHost` surface
would lag behind what callers need, and the external host runtime would carry
host semantics as a compatibility layer that `VkHost`'s tests never see and a
second consumer of the API would have to rebuild. The format's semantics, both
A8 paths and every remap therefore belong in Gantry: the neutral API states
them (section 4) and `VkHost` implements and proves them (sections 6, 7 and
10). The external host route consumes them. It maps DXGI 65 to `A8Unorm`, reads
`features().a8`, and passes clears, blend state and shaders through
unchanged on both paths. For a texture the fallback carries, it also refuses
the fallback's shapes at the D3D12 call that makes them (section 8). This is
the host side as the contract, not a route workaround.

An external host runtime is separate from this repository and outside its
release checklist. That does not move host semantics into it.
Generic format support (the `Format` variants, the A8 container, swizzle,
clear and export conventions, the `VkHost` mapping and its tests) stays in
Gantry. Only the external host route, its DXGI map and its pipeline
translation, lives outside Gantry and consumes the host contract.

### 5.4 Options

| Option | Exact? | Verdict |
|---|---|---|
| **Native `VK_FORMAT_A8_UNORM`** | Yes, for every usage the device's format features cover: reads, filtering, every border colour, attachment writes, blending, clears, copies, storage and multisampling. Nothing is remapped. | **Chosen for every A8 texture whose usage the native format supports.** |
| **`R8_UNORM` + swizzle fallback, in `VkHost`** | Yes for reads, clears, render-target writes and copies, checked against native by the dual-path oracle (10.3). The host refuses blending, storage, input attachments and multisampling by name (7.5). The route refuses an opaque-black border paired with a fallback view (8.4). | **Chosen for an A8 texture whose usage native cannot carry and the fallback can.** The host reports the rule in `A8Support`. |
| `R8G8B8A8_UNORM` replication | No. A buffer copy moves one byte per texel in D3D12 and four here, so row pitches and sizes differ and every buffer copy needs a conversion pass. It also uses four times the memory (33 MB for the 3840x2160 target instead of 8 MB). | Rejected. |
| Record in the route, refuse at first use | Not support at all, and it leaves Gantry stale (5.3). | Rejected by the owner. |
| A substitute for a missing usage of another format (for example a float format for `R16G16_UNORM`) | No: different bits, conversions and copies. | Rejected for every format: exact or refused (section 2). |

## 6. `VkHost` mapping

### 6.1 Formats

| Neutral | Vulkan | Slice |
|---|---|---|
| `R32G32Float` | `VK_FORMAT_R32G32_SFLOAT` | F1 |
| `R16G16Unorm` | `VK_FORMAT_R16G16_UNORM` | F1 |
| `R8Uint` | `VK_FORMAT_R8_UINT` | F1 |
| `A8Unorm`, native path | `VK_FORMAT_A8_UNORM` (`_KHR` through the extension) | F2a |
| `A8Unorm`, fallback path | `VK_FORMAT_R8_UNORM` + section 7 | F2b |

Until F2a, `VkHost` reports `A8Support::NONE`, and `create_texture` refuses
every `A8Unorm` texture.

### 6.2 The A8 rule `VkHost` reports

`VkHost` computes `A8Support` once, at construction:

- **`native`.** This stays `TextureUsage::NONE` unless `maintenance5` is
  enabled. When it is, each usage is set when the A8 format's optimal-tiling
  features (`vkGetPhysicalDeviceFormatProperties`) carry it:

  | Usage | Required features |
  |---|---|
  | `sampled` | `SAMPLED_IMAGE` and `SAMPLED_IMAGE_FILTER_LINEAR` (a slot's view may meet a bilinear sampler, section 6.4) |
  | `render_target` | `COLOR_ATTACHMENT` |
  | `unordered_access` | `STORAGE_IMAGE` |
  | `copy_source` | `TRANSFER_SRC` |
  | `copy_dest` | `TRANSFER_DST` |
  | `depth_stencil` | never |

  `maintenance5` is enabled as follows. `Context` queries
  `VkPhysicalDeviceMaintenance5FeaturesKHR` into the queried set. When the
  device lists `VK_KHR_maintenance5`, `Context` enables the extension and
  the feature from a fresh struct, flag by flag (the CONTRIBUTING.md invariant),
  and records `maintenance5` in its own `Features`. That is the host crate's
  `Context::features`, not the API's. `VkHost` keeps its 1.3 API version. A
  device that offered the feature only through 1.4 core would need
  `VkPhysicalDeviceVulkan14Features` and a 1.4 API version instead. That is
  the same feature bit, and F2a records whether any surveyed device needs
  it.
- **`fallback`.** Set (from F2b) when some texture within
  `FALLBACK_USAGE` would not be native, that is, when `native` does not
  cover all of `FALLBACK_USAGE`. Vulkan's required-format table gives
  `R8_UNORM` sampling, linear filtering, colour attachment, blending and
  transfer on every device, so the fallback needs no device check. On a
  device whose native A8 covers every usage, `fallback` is false: no texture
  could take it.

`create_texture` applies `features().a8.path(desc)`:

- `Native` creates an `A8_UNORM` image.
- `Fallback` creates an `R8_UNORM` image.
- `None` is refused with section 6.3's usage name for the first usage
  neither path carries, or with `"a8 multisampling"` for a multisampled
  texture the native path does not carry.

Then `vkGetPhysicalDeviceImageFormatProperties` answers for the chosen
format with the exact usage, type, extent and sample count, as for every
format. A refusal there stays a refusal (`OutOfRange`,
`"texture sample count"`), never a switch to the other path. The texture
remembers its path, and every view, clear, pass, pipeline variant and copy
of it follows that path.

**Test hook.** A `VkHost`-specific construction option, not a `HostGpu`
method (like `image_slot`), takes `A8Path`-limiting values. `Auto` is the
rule above. `Fallback` makes `native` `NONE` and `fallback` true.
`NativeOnly(usage)` intersects `native` with `usage`, to imitate a device
whose native A8 lacks some usages, so mixed hosts are testable on one
machine. The reported `A8Support` is always the rule the host applies, so
the field never misstates a path. The demo switch is
`--a8 native|fallback|both|mixed` (section 10.3). The neutral `Format` API
does not change for it.

### 6.3 Textures, views and named usage refusals

Creation is an optimal image from the shared allocator, after the format
checks. No new format joins `srgb_partner`, so none is `MUTABLE_FORMAT`.

From F1, for every format with a mapping, `create_texture` checks each
requested usage against the format's optimal-tiling features before
`vkGetPhysicalDeviceImageFormatProperties`, in a fixed order: sampled,
render target, depth stencil, storage, copy source, copy destination. The
depth-stencil row sits between render target and storage, so a depth
format's missing depth attachment is named before its storage or copy
support; a colour format asked for depth usage is refused earlier, by the
depth-usage rule. The first one the device lacks is refused as
`Unsupported("texture format usage: <Format> <usage>")`, for example
`"texture format usage: R16G16Unorm storage"`. The reasons are
`&'static str`: a `macro_rules!` table builds one literal per (variant,
usage) with `concat!` and `stringify!`, so nothing allocates.

(#328) One exception to "the format's own features answer": a texture in
one half of an sRGB/linear pair (`srgb_partner`) takes a usage that only a
*view* exercises from the other half. D3D12 lets a texture created in an
sRGB format carry the unordered-access flag, because its UAV is in the
linear format, and Vulkan has no storage on sRGB formats. For sampled,
render target and storage, a feature the texture's own format lacks and its
partner has counts as carried
(`textures::check_format_usage_via_partner`); the copy usages act on the
image itself and are never borrowed, and the refusal still names the
texture's own format (`"texture format usage: Bc1UnormSrgb storage"` when the
partner lacks it too). The image is created with `MUTABLE_FORMAT`, a
`VkImageFormatListCreateInfo` of exactly the pair, and `EXTENDED_USAGE` only
when a usage is borrowed, and the image-format query carries the same flags
and list (`vkGetPhysicalDeviceImageFormatProperties2`). This is still no
other format tried for the *image*: its format is the one the caller named.
A view keeps the usages its own format supports (`view_usage`), so the
linear view of such a texture binds a storage slot and the sRGB view does
not; a storage record (`Descriptor::Texture` in a UAV heap, or
`Descriptor::StorageTexture`) of an sRGB-format view is
`InvalidArgument("storage view in an sRGB format")` on both hosts, as D3D12
refuses an sRGB UAV. If the image-format query of an extended image fails
with `ERROR_FORMAT_NOT_SUPPORTED` (a driver that will not extend the usage to
the partner's view), the refusal is the usage the format's own features lack,
by name (`"texture format usage: R8G8B8A8UnormSrgb storage"`), not
`"texture format"` (`textures::image_query_error`). A view of an image whose
usages the view's own format cannot exercise at all (a texture of storage and
copies only, viewed in its sRGB format) is `Unsupported("view format")` on
`VkHost`, as it already is for a copy-only texture; `MockHost` keeps no view
usage and makes the view.

`"texture format"` stays the answer for a variant the host has no mapping
for at all. `ERROR_FORMAT_NOT_SUPPORTED` from the image-format query of an
image that is not extended, once every feature is present, also keeps
`"texture format"`. For `A8Unorm`, the
usage name is the first usage that neither `native` nor the fallback can
carry.

`R8_UINT`'s render target allows unordered access. The measured devices give
all four formats `STORAGE_IMAGE`, so the observed resources are accepted;
a device without it refuses them by that usage's name.

Views use the existing checks. A view's format must equal the texture's
(section 4.2 does not widen views), so an `A8Unorm` view of an `R8Unorm`
texture is `"view format is incompatible with the texture"`, as D3D12
refuses it, on both paths. A view of a native A8 texture is an `A8_UNORM`
`VkImageView`. A view of a fallback texture is an identity `R8_UNORM` one,
plus section 7.1's sampled view.

### 6.4 Image slots (RFC 0005)

`image_slot(view)` accepts float-class formats, so `R32G32Float`,
`R16G16Unorm` and `A8Unorm` views enter the set. `R8Uint` is refused
(`"texture slot format"`), because RFC 0005's image array is
`OpTypeImage %float` (section 11). A shader picks its sampler at run time
(RFC 0005 section 4.6), so any S# the host accepts may filter a slot's view.
F1 therefore adds one row: a view whose format lacks
`SAMPLED_IMAGE_FILTER_LINEAR` is refused (`"texture slot filter"`). The
three float-class formats, native A8 and `R8_UNORM` all have that feature on
the measured devices, and a native A8 `sampled` usage already requires it
(6.2).

- **Native texture:** the slot writes the view's own `VkImageView`, with an
  identity swizzle, and it returns `(0, 0, 0, a)`.
- **Fallback texture:** the slot writes the view's swizzled `VkImageView`
  (section 7.1).

### 6.5 Render targets, the fragment output and A8 pipeline variants

The pass and pipeline rows are unchanged: `COLOR_ATTACHMENT` for the
target, and `COLOR_ATTACHMENT_BLEND` when the target blends
(`"render target blend"`). `R8_UINT` has no blend feature, and D3D12 does
not blend an integer target either.

Vulkan writes an attachment from the fragment output at its location: the
output's numeric class must match the format's, and a component the output
does not have is undefined. F1 extends `shaders::Module::scan` to read each
`Output` variable's `Location`, its component type and its component count.
`create_graphics_pipeline` then refuses `"render target output"` when the
output at a render target's location has:

- an integer class that differs from the format's: a float output at
  `R8Uint`, a signed-integer output at `R8Uint`, or an integer output at a
  float format;
- fewer components than the format writes: one for `R8Uint`, two for
  `R32G32Float` and `R16G16Unorm`, and four for `A8Unorm`, whose stored
  value is component 3.

A target with no output at its location keeps today's behaviour. That is a
question for every format, not for these four.

A neutral pipeline names `A8Unorm` for a target, not a path. Its Vulkan
pipeline's attachment format is `A8_UNORM` at a native target and
`R8_UNORM`, with section 7.3's wrapper, at a fallback one. One pass can
attach a native A8 view at one location and a fallback A8 view at another:
on a mixed host a render-target-only texture can be native while a sampled
render target falls back. `VkHost` therefore builds, at
`create_graphics_pipeline`, one variant for each allowed **combination of
per-attachment paths**:

- A colour target that is not `A8Unorm` has no path. Its attachment format
  is the same in every variant.
- Each `A8Unorm` target is native or fallback. A native target needs
  `a8.native.render_target`. A fallback target needs `a8.fallback`, since
  `render_target` is in `FALLBACK_USAGE`.
- Blending is restricted per attachment. A combination that puts the
  fallback path at a target that blends is not built. A native A8 target
  may blend, and a non-A8 target keeps the existing blend rows.

The host builds every combination its `A8Support` allows, at most 2^N for N
`A8Unorm` targets. From F2b every host has at least one path for an A8
render target, so only blending can leave a pipeline with none. If it does,
creation is refused (`"a8 blending"`). On the development devices only the
all-native combination exists. A host with both paths is a mixed host and
has every combination its rule allows. F2b's `NativeOnly` hook produces one
on demand, which makes this testable.

A draw uses the variant whose per-attachment formats match the open pass.
Each A8 attachment's format is its texture's path, so the pass names one
combination. The existing "pass formats are the pipeline's" row compares
each attachment: a non-A8 location by format, as today, and an A8 location
by path. A variant that has native at a location never matches a pass that
attaches a fallback view there, nor the reverse. A pass that attaches a
fallback A8 view at a location the pipeline blends has no variant, and the
draw is refused (`"a8 blending"`).

### 6.6 Clears and blending

A float clear passes the neutral colour unchanged. On a native A8 texture
Vulkan's clear stores element 3, both in the one-attachment instance outside
a pass and through `vkCmdClearAttachments` inside one (#184's rows are
unchanged). A fallback texture remaps (section 7.2). An integer clear
(`R8Uint`, `R32Uint`) uses the `ClearColorValue` `uint32` member, converted
by section 4.3's rule on the host before recording, so the value is always
inside the format's range.

Blending maps as today: the same factor and operation for colour and alpha.
On a native `A8Unorm` target only the alpha triplet acts, and Vulkan's alpha
forms are section 4.4's: `SRC_COLOR` and `SRC_ALPHA` give As, `DST_COLOR`
gives Ad, and the `ONE_MINUS_*` factors give one minus those. Every neutral
factor and all five operations are exact on native A8.

### 6.7 Copies

Buffer/texture copies use each format's texel size: 8, 4, 1 and 1 bytes, on
either A8 path. The existing rows hold unchanged: a row pitch that is whole
texels, a buffer offset aligned to the texel (8 bytes for `R32G32Float`), and
a slice pitch of whole rows. D3D12's 256-byte pitch and 512-byte placement
alignments meet all three.

Texture copies take `copy_compatible` (section 4.2) and record
`vkCmdCopyImage` between size-compatible formats, with two exceptions that
route through a host-owned device-local staging buffer (`vkCmdCopyImageToBuffer`,
a `COPY` buffer barrier, and `vkCmdCopyBufferToImage`, retired against the
submission):

1. An `A8Unorm` -> `A8Unorm` copy between a native and a fallback texture cannot
   use `vkCmdCopyImage` (section 5.2). Both images hold the alpha byte, so the
   staging copy is byte-identical. Only a mixed host can meet this case.
2. (#509) A compressed <-> uncompressed copy touching any partial-block region
   — tail mips (`2×2`, `1×1`) or non-multiple-of-4 edge blocks (`6×6`, `3×3`) —
   would violate `VUID-vkCmdCopyImage-dstOffset-00150`/`00151` on direct
   `vkCmdCopyImage` (`0 + 1 * 4 > 2`) or risk driver block-division quirks.
   Block-aligned regions fitting within `dst` mip bounds stay on the direct
   `vkCmdCopyImage` fast path (`block_staging_plan` returns `None`); partial-block
   regions clamp the compressed `imageExtent` to the destination mip edge so row
   packing and byte layout match identically.

### 6.8 Descriptor records

A T# in a shader-visible heap is built by `texture::image_words` from the
view: word 0 is the image slot, then the mip extent, `RESOURCE_LEVEL`,
identity `DST_SEL`, one level, `TYPE` 9 and `FORMAT` 0. It is unchanged for
every new format and both A8 paths. The slot's `VkImageView` carries the
format and, for a fallback texture, the swizzle.

## 7. The fallback path (`VkHost`, F2b)

This section is the complete design for an `A8Unorm` texture whose path is
`Fallback`. All of it lives in `VkHost`; nothing reaches the neutral API,
and the route does no remap.

### 7.1 Storage and views

The texture is an `R8_UNORM` image whose byte is the alpha, created only
with usages inside `FALLBACK_USAGE` and one sample (6.2). Each neutral view
keeps its identity `VkImageView` for attachments and clears
(`VUID-VkRenderingInfo-colorAttachmentCount-09479`). `image_slot` creates a
second `VkImageView` over the same subresources with components
`(ZERO, ZERO, ZERO, R)` and writes that one into the slot. The slot owns
it, and it is destroyed with the view, or with its texture.

### 7.2 Clears

A clear stores the colour's alpha in R: the host records
`(c[3], 0, 0, 0)`. That covers the one-attachment instance outside a pass,
`vkCmdClearAttachments` inside one, and a `ColorAttachment` clear load.

### 7.3 The export wrapper, in `VkHost`

A pipeline variant (6.5) with at least one fallback location uses a
fragment module that `VkHost` rewrites at each **fallback** `A8Unorm`
location N, in `vkhost/shaders.rs`, which already reads modules without a
SPIR-V crate. Native A8 locations and non-A8 locations are left untouched:
in a mixed variant with native at location 0 and fallback at location 1,
only location 1 is rewritten. The wrapper is built per fallback-location
set, one module per pipeline variant; the all-native variant uses the
module unchanged. At each fallback location N:

1. The `Output` variable at location N must be a `vec4` of `f32`, not in a
   block or an array (`"render target output"` otherwise). It becomes a
   `Private` variable. Its pointee value type `%T` is kept, but its pointer
   type changes from `OpTypePointer Output %T` to
   `OpTypePointer Private %T`, and so does every pointer derived from it.
   The wrapper retypes, one instruction at a time:
   - the `OpVariable`, whose result type and storage class become
     `Private`;
   - every `OpAccessChain` and `OpInBoundsAccessChain` whose base is the
     variable or another such chain. Its result type becomes the `Private`
     pointer to the same element type.

   `OpLoad`, `OpStore` and `OpCopyMemory` take those ids as their pointer
   operands, so after the retype every such operand is a `Private` pointer.
   The values they load and store keep their types. The wrapper adds
   any `Private` pointer type the module lacks. It never edits a shared
   `Output` pointer type, because other outputs, native A8 locations
   included, still use it. The variable also loses its `Location`
   decoration, which Vulkan does not allow on a `Private` variable; step 2's
   new output carries it. Any other instruction in a function that uses a
   pointer into the variable, such as an `OpFunctionCall` argument or
   `OpCopyObject`, is refused (`"render target output"`). The shader's
   functions keep their value logic, and no `Output` pointer to the
   original variable remains.
2. A new `Output` `vec4` variable decorated `Location N` is added. How the
   entry point's interface changes depends on the module's SPIR-V version,
   read from the header:
   - **SPIR-V 1.4 and later**, the live path: the repository's emitted
     shaders are SPIR-V 1.6. From 1.4 the interface lists every global
     variable the entry point's call tree references, in every storage
     class. The original variable, now `Private`, is still accessed by the
     shader and by step 3, so it **stays** in `OpEntryPoint`'s interface,
     and the new output is added to it. The interface lists both; the
     original entry is not replaced.
   - **Before SPIR-V 1.4**, the interface lists only `Input` and `Output`
     variables, so the new output replaces the original entry and the
     `Private` variable is not listed.
3. Before every `OpReturn` of the entry point function, the wrapper loads
   the private value `v` and stores `(v.w, 0, 0, v.w)` into the new output,
   so the fallback location's R write is `v`'s component 3. A discarding
   exit (`OpKill`, `OpTerminateInvocation`) writes nothing, as before.

The rewritten module goes through the same scan, check and validation layer
as any other. A unit test wraps modules that write the output whole,
through an access chain to one component, and by `OpCopyMemory`. It then
scans each wrapped module and asserts:

- the original variable's storage class and pointer type are `Private`, and
  it has no `Location` decoration;
- every access chain rooted at it has a `Private` result type, and every
  `OpLoad`, `OpStore` and `OpCopyMemory` pointer operand into it is a
  `Private` pointer, so no `Output` pointer to it remains;
- for a 1.4+ module, `OpEntryPoint`'s interface lists both the `Private`
  variable and the new output (the project's interface-global invariant). For
  a module before 1.4 it lists the new output and not the `Private`
  variable.

A wrapped 1.6 module passes the validation layer, with 0 errors, when its
variant is created in 10.3's runs.

The wrapper is in `VkHost`, not in the route's pipeline translation, for
three reasons:

- The neutral contract for `A8Unorm` stays one contract. A module written
  for D3D12's semantics is correct on every host and on both paths.
- `VkHost`'s tests and the dual-path oracle see the remap.
- A second consumer of the API inherits it without rebuilding it.

### 7.4 Copies

Byte-identical to the native path: one byte per texel, the same rows. A copy
to or from a native A8 texture goes through a buffer (6.7). The oracle
compares copies (section 10.3).

### 7.5 Named refusals

Each is checked before anything is recorded. Because the path follows from
the usage, a shape the fallback cannot carry is refused at the earliest
call that shows it.

| Shape | Refusal | Why identity `R8_UNORM` cannot express it |
|---|---|---|
| A fallback A8 render target with blending enabled | `"a8 blending"`, at `create_graphics_pipeline` when blending leaves the pipeline no path combination (6.5), else at the draw that attaches a fallback view at a location the pipeline blends | The `R8_UNORM` attachment blends its R channel with the colour factors. The fallback contract does not claim that equals D3D12's alpha blend. |
| An A8 texture with `unordered_access` that native cannot carry | `"texture format usage: A8Unorm storage"` at `create_texture` | `unordered_access` is not in `FALLBACK_USAGE`. `VUID-...-00336` requires the identity swizzle on a storage descriptor, so a storage read would return `(r, 0, 0, 1)` and a store would write component 0. |
| An A8 view as an input attachment | `"a8 input attachment"` | `VUID-...-00336` again. `HostGpu` has no input attachments today (no local read and no usage flag), so the row is the rule for the change that adds them. |
| A multisampled A8 texture that native cannot carry | `"a8 multisampling"` at `create_texture` | No oracle reaches it: RFC 0005 cannot read a multisampled image, and `HostGpu` has no resolve. A resolve added later is shown exact against native A8, or the refusal stays. |

**The opaque-black border is not a host refusal.** A sampler meets a view
at run time (RFC 0005 section 4.6), so `VkHost` cannot tell whether an
opaque-black sampler will ever sample a fallback A8 view. Refusing every
opaque-black sampler on a fallback-capable host would refuse pairings that
are exact. The owner decided that the route refuses the pairing instead
(section 8.4). The host's part is the contract and a defined result:

- `A8Path::Fallback`'s documentation states the difference: an
  opaque-black border sample of a fallback view returns `(0, 0, 0, 0)`,
  where native returns `(0, 0, 0, 1)`.
- Today the neutral sampler has no border colour and every border mode is
  `"sampler border colour"`, so no border sample happens. The growth that
  adds border colours enables `borderColorSwizzle` and
  `borderColorSwizzleFromImage` where the device offers them (all three
  measured devices do). (RFC 0012 SX3, #283: `Context` now does, through
  `VK_EXT_border_color_swizzle`, and records both in
  `context::Features::{border_color_swizzle, border_color_swizzle_from_image}`.) With both enabled the result is defined: the
  swizzle applies to the border and gives `(0, 0, 0, Br) = (0, 0, 0, 0)`.
  Without `borderColorSwizzleFromImage` the Component Swizzle text makes the
  sample poison. On such a device a pairing the route misses is undefined,
  not merely different; the route's check (8.4) is the guard either way.
- Native A8 opaque-black borders are exact (`[0, 0, 0, Ba]`, an identity
  view) and are never refused.

**Residual risk, stated plainly.** If the route misses a pairing of a
fallback A8 view with an opaque-black sampler, the host samples it and the
result differs from native, silently: alpha 0 instead of 1 at the border.
The route owns that check (8.4), and its tests are the only guard.

Transparent-black and opaque-white borders match native on the fallback:
`(0, 0, 0, 0)` and `(0, 0, 0, 1)`. The same border-colour growth enables
them on both paths.

## 8. External host route obligations

These apply to the downstream host route integration (F3). They were observed against the
route design as of G6-c3. Because the route lives in an external host runtime, this section
names its interface obligations rather than its code. This RFC changes none of it.

### 8.1 The format map (c3)

The route's map from a DXGI format to a neutral one gains:

| DXGI | Neutral |
|---|---|
| 15, 16 | `R32G32Float` (typeless 15 takes its float member, as 1, 9, 27 and 33 do) |
| 35 | `R16G16Unorm` |
| 62 | `R8Uint` |
| 65 | `A8Unorm` |

Typeless 33 stays `R16G16Float` and 60 stays `R8Unorm`. A typeless resource
viewed under another member of its group is a cast (section 11), which the
neutral view rule refuses as before. The four observed resources are typed.
None of the four formats needs one of the route's render-target stand-ins
(formats a PC GPU does not render to): each one is native. The route adds
no new stand-in for any format (section 2).

### 8.2 Layout and uploads

The four formats' console elements are 8, 4, 1 and 1 bytes, equal to
`bytes_per_pixel`, so the route's texel-size check passes. An A8 element is
laid out as the 8-bit element it is in console memory. The observed
resources are render targets, which the route does not upload. A
sampled-only texture in one of these formats is uploaded from its console
layout with the format's element size, through the same path as `R8Unorm`
or `R16G16Float`. That is the same on both A8 paths.

### 8.3 Consuming the A8 rule

The route reads `features().a8` once, when it opens the host, and logs it
with the host's other reports. For each A8 resource it computes
`features().a8.path(desc)` before creating it and logs the path with the
resource:

| Path | The route |
|---|---|
| `Native` | Maps the resource, its clears, blend state and shaders as below. No remap and no extra refusal. |
| `Fallback` | The same mapping, again with no remap, because `VkHost` does the clear and export remaps. It also refuses the fallback's shapes at the D3D12 call that makes them, with the host's reasons, so a run's stop names the title's call: a pipeline that blends an A8 target at the draw that attaches a fallback A8 view to that target (`a8 blending`). The host would refuse it anyway; the route reports it earlier. |
| `None` | Refuses the resource at creation with the host's usage name (`texture format usage: A8Unorm <usage>`) or `a8 multisampling`. |

### 8.4 The opaque-black pairing check (owned by the route)

A fallback A8 view sampled with an opaque-black border returns
`(0, 0, 0, 0)` where D3D12 returns `(0, 0, 0, 1)` (section 7.5). The host
cannot see which sampler meets which view, so it does not refuse. The route
can see what a draw or dispatch makes reachable, so it refuses the pairing.
A native A8 view with an opaque-black border is exact and is never refused.

**What the route knows.** For every mirrored texture, its path, from
`features().a8.path(desc)` (8.3). For every slot of every title heap, the
record it last translated: a view (with its texture) or a sampler (with the
title's border colour and address modes). For every root signature, its
static samplers. For every recording, the root signature and the tables
bound when each draw or dispatch is recorded.

**The check.** A translated shader reaches T#s and S#s only through the
bound signature's tables and its static samplers. That is RFC 0008's
addressing: root descriptors are buffers, and the route passes no
descriptor through root constants. The route therefore computes, at each
draw and dispatch, the reachable set: every record in every range of every
bound table, plus the signature's static samplers. It refuses the call with
`a8 fallback opaque black border` when both of these hold:

- the set holds a view of a texture whose path is `Fallback`;
- the set holds a sampler whose border colour is opaque black and which has
  at least one `Border` address mode (only those can produce a border
  sample).

The refusal happens before the route makes any host call for that draw or
dispatch.

**Sound before precise.** Co-reachability is a superset of the pairs a
shader actually samples, so the check may refuse a draw whose shader never
combines the two. That is the safe direction. A finer check, the pairs the
translator can prove from each sample instruction's T# and S# sources, may
replace co-reachability only for a shader whose every sample instruction
has a proven pair. When any pair is unproven, co-reachability stays.

**When records change.** D3D12 lets a title rewrite a descriptor after
recording and before execution. The route runs the same check again at
`ExecuteCommandLists`, over the records each recorded range holds then.
These are the moments at which `VkHost` already re-checks a bound range's
records (`Locked::live`). A rewrite that creates the pairing is refused at
submission, by name.

**When it is live.** Today the neutral sampler has no border colour, and
every border mode is refused (`"sampler border colour"`), so no border
sample reaches the host. F3 still lands the check and its device-free tests
now, against the title's own sampler records, which carry the border colour.
The check is then live the day the border-colour growth lands, and that
growth's slice adds the device run (10.4).

**Tests (F3, device-free route tests).**

1. A fallback A8 view and an opaque-black `Border` sampler in ranges bound
   to one draw: refused by name, and no host call is made for that draw.
2. The same with a native A8 view: accepted.
3. A fallback A8 view with a transparent-black or opaque-white border, and
   with an opaque-black sampler that has no `Border` address mode:
   accepted.
4. A fallback view and an opaque-black sampler bound to two different
   draws: accepted.
5. An opaque-black static sampler in the signature with a fallback view in
   a table: refused. The same at a dispatch: refused.
6. A slot rewritten after recording, to a fallback view or to an
   opaque-black sampler: refused at `ExecuteCommandLists`, by name.

**Residual risk.** If the route misses a pairing, the host samples it, and
the fallback returns alpha 0 at the border where D3D12 returns 1, silently.
This covers a reachable path the route does not model, a descriptor that
reaches a shader by another way, or a rewrite it does not re-check. The
host's defined result (7.5) makes the miss deterministic, not detectable.
The route owns the check, and the tests above are the guard.

### 8.5 Clears, blend state and exports (c4)

- **Clears.** `ClearRenderTargetView` passes the title's four floats
  unchanged on both paths. `VkHost` stores A8's element 3, natively or by
  section 7.2's remap, and converts an integer target's floats (section
  4.3).
- **Blend state.** For an `A8_UNORM` target, the neutral `BlendState` is
  built from the D3D12 alpha triplet, because the colour factors do not act
  on A8, and a colour triplet that differs from the alpha one is not a
  "separate alpha blend" refusal there. The exact alpha-factor map for a
  native target:

  | D3D12 alpha factor | Neutral | Why exact on A8 |
  |---|---|---|
  | `ZERO`, `ONE` | `Zero`, `One` | |
  | `SRC_ALPHA`, `INV_SRC_ALPHA` | `SrcAlpha`, `OneMinusSrcAlpha` | |
  | `DEST_ALPHA`, `INV_DEST_ALPHA` | `DstColor`, `OneMinusDstColor` | section 4.4: the alpha form of `DstColor` is Ad |
  | `SRC_ALPHA_SAT` | `One` | its alpha form is 1 |
  | `BLEND_FACTOR`, `INV_BLEND_FACTOR`, `SRC1_*` | refused by name | the route's rule: pipeline state the neutral description cannot carry is refused at the draw (no neutral blend constant or dual source) |

  `BlendOpAlpha` maps one to one. The neutral `RenderTargetState` carries
  the D3D12 write mask (`ColorWriteMask`, #331: red 1, green 2, blue 4,
  alpha 8, default all four), so the route passes `RenderTargetWriteMask`
  through unchanged. A mask that includes alpha is a full write on A8. A mask
  without alpha writes nothing, and the neutral pipeline now states that:
  the `colorWriteMask` of the native `A8_UNORM` attachment and of the
  fallback's `R8_UNORM` attachment, whose byte is the alpha, is the same on
  both paths: every component when the mask has alpha (only the alpha bit has
  a channel, and an unmasked target keeps the mask it always had), none when
  it has not, so whether a pipeline needs `independentBlend` does not depend
  on the path. Other
  targets keep the route's pipeline-state rule unchanged. A fallback target
  refuses any enabled blend (8.3).
- **Exports.** The translated fragment module writes `SV_Target[n]` as a
  `vec4` in D3D12 component order, whatever export format the console
  pipeline used (a compressed 16-bit export is unpacked first). For an A8
  target that means alpha is in component 3, on both paths. For an
  `R8_UINT` target the output is an unsigned-integer type carrying the
  export's integer bits. `VkHost` refuses anything else by name
  (section 6.5) and applies the fallback's wrapper itself (section 7.3).

### 8.6 Descriptors

The route maps an SRV's format through the same DXGI map, so an A8 SRV
becomes an `A8Unorm` view whose slot returns `(0, 0, 0, a)` on both paths.
The route ignores the SRV's `Shader4ComponentMapping` today. That is correct
only for the default identity mapping, for every format, and it matters for
A8, where a non-default mapping reads `(0, 0, 0, a)` in another order. F3
refuses a non-default mapping by name (`shader view component mappings`). A
neutral mapping would be RFC 0009 growth (a new view-creation method),
designed when a run meets one. An `R8_UINT` SRV reaches `VkHost`'s
`"texture slot format"` (section 11).

### 8.7 The D3D12 leg

`D3d12Host` maps the four variants to DXGI 16, 35, 62 and 65 one to one and
reports every colour usage as native A8, so the D3D12 path through
`HostGpu` carries them too. Until it does, it answers `Unsupported` and
reports `A8Support::NONE`, as RFC 0009 requires of a host that does not
know a variant.

### 8.8 What changes in c3 and c4

- **c3.** The four `CreateResourceAtAddress` calls mirror their resources,
  and the local format bypass goes. The experimental run also skipped a
  second blocker: G6-c2's closed list executed again, which `VkHost` does
  not replay. That is a separate design this RFC does not touch. Until it
  lands, F3's run states whether that bypass is still in place. With both
  resolved, the expected stop moves back to #67, `DrawInstanced:
  unsupported: draws`, which is c4's.
- **c4.** Pipelines with these target formats use 8.5's blend and export
  rules. The synthetic card proof for c4 runs an A8 target on both paths:
  the fallback through `VkHost`'s hook (6.2). It shows that the route
  passes clears, blend state and exports through unchanged and that the
  fallback's refusals surface at the D3D12 call.

## 9. Slices, pin bump and approvals

| Slice | Status | Where | Content | Acceptance (besides section 10's evidence) |
|---|---|---|---|---|
| **F1** | Landed (#194) | Gantry | The four `Format` variants, `is_integer`, `copy_compatible`, the integer-clear and blend alpha-form documentation, `Features::a8`, `A8Support` and `A8Path` (`MockHost` every colour usage native, presets `NONE`), and `MockHost`. `VkHost`: `R32G32Float`, `R16G16Unorm` and `R8Uint` (section 6), named usage refusals for every mapped format (6.3), the integer clear in place of `"integer colour clear"`, `"texture slot filter"` and `"render target output"`. It reports `A8Support::NONE`. Also a new headless `formats` demo with `--vkhost` cases, added to `scripts/linux-validation.sh`, one conformance contract case, unit tests, and CONTRIBUTING.md and the README status table updated. | No format maps to a substitute. Every unsupported usage of the three formats is refused with its format and usage name. |
| **F2a** | Landed (#199) | Gantry | The native path: `maintenance5` device setup, `A8Support::native` (6.2) with `fallback` still false, the native mapping, the A8 output row, the rule printed by `probe` and `formats`, and native-only cases. | `path` decides every A8 texture. A texture native cannot carry is refused by usage name, not created another way. |
| **F2b** | Landed (#198) | Gantry | The fallback path (section 7) and its host refusals, `fallback` in the reported rule, `A8Path::Fallback`'s documented border difference, one pipeline variant per allowed per-attachment path combination (6.5), the cross-path copy (6.7), the test hook and `--a8` switch, the dual-path oracle with its simultaneous mixed-attachment draw (10.3), and the A8 conformance rows. | One path per image: no image has views of both paths. The oracle passes on Tier-1 devices for every comparable shape. Each host refusal, `"a8 blending"` included, is asserted by name. The host refuses no sampler for its border: no opaque-black row is added to `VkHost`. |
| **F3** | Downstream | External host runtime | The pin bump, section 8's mapping, rule consumption and refusals, the opaque-black pairing check (8.4), the c3 gate, and c4's blend and export rules on both paths. | No stand-in or fallback in the route. Every A8 resource's path is logged from `path`. The pairing check's six tests (8.4) pass. The `DEST_ALPHA` -> `DstColor` map and the `Shader4ComponentMapping` refusal are unit-tested. The integer clear rule is checked against the D3D12 path (12.3). |
| **Format Sweep** | Landed (#270) | Gantry | Expands `Format` from 21 to 62 variants (+27 standard 8/16/32-bit/packed uncompressed, +14 `BC1`–`BC7` block-compressed), adds `block_extent`/`block_bytes`/`is_signed_integer`/`is_signed_normalized`, `Features::texture_compression_bc` gating, 4x4 block-aligned copy validation (including non-multiple-of-4 mip tails), 6 sRGB view pairs, 18 typeless copy groups, and `Sint`/packed `Uint` clears (`OutputClass::Sint`). | Conformance case #31 passes on `MockHost` and `VkHost`; `formats --vkhost` validates all 62 format usages, uncompressed reads, `R32Sint` clears, and `BC1`–`BC7` `6x6 -> 3x3 -> 1x1` mip tails + sRGB views with `0` validation errors. |

Sequence:

1. The owner has decided this RFC's open points (section 12). This PR
   (#191) merges after a clean Codex review.
2. The orchestrator files F1, F2a and F2b as issues.
3. F1 merges, then F2a. No pin bump follows either: the run's first refused
   resource is an A8 target, and F3 should consume the whole contract,
   fallback included.
4. F2b merges at Gantry commit `S`, with the oracle passing on the
   development devices and the fallback's expected-value run on lavapipe.
5. The owner approves an external host runtime's pin change, because its rules
   require explicit approval for any Cargo edit.
6. F3's first commit moves the Gantry pin to `S` and nothing else, as
   the previous pin bump did. Its next commits carry the mapping and tests.
   The c3 run is recorded in the runtime's own issue ledger, the owner
   reviews it, and the branch merges into the runtime's integration branch.

There is one pin bump, to F2b's merge (owner decision 12.1). F1, F2a and
F2b all land in Gantry first. F3 is the pin, the mapping and the c3
title gate. The development devices carry every A8 usage natively, so F2a
alone would unblock the first frame. Waiting for F2b means the route is
built and tested against both paths the contract names, not only the path
the development machine happens to take.

## 10. Evidence

All readbacks are synthetic: hand-written patterns and seeded xorshift32
data. No title data, capture or image is committed. Every demo runs with
`--validation` on `--device <N>` and, through `scripts/linux-validation.sh`,
on lavapipe, with 0 validation errors. A8 runs also cover `--device 0`.

### 10.1 F1

- *Per-format round trip.* For each of `R32G32Float`, `R16G16Unorm` and
  `R8Uint`: buffer -> texture -> buffer over an odd 13x7 extent with a
  256-byte row pitch, byte-exact. `R32G32Float` includes NaN, infinity,
  negative-zero and denormal bit patterns, because a copy moves bits.
- *Sampled reads* through RFC 0005's set (`image_load`): `R32G32Float`
  reads `(r, g, 0, 1)` bit-exact; `R16G16Unorm` reads `(r, g, 0, 1)` equal to
  the `f32` nearest `c / 65535`, as `texsample` compares 8-bit unorm.
- *Draws.* `R32G32Float` writes `(1.5, -2.25)` exactly. `R16G16Unorm`
  writes 0.0, 1.0, 2.0 (stored as 65535) and -1.0 (stored as 0) exactly,
  plus a mid value away from a rounding tie, compared with round to
  nearest. `R8Uint` writes 0, 7 and 255 through a `uvec4` output, and the
  PR records the device's answer for 300.
- *Clears.* `R8Uint` cleared with 0.0, 7.0, 255.0, 256.0, 3.7, -2.0, NaN and
  +inf reads 0, 7, 255, 255, 3, 0, 0 and 255, both outside a pass and inside
  one. Float formats read their clear values.
- *Copy groups.* `R8Unorm` <-> `R8Uint` and `R16G16Float` <-> `R16G16Unorm`
  texture copies are byte-exact. `R32G32Float` <-> `R16G16Float` is refused
  (`"copy formats are incompatible"`).
- *Refusals, each asserted by name before anything is recorded:* an
  `R8Uint` blend (`"render target blend"`), an `R8Uint` image slot
  (`"texture slot format"`), a float output at an `R8Uint` target, a
  signed-integer output at an `R8Uint` target and a one-component output at
  an `R32G32Float` target (`"render target output"`), and `A8Unorm` while
  the rule is `NONE` (`"texture format usage: A8Unorm sampled"` for a
  sampled texture).
- *Exact or refused (decision 12.6).* A device-free test drives
  `create_texture`'s usage check with feature sets that lack each usage in
  turn. It asserts `"texture format usage: <Format> <usage>"` for every
  mapped format, the four new ones and the existing ones, and each usage, in
  the order sampled, render target, depth stencil, storage, copy source, copy
  destination. It also asserts that no other Vulkan format is tried. The PR
  records any usage lavapipe lacks, which takes the same named refusal on the
  device. (#328) The partner rule has its own device-free test
  (`an_srgb_texture_borrows_view_usages_from_its_partner`), and `texstore`
  proves it on a device.
- *Texture-slot filter (decision 12.5).* A device-free test gives
  `check_image_slot` a float-class view whose format lacks
  `SAMPLED_IMAGE_FILTER_LINEAR` and asserts `"texture slot filter"`. A
  filterable view is accepted.
- *Typeless-group copies (decision 12.4)* are the copy-group bullet above,
  on `MockHost` (the conformance case) and on `VkHost` (`formats`).
- *Integer clears (decision 12.3)* are the clear table above. F3 compares
  the same table against the D3D12 path.
- *Unit tests:* sizes, `row_bytes` and `is_integer`; the `vk_format` table;
  `copy_compatible`; the clear conversion's table; the output scan on
  hand-written modules; `A8Support::path` over every usage, sample count
  and rule; both presets' `NONE`. *Conformance:* the new contract case on
  `MockHost` and on `VkHost` (`GANTRY_VKHOST_CONFORMANCE=1`).

### 10.2 F2a: native A8

- *Device query, not assumption.* `probe` prints, per device, whether
  `VK_KHR_maintenance5` and the feature are present, A8's optimal-tiling
  features, and the `A8Support` `VkHost` reports. `formats` prints the rule
  and each A8 texture's path on its result line. The PR records the answers
  for devices 0, 1 and 2, and for lavapipe from CI.
- *Native against expected values*, each byte or vector exact:
  - bytes 0..=255 round-trip buffer -> A8 -> buffer and A8 -> A8;
  - `image_load` and point `image_sample` read `(0, 0, 0, k / 255)`, the
    `f32` nearest;
  - a draw whose output is `(1, 1, 1, a)` stores `a`, and `(r, g, b, 0)`
    stores 0;
  - `(0.25, 0.5, 0.75, a)` clears store `a`'s byte, outside and inside a
    pass.
- *Native-only shapes* (not compared with the fallback): blending with
  results exact in 8 bits. `One`/`One` saturates, `Zero`/`One` keeps the
  destination, and `DstColor`/`Zero` with source alpha 1 stores the
  destination alpha, reading Ad rather than 1. `OneMinusDstColor`, `Max` and
  `Min` likewise. A multisampled A8 render target is created, cleared and
  drawn where the device's sample counts allow it.
- *Refusals:* an `A8Unorm` view of an `R8Unorm` texture, an A8 <-> R8 copy,
  and a two-component output at an A8 target, each by name.
- *Setup:* the `maintenance5` enable line and its `Context` feature field,
  and the device-free rule computation. Each missing format feature removes
  exactly its usage from `native`, and no extension or no feature gives
  `NONE`.

### 10.3 F2b: the fallback and the dual-path oracle

This is the fallback's independent oracle. Two implementations of one
contract run the same logical script: the driver's native A8 format, and
`VkHost`'s `R8_UNORM` convention. Their observed outputs are compared
exactly with each other, not only with hand-written expectations. Native A8
is the ground truth. A shared mistake in the expected values cannot hide
both paths, and a convention bug shows up as a difference from the driver.

- **How it runs.** `formats --vkhost --a8 both`, the default, creates two
  `VkHost`s on the selected device: one with the hook at `Auto`, whose rule
  must make every scripted texture `Native`, and one at `Fallback`, whose
  rule makes every one `Fallback`. It runs the script below on each and
  compares every readback. `--a8 native` and `--a8 fallback` run one host
  alone. `--a8 mixed` runs one host at `NativeOnly` with render target,
  copy source and copy destination only, so sampled textures fall back while
  render-target-only textures stay native. That exercises per-texture paths,
  every per-attachment path combination a two-target A8 pipeline allows
  (6.5), the simultaneous mixed-attachment draw and the cross-path copy on
  one machine. No environment variable and no neutral API change is
  involved.
- **Compared shapes.** Each is compared as UNORM8 bytes or returned `f32`
  vectors, bit for bit:
  - **clears** to alpha 0, 1/255, 77/255, 128/255, 254/255 and 1 (colour
    components set to unrelated values), outside a pass, inside a pass and
    as a `ColorAttachment` clear load, then read back by a copy to a
    buffer;
  - **sampled reads** of written A8 texels: a 0..=255 upload read by
    `image_load` and by point `image_sample` at texel centres through
    RFC 0005's set, and a bilinear sample at the midpoint of two texels;
  - **render-target draws** whose fragment output is `(r, g, b, a)`, with
    varying `r, g, b` and `a = k / 255` away from ties, then read back by a
    copy and sampled through the slot;
  - **copies**: buffer -> A8 -> buffer, A8 -> A8 (whole and a sub-box), and
    a draw's result copied out;
  - in `mixed` mode, also the native -> fallback and fallback -> native
    copies through the staging buffer, and one draw through each allowed
    path combination of a two-target A8 pipeline: native-native,
    fallback-fallback, fallback-native, and native-fallback, which is the
    simultaneous mixed-attachment draw below. Each is compared with the
    `both` run's native bytes for the same draw, the native reference;
  - in `mixed` mode, the **simultaneous mixed-attachment draw**. One pass
    attaches a render-target-only A8 texture, native under the hook, at
    location 0 and a sampled render-target A8 texture, fallback, at
    location 1. The fragment shader writes `(r0, g0, b0, a)` to location 0
    and `(r1, g1, b1, a)` to location 1: the same alpha, `a = k / 255` away
    from ties, and every colour component unequal to `a`. The wrapper
    rewrites only location 1. Each attachment is copied to a buffer.
    Location 0's bytes must equal the native reference's, and location 1's
    R byte must equal the same alpha's. A readback cannot show whether
    location 0 was rewritten, because native A8 stores component 3 either
    way. The draw's variant module is therefore also scanned: its location
    0 output is the shader's own variable, and only location 1 is replaced.
- **Not compared.** Blending, storage, input attachments, multisampling and
  resolve are host refusals on the fallback. The fallback run asserts each
  one's name (section 7.5), `"a8 blending"` included (decision 12.8). The
  native run tests the reachable ones separately (10.2).
- **Borders are outside the oracle.** The comparable shapes above have no
  border sample, because the neutral sampler cannot name a border colour
  today, and both hosts assert `"sampler border colour"` for a border
  address mode. The opaque-black pairing with a fallback view is the
  route's refusal. F3's pairing tests assert it (8.4), not this oracle, and
  `VkHost` adds no border refusal. The border-colour growth adds
  transparent-black and opaque-white border samples to the compared
  shapes, since both paths give `(0, 0, 0, 0)` and `(0, 0, 0, 1)`. It runs
  native opaque black alone, expecting `(0, 0, 0, 1)`, and records the
  fallback's documented `(0, 0, 0, 0)` as the difference the route
  prevents, never as a pass.
- **A device without native A8.** `--a8 both` prints a named skip line,
  `SKIPPED: a8 cross-check: device has no native A8`, never a pass. It then
  runs the fallback against the documented expected values (10.2's list).
  `--a8 native` fails there with the device's usage refusal. Lavapipe takes
  this branch if it has no native A8.
- **Acceptance.** F2b merges only when all of the following hold:
  - `--a8 both` reports every comparable shape equal on Tier-1 devices;
  - `--a8 mixed` matches the native bytes;
  - the simultaneous mixed-attachment draw stores the native reference at
    its native location and the same alpha in its fallback location's R,
    and its variant module leaves the native location unrewritten;
  - every host refusal on the fallback is asserted by name;
  - a unit test shows no image ever gets views of both paths;
  - no sampler is refused for its border by `VkHost`;
  - both hosts finish with 0 validation errors.

The fallback's own unit tests cover the slot view's swizzle, the wrapper on
modules with two returns and a discard, the wrapper on a two-output module
rewriting only its fallback location, the wrapped module's `Private` pointer
types and entry-point interface for a 1.6 and a pre-1.4 module (7.3), the
clear remap's values, the
combinations built for each rule and per-attachment blend state, the
variant choice at a draw, and each refusal row.

### 10.4 F3 (External host runtime)

F3 is the pin, the mapping and the c3 title gate.

- *Route unit tests:*
  - the DXGI map's new rows and the unchanged typeless rows;
  - the A8 alpha-factor map, with `DEST_ALPHA` -> `DstColor` and
    `INV_DEST_ALPHA` -> `OneMinusDstColor` on a native A8 target
    (decision 12.7);
  - the path table (8.3);
  - `shader view component mappings`;
  - the opaque-black pairing check's six tests (8.4).
- *Integer clears against the D3D12 path (decision 12.3).* Locally, the
  route's D3D12 leg clears an `R8_UINT` target with the 10.1 table's eight
  values and reads it back. The run records whether every byte matches
  `VkHost`'s, as a count of equal bytes only. A difference reopens the rule
  with the owner. It does not change `VkHost` silently.
- *Card proof (c4).* The synthetic proof runs an A8 target on both paths
  (8.8), including a fallback-path draw whose pipeline blends, refused as
  `a8 blending` at the D3D12 call.
- *The c3 title gate.* The title run without the format bypass passes the
  four `CreateResourceAtAddress` calls and logs the rule and each A8 path.
  With the re-executed list handled (or its bypass named, 8.8), it presents
  the first frame with the same exact count (2,072,490 of 2,072,490 texels)
  and stops at #67.

Only counts are recorded, as the owner already decided for the route's runs:
no image or capture.

## 11. Refusals and gaps

| Shape | Native A8, or the three formats | Fallback A8 | Kind |
|---|---|---|---|
| A usage the device lacks for `R32G32Float`, `R16G16Unorm` or `R8Uint` | `"texture format usage: <Format> <usage>"` | n/a | exact-or-refused rule (section 2); never a substitute |
| An A8 texture neither path carries | `"texture format usage: A8Unorm <usage>"`, or `"a8 multisampling"` | same | the per-texture rule (6.2); no fallback of the fallback |
| A8 blending | exact for every neutral factor and operation (6.6) | `"a8 blending"` | fallback refusal (7.5) |
| D3D12 alpha factors with no neutral form (`BLEND_FACTOR`, `SRC1_*`) | refused by the route | same | the route's existing pipeline-state rule; a neutral blend constant is RFC 0009 growth when a run meets one |
| An A8 write mask | exact: alpha in the mask is a full write, a mask without alpha writes nothing (#331) | exact, the same bytes: `R8_UNORM` is written exactly when the mask has alpha | `RenderTargetState::write_mask`; `formats --vkhost`'s masked draws compare the two paths byte for byte |
| A8 storage (UAV) | exact once texture storage views exist, where native carries `unordered_access` | not a fallback usage: refused at creation | `#210`/`#212`/`#262` landed storage image views (`binding 2`), `image_store`, and `R32Uint` `image_atomic_*`; A8 storage remains `Native`-only (`"texture format usage: A8Unorm storage"` when native lacks it) |
| A8 input attachment | n/a: `HostGpu` has no input attachments | `"a8 input attachment"` | fallback rule for the change that adds input attachments |
| Multisampled A8 | the device's sample counts; else `"texture sample count"` | not a fallback shape: `"a8 multisampling"` | `HostGpu` has no resolve for any format |
| A8 border colours | `[0, 0, 0, Ba]` once border colours exist; opaque black exact, never refused | transparent black and opaque white exact once they exist; opaque black returns the documented `(0, 0, 0, 0)` and is refused by the route when paired (`a8 fallback opaque black border`, 8.4) | today every border mode is `"sampler border colour"` on both paths. The pairing is a route refusal (12.2); a pairing the route misses is a silent mismatch, and the route owns that risk. |
| A copy between a native and a fallback A8 texture | n/a | through a staging buffer, exact (6.7) | not a gap; a mixed host only |
| Format cast (a typeless resource viewed under another member; A8 <-> R8 under relaxed casting) | refused by the view rule (`"view format is incompatible with the texture"`) | same | general: the neutral `TextureDesc` has no castable-format list. That needs RFC 0009 growth (a new creation method), with Vulkan's `MUTABLE_FORMAT` and a format list. An A8 <-> R8 cast cannot be a Vulkan view at all, because the alpha class is separate (5.2), so it would need its own design. Copies within a group are exact now (4.2). |
| `R8Uint` (and `R32Uint`) sampled through RFC 0005 | `"texture slot format"` | n/a | general: RFC 0005's image array is float-typed. Its section 7 lists integer sampled types as their own slice. The four observed resources are not read before the first draw. |
| An integer clear's non-integral value | defined by section 4.3 | n/a | not a gap; checked against the D3D12 path in F3 (12.3) |
| An out-of-range integer render-target output | the device's conversion | n/a | recorded, not asserted (3.1) |
| A non-default `Shader4ComponentMapping` | refused by the route | same | general: a neutral component mapping is RFC 0009 growth (8.6) |
| Typed buffer views in these formats | refused (RFC 0008 section 4 records) | same | general; this RFC is about textures |

## 12. Owner decisions and risks

The owner decided every open point on 2026-12-03. Each decision below is
adopted, and each names the test that holds it. None is open.

### 12.1 Pin timing: one pin after F2b

F1, F2a (native A8) and F2b (fallback and dual-path oracle) all land in
Gantry before the external host runtime pin bump. F3 is the pin, the mapping and the c3
gate (section 9). The first frame waits for F2b, although the
development devices carry every A8 usage natively. In exchange, the route
is built and tested against both paths the contract names.
*Held by:* section 9's sequence and the F2b acceptance (10.3) before step 5.

### 12.2 The opaque-black A8 pairing is refused by the route

`VkHost` does not refuse opaque-black samplers on a fallback-capable host.
It exposes `A8Support` and the fallback path. It documents the fallback's
border result, `(0, 0, 0, 0)` where native gives `(0, 0, 0, 1)`, and makes
that result defined (7.5). The external host route refuses by name
(`a8 fallback opaque black border`) when a draw or dispatch makes a fallback
A8 view and an opaque-black `Border` sampler reachable together, and
re-checks at submission (8.4). Native A8 opaque-black borders are exact and
never refused.
*Held by:* F3's six pairing tests (8.4), and F2b's acceptance that
`VkHost` refuses no sampler for its border (10.3).
*Residual risk:* if the route misses a pairing, the fallback silently
returns alpha 0 at the border where D3D12 returns 1. The route owns the
check.

### 12.3 Integer clears use D3D's documented conversion

Section 4.3's rule: round toward zero, NaN to 0, clamp to the format's
range. It replaces `"integer colour clear"`.
*Held by:* the clear table in 10.1 on `VkHost`, and the same table run on
the D3D12 path during F3, recorded as a count of equal bytes (10.4). A
difference goes back to the owner.

### 12.4 Copies within a D3D12 typeless group

`copy_compatible` accepts `R8Unorm` <-> `R8Uint` and `R16G16Float` <->
`R16G16Unorm` (4.2), a `MockHost` policy change. Views stay exact-format.
*Held by:* the copy-group readbacks and the refused cross-group copy (10.1),
on `MockHost` (conformance) and `VkHost` (`formats`).

### 12.5 The texture-slot filter refusal

`image_slot` refuses a float-class view whose format lacks
`SAMPLED_IMAGE_FILTER_LINEAR` (`"texture slot filter"`, 6.4). Native A8's
`sampled` usage requires linear filtering (6.2).
*Held by:* the device-free slot test (10.1) and the rule computation's
table (10.2).

### 12.6 Format-and-usage refusal names for every format

`create_texture` names the format and the first missing usage,
`"texture format usage: <Format> <usage>"`, for every mapped format, not
only the four (6.3). `"texture format"` remains only for an unmapped
variant and a residual image-format refusal.
*Held by:* the device-free usage test over every mapped format and usage
(10.1).

### 12.6a A usage only a view exercises may come from the sRGB/linear partner (#328)

An sRGB-format texture asked for storage (or sampling or a colour
attachment) that its own format lacks and its partner has is created, as a
mutable-format, extended-usage image listing both formats; a transfer usage
is never borrowed, and the refusal when neither half has the usage names the
texture's own format (6.3). A storage view of it is the linear partner's; an
sRGB storage record is refused by name on both hosts.
*Held by:* the device-free partner test (10.1), `check_write`'s rows against
`MockHost`, the `neutral_formats_follow_rfc_0011` case, and `texstore`'s
sRGB-storage section on a device.

### 12.7 `DEST_ALPHA` maps to `DstColor` on native A8

On a native A8 target the route maps D3D12's `DEST_ALPHA` and
`INV_DEST_ALPHA` alpha factors to `DstColor` and `OneMinusDstColor`
(8.5), by section 4.4's alpha forms. `BlendFactor` does not grow a
`DstAlpha` now.
*Held by:* the route's alpha-factor map test (10.4), and `VkHost`'s native
`DstColor`/`Zero` readback that shows Ad, not 1 (10.2).

### 12.8 Fallback blending is refused

A blending pipeline on a fallback A8 target is `"a8 blending"` (7.5), at
pipeline creation or at the draw, and the route reports it at the D3D12
call (8.3). This RFC makes no claim that the R channel's blend could equal
native's. Lifting the refusal would be a new owner decision.
*Held by:* the fallback run's refusal assertions (10.3), and the c4 card
proof's refused blending draw (10.4).

### 12.9 The general follow-ups are filed

When this RFC merges, the orchestrator files one issue for each of
section 11's general rows, each naming its trigger:

- integer sampled types (RFC 0005; depth shadow `D32Float`/`D16Unorm` sampled slots landed in `#262`, while integer sampled types stay `"texture slot format"`);
- texture storage views (landed in `#210`, `#212`, `#216`, `#254`, `#262`);
- border colours in the neutral sampler, including the route's pairing
  check going live and the border shapes joining the oracle (10.3);
- castable formats;
- a neutral SRV component mapping;
- input attachments, with `"a8 input attachment"`;
- a resolve command.

*Held by:* the issue numbers, recorded in this RFC's slice list when they
are filed.

### Risks

- **Driver coverage.** Native A8 was measured on AMD's Windows driver only.
  F2a's device query and F2b's lavapipe run put the other drivers on record.
  Every path the contract names is built, so coverage changes which path a
  texture takes, not whether A8 runs.
- **`maintenance5` is a broad extension.** Most of its additions are new
  entry points and properties, but a few behaviours change once it is
  enabled. For example, `vkGetDeviceProcAddr` returns NULL for commands of
  an extension the device did not enable. F2a therefore re-runs the full
  `resources --vkhost` demo and the conformance suite with it enabled, and
  names any difference.
- **The export wrapper** is the only SPIR-V rewrite in `VkHost`. It is
  confined to the fragment outputs at a variant's fallback A8 locations,
  validated like any module, and checked against native output by the
  oracle.
- **Mixed hosts cost more pipelines and a staging buffer.** A pipeline gets
  one variant per allowed per-attachment path combination (6.5): at most
  2^N for N A8 colour targets, fewer when an A8 target blends, and one on a
  host that is not mixed. A cross-path copy takes a staging buffer. Only a
  device whose native A8 lacks some fallback usage is mixed. The development
  devices are not, and the hook makes the mixed case testable anyway.
- **Two `VkHost`s on one device** in the oracle run are two logical
  devices on one physical device. That is legal Vulkan, and each host owns
  its own `Context`, so nothing is shared between them.
- **The observed set is incomplete.** A later run may meet another format.
  Section 2's rule covers it: a new variant with its semantics in the
  documentation, an exact `VkHost` mapping with named usage refusals and a
  route row, or a design of its own.
