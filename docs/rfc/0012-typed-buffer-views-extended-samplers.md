# RFC 0012 - Typed buffer views and extended samplers

Status: proposed. Lands with issue #275 as a design record only: no code, no
test and no `Features` field changes in this change. Each slice in sections 11
and 19 is a separate issue that opens after this RFC merges. Slice TV1
(`tbuffer_*` with a static `FORMAT`) has landed with #278; section 11.1 records
what it decided where this text was silent or needed a refinement.

Slice status: **TV1 landed** (#278), **runtime-format & TV4 shader forms landed** (#374), **TV3 landed** (#410), **SX1 landed** (#281; section 19.1 records what it decided), **SX2 landed** (#282; section 19.2) and **SX3 landed** (#283; section 19.3). Every other slice is open.

Two capabilities are refused today, and this RFC settles both before any code
is written:

- **Typed buffer views.** A `BufferView` with `format: Some(..)`, read and
  written with format conversion, including the integer atomics on
  `R32Uint`/`R32Sint` typed unordered-access views. (Originally refused on
  `VkHost` and `gfx10-spv` when proposed in #275; shader forms landed in
  TV1 #278 and TV2/TV4 #374, and host-side `Features::typed_buffer_views`,
  `VkHost` V# encoding, and `MockHost` rows landed in TV3 #410.)
- **Extended samplers.** Separate min/mag filters, min/max reduction, and
  custom float border colours. [RFC 0009](0009-hostgpu-api-growth.md)
  section 2.4 forbids growing `SamplerDesc`, so they need a new description.

The two halves are independent. Part A (sections 3-11) is the buffer half and
Part B (sections 12-19) the sampler half; section 20 covers what is
deferred, section 21 the evidence and open items, section 22 the documents
this change updates and section 23 the risks. Each half has its own slice list, and
no slice of one waits for a slice of the other.

The decisions, in one place:

| # | Decision | Section |
|---:|---|---|
| D1 | A typed view stays a V# in memory. The conversion is translated-shader code driven by the V#'s `FORMAT` field through one table-driven helper. Vulkan texel buffers are not used. | 5 |
| D2 | The helper takes a format row as SPIR-V values: constants for `tbuffer_*` (static format) and a table lookup for `buffer_*_format_*` (runtime format). One conversion implementation, two entry points. | 9.2 |
| D3 | The table covers the 63 codes AMD's public RDNA2 guide lists. The 14 codes only the repo's own assembler names carry are a documented gap: they behave as an unbound resource, and a static one is refused by name. | 7.2 |
| D4 | Host-encoded typed V#s use identity `DST_SEL` (`SEL_1` for the fourth channel of a format without alpha), `STRIDE` = texel bytes, `NUM_RECORDS` in texels, `OOB_SELECT` 0, `RESOURCE_LEVEL` 1 and linear addressing. Raw and structured V#s are unchanged. | 10 |
| D5 | Conversion semantics are D3D12's published rules, stated bit by bit in section 6; the ISA is silent on them. | 6 |
| D6 | Packed component order is not stated by any public AMD text. One order (Reading M) is chosen provisionally for all 12 packed codes (`36`, `43`, `44–45`, `48–49`, `50–55`); twin codes (`43`, `44–45`, `48–49`) remain provisional (self-consistency only until a hardware readback settles O-1). | 4.3, 7.3, 21 |
| D7 | `Features::typed_buffer_views`. `MockHost` opts in and enforces the shared rows, as it does for `texture_compression_bc`. | 8 |
| D8 | `d16` shader forms (`buffer_*_format_d16_*`, `buffer_*_format_d16_hi_x`, `tbuffer_*_format_d16_*`, and subword `d16{,_hi}`) landed with #374 using RTZ float load narrowing (section 6.2 / O-6) and kept-half preservation. | 11 |
| D9 | `SamplerDescEx`, `SamplerReduction`, `SamplerBorder`, `Descriptor::SamplerEx` and a default `create_root_signature_ex`, with four sampler `Features` fields. `MockHost` implements none of it. | 13 |
| D10 | Equal legacy and extended descriptions share one sampler slot through a canonical key; a custom border colour compares by bits. | 15 |
| D11 | Reduction and custom border colours are gated by what the device proves, and every pairing rule that depends on a view (A8 fallback, format support) is owned by the caller, not guessed by the host. | 14 |
| D12 | UAV counters, integer border colours, unnormalized coordinates and console-only sampler modes are deferred and named. | 20 |

## 1. The problem

### 1.1 Typed buffer views

`HostGpu` heaps hold console-format records ([RFC 0008](0008-root-signature-addressing.md)
section 4). A `Descriptor::Buffer(BufferView)` becomes a V#: a raw view
(`stride == 0`), or a structured view (`stride` in `1..=0x3FFF`, landed with
#240). A view with `format: Some(..)` is the third kind, a typed view: the
element is not a byte or a record but a texel with a format, and a shader reads
and writes it with conversion. It is what D3D12 calls a typed buffer SRV or UAV
(`Buffer<float4>`, `RWBuffer<uint>`).

Where it originally stopped (now landed across #278, #374, and #410):

| Layer | Where | Original state (pre-#278/#374/#410) / Landed state |
|---|---|---|
| `VkHost` | `crates/gantry-host/src/vkhost/heaps.rs`, `buffer_record` | Originally answered `GpuError::Unsupported("typed buffer view")`; TV3 (#410) enforces section 8 rows 1–9 and encodes typed V#s per section 10 (`typed_buffer_views = true`). |
| `MockHost` | `crates/gantry-host-api/src/mock.rs`, the `write_descriptors` buffer arm | Originally over-accepted `BC1`/`D32Float`; TV3 (#410) sets `typed_buffer_views = true` and calls `BufferView::check_typed` for rows 1–9. |
| Conformance | `crates/gantry-host/tests/conformance.rs`, `structured_buffer_views_on_vkhost_and_mock` | Originally pinned the divergence (`MockHost` `Ok`, `VkHost` `Unsupported`); TV3 (#410) aligns both hosts (`Ok`) and adds `typed_buffer_views_follow_their_flag`. |
| Shader backend | `crates/gfx10-spv/src/spirv/typed_buffer.rs` & `emit_stage/typed.rs` | Originally refused all typed ops; TV1 (#278) and TV2/TV4 (#374) lowered `tbuffer_*` and `buffer_*_format_*` (incl. `d16` and packed codes). |
| Decoder | `crates/gfx10-spv/src/gfx10/fields.rs`, the `Encoding::Mubuf \| Encoding::Mtbuf` arm | Already decodes the MTBUF `format` field (`w0 >> 19 & 0x7F`), `offen`, `idxen`, `tfe` and the cache bits. The decoder needs nothing. |
| Printer | `crates/gfx10-spv/src/gfx10/sp3.rs`, `buffer_format` | Names every code `1..=77` as `BUF_FMT_<name>`. |

### 1.2 Extended samplers

`SamplerDesc` (`crates/gantry-host-api/src/descriptor.rs`) has one
`filter` for both minification and magnification, no reduction mode and a
`BorderColor` of three built-in colours. [RFC 0009](0009-hostgpu-api-growth.md)
section 2.4 says a field added to a struct that a method takes is a signature
change, and `SamplerDesc` is taken by `write_descriptors` (inside
`Descriptor::Sampler`) and by `create_root_signature` (inside `StaticSampler`).
`Descriptor` is `#[non_exhaustive]`, so a new variant is not a break.

A D3D12 sampler has all three capabilities: independent min/mag/mip filters
(`D3D12_FILTER`), a reduction type (standard, comparison, minimum, maximum) and
a four-float `BorderColor` on every heap sampler. The neutral API can express
none of the last two, and cannot express a min filter that differs from the
mag filter.

The shader backend is not involved. `gfx10-spv` reads only word 0 of an S# (the
sampler slot, RFC 0005 section 4.4). Every other S# word is host state, so every
sampler change in this RFC lives in the host and its API.

## 2. Rules

- **The neutral semantics are D3D12's**, as in [RFC 0011](0011-neutral-formats-a8.md).
  A typed view's conversions, an out-of-range load and a sampler's reduction
  and border colour mean what D3D12 documents. Where the AMD ISA and D3D12 are
  both silent, the RFC says so and decides.
- **Descriptors are memory** (RFC 0004). No decision here adds a binding, a
  descriptor set or a host object that a V# names.
- **Never from memory.** Every ISA claim carries a section or table number of
  the public RDNA2 guide (section 3). Where that text is ambiguous or
  silent, section 21 records it and names the readback that settles it.
- **RFC 0009 holds.** No required `HostGpu` method changes. New capability is a
  default method and a `Features` flag that defaults to `false`; a signature
  change is a new name.
- **Exact or refused.** A format, a sampler or a pairing the host cannot carry
  exactly is refused by a stable name before anything is recorded. No lossy or
  wider substitute exists, as in RFC 0011 section 2.
- **Slices stay under the size rule.** Each slice below is sized to stay under
  1,000 new production lines and names its own split point.

## 3. Sources

The ISA text is AMD's public *"RDNA 2" Instruction Set Architecture* reference
guide (30 November 2020, 283 pages), published as a PDF on AMD's
documentation portal (docs.amd.com). Section and table numbers
below are the guide's, and "p. N" is its own printed page number, not the PDF
page. The conversion rules are Microsoft's published *Data Conversion Rules*
(Direct3D 10 graphics programming guide) and *Floating-point rules* pages. The
Vulkan rules are the specification's reference pages, cited by `VUID`.

The RFC read these tables directly rather than recalling them, and checked the
repo against them. The repo's own table, `NAMES` in `crates/gfx10-spv/src/gfx10/sp3.rs`
(78 entries: invalid plus 77 codes), agrees with the public Table 47 on every code
Table 47 lists (63 of 77). The other 14 are discussed in section 7.2.

| Fact | Where |
|---|---|
| Typed and untyped buffer instruction families, `D16` forms | RDNA2 guide section 8.1.2, Table 28 (p. 56) |
| MTBUF fields: `FORMAT` is bits 25:19 of dword 0; MTBUF opcodes 0-15 | section 12.15 (p. 215), Tables 96-97 (p. 272) |
| Which instructions take their format and `DST_SEL` from where | section 8.1.4, Table 31 (p. 58) |
| Read data format and conversion note | section 8.1.3 (p. 58) |
| V# addressing fields | section 8.1.5, Tables 32-33 (p. 59-60) |
| Range checking, `OOB_SELECT` | section 8.1.5, Table 35 (p. 61-62) |
| Swizzled and linear address formulas | section 8.1.5 (p. 62) |
| Alignment of formatted ops | section 8.1.7 (p. 64) |
| Buffer resource descriptor | section 8.1.8, Table 37 (p. 65) |
| S# fields, filter mode, clamp modes | section 8.2.7, Table 46 (p. 76-77) |
| Data formats | section 8.2.8, Table 47 (p. 78-79) |
| `DS_APPEND`/`DS_CONSUME`, GDS | sections 2.3.2, 10.5, 12.13 (p. 10, 97, 196) |

## 4. The V# word 3 layout

Table 37 numbers the bits of the 128-bit descriptor. Word 3 is bits 127:96, so a
field at descriptor bits `H:L` sits at word-3 bits `H-96 : L-96`. The check
against the field the emitter already decodes, `OOB_SELECT` at
`(word3 >> 28) & 3` (`emit_stage/memory.rs`), is that descriptor bits 125:124
land on word-3 bits 29:28.

### 4.1 Word 3

| Descriptor bits | Word-3 bits | Field | Meaning in Table 37 |
|---|---|---|---|
| 98:96 | 2:0 | `DST_SEL_X` | Destination channel select: 0 = 0, 1 = 1, 4 = R, 5 = G, 6 = B, 7 = A |
| 101:99 | 5:3 | `DST_SEL_Y` | as above |
| 104:102 | 8:6 | `DST_SEL_Z` | as above |
| 107:105 | 11:9 | `DST_SEL_W` | as above |
| 114:108 | 18:12 | `FORMAT` | "Memory data type": one of the Table 47 codes, 7 bits |
| 116:115 | 20:19 | (unlisted) | Table 37 lists nothing at these bits. |
| 118:117 | 22:21 | `INDEX_STRIDE` | 0 = 8, 1 = 16, 2 = 32, 3 = 64; swizzled addressing only |
| 119 | 23 | `ADD_TID_ENABLE` | Add the thread ID within the wave to the index |
| 120 | 24 | `RESOURCE_LEVEL` | "Set to 1." |
| 123:121 | 27:25 | (unlisted) | Table 37 lists nothing at these bits. |
| 125:124 | 29:28 | `OOB_SELECT` | Out-of-bounds select (Table 35) |
| 127:126 | 31:30 | `TYPE` | "Value == 0 for buffer." It overlaps the upper two bits of the four-bit `TYPE` of the 128-bit T#. |

The guide adds that "a resource set to all zeros acts as an unbound texture or
buffer (return 0,0,0,0)".

Words 0-2, for completeness (the same table):

| Descriptor bits | Field |
|---|---|
| 47:0 | base address (byte address) |
| 61:48 | `STRIDE`, 0 to 16383 bytes |
| 62 | cache swizzle |
| 63 | swizzle enable: "Swizzle AOS according to stride, index_stride, and element_size, else linear (stride * index + offset)" |
| 95:64 | `NUM_RECORDS` |

In word terms: word 1 holds address bits 47:32, `STRIDE` in bits 29:16, cache
swizzle in bit 30 and swizzle enable in bit 31. That matches what
`buffer_record` writes (`address >> 32 | stride << 16`) and the emitter reads,
with one gap: the emitter ignores bits 30 and 31 of word 1 and every field of
word 3 except `OOB_SELECT`. A V# with swizzle enabled would be addressed
linearly, not swizzled. That gap predates this RFC and affects raw and
structured buffers too; section 9.4 states how typed access treats it.

### 4.2 `RESOURCE_LEVEL`, and the raw V#s the host already writes

Table 37 says `RESOURCE_LEVEL` is "set to 1". The host-encoded raw and
structured V#s that `buffer_record` writes have word 3 = 0, so `RESOURCE_LEVEL`
is 0 and `FORMAT` is 0 (`INVALID`). Table 31's note says "the resource's data
format must not be INVALID; that format has specific meaning (unbound resource)",
and that note is attached to the derived-format operations too.

**Decision.** Host-encoded raw and structured V#s do not change. Only translated
shaders read them, the translated dword, sub-dword and atomic paths read word 3
for `OOB_SELECT` alone, and changing the bytes would alter every existing
demo's descriptor words for no observable effect. A host-encoded **typed** V#
sets `RESOURCE_LEVEL` to 1 (it is the only V# whose `FORMAT` is meaningful), so
that a typed V# is a valid Table 37 descriptor on its own terms. The helper
never reads `RESOURCE_LEVEL`: a typed access treats `FORMAT == 0` as the
unbound marker (section 9.4), which is the one reading of "invalid format" this
backend needs.

### 4.3 What Table 47 does and does not say

Table 47 ("Buffer and Image Data Formats", p. 78-79) lists a format number and
a name. It does not define the bit positions of any packed format, so it does
not say whether `10_11_11_FLOAT` has its 10-bit field at the top of the dword
or the bottom. Section 7.3 states the two readings and what each implies, and
section 21 states the readback.

## 5. Why descriptors stay memory

RFC 0004 chose the console model: a descriptor is bytes in memory, copied
verbatim, and the translated shader loads and interprets it. RFC 0005 made one
exception for images and samplers, because SPIR-V can only load an
`OpTypeImage` or `OpTypeSampler` from a binding, and RFC 0008 section 4 kept
V#s as plain device-addressable bytes. The question here is whether a typed
view should be a second exception: a Vulkan texel buffer (a `VkBufferView`
bound as `UNIFORM_TEXEL_BUFFER` or `STORAGE_TEXEL_BUFFER`, read with
`OpImageFetch` and written with `OpImageWrite`).

It should not. In order of weight:

1. **The format is runtime data.** A `buffer_load_format_*` instruction takes
   its format from the V# (Table 31), and the V# is bytes the shader just
   loaded. A `VkBufferView`'s format is fixed when the view is created, and a
   SPIR-V image type fixes its format at compile time (or `Unknown` with
   `StorageImageReadWithoutFormat`). No Vulkan object can follow a format
   field a shader reads from memory. Texel buffers can serve a view the host
   authored, and cannot serve a descriptor that arrives as bytes. That is two
   mechanisms for one operation, and the second is the console model.
2. **It breaks verbatim copy.** RFC 0005 section 5 lists why the exception
   cannot leak into buffers: a V# is a byte copy and a `Buffer.address`, and
   never calls the slot allocator. A texel-buffer record would name a host
   object (a `VkBufferView`) through a slot, exactly as a T# names a view. It
   would add `copy_descriptors` lifetime tracking (the T# machinery in
   `Names::Texture`), retirement against submissions, and a slot array in the
   fixed set. RFC 0005 section 5, argument 1 (disjoint types) would no longer
   hold: a buffer would be an image-typed value.
3. **It depends on device features and formats.** A storage texel buffer needs
   per-format `VK_FORMAT_FEATURE_*_TEXEL_BUFFER_*` bits, and an atomic needs the
   `ATOMIC` bit per format. That is a per-format, per-device matrix, and
   `Features` would have to report it. The translated-shader route needs no
   optional device feature: integer arithmetic on dwords, the `Int64` and
   `PhysicalStorageBufferAddresses` capabilities every module already uses
   (RFC 0004 section 4), and the Device-scope compare-and-swap the sub-dword
   paths already emit (#264).
4. **It would not run everywhere.** The shader route runs on lavapipe and on
   every Vulkan 1.3 device the host already runs on, with no probe; the demos
   gate on the same device set as `global` and `mubuf`.

The cost of the shader route is shader code per access (a handful of integer
and float operations per component) and a conversion helper in `gfx10-spv`. The
decision follows RFC 0004 section 3: console descriptors are memory, and the
conversion is the shader's. Atomics on `R32Uint`/`R32Sint` typed views are
cheaper still: section 9.6.

## 6. Conversion semantics

The ISA says what moves where (section 8.1.3: float or normalised data is
returned as floats, integer formats as integers, and memory reads of 32 or 64
bits "do not undergo any format conversion" unless they return as 16-bit) and says nothing about how a
normalised or float component is rounded, clamped or narrowed. This RFC
decides those rules, and takes them from the public D3D rules (section 3) so
that the semantics are D3D12's, as the owner rule in RFC 0011 requires.

### 6.1 Loads (memory to shader)

| Class | Rule |
|---|---|
| `UNORM` n | `float(u) / (2^n - 1)`, with `u` the zero-extended field. |
| `SNORM` n | `max(float(s) / (2^(n-1) - 1), -1)`, with `s` the sign-extended field. The most negative value and the one above it both give `-1.0`. |
| `USCALED`, `SSCALED` | `float(u)`, `float(s)`: a plain integer-to-float conversion. |
| `UINT` | The zero-extended field, as a 32-bit unsigned value. |
| `SINT` | The sign-extended field, as a 32-bit two's-complement value. |
| `FLOAT` 32 | The bits, unchanged. |
| `FLOAT` 16 | Widened exactly: a zero, denormal or normal value is exact in `f32`; infinity stays infinity; a NaN becomes a quiet NaN. |
| `FLOAT` 11, 10 | Widened exactly with no sign bit: five exponent bits, six (11-bit) or five (10-bit) fraction bits, denormals preserved, exponent 31 with a non-zero fraction is NaN and with a zero fraction is `+inf`. |

A component the format lacks reads as 0 before `DST_SEL` is applied
(section 6.4).

`UNORM`/`SNORM` rest on a division. SPIR-V's `OpFDiv` is allowed 2.5 ULP in
single precision, so the quotient is not guaranteed to be the nearest `f32`
(the Vulkan precision table lists `OpFAdd`/`OpFSub` as correctly rounded,
and `OpFDiv` as "2.5 ULP for |y| = 0 or |y| in the range [2^-126, 2^126]").
The contract is the correctly rounded quotient. The device evidence asserts
exact bits on the AMD devices, as `formats --vkhost` does for A8 (CONTRIBUTING.md, "Known fidelity gaps"),
except that on AMD RX 7900 XT `R10G10B10A2Unorm` component 3 (2-bit UNORM `3.0 / 3.0`)
evaluates `OpFDiv` to `0x3f7fffff` instead of `0x3f800000` (1 ULP below 1.0, within Vulkan's
2.5-ulp `OpFDiv` bound, round-tripping to `3`), and `mubuf --tbuffer --vkhost` accepts
1 ULP when the value still converts back to the stored integer for that 2-bit `OpFDiv`
and on CPU-type devices (`Physical::software` tolerance).
The 16-bit float and integer classes have no such tolerance: they are integer
arithmetic.

### 6.2 Stores (shader to memory)

The source value is the VGPR's 32-bit pattern, interpreted by the format's
class.

| Class | Rule |
|---|---|
| `UNORM` n | NaN gives 0. Clamp to `[0, 1]`. Multiply by `2^n - 1`, add `0.5`, drop the fraction. (D3D's *FLOAT to UNORM* row; round-half-up.) |
| `SNORM` n | NaN gives 0. Clamp to `[-1, 1]`. Multiply by `2^(n-1) - 1`. Add `0.5` if the product is non-negative, subtract `0.5` otherwise, drop the fraction. (D3D's *FLOAT to SNORM* row; round half away from zero.) |
| `USCALED`, `SSCALED` | NaN gives 0. Clamp to the field's range, round to nearest even. D3D has no scaled formats; this is rule 1 of the same page's *Floating Point Conversion* section: "If the target is an integer or fixed point format, round-to-nearest-even is used, unless the conversion is explicitly documented as using another rounding behavior" (UNORM and SNORM are such documented exceptions). The round-toward-zero rule of `draws::integer_clear` is D3D11.1's separate `ClearView` rule, not this one. |
| `UINT`, `SINT` | The 32-bit value is clamped to the field's range. D3D's *SINT or UINT to SINT or UINT with fewer or equal bits* row: "simply clamped", not truncated. A `UINT` source is read as unsigned and a `SINT` source as signed. |
| `FLOAT` 32 | The bits, unchanged. |
| `FLOAT` 16 | See below. |
| `FLOAT` 11, 10 | See below. |

**Narrowing floats.** Microsoft's *Data Conversion Rules* page says a
conversion to another float format uses round-to-zero ("Round-to-zero is used
during conversion to another float format"), that a finite source
above the target's range gives "the maximum representable (appropriately
signed) value ... NOT including signed infinity", that infinity stays infinity
if the target has one, and that a NaN stays a NaN if the target has a NaN
representation. Its floating-point rules page adds that 11-bit and 10-bit
floats have no sign bit, preserve denorms, and that "Any operation that would
result in a number less than zero is clamped to zero."

**Decision.** The helper implements exactly those rules for `f32` to `f16`,
`f11` and `f10`:

- round toward zero in the target's fraction;
- a finite source above the largest finite value stores that value
  (`0x7BFF` for `f16`, `0x7BF` for `f11`, `0x3DF` for `f10`);
- `+inf` stores infinity (`0x7C00`, `0x7C0`, `0x3E0`);
- `-inf` stores negative infinity (`0xFC00`) for `f16` and 0 for `f11`/`f10`;
  a finite negative source stores the `f16` of its magnitude with the sign bit
  set, and 0 for `f11`/`f10`, which have no sign bit;
- a NaN stores the canonical quiet NaN (`0x7E00`, `0x7E0`, `0x3F0`); the
  payload is not preserved, as in the existing 16-bit emulation
  (`crates/gfx10-spv/src/spirv/half.rs`, CONTRIBUTING.md "Known fidelity gaps");
- a target denormal is produced where the source is in its range; a source
  smaller than the smallest target denormal stores zero of the source's sign
  (zero for `f11`/`f10`).

This is the one rule here that the owner may want to flip. Vulkan allows either
neighbour for a 16-bit float conversion, hardware commonly rounds to nearest
even, and the ISA does not say what the texture unit's store conversion does.
Open item O-6 records it. Flipping to nearest-even is one rounding constant in
the helper, with no API change; the evidence below pins whichever rule the
owner picks. The rule is identical for `buffer_*` and `tbuffer_*`.

**Worked cases** (inputs and expected results the demo asserts; the rule is
round-toward-zero, shown against round-to-nearest-even where they differ):

| Input `f32` | `f16` here | Nearest-even would give |
|---|---|---|
| `0x3F80_1001` (1 plus 2^-11 plus 2^-23) | `0x3C00` | `0x3C01` |
| `0x477F_F000` (65520.0) | `0x7BFF` | `0x7C00` (infinity) |
| `0x3F80_0000` (1.0) | `0x3C00` | `0x3C00` |

### 6.3 Out-of-range access

Table 35, note 1: "reads that go out-of-range return zero (except for
components with V#.dst_sel = SEL_1 that return 1)". Note 2: out-of-range
writes write nothing. Note 3: "load/store-format-* instruction and atomics are
range-checked 'all or nothing' - either entirely in or out." The `OOB_SELECT`
formulas are Table 35, and the emitter already evaluates them for the dword
forms (`emit_stage/memory.rs`, `mubuf_inst`). A typed access evaluates the same
formulas once, with the access width equal to the format's texel bytes, and a
failing check gives all-zero components (all four, after `DST_SEL`, except a
component that `DST_SEL` names `SEL_1`) or drops the store whole.

For a host-encoded V#, `DST_SEL` is the identity except for the fourth channel
of a format without alpha, which is `SEL_1` (section 10). An out-of-range read
is therefore `(0, 0, 0, 0)` for a format with alpha, and `(0, 0, 0, 1)` for one
without; section 6.4 states the one resulting deviation from D3D12.

### 6.4 `DST_SEL` and missing components

Table 31 gives three rules and they differ:

- `TBUFFER_{LOAD,STORE}_FORMAT_*`: the format comes from the instruction and
  `DST_SEL` is "identity", which the guide defines as "X000, XY00, XYZ0, or
  XYZW" depending on the number of components in the format.
- `BUFFER_{LOAD,STORE}_FORMAT_*`: the format comes from the resource, and so
  does `DST_SEL`.
- Atomics derive the format from the opcode and use the identity `DST_SEL`.

So a `tbuffer_load` of a one-component format returns `(x, 0, 0, 0)`: the
fourth component is 0, not D3D's default of 1. D3D's `(r, 0, 0, 1)` therefore
has to come from a `buffer_load_format_*` through a V# whose `DST_SEL` selects
a constant one in the fourth channel, or from the shader.

**Decisions.**

1. `tbuffer_*`: components beyond the format's count are 0 on loads, as Table 31
   says. On stores, an opcode component the format lacks is ignored.
2. `buffer_*_format_*`: the helper builds the vector `(c0..c3)` from the
   format's components, with a missing component 0, and applies `DST_SEL`: code
   0 gives 0, code 1 gives 1, codes 4-7 select the vector's X, Y, Z or W. The
   guide does not say what selecting a component the format lacks returns
   (O-3); the helper returns the vector's value, 0.
3. D3D12's default fourth component of 1 for a format without alpha is
   delivered by the host's encoding, not by the helper: the host writes
   `DST_SEL_W = SEL_1` for exactly those formats (section 10). This uses only
   behaviour the guide states.
4. The consequence is the one documented deviation: Table 35 says an
   out-of-range read returns 1 for a `SEL_1` channel, so an out-of-range read of
   a format without alpha returns 1 in the fourth channel where D3D12 returns 0.
   The neutral contract states it (section 8) and the conformance row asserts
   it. Section 10.2 gives the alternative that removes the deviation and what
   it costs.

## 7. BUF_FMT codes and the neutral subset

### 7.1 The codes

The codes 1-77, with the repo's own table (`NAMES`) agreeing on every row the
public Table 47 lists. Rows marked `*` are named by the repo's table but are
absent from the public Table 47 (section 7.2). `texel` is bytes per texel.

| Codes | Family | texel | Components |
|---|---|---:|---|
| 1-6 | `8_{UNORM,SNORM,USCALED,SSCALED,UINT,SINT}` | 1 | 1 x 8 |
| 7-13 | `16_{UNORM,SNORM,USCALED,SSCALED,UINT,SINT,FLOAT}` | 2 | 1 x 16 |
| 14-19 | `8_8_{UNORM,SNORM,USCALED,SSCALED,UINT,SINT}` | 2 | 2 x 8 |
| 20-22 | `32_{UINT,SINT,FLOAT}` | 4 | 1 x 32 |
| 23-29 | `16_16_{UNORM,SNORM,USCALED,SSCALED,UINT,SINT,FLOAT}` | 4 | 2 x 16 |
| 30-35* | `10_11_11_{UNORM,SNORM,USCALED,SSCALED,UINT,SINT}` | 4 | 3, widths 10/11/11 |
| 36 | `10_11_11_FLOAT` | 4 | 3, widths 10/11/11 |
| 37-42* | `11_11_10_{UNORM,SNORM,USCALED,SSCALED,UINT,SINT}` | 4 | 3, widths 11/11/10 |
| 43 | `11_11_10_FLOAT` | 4 | 3, widths 11/11/10 |
| 44-45, 48-49 (46-47*) | `10_10_10_2_{UNORM,SNORM,USCALED,SSCALED,UINT,SINT}` | 4 | 4, widths 10/10/10/2 |
| 50-55 | `2_10_10_10_{UNORM,SNORM,USCALED,SSCALED,UINT,SINT}` | 4 | 4, widths 2/10/10/10 |
| 56-61 | `8_8_8_8_{UNORM,SNORM,USCALED,SSCALED,UINT,SINT}` | 4 | 4 x 8 |
| 62-64 | `32_32_{UINT,SINT,FLOAT}` | 8 | 2 x 32 |
| 65-71 | `16_16_16_16_{UNORM,SNORM,USCALED,SSCALED,UINT,SINT,FLOAT}` | 8 | 4 x 16 |
| 72-74 | `32_32_32_{UINT,SINT,FLOAT}` | 12 | 3 x 32 |
| 75-77 | `32_32_32_32_{UINT,SINT,FLOAT}` | 16 | 4 x 32 |

The widths of the packed rows are listed in the names' own order; which end
of the dword each width occupies is section 7.3.

Table 47 also lists image-only codes from 128 up (`8_SRGB`, `5_9_9_9_FLOAT`,
the depth/stencil codes, `BC1`-`BC7` and others). They are not buffer formats
and a buffer access that meets one treats it as unbound (section 9.4).

### 7.2 All 77, or the subset: the 14 undocumented codes

Table 47, as AMD publishes it, omits 14 codes from the buffer column: 30-35
(`10_11_11` with a non-float class), 37-42 (`11_11_10` the same) and 46-47
(`10_10_10_2_USCALED`, `10_10_10_2_SSCALED`). The repo's assembler table names
them. The public guide does not list them, defines none of them, and lists only
the float class for the 10/11/11 families, which is what D3D12 has
(`DXGI_FORMAT_R11G11B10_FLOAT`) too.

**Decision (updated by #374).** The runtime table decodes all 63 codes Table
47 lists (normalised, scaled, integer and float at 8, 16, 32 and all 12 packed
codes under Reading M of section 7.3; the twin codes `43`, `44–45`, `48–49`
remain provisional until settled per section 21.1). The 14 undocumented codes
plus `0` and `78..=127` remain a documented gap:

- a runtime `FORMAT` equal to one of them behaves as an unbound resource
  (section 9.4): loads return zero, stores are dropped;
- an `MTBUF` instruction whose static `FORMAT` is one of them is refused at
  translation by `Unsupported("tbuffer format code")`;
- a code the guide lists as image-only (`>= 128`), or `0`, behaves as unbound
  at runtime and is refused by the same name when static.

A code is added to the table only when the public guide (or a later guide)
lists it, or when a device readback supplies its layout. That keeps the
"all 77" question honest: the repo knows 77 names, the guide defines all 63 of
them, and the shader decodes all 63 under Reading M (twin-code order provisional
until section 21.1 settles it).

Of the 63, the host emits the codes in section 7.4. The rest are reachable
only from a console-authored V# or an `MTBUF` instruction, which is why the
table covers them and the host mapping does not.

### 7.3 Packed component order

The names `10_11_11`, `11_11_10`, `10_10_10_2` and `2_10_10_10` list widths.
Neither the format table nor any other text of the public guide says which
width sits at the least-significant end of the dword. Two readings exist, and
each makes exactly one code of each pair the D3D12 layout:

| | Reading M (listed most-significant first) | Reading L (listed least-significant first) |
|---|---|---|
| `10_11_11` (36) | W-Z-Y order: `X` bits 10:0, `Y` bits 21:11, `Z` bits 31:22 | `X` bits 9:0, `Y` bits 20:10, `Z` bits 31:21 |
| `11_11_10` (43) | `X` bits 9:0, `Y` bits 20:10, `Z` bits 31:21 | `X` bits 10:0, `Y` bits 21:11, `Z` bits 31:22 |
| `2_10_10_10` (50-55) | `X` bits 9:0, `Y` 19:10, `Z` 29:20, `W` 31:30 | `X` bits 1:0, `Y` 11:2, `Z` 21:12, `W` 31:22 |
| `10_10_10_2` (44-49) | `X` bits 1:0, `Y` 11:2, `Z` 21:12, `W` 31:22 | `X` bits 9:0, `Y` 19:10, `Z` 29:20, `W` 31:30 |

DXGI's `R11G11B10_FLOAT` has R in bits 10:0, G in 21:11 and B in 31:22, and
`R10G10B10A2` has R in bits 9:0 and A in 31:30; Vulkan's
`B10G11R11_UFLOAT_PACK32` and `A2B10G10R10_UNORM_PACK32` have the same
layouts. Under Reading M that is code 36 and code 50; under Reading L, code 43
and code 44.

**Decision (provisional, O-1; updated by #374).** The helper uses Reading M
for all 12 packed Table 47 codes (`36`, `43`, `44–45`, `48–49`, `50–55`), and
the host emits 36, 50 and 54 for `R11G11B10Float`, `R10G10B10A2Unorm` and
`R10G10B10A2Uint`. The twin codes (`43`, `44–45`, `48–49`) also decode and
encode under Reading M rather than treating them as unbound; that choice remains
provisional (self-consistency only against the CPU reference — section 21
states the settling hardware readback for console-authored descriptors).

### 7.4 The neutral buffer-capable subset

A `Format` const fn, `buffer_texel_bytes(self) -> Option<u32>` (section 8),
returns `Some` for exactly these 39 of the 62 `Format` variants, with the code
the host writes:

| `Format` | Code | | `Format` | Code |
|---|---:|---|---|---:|
| `R8Unorm` | 1 | | `R16G16Unorm` | 23 |
| `R8Snorm` | 2 | | `R16G16Snorm` | 24 |
| `R8Uint` | 5 | | `R16G16Uint` | 27 |
| `R8Sint` | 6 | | `R16G16Sint` | 28 |
| `R16Unorm` | 7 | | `R16G16Float` | 29 |
| `R16Snorm` | 8 | | `R11G11B10Float` | 36 (O-1) |
| `R16Uint` | 11 | | `R10G10B10A2Unorm` | 50 (O-1) |
| `R16Sint` | 12 | | `R10G10B10A2Uint` | 54 (O-1) |
| `R16Float` | 13 | | `R8G8B8A8Unorm` | 56 |
| `R8G8Unorm` | 14 | | `R8G8B8A8Snorm` | 57 |
| `R8G8Snorm` | 15 | | `R8G8B8A8Uint` | 60 |
| `R8G8Uint` | 18 | | `R8G8B8A8Sint` | 61 |
| `R8G8Sint` | 19 | | `R32G32Uint` | 62 |
| `R32Uint` | 20 | | `R32G32Sint` | 63 |
| `R32Sint` | 21 | | `R32G32Float` | 64 |
| `R32Float` | 22 | | `R16G16B16A16Unorm` | 65 |
| `R32G32B32A32Uint` | 75 | | `R16G16B16A16Snorm` | 66 |
| `R32G32B32A32Sint` | 76 | | `R16G16B16A16Uint` | 69 |
| `R32G32B32A32Float` | 77 | | `R16G16B16A16Sint` | 70 |
| | | | `R16G16B16A16Float` | 71 |

The 23 refused formats, each by `Unsupported("typed buffer view format")`:

- `R8G8B8A8UnormSrgb`, `B8G8R8A8UnormSrgb`: sRGB is image-only in Table 47 (code
  130 is `8_8_8_8_SRGB`);
- `B8G8R8A8Unorm`: no BGRA buffer code exists, and a `DST_SEL` swap would not
  apply to a store, so a view used for both would round-trip in the wrong
  order. It is a documented gap, not an approximation;
- `A8Unorm`: alpha-only, and RFC 0011 gives it two paths that a buffer view
  would add a third to;
- `R9G9B9E5Ufloat`: `5_9_9_9_FLOAT` is an image-only code (132);
- the 14 `BC1`-`BC7` formats, and the four depth/stencil formats
  (`D16Unorm`, `D24UnormS8Uint`, `D32Float`, `D32FloatS8Uint`): not buffer
  formats.

Three-component 32-bit codes (72-74) have no neutral variant today. They stay
in the shader table, because an `MTBUF` instruction can name them.

### 7.5 Texel size and the existing rows

`Format::buffer_texel_bytes` is the bytes per texel of a subset format: 1, 2,
4, 8 or 16. It is the `block_bytes` already defined for the same variants, so
it adds a subset test, not a second size table. For untyped views
(`format.is_none()`), the `address % 4 != 0` row,
`InvalidArgument("buffer view alignment")`, stays and fires first.

Table 32's text says the element size of a buffer instruction "is fixed at 4
bytes". Section 8.1.7 says "formatted ops such as BUFFER_LOAD_FORMAT_* must
always be aligned to element_size". Read against the first sentence, formatted
ops need 4-byte alignment; read against the format, texel alignment. For typed
views (`format.is_some()`), this RFC uses element alignment: `BufferView::check_typed`
enforces `address % texel_bytes != 0` (`InvalidArgument("typed buffer view alignment")`),
and the `% 4` row is skipped so sub-4-byte formats (`R8*` at 1-byte alignment,
`R16*`/`R8G8*` at 2-byte alignment) are accepted for D3D12 callers whose
`FirstElement * texel` is not 4-byte aligned, while 4-, 8-, and 16-byte formats
enforce 4-, 8-, and 16-byte alignment via row 8 (#546, O-4).

## 8. Neutral API, rows and `Features`

The API change is small and has no new method.

```rust
// resource.rs
impl Format {
    /// Bytes per texel when a buffer view may carry this format (RFC 0012
    /// section 7.4), `None` otherwise.
    pub const fn buffer_texel_bytes(self) -> Option<u32>;
}

// device.rs, appended after `selective_depth_stencil_clears`
pub struct Features {
    // ...
    /// `Descriptor::Buffer` with `format: Some(..)` (RFC 0012).
    pub typed_buffer_views: bool,
    // the four sampler fields are in section 13
}
```

`Features` stays a plain struct (RFC 0009 section 2.3); the field is `false` in
`Features::default()` and `Features::minimal()`.

**The rows.** One shared function in `gantry-host-api` runs them for both
hosts, so the strings and the order cannot drift:

```rust
impl BufferView {
    /// RFC 0012 section 8: the rows of a typed view in a heap of `kind`.
    pub fn check_typed(&self, kind: DescriptorKind) -> GpuResult<()>;
}
```

| Order | Case | Result |
|---:|---|---|
| 1 | `stride != 0` and `format.is_some()` | `InvalidArgument("structured buffer view cannot have a format")` (exists) |
| 2 | structured size not a multiple of `stride` | `InvalidArgument("structured buffer view size")` (exists) |
| 3 | `format.is_none()` and `address % 4 != 0` | `InvalidArgument("buffer view alignment")` (exists) |
| 4 | `format.is_some()` and the host reports `typed_buffer_views == false` | `Unsupported("typed buffer view")` (exists, same position) |
| 5 | `format.is_some()` in a `ConstantBufferView` heap | `InvalidArgument("typed constant buffer view")` |
| 6 | a format that is not buffer-capable | `Unsupported("typed buffer view format")` |
| 7 | `size % texel_bytes != 0` | `InvalidArgument("typed buffer view size")` |
| 8 | `address % texel_bytes != 0` (covers 2-, 4-, 8-, and 16-byte texels; 1-byte texels accept any byte offset) | `InvalidArgument("typed buffer view alignment")` |
| 9 | `size / texel_bytes > u32::MAX`, or an address at or above 48 bits | the existing `Unsupported("buffer view size")` / `("buffer address above 48 bits")` |

Rows 1-4 are today's behaviour in today's order, so a host that reports
`false` is byte-for-byte unchanged. Rows 5-9 run only when the flag is true.
Row 5 is D3D12's rule (a CBV has no format; the existing rows already let a
CBV heap take a structured view, which this RFC does not touch). A root
descriptor is a `GpuAddress` and a size with no format field (RFC 0008
section 2.1), so a typed root descriptor does not exist; the root signature
needs no row.

**The neutral contract**, written on `BufferView::format`: an in-range load
returns the format's components converted as section 6.1 and a fourth component
of 1 when the format has no alpha; an out-of-range load returns zero in each
component the format has and 1 in the fourth component of a format without
alpha; an out-of-range store writes nothing; atomics are valid only on
`R32Uint` and `R32Sint` (section 9.6) and are not validated by the host, since
an atomic is an instruction in a shader the host does not see.

**MockHost.** `MockHost` opts in: `typed_buffer_views: true`, and its
`write_descriptors` calls `BufferView::check_typed`. This is the precedent set
by `texture_compression_bc: true` and the A8 rule on `MockHost`. It departs from
the RFC 0009 section 2.5 sentence "`MockHost` opts in to nothing", which is about
the default-method groups; section 18 records the exception. Typed views are not
a default method group: the field already exists on a required method's
argument, and `MockHost` is the device-free policy host, so it states the
policy. It
fixes today's gap too (it accepts a `BC1` or depth format as a typed view).
Section 17 takes the other stance, for extended samplers.

`structured_buffer_views_on_vkhost_and_mock` in `tests/conformance.rs` changes
from "MockHost `Ok`, VkHost `Unsupported`" to a flag-driven assertion: both
hosts report the flag, and the cases that require it skip when it is `false`
(`Report::Skip`, as the portable oracle already does for the other flags).

**RFC 0009 classification.**

| Change | Rule |
|---|---|
| `Format::buffer_texel_bytes` | a `const fn` on an existing type; no signature changes |
| `BufferView::check_typed` | a new method on a struct; no field is added to `BufferView` (RFC 0009 section 2.4) |
| `Features::typed_buffer_views` | one `bool`, `false` in both presets (section 2.3) |
| the rows | a refusal that was `Unsupported` becomes an accept or a named refusal; nothing a v0 caller accepted is newly refused except what `MockHost` over-accepted |

## 9. Shader side

Everything in this section is `gfx10-spv`. The decoder needs nothing
(section 1.1).

### 9.1 What changes in the dispatch

`parse_mubuf` stays untyped. `parse_typed_buffer(name)` recognises
`buffer_{load,store}_format_{x,xy,xyz,xyzw}`, `tbuffer_{load,store}_format_{x,xy,xyz,xyzw}`,
and their `d16` / `d16_hi_x` forms (implemented since #374 alongside subword
`buffer_{load,store}_{ubyte,sbyte,short,byte}_d16{,_hi}`). The existing refusals
(`lds`, `tfe`, `slc`, a real `soffset`) apply unchanged and keep their names.
Atomics need no change (section 9.6).

### 9.2 One helper, two entry points

The conversion is one helper function in the emitted module, in the family of
`spirv/half.rs` and `spirv/wide.rs` (portable, no optional capability). Its
inputs are the access (address and texel bytes), the opcode's direction and
component count, and a **format row**: texel bytes, component count, class, and
per-component bit offset and width. Its outputs are four component values.

- **`tbuffer_*` (static format).** The `FORMAT` field is an instruction field,
  so the row is a compile-time constant and the helper's selections fold. The
  code is checked at translation: a code outside the supported set refuses with
  `Unsupported("tbuffer format code")`.
- **`buffer_*_format_*` (runtime format).** The row is read from a constant
  table indexed by `(word3 >> 12) & 0x7F`: a 128-entry array of rows in a
  `Private` variable whose initialiser is an `OpConstantComposite`. A code with
  no row (section 7.2) selects the unbound row. The table is emitted only when a
  module uses a runtime-format op, so no other module pays for it.

The helper has no branches that depend on the lane's data other than the
class selection, which is wave-uniform in practice (the V# is an SGPR set) and
correct regardless. Every class is expressed as selections over integer and
float operations; no capability beyond the module's existing ones is
required. In particular the 16-bit paths use the integer emulation the module
already has (`half.rs`), not `Float16`, and no `PackHalf2x16` (whose rounding
the Vulkan precision table calls "implementation defined").

### 9.3 Addressing

A typed access reuses the existing buffer address and bounds code
(`mubuf_address` and the bounds check in `emit_stage/memory.rs`):
`byte_offset = index * stride + offset`, `OOB_SELECT` from word 3, all-or-nothing
over the whole texel. Three differences:

- the access width is the format's texel bytes, not the opcode's dword count;
- a typed access does not require `stride == 0`: a host-encoded typed V# has
  `stride == texel bytes` (section 10), and an access with `idxen` indexes by
  texel;
- a console-authored V# may have `stride == 0` and use `offen`. The check
  handles that exactly as the dword forms do (raw bounds).

The memory reads are dword reads for 4-, 8-, 12- and 16-byte texels and the
sub-dword byte and short reads (#264) for 1- and 2-byte texels. Stores are
dword stores for 4 bytes and up, and the Device-scope compare-and-swap on the
containing dword for 1- and 2-byte texels, so two lanes storing to adjacent
`R8` or `R16` texels never tear one another. That is D3D12's rule for typed
UAV stores and is already how the sub-dword buffer stores work.

### 9.4 The unbound resource

The guide: all-zero descriptor "acts as an unbound texture or buffer (return
0,0,0,0)", and an `INVALID` format has "specific meaning (unbound resource)".
A typed access treats these as unbound, all-or-nothing, with no memory access
and no dereference of the base:

- `FORMAT == 0`, or a code with no row (section 7.2);
- `TYPE` (word-3 bits 31:30) not 0;
- on Vertex/Fragment stages only, a dynamic `ADD_TID_ENABLE` (word 3 bit 23)
  set (Compute and Mesh implement `ADD_TID_ENABLE`, and Vertex/Fragment refuse
  a statically constant `ADD_TID_ENABLE == 1` as
  `Unsupported("buffer add_tid in graphics stage")`; swizzled addressing via
  word 1 bit 31 and `INDEX_STRIDE` is implemented since #374).

Loads then return `(0, 0, 0, 0)` (with `SEL_1` returning 1 only when bound and
out of range, Table 35); stores write nothing.

### 9.5 Component counts

The opcode names a component count (`x`, `xy`, `xyz`, `xyzw`) and the format has
its own. Loads write as many VGPRs as the opcode names, each being the format's
component, or zero, or one, per section 6.4. Stores read as many VGPRs as the
opcode names; a component of the format the opcode does not supply is stored as
zero (O-5: the guide does not say). A D3D12 caller stores the whole value, so
the case does not arise from the neutral route.

### 9.6 Atomics

`BUFFER_ATOMIC_*` derives its format from the opcode and uses the identity
`DST_SEL` (Table 31), so it ignores the V#'s `FORMAT` and `DST_SEL`. The
emitter already reads word 3 for `OOB_SELECT` alone, so a typed V# in word 3
changes nothing for it. The 32-bit integer atomics landed in #264 (`buffer_atomic_*`
with `idxen` and `offen`, structured decode in #240). Atomics on an
`R32Uint`/`R32Sint` typed UAV therefore need two things: the host encodes the
V# (section 10) and the conformance and demo cover it. No emitter change is
needed. D3D12 allows typed atomics on those two formats (and an exchange on
`R32_FLOAT`); the host does not see the shader, so it validates neither
(section 8).

## 10. `VkHost` V# encoding

`buffer_record` gains one branch. For a typed view, with `texel =
format.buffer_texel_bytes()` and `code` from section 7.4:

| Word | Content |
|---|---|
| 0 | address bits 31:0 |
| 1 | address bits 47:32 in bits 15:0; `STRIDE = texel` in bits 29:16; bits 31:30 zero (no swizzle) |
| 2 | `NUM_RECORDS = size / texel` |
| 3 | `0x0100_0000 \| (code << 12) \| dst_sel`: `FORMAT = code`, `RESOURCE_LEVEL = 1`, `OOB_SELECT = 0`, `TYPE = 0`; `dst_sel` is `0xFAC` (X=4, Y=5, Z=6, W=7, each in three bits from bit 0) for a format with alpha, and `0x3AC` (W = `SEL_1`) for one without |
| 4-7 | zero |

Worked values (computed from the field table in section 4.1): `R32Uint`
(code 20, no alpha) is `0x0101_43AC` and `R8G8B8A8Unorm` (code 56, alpha) is
`0x0103_8FAC`. Atomics ignore `FORMAT` and `DST_SEL` (section 9.6), so the
alpha-less encoding does not affect `R32Uint` atomics.

`OOB_SELECT = 0` is the structured form, `(index >= NumRecords) | (offset >=
stride)` (Table 35), which is the right bound for a view addressed by texel
index. A shader that addresses by byte offset with `idxen = 0` (index 0) is in
range for offsets below one texel, which is the D3D12 shape too: a typed
buffer is read by element index.

### 10.1 Two table conflicts, decided

- Table 33 says `const_num_records` counts bytes if `const_stride == 0` or
  `const_swizzle_enable == false`, and is otherwise in units of stride. Table 37
  says "In units of stride if (stride >=1), else in bytes." They disagree when the
  stride is non-zero and swizzle is off, which is exactly the shape the
  structured V# (#240) and this typed V# use. The emitter and `buffer_record`
  follow Table 37, and so does this RFC; the existing structured demos already
  establish the choice on the translated path. A host never writes this
  descriptor to hardware, so the conflict cannot affect it (O-7).
- The `NUM_RECORDS`-in-texels choice and `STRIDE = texel` are what makes the
  descriptor identical in form to the structured V#, so every bound check is
  the one #240 tests.

### 10.2 The identity-`DST_SEL` alternative

With identity `DST_SEL` for every format and the helper returning 0 for a
lacking component, a format without alpha would read a fourth component of 0,
not D3D12's 1. This RFC therefore encodes `SEL_1` for that channel (section
6.4), at the price of the out-of-range deviation.

The alternative keeps identity `DST_SEL` for every format and has the helper
return 1 when a `buffer_*_format_*` selects a lacking fourth component (0 for
the others). An out-of-range read is then all zero, exactly D3D12, with no
deviation. It costs one rule the ISA does not state ("selecting a component the
format lacks returns the D3D12 default"), so it is a decision about what the
helper does where the guide is silent (O-3), not about hardware. Both satisfy
every in-range case. **This RFC takes the `SEL_1` encoding, because it uses only
behaviour the guide states, and records the alternative as a one-line change if
the owner prefers D3D12's out-of-range rule.** The slice demo asserts the
chosen form and the conformance row names it.

## 11. Slice plan for typed views

Each slice has a demo with a `--device <N> --validation` readback, runs on
lavapipe through `scripts/linux-validation.sh`, adds its demo to
`docs/demos.md`, and keeps the hand-encoded words in the demo and in a
`spirv/tests/` test, as CONTRIBUTING.md requires. Each states its own split point if
it nears the 1,000-line rule.

| Slice | Content | Demo and readback |
|---|---|---|
| **TV1** (a) - landed, #278 | `tbuffer_{load,store}_format_{x,xy,xyz,xyzw}` with a static `FORMAT`. The helper of section 9.2 with constant rows; the typed address path of section 9.3; loads and stores for the codes in sections 7.4 and 7.1 that are not packed. The 14 undocumented codes, the image-only codes and `d16` are refused by name. Splits at loads and stores if it nears the limit. | New `mubuf --tbuffer` mode (a mode of the `mubuf` demo): for each class (`8_UNORM`, `8_SNORM`, `8_8_UINT`, `16_FLOAT`, `16_16_SINT`, `32_FLOAT`, `8_8_8_8_UNORM`, `32_32_32_32_UINT`) a store from known floats/integers, a load back, and a raw dword readback of the bytes. Each stored byte pattern is asserted against a CPU reference that implements section 6 independently (a second implementation, not the emitter); the load results are asserted bitwise. The worked cases of section 6.2 are rows. |
| **TV2** (b) - landed, #374 | `buffer_{load,store}_format_*` with the runtime table of section 9.2, `DST_SEL` (load and dynamic store swizzle), the unbound rules of section 9.4, `ADD_TID_ENABLE` (compute/mesh), swizzled addressing (§8.1.5), and all 12 packed formats under Reading M. | `mubuf --tbuffer` runtime-format mode: 12 matrix rows (packed 36/43/50/44, BGRA load/store `DST_SEL`, `d16`/`hi_x`/subword, swizzled addressing, OOB vs unbound) + 32 `ADD_TID_ENABLE` lanes. |
| **TV3** (c) - landed, #410 | The host: `Features::typed_buffer_views`, `Format::buffer_texel_bytes`, `BufferView::check_typed`, the shared rows and their `MockHost` and `VkHost` tests, `VkHost` V# encoding (section 10), `typed_buffer_views = true` on `VkHost` and `MockHost`, the conformance cases, `R32Uint`/`R32Sint` atomics through the host-encoded V#. | `mubuf --tbuffer --vkhost`: every one of the 39 formats of section 7.4 is written through `write_descriptors`, stored and loaded by a hand-encoded shader with `buffer_{store,load}_format_xyzw` reading from a descriptor table, and the bytes are read back through a plain copy (including in-range W=1 and OOB `SEL_1` on alpha-less formats). `buffer_atomic_add` on an `R32Uint` view by 64 lanes into one texel reads back 64. Every named refusal of section 8 asserts. Conformance: `typed_buffer_views_follow_their_flag` on both hosts. |
| **TV4** (d) - shader forms landed, #374 | The `d16` forms of `buffer_*_format_d16_*`, `buffer_*_format_d16_hi_x`, `tbuffer_*_format_d16_*`, and subword `buffer_*_{ubyte,sbyte,short,byte}_d16{,_hi}`: two 16-bit values per VGPR, kept-half preservation, and RTZ float narrowing (section 6.2 / O-6). | `mubuf --tbuffer` (rows 5–6) + `spirv::tests::tbuffer`. |

### 11.1 Slice TV1 as landed (#278)

TV1 follows the rows above; the points below are where it chose, or where this
RFC's text is refined by the code.

1. **Codes.** The decoded codes are the equal-width families of section 7.1:
   1-29 (`8`, `16`, `8_8`, `32` and `16_16`) and 56-77 (`8_8_8_8`, `32_32`,
   `16_16_16_16`, `32_32_32` and `32_32_32_32`). Every other static `FORMAT`
   (`0`, the packed codes 30-55, the undocumented codes among them and the
   image-only codes) is refused as `Unsupported("tbuffer format code")`, the
   packed ones too, so TV2 can add them with their evidence without changing
   a name.
2. **`d16`.** Every `d16` form is `Unsupported("buffer d16")`, for the
   `tbuffer_*` family and for `buffer_*_format_d16_*` alike; slice TV4 owns
   them. `buffer_{load,store}_format_{x,xy,xyz,xyzw}` themselves are not
   recognised in TV1 and keep the refusal they had (section 9.1's
   `parse_typed_buffer` recognises the `tbuffer_*` family only until TV2).
3. **One helper, as two functions.** Section 9.2's helper is two emitted
   functions, `decode` (raw dwords of the texel, class, field width, bit
   offset and dword index to the VGPR bits of one component) and `encode`
   (source bits, class and width to the masked field). A `tbuffer_*` call
   passes the row as `OpConstant`s, and the driver folds them; a runtime-format
   entry point passes values it loaded from the table, and `decode` and
   `encode` do not change. The access around them is `mubuf_inst`'s: texel
   bytes of 1 and 2 use the byte and short helpers, larger texels use dword
   helpers, and the check is all-or-nothing over the whole texel (section 9.3).
4. **Exactness.** `UNORM` and `SNORM` stores are exact integer arithmetic on
   the source's mantissa in 64 bits, so no float multiply-add rounds across a
   half-way integer; the `f32` to `f16` narrowing (round toward zero) and the
   scaled classes' NaN test work on the source's bits, because a driver may
   assume no NaNs in a float compare (CONTRIBUTING.md, "NaN results assume the driver
   keeps NaNs"). The `UNORM`/`SNORM` loads are one `OpFDiv` each; the demo
   asserts them bitwise on the AMD devices and finds them correctly rounded
   there (RX 7900 XT).
5. **Missing components** are as section 6.4 decides: a load names more
   components than the format has, the rest read 0; a store names more, the
   extras are ignored; a store names fewer, the rest store 0.
6. **Unbound rules** (section 9.4) and `DST_SEL` are not part of TV1: a
   `tbuffer_*` access is always bound by the V#'s base and size, with the
   identity `DST_SEL`, and the V#'s own `FORMAT` field is not read.

### 11.2 TV2 & TV4 shader forms as landed (#374)

Issue #374 implements the runtime-format `buffer_{load,store}_format_*` entry
point, all 12 packed Table 47 codes under Reading M (`36`, `43`, `44–45`, `48–49`,
`50–55`; twin codes remain provisional, self-consistency only until hardware
readback), `ADD_TID_ENABLE` (in Compute and Mesh; Vertex/Fragment refuse a
statically constant `ADD_TID_ENABLE == 1` as `"buffer add_tid in graphics stage"`
and treat a dynamic one as unbound so they never read `SubgroupLocalInvocationId`
without subgroup-size control), swizzled addressing (§8.1.5), unbound vs
out-of-range separation, dynamic store `DST_SEL` swizzling (constant
non-identity store `DST_SEL` over the instruction's written channels is refused
as `"buffer store dst_sel"`, and the direction — forward vs inverse — of
non-symmetric 3-cycle store `DST_SEL` permutations remains unverified on
hardware), and all `d16` format and subword buffer forms (`d16` float narrowing
uses RTZ per section 6.2 / O-6). Host-side `Features::typed_buffer_views` (TV3)
remains open.

## 12. What exists for samplers

The facts the sampler design rests on, each traced to code:

- `SamplerDesc` has `filter`, `mip_filter`, three address modes, `mip_lod_bias`,
  `max_anisotropy`, `compare: Option<CompareOp>`, `min_lod`, `max_lod` and
  `border_color: BorderColor` with three built-in colours (`descriptor.rs`).
  `Descriptor` is `#[non_exhaustive]`; `SamplerDesc`, `BorderColor`, `Filter`
  and `AddressMode` are not.
- `VkHost` builds one `VkSampler` per description (`vkhost/pipelines.rs`,
  `sampler_info`), with the same filter for min and mag, and the three
  built-in `VkBorderColor`s. `check_sampler` (`vkhost/roots.rs`) refuses
  `max_anisotropy` over the device's limit, `MirrorOnce`
  (`"sampler mirror once"`; issue #274 changes that row and this RFC does not
  touch it), a LOD bias past `maxSamplerLodBias` and a bad LOD range.
- `SamplerSlots` shares a slot between equal descriptions by `PartialEq`
  on the whole `SamplerDesc`, which compares its `f32` fields with `==`.
- The sampler array is RFC 0005's binding 1: a set-0 array of `VkSampler`s
  in a descriptor buffer, `N` slots, slot 0 reserved. The image and the
  sampler meet at the `OpSampledImage` instruction, at run time.
- `VkHost` does not enable `VK_EXT_custom_border_color`,
  `VK_EXT_border_color_swizzle` or `samplerFilterMinmax` (no field of
  `context.rs`'s `Features` names any of them).
- RFC 0011 section 7.5 says "today the neutral sampler has no border colour
  and every border mode is refused". That is no longer true: the three built-in
  colours and `AddressMode::Border` landed (RFC 0005 notes #254/#262), so the
  opaque-black fallback pairing of RFC 0011 section 8.4 is live today. This RFC
  corrects that in section 18.

## 13. Neutral API shape

### 13.1 Types

```rust
/// How the texels in a sampling footprint combine (D3D12's filter reduction
/// type, minus comparison, which `compare` already carries).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SamplerReduction {
    #[default]
    WeightedAverage,
    Min,
    Max,
}

/// A sampler's border colour.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SamplerBorder {
    #[default]
    TransparentBlack,
    OpaqueBlack,
    OpaqueWhite,
    /// Float RGBA, held as bit patterns so that equality and hashing are by
    /// bits.
    CustomFloat([u32; 4]),
}

/// A sampler description with the capabilities `SamplerDesc` cannot grow.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct SamplerDescEx {
    pub min_filter: Filter,
    pub mag_filter: Filter,
    pub mip_filter: Filter,
    pub reduction: SamplerReduction,
    pub address_u: AddressMode,
    pub address_v: AddressMode,
    pub address_w: AddressMode,
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub compare: Option<CompareOp>,
    pub min_lod: f32,
    pub max_lod: f32,
    pub border: SamplerBorder,
}
```

`SamplerDescEx` is `#[non_exhaustive]` so a later capability adds a field
without a `SamplerDescEx2`; because a non-exhaustive struct cannot be built with
a struct expression outside its crate, it has `const` constructors in place of
the public-field convention of RFC 0009 section 2.4: `from_legacy(&SamplerDesc)`
and `with_min_filter`, `with_mag_filter`, `with_reduction`,
`with_border` (all `const fn`). `SamplerBorder::custom_float([f32; 4])` is a
`const fn` that stores `f32::to_bits`. `SamplerDescEx::to_legacy(&self)
-> Option<SamplerDesc>` is `Some` exactly when `min_filter == mag_filter`,
`reduction` is `WeightedAverage`, and the border is one of the three built-ins
after canonicalisation (section 15).

```rust
#[non_exhaustive]
pub enum Descriptor {
    // ...
    /// An extended sampler; used by sampler heaps.
    SamplerEx(SamplerDescEx),
}

pub struct StaticSamplerEx {
    pub shader_register: u32,
    pub register_space: u32,
    pub desc: SamplerDescEx,
}

pub struct RootSignatureDescEx<'a> {
    pub parameters: &'a [RootParameter<'a>],
    pub static_samplers: &'a [StaticSamplerEx],
}

// host.rs, a default method (RFC 0009 section 2.2)
fn create_root_signature_ex(&self, desc: &RootSignatureDescEx<'_>)
    -> GpuResult<RootSignatureId> {
    let _ = desc;
    Err(GpuError::Unsupported("extended samplers"))
}
```

A `Descriptor::SamplerEx` written to a `Sampler` heap is the extended sampler.
A host that reports `extended_samplers == false` answers
`Unsupported("extended samplers")` for it, which is how `VkHost` already
answers a `Format` it does not map (`"texture format"`; RFC 0011 section 4.7).
`create_root_signature_ex` exists because the root signature takes its static
samplers by value in a struct, and RFC 0009 section 2.4 forbids changing that
struct or the signature of `create_root_signature`.

### 13.2 `Features`

Appended after `typed_buffer_views`, all `false`/`0` in both presets:

| Field | Meaning |
|---|---|
| `extended_samplers` | `Descriptor::SamplerEx` and `create_root_signature_ex` work, with separate min/mag/mip filters and every field `SamplerDesc` has. |
| `sampler_reduction` | `Min` and `Max` reduction are accepted. |
| `sampler_custom_border_colors` | `CustomFloat` borders are accepted. |
| `max_custom_border_colors: u32` | The most live samplers with a custom border colour; 0 when `sampler_custom_border_colors` is false (RFC 0009 section 2.3: "a zero limit means not available"). |

`VkHost` reports them from what the device proves:

- `extended_samplers`: always `true` where RFC 0005's set is available. Min and
  mag filters are core `VkSamplerCreateInfo` fields.
- `sampler_reduction`: `samplerFilterMinmax` **and**
  `filterMinmaxImageComponentMapping`. The second is required because an A8
  fallback view carries a non-identity component mapping (RFC 0011 section
  5.2), and `VkPhysicalDeviceSamplerFilterMinmaxProperties` says that when it
  is false, "the component mapping of the image view used with min/max filtering
  must have been created with the r component set to the identity swizzle" and
  only the r component is defined (the specification's text for
  `VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT`). The host cannot see which view a sampler will meet, so
  it reports the capability only where every view is safe.
- `sampler_custom_border_colors`: `customBorderColors` **and**
  `customBorderColorWithoutFormat`. RFC 0005 section 4.6 pairs a sampler with
  an image at run time, so a custom colour sampler cannot name a format:
  `VUID-VkSamplerCustomBorderColorCreateInfoEXT-format-04014` forbids
  `VK_FORMAT_UNDEFINED` without the second feature.
- `max_custom_border_colors`: `maxCustomBorderColorSamplers`
  (`VkPhysicalDeviceCustomBorderColorPropertiesEXT`), capped at the sampler
  array's slot count.

The device-extension and feature enables follow the existing rule (CONTRIBUTING.md:
query into one set of structs, enable flag by flag from fresh ones, add a
`context::Features` field for each).

## 14. Pairing and device rules

Each rule has an owner: `shared` (the API crate's `SamplerDescEx::check`,
run by both hosts), `VkHost`, or `caller` (a pairing only the code that sees
both the sampler and the view can refuse, as in RFC 0011 section 8.4).

| # | Rule | Owner | Result |
|---:|---|---|---|
| P1 | `reduction` is `Min` or `Max` with `compare.is_some()`. | shared | `InvalidArgument("sampler reduction with compare")`. D3D12's filter enum encodes comparison *as* a reduction type, so the combination cannot be expressed; `VUID-VkSamplerCreateInfo-compareEnable-01423` requires `WEIGHTED_AVERAGE` when compare is on. |
| P2 | A border component is NaN or infinite. | shared | `InvalidArgument("sampler border colour")`. |
| P3 | `reduction != WeightedAverage` and `sampler_reduction == false`. | VkHost | `Unsupported("sampler reduction")`. Also `VUID-VkSamplerCreateInfo-pNext-06726`. |
| P4 | `CustomFloat` that is not one of the three built-ins after canonicalisation, and `sampler_custom_border_colors == false`. | VkHost | `Unsupported("sampler custom border colour")` (`VUID-VkSamplerCreateInfo-customBorderColors-04085`). |
| P5 | A new custom-border sampler when `max_custom_border_colors` samplers already exist. | VkHost | `Unsupported("custom border colour samplers exhausted")` (section 14.2). |
| P6 | A reduction sampler sampling a view whose format lacks `VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT`. | caller | Invalid usage in Vulkan. `VkHost` offers a host-specific query beside `image_slot` (section 14.1). |
| P7 | A custom-colour sampler with a view of one of four packed 16-bit formats. | caller | `VUID-VkSamplerCustomBorderColorCreateInfoEXT-format-04015` needs a format when it is sampled; the neutral `Format` has none of them, so the rule has no case today and is recorded for the format that adds one. |
| P8 | A custom border colour with `r != a` (compared by bits) sampling an A8 view on the fallback path. | caller | The fallback view's border sample is `(0, 0, 0, Br)` and native A8's is `(0, 0, 0, Ba)` (RFC 0011 sections 3.2 and 7.5); they agree only when `Br == Ba`. Section 14.3. |
| P9 | The existing `check_sampler` rows (`"sampler anisotropy"`, `"sampler lod bias"`, `"sampler lod range"`, and `"sampler mirror once"` until #274). | VkHost | Unchanged. They apply to the extended form. |
| P10 | `unnormalizedCoordinates`. | n/a | There is no field for it (section 20). |

### 14.1 Format support for reduction (P6)

`filterMinmaxSingleComponentFormats` guarantees a minimum set of single-component
formats (R8, R16, R32 variants and some depth formats) supports min/max.
Other formats' support is a per-format feature bit, `VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT`.
A sampler and a view meet in the shader, so the host cannot refuse the pair at
creation. Two things make it reachable for the caller: `VkHost` already knows
a view's format at `image_slot` time, so a `VkHost::view_supports_reduction(view)`
query (host-specific, beside `image_slot`, not on `HostGpu`) answers it per view;
and the sampler slice's demo measures the formats the neutral API can express
and records the table, so the slice does not rest on a promise. D3D12 has the
same shape (min/max filtering is per-format there too).

### 14.2 `maxCustomBorderColorSamplers` and the slot count

`VUID-VkSamplerCreateInfo-None-04012` says the number of simultaneously created
samplers with a custom border colour is the device's
`maxCustomBorderColorSamplers`. The slot array holds `N` slots (RFC 0005
section 4.5; clamped by the per-stage and descriptor-buffer limits), and equal
descriptions share a slot, so the live custom-colour samplers never exceed `N`.
But a slot let go is retired against a submission and its `VkSampler` is
destroyed only when that submission completes, so a sampler that no slot holds
still counts against the device's number until then. The rule: `VkHost` counts
the custom-colour samplers it has created and not yet destroyed, collects
completed retirements first (as it does for `"sampler slots exhausted"`), and
refuses with `"custom border colour samplers exhausted"` if the count is still at
the limit. `Features::max_custom_border_colors` reports `min(maxCustomBorderColorSamplers,
N)`. (SX3: a slot and its sampler are freed together, so the count can pass the
limit only where the device's number is below the slot count; section 19.3.)

### 14.3 The A8 fallback and custom border colours (P8)

RFC 0011 section 5.2 quotes the specification: with a non-identity component
swizzle, an opaque-black border sample is poison unless the device enables
`borderColorSwizzleFromImage` or the sampler names the mapping. With
`borderColorSwizzleFromImage` the swizzle applies to the border, so the
fallback `(ZERO, ZERO, ZERO, R)` view returns `(0, 0, 0, Br)`. RFC 0011
section 3.2 says native A8 returns `(0, 0, 0, Ba)`. They are equal only when
`Br == Ba`. For the built-in colours that is transparent black (equal), opaque
white (equal) and opaque black (`Br = 0`, `Ba = 1`: the hazard RFC 0011 section
8.4 guards). A custom colour widens the hazard from one colour to every colour
with `r != a`.

**Decision.** The route's pairing check (RFC 0011 section 8.4) generalises from
"opaque-black border" to "border whose `r` and `a` differ by bits", for the
three built-ins and for `CustomFloat`. The host's part is unchanged: a defined
result. The host cannot know the pair, and a per-sampler
`VkSamplerBorderColorComponentMappingCreateInfoEXT` cannot fix it, because one
sampler meets both native and fallback views. Slice SX3 also does what RFC 0011
section 7.5 promised and this repo has not done: enable `borderColorSwizzle` and
`borderColorSwizzleFromImage` where the device offers them (`VK_EXT_border_color_swizzle`),
record them in `context::Features`, and add a device run of the A8-fallback
border sample, which RFC 0011 section 7.5 defers to the border growth. Until that lands the
fallback pairing result is poison on a device without the second feature, and
the route check is the only guard (RFC 0011 section 12.2).

### 14.4 Descriptor buffers and immutable samplers

- **Immutable samplers.** `VUID-VkDescriptorSetLayoutBinding-pImmutableSamplers-04009`
  forbids a custom border colour on a sampler passed as an immutable sampler. The
  sampler array (binding 1) has no immutable samplers (RFC 0005 section 4.5), and
  RFC 0008 section 5's static samplers are slots in that array plus an S# table in
  memory, not Vulkan immutable samplers. The rule does not apply and should never
  be made to apply.
- **Descriptor buffers.** The sampler array is a descriptor buffer
  (`VK_EXT_descriptor_buffer`). The pages of the specification this RFC read for
  `vkGetDescriptorEXT` and for descriptor sets do not state any rule that ties a
  custom-border sampler to a descriptor buffer, so none is claimed. Slice SX3's
  first step is a validation-clean run that writes a custom-border sampler into
  the array and samples with it; if validation refuses it, the host reports
  `sampler_custom_border_colors = false` and the slice records why (O-8).
  The run was clean (section 19.3), so the host reports the flag.

## 15. Slot sharing

RFC 0005 section 4.6 and RFC 0008 section 4 share a slot between equal
descriptions. With two description types, "equal" needs a definition.

**The key.** `SamplerSlots` keys its slots by a canonical `SamplerKey`:

1. Canonicalise: `SamplerDescEx::canonical()` replaces a `CustomFloat` border
   that equals a built-in colour (by value: `(0,0,0,0)`, `(0,0,0,1)` or
   `(1,1,1,1)`, so `-0.0` equals `0.0`) with that built-in, so it takes no
   custom-colour budget and shares with a legacy sampler that names it.
2. If `to_legacy()` is `Some`, the key is the `SamplerDesc` itself. A legacy
   `Descriptor::Sampler(desc)` and a `Descriptor::SamplerEx` that is
   `from_legacy(desc)` share one slot, one `VkSampler` and one S# record.
3. Otherwise the key is the full `SamplerDescEx`, compared field by field with
   the border compared by its bit patterns (`[u32; 4]`) and every other `f32`
   by `==`, as today.

The `f32` fields stay compared by `==`, as in the legacy key. A NaN LOD or bias
never reaches the table (`check_sampler` refuses it before the lookup), and
`-0.0` and `0.0` build identical samplers, so sharing them is correct. Only
the border is by bits, because it is the one float a NaN could reach and
because two colours that differ only in a payload bit are distinct inputs
(P2 refuses NaN and infinity first, so by-bits and by-value agree on every
accepted colour; the rule exists so the key has no `PartialEq` surprises).

`SamplerDescEx` derives `PartialEq` only, as `SamplerDesc` does. The key type is
the host's own (`Eq` over a canonical form), so no API type gains `Hash` over a
float.

## 16. Mapping to Vulkan

| Neutral | Vulkan |
|---|---|
| `min_filter`, `mag_filter`, `mip_filter` | `minFilter`, `magFilter`, `mipmapMode`. |
| `reduction` | `VkSamplerReductionModeCreateInfo` in the `pNext` chain when not `WeightedAverage`. |
| `border` built-in | `VK_BORDER_COLOR_FLOAT_*`, as today. |
| `border` `CustomFloat` | `VK_BORDER_COLOR_FLOAT_CUSTOM_EXT` plus `VkSamplerCustomBorderColorCreateInfoEXT { customBorderColor, format: VK_FORMAT_UNDEFINED }`. |

`maxAnisotropy` with a non-`Linear` min or mag filter is accepted: Vulkan allows
it and the S# anisotropic filter codes (Table 46: `aniso-point`, `aniso-linear`)
have both. No row is added.

The same mapping serves the S# path in `texture.rs` (the demo path that
decodes a console S#): `XY_MAG_FILTER`/`XY_MIN_FILTER` already name separate
filters, and `FILTER_MODE` (Table 46, bits 30:29: 0 blend, 1 min, 2 max) maps to
`reduction`. Slices SX1 and SX2 relax RFC 0005's "must be 0" rows for them
exactly as far as the host accepts them.

## 17. Stance of `MockHost`

`MockHost` implements none of this, as RFC 0009 section 2.5 says of default-method
groups: its `Features` literal sets `extended_samplers`,
`sampler_reduction` and `sampler_custom_border_colors` to `false` and
`max_custom_border_colors` to 0, it keeps the default `create_root_signature_ex`,
and `write_descriptors` answers `Unsupported("extended samplers")` for
`Descriptor::SamplerEx`. The portable oracle requires either that name (flag
false) or the capability's behaviour (flag true), as for every other group.

The rows P1 and P2 are device-free and live in one shared function,
`SamplerDescEx::check`, which `VkHost` calls and the API crate tests directly,
so `MockHost` is not needed to keep them honest. This is the deliberate contrast
with typed views (section 8): there `MockHost` is the policy host because the
field exists on a required method's argument; here the capability is a default
method group and the API's own tests carry the shared rows.

## 18. Amendments to RFC 0004, RFC 0005, RFC 0008, RFC 0009 and RFC 0011

These land with the slice that makes them true, each as a short note beside the
text it changes (the blockquote-note convention those RFCs already use). This RFC
changes none of their text itself, apart from a one-line pointer in each
(section 22).

**RFC 0005.**

- Section 4.4 (S# table): `FILTER_MODE` "must be 0" becomes "0, 1 or 2 where
  `Features::sampler_reduction`" (SX2); `XY_MAG_FILTER`/`XY_MIN_FILTER` map to
  `mag_filter`/`min_filter` (SX1); `BORDER_COLOR_TYPE` 3 (table colour) stays
  refused, because the table's contents are not in the S#.
- Section 6 refusal list: "min/max reduction filters" leaves the refused list in
  SX2.
- Section 4.6 (pairing): add that a pairing's validity can depend on the view's
  format (P6) and on the A8 path (P8), and who owns each.

**RFC 0008.**

- Section 5 (static samplers): `create_root_signature_ex` and
  `StaticSamplerEx` carry the same descriptions to the same slots. Static and heap
  samplers still accept the same descriptions.
- Section 7.3 (refusals): the rows P1-P5 and the typed-view rows of section 8 are
  added to the table, and the row "a buffer view with a stride (structured) or a
  format (typed)" loses its typed half in TV3.
- Section 4 (the heap record table): the V# row gains the typed V# of section 10
  and its note ("V# word 3 holds the format and out-of-bounds fields, which no
  landed slice decodes. It stays 0 until one does") is replaced in TV3, when the
  slice that decodes word 3 lands.
- Section 7.3, the `AddressMode::Border` row ("`SamplerDesc` has no colour
  field") has been stale since #254 and #262 added the three built-in colours;
  SX3 rewrites it for the custom colour.

**RFC 0009.**

- Section 2.5: "`MockHost` opts in to nothing" gains the exception of
  `typed_buffer_views` (TV3), because a typed view is a field of a required
  method's argument, not a default-method group. The extended-sampler fields
  stay `false` on `MockHost` (section 17).

**RFC 0011.**

- Section 7.5 and section 8.4: the statement that no border sample reaches the
  host is stale (section 12); the pairing check generalises to `r != a`
  (section 14.3).

**RFC 0004.**

- The status line's "typed buffer views remain refused" and the S5c text are
  pointed at this RFC.

## 19. Slice plan for extended samplers

| Slice | Content | Demo and readback |
|---|---|---|
| **SX1** | The API of section 13 (`SamplerDescEx`, `SamplerReduction`, `SamplerBorder`, `Descriptor::SamplerEx`, `StaticSamplerEx`, `RootSignatureDescEx`, the default `create_root_signature_ex`, the four sampler `Features` fields), the shared `check`, the canonical key and `SamplerSlots` change, and `VkHost`: separate min/mag filters, the legacy equivalence, `extended_samplers = true`. Reduction and custom colours stay refused by name. The `texture.rs` S# decode accepts separate min/mag. | `texsample --vkhost`: a 4x4 texture sampled with a nearest-min, linear-mag sampler at a minified and at a magnified coordinate; the two results differ and each equals the CPU reference. A legacy sampler and a `from_legacy` extended sampler on the same description return one slot (asserted). |
| **SX2** (landed, #282) | `sampler_reduction`: enable `samplerFilterMinmax`, record it and `filterMinmaxImageComponentMapping`, map `Min`/`Max`, P1, P3, P6 and `view_supports_reduction`. The S# `FILTER_MODE` mapping. | `texsample --vkhost`: a 2x2 texture whose texels are distinct, sampled bilinearly at the centre with `WeightedAverage`, `Min` and `Max`; the readback is the average, the smallest and the largest of the four. A `compare` plus `Min` asserts P1. Lavapipe records the formats that lack the feature. |
| **SX3** (landed, #283) | `sampler_custom_border_colors`: enable `VK_EXT_custom_border_color` (`customBorderColors`, `customBorderColorWithoutFormat`) and `VK_EXT_border_color_swizzle` where offered, P2, P4, P5, the counting of section 14.2, the descriptor-buffer validation run of section 14.4, canonicalisation of built-in-equal colours, and the A8 border device run of section 14.3. The route-check generalisation is the caller's. | `texsample --vkhost`: a texture sampled outside `[0, 1]` with `AddressMode::Border` and a custom colour `(0.25, 0.5, 0.75, 0.125)` returns exactly that colour (from a float image; an 8-bit image returns it within half an 8-bit step, section 19.3); a colour equal to opaque white takes no custom budget and shares a slot with the built-in; a native A8 view returns `(0, 0, 0, 0.125)` and the fallback view returns `(0, 0, 0, 0.25)` (the P8 difference, observed, not hidden). |

### 19.1 SX1 as landed (#281)

SX1 implements the section 13 API, `SamplerDescEx::check`, the canonical key and
the `VkHost` mapping of separate min/mag filters. The decisions the RFC left
open, each chosen by the rules above:

- **`Features` field position.** The four fields are appended after
  `sampler_mirror_once`, because `typed_buffer_views` (section 8) has not
  landed. The order among them and the default (`false`/`0` in both presets and
  on `MockHost`) are section 13.2's.
- **What `check` carries.** `SamplerDescEx::check` carries both device-free rows,
  P1 then P2 (section 17 puts both in the one shared function), so SX2 and SX3
  do not touch it. In `VkHost` it runs first (`InvalidArgument` beats
  `Unsupported`), then the two capability rows P3 and P4, which SX1 answers
  unconditionally because no flag is true yet: `Unsupported("sampler
  reduction")`, then `Unsupported("sampler custom border colour")`, then the
  existing `check_sampler` rows. SX2 and SX3 replace the unconditional refusal
  with the flag test.
- **Canonicalisation lands in SX1**, not SX3: the key needs it. A `CustomFloat`
  equal by value to a built-in colour is that built-in colour, accepted without
  `sampler_custom_border_colors`, taking no custom budget and sharing the built-in
  sampler's slot.
- **The key is the canonical `SamplerDescEx`.** Section 15's two cases (a legacy
  `SamplerDesc` when `to_legacy()` is `Some`, else the full extended description)
  are one rule: `from_legacy` is injective, so equality of canonical extended
  descriptions is equality of the section 15 keys. `SamplerKey` in
  `vkhost/roots.rs` is that rule, and every legacy entry point converts first.
- **Order of refusals for `Descriptor::SamplerEx`.** The descriptor-kind row
  (`InvalidArgument("descriptor kind mismatch")`), as for every descriptor, then
  the capability: `MockHost` answers `Unsupported("extended samplers")`; `VkHost`
  runs the shared and capability rows, and `Unsupported("texture binding
  features")` on a device without RFC 0005's set, as for a legacy sampler.
- **`Features::extended_samplers` on `VkHost`** is true exactly where RFC 0005's
  set exists (section 13.2 says "where RFC 0005's set is available"), not
  unconditionally, and `create_root_signature_ex` answers
  `Unsupported("extended samplers")` where it is false.
- **A host-specific slot accessor.** `VkHost::acquire_sampler_slot_ex(&SamplerDescEx)`
  sits beside `acquire_sampler_slot` (neither is on `HostGpu`), so the demo can
  assert that a legacy sampler and its `from_legacy` form return one slot.
- **The `texture.rs` S# decode needed no change.** It already decodes
  `XY_MAG_FILTER` and `XY_MIN_FILTER` separately and builds the `VkSampler` with
  both; SX1 pins that with a differing-filters test and records it in RFC 0005
  section 4.4.
- **The demo selects the filter with the LOD.** Vulkan magnifies at a
  non-positive LOD and minifies above it, so `texsample --vkhost` draws each
  sampler at LOD 0 and at LOD 1 of a one-level image, a quarter texel off every
  texel centre. Nearest results are compared exactly and bilinear ones within
  one 8-bit step of a CPU model (the run prints the worst step it saw).

### 19.2 SX2 as landed (#282)

SX2 reports `Features::sampler_reduction`, maps `Min`/`Max`, answers P3 by the
flag, adds `VkHost::view_supports_reduction` for P6, and maps the S# `FILTER_MODE`
field. The decisions the RFC left open, each chosen by the rules above:

- **The device half.** `Context` enables `samplerFilterMinmax` from a fresh
  `VkPhysicalDeviceVulkan12Features` (core in Vulkan 1.2, so no extension) and
  records it with `filterMinmaxImageComponentMapping`, read from
  `VkPhysicalDeviceSamplerFilterMinmaxProperties` in the existing properties
  query. `context::Features::sampler_reduction()` is their conjunction
  (section 13.2).
- **`Features::sampler_reduction` also needs `extended_samplers`.** Section 13.2
  says "what the device proves", but a reduction sampler lives in a slot of RFC
  0005's set, so a host with no set cannot create one. `VkHost` reports the flag
  as `extended_samplers && device proof`, which keeps the flag's meaning ("`Min`
  and `Max` are accepted") true.
- **P3 is a flag test.** `check_sampler` takes the flag as an argument (the
  slice replaces SX1's unconditional refusal, section 19.1), after the shared
  rows P1 and P2 and before the custom-colour row, so the order of refusals
  is unchanged. P3 applies to the slot, the static-sampler and the heap-write
  routes alike, because all three call `check_sampler`.
- **The reduction mode is a `pNext` struct the caller chains.** `sampler_info`
  no longer refuses a reduction; `reduction_info` returns the
  `VkSamplerReductionModeCreateInfo` (none for the weighted average, which is
  the default), and the one `vkCreateSampler` call site chains it. The mode is
  part of the canonical key already (section 15 compares every field), so a
  `Min`, a `Max` and an average sampler of one set of filters are three slots.
- **`view_supports_reduction(view) -> GpuResult<bool>`** answers the format rule
  of P6 alone: the Vulkan format the view is stored in (an `A8Unorm` view of a
  fallback texture is `R8_UNORM`, section 14.3's path) has
  `SAMPLED_IMAGE_FILTER_MINMAX`. It does not fold in `Features::sampler_reduction`
  (P3) or the view's usage, so a caller reads each rule from its own place, and
  it answers `InvalidHandle` for a dead view and `false` for a format with no
  Vulkan mapping.
- **The S# decode maps and does not gate.** `TranslatedSamplerDescriptor::decode`
  is device-free, so it reads `FILTER_MODE` 0, 1 and 2 into
  `SamplerState::reduction_mode` and keeps 3 (reserved) as
  `"sampler min/max filter"`. `create_sampler(&Context)` chains the mode and
  refuses 1 and 2 by that same name where `Features::sampler_reduction()` is
  false. The create info stays a `'static` value without the chain, so
  `create_info` documents that the caller adds the reduction struct.
- **The demo's table.** `texsample --vkhost` asks `view_supports_reduction` of a
  sampled 4x4 texture of every neutral format and prints the formats that lack
  the feature (section 14.1's "records the table"). On the RX 7900 XT the 14 BC
  formats lack it and 47 of the 61 creatable formats have it (the 62nd,
  not creatable as a sampled 4x4 texture, is counted apart). A8 is in the
  supporting set on the native path (the only one AMD RX 7900 XT/XTX (RDNA3) takes; the fallback
  path's `R8_UNORM` view follows the same format rule, not run here). The demo
  reads the average, minimum and maximum of a 2x2 image back at the centre,
  where all four texels weigh a quarter; the specification takes the minimum
  and maximum over footprint texels "with non-zero weights", and the demo does
  not sample off-centre footprints. The image is `R8G8B8A8Unorm` where that
  format has the min/max feature and `R8Unorm` (red only compared) where it
  does not, because section 14.1 guarantees only single-component formats; the
  run prints which it used, so a device that lacks the RGBA8 bit still proves
  reduction without drawing an invalid pairing.
- **No `gfx10-spv` change.** The S# path is `texture.rs`; the shader reads only
  word 0 (the slot) as before.

### 19.3 SX3 as landed (#283)

SX3 reports `Features::sampler_custom_border_colors` and
`max_custom_border_colors`, maps `SamplerBorder::CustomFloat`, answers P4 by the
flag and P5 by the count, enables `VK_EXT_border_color_swizzle` where offered,
and runs the descriptor-buffer validation (section 14.4) and the A8 border
(section 14.3). It changes no API-crate code: `SamplerBorder::CustomFloat`,
`canonical` and the P2 row came with SX1. The decisions the RFC left open, each
chosen by the rules above:

- **The device half.** `Context` enables `VK_EXT_custom_border_color` where the
  device offers it, and each of `customBorderColors` and
  `customBorderColorWithoutFormat` from a fresh
  `VkPhysicalDeviceCustomBorderColorFeaturesEXT`, flag by flag from its own query
  bit, recording each in `context::Features` with
  `maxCustomBorderColorSamplers` (`VkPhysicalDeviceCustomBorderColorPropertiesEXT`,
  queried when the extension is on).
  `context::Features::sampler_custom_border_colors()` is the conjunction of both
  features and a non-zero limit (section 13.2); one feature alone proves
  nothing. `VK_EXT_border_color_swizzle` is enabled independently of that
  conjunction, wherever the device has it and the first extension (which it
  requires), with `borderColorSwizzle` and `borderColorSwizzleFromImage` each
  from its own query bit and recorded as `border_color_swizzle` and
  `border_color_swizzle_from_image`: section 14.3 wants them where offered
  because the fallback A8 view's built-in opaque-black border depends on them
  too.
- **`Features::sampler_custom_border_colors` also needs `extended_samplers`**,
  as SX2 did for reduction: a custom colour lives in a slot of RFC 0005's set.
  `max_custom_border_colors` is `min(maxCustomBorderColorSamplers, N)` where `N`
  is the slot count the set was built with (1024 on the RX 7900 XT, whose device
  limit is 4096), and the flag is true exactly when it is non-zero.
- **P4 is a flag test**, as P3: `check_sampler` takes the flag after the
  reduction flag, so the order of refusals (shared rows, P3, P4, the legacy rows)
  is unchanged, and it applies to the slot, the static-sampler and the
  heap-write routes alike.
- **The colour is a `pNext` struct the caller chains**, as the reduction mode is:
  `sampler_info` maps a custom border to `FLOAT_CUSTOM_EXT` and
  `custom_border_info` returns the `VkSamplerCustomBorderColorCreateInfoEXT`
  (`format: UNDEFINED`), `None` for a built-in colour, including a custom one
  equal to a built-in by value. No `VkSamplerBorderColorComponentMappingCreateInfoEXT`
  is chained, as section 14.3 decided.
- **P5 counts at the set.** `TextureSet` owns a `CustomBorders` count of the
  custom-colour samplers it has created and not destroyed, and every
  destruction path (`release_sampler`, `due`, teardown, the collection that
  `acquire_sampler` and `hold_sampler` run first) uncounts. The check sits in
  `write_sampler`, the one place a sampler is created, so only a new sampler
  (not a shared slot) spends budget and the refusal comes after the slot rows,
  with nothing created. Because a slot and its sampler are freed together, the
  count never exceeds the occupied slots, so P5 is reachable only on a device
  whose limit is below the slot count; the rule is kept because section 14.2
  states it and the cost is one comparison. `VkHost::custom_border_samplers()`
  (beside `acquire_sampler_slot_ex`, not on `HostGpu`) exposes the count so the
  demo can assert that a colour equal to a built-in one takes none.
- **O-8 is settled: legal.** Writing a custom-border sampler into the
  descriptor-buffer sampler array and sampling with it is validation-clean on the
  RX 7900 XT and on lavapipe (Mesa 26.2), so no fallback was needed and the
  host reports the flag from the device's proof alone.
- **"Returns exactly that colour" holds for a float image.** The RX 7900 XT
  stores a custom colour with the precision of the sampled image's format: from
  an `R8G8B8A8Unorm` image `(0.25, 0.5, 0.75, 0.125)` reads
  `(0.2509804, 0.5019608, 0.7490196, 0.1254902)`, the nearest 8-bit values, half
  an 8-bit step off at the worst (lavapipe returns the float unchanged). The
  demo therefore compares a `R32G32B32A32Float` image's border bit for bit into
  a float target, and an 8-bit image's within half an 8-bit step, printing the
  worst step it saw. A caller that needs a colour exactly samples a float
  format; the neutral API does not promise more than the format holds.
- **The A8 border run (section 14.3) is observed.** `texsample --vkhost` opens a
  host on each path after the main one is gone (`A8Hook::Auto`, then
  `A8Hook::Fallback`, each on its own `Context`) and samples an `A8Unorm` texture
  outside `[0, 1]` with the custom colour: native `(0, 0, 0, 0.125)` (`Ba`) and
  fallback `(0, 0, 0, 0.25)` (`Br`), as P8 says, both within the 8-bit step above
  (`borderColorSwizzle` and `borderColorSwizzleFromImage` are true on both
  devices). The fallback half runs only where `borderColorSwizzleFromImage` is
  on, because without it the border of a swizzled view is undefined (section
  14.3) and the demo, like SX2's, never draws an invalid pairing: it names the
  half `SKIPPED` instead; a device with no native A8 skips the native half by
  name. Nothing in the host refuses the pairing: the route check stays the
  caller's.
- **The static sampler and heap-write routes need no code.** Both call
  `check_sampler` and `acquire_sampler`, so a custom colour is accepted or
  refused by name there with the slot's flag; `resources --vkhost` follows the
  flag for both, as it does for reduction.

SX1-SX3 touch no `gfx10-spv` code, so their evidence is the host demos and the
API crate's tests (a shared-row unit test per string, the key tests, a
`tests/growth.rs`-style test that the default `create_root_signature_ex` answers
`Unsupported("extended samplers")` on `MockHost` and through `Box<dyn HostGpu>`,
and that both presets report no extended sampler capability).

> [RFC 0013](0013-bindless-descriptor-heap-roots.md) (bindless descriptor-heap roots) composes with this RFC: a typed V# loaded from a heap is the same value as one loaded from a table, so TV1-TV4 neither wait for it nor block it (its section 13).

## 20. Deferred

Each is named so that it is refused by a stable string or has no field.

- **Integer border colours** (`VK_BORDER_COLOR_INT_CUSTOM_EXT`): blocked on
  integer sampled views. RFC 0005 section 6 refuses integer sampled formats, and
  the border type must match the view's sampled type (stated for a named
  `format` by `VUID-VkSamplerCustomBorderColorCreateInfoEXT-format-07605`; with
  the `VK_FORMAT_UNDEFINED` this RFC uses, section 16, the pairing is the
  caller's, as P6 and P8 are), so a float custom colour is never meaningfully
  paired with an integer view. `SamplerBorder` is
  `#[non_exhaustive]` to take a `CustomInt` variant later.
- **Unnormalized coordinates.** Table 46 has `force unnormalized` (bit 15).
  Vulkan's `unnormalizedCoordinates` constrains the sampler heavily
  (`VUID-...-01072` to `-01077`: equal filters, nearest mip mode, zero LOD
  range, clamp modes only, no anisotropy, no compare). It has no neutral field,
  and the S# path keeps refusing the bit by name. A later design adds a field and
  those rows.
- **Console-only sampler modes with no Vulkan equivalent**: Table 46 clamp modes
  `ClampHalfBorder` (4), `MirrorOnceHalfBorder` (5) and `MirrorOnceBorder` (7),
  and the table-colour border type. They stay refused by name (`"sampler
  half-border"`, `"sampler mirror once border"`, `"sampler border colour table"`).
  Mirror-once-to-last-texel (3) is `MirrorOnce`, which #274 handles.
- **Reduction with comparison** is invalid, not deferred (P1).
- **Sampler feedback**, as in RFC 0005 section 6.

### 20.1 UAV counters

A D3D12 structured-buffer UAV can have an append/consume counter, a hidden
32-bit value `IncrementCounter()`/`DecrementCounter()` change, at
`CounterOffsetInBytes` in the same or another resource. The neutral API has no
counter, and no UAV counter is read from `BufferView`.

**The facts.** This repo has no compiled shader that addresses a counter, so
how translated shaders reach it is unknown and this RFC does not guess. The
public guide shows one mechanism: section 12.13 describes `DS_CONSUME` (and its
`DS_APPEND` partner) as "for the traditional append buffer operations" on the
GDS, with "the M0 register enable[ing] the compiler to do indexing of UAV
append/consume counters", and section 2.3.2 says the GDS "contains support
logic for unordered append/consume ... operations to buffers in memory". That
is evidence the counter can live in the GDS; it is not evidence about the
console's compiled code.

**The three candidate ABIs.** None is chosen.

1. **A counter V# in the descriptor record.** The counter lives in memory next
   to the view: the heap record's second V# (bytes 16-31, today zero) addresses
   the counter. A shader loads it with the second descriptor and uses
   `buffer_atomic_add`/`_sub` with the return value. *Minimal design:* a
   `BufferView` gains a counter address through a new
   `Descriptor::BufferWithCounter(BufferView, GpuAddress)` (a new variant, so
   no `BufferView` field is added: RFC 0009 section 2.4), the host writes bytes
   0-15 as today and bytes 16-31 as a raw V# of 4 bytes at the counter address,
   and a `Features::uav_counters` flag gates it. The atomics are already
   translated (#264). No emitter change; the host and the descriptor layout
   change, and `copy_descriptors` already copies 32 bytes.
2. **A separate descriptor or root address.** The counter is a second
   descriptor in a table, or a root descriptor, that the shader names
   independently of the view (D3D12's "counter resource" is a separate
   resource). *Minimal design:* nothing in `BufferView`; the caller creates the
   counter as an ordinary raw view of 4 bytes and binds it. The shader backend
   needs no change. What the host adds is a documentation rule and a
   conformance case, plus the D3D12-side `CreateUnorderedAccessView` mapping
   that supplies the counter resource's address to the second descriptor. It is
   the cheapest and the least faithful to a console that packs the counter with
   the view.
3. **GDS.** The counter is an offset in the global data share and the shader
   uses `ds_append`/`ds_consume`/`ds_add_*` with `gds` set and `M0` carrying the
   base and size (section 10.5). *Minimal design:* GDS does not exist on
   Vulkan, so the emitter lowers the `gds` forms to atomics on a device buffer
   the host reserves (a GDS emulation buffer, addressed through a root field),
   and the host must preserve the buffer across submissions. `ds_ordered_count`
   and domain-ordered append have ordering semantics that a device buffer does
   not provide, and RFC 0007 section 3.1's refusal of GDS stays until a design says
   how. It is the largest design.

The evidence that picks one is a compiled shader that uses a UAV counter: the
instruction it emits for the increment, and where its counter address comes from
(a second V#, a user-data SGPR, or `M0`). Until a slice has that, the three stay
candidates, the neutral API gains no counter, and `Unsupported("uav counter")`
is the name a first host answers with.

## 21. Evidence and the ambiguity register

### 21.1 The packed-order readback (O-1)

**What it must prove.** That the helper's packed rows (section 7.3, Reading M)
write and read the bytes the neutral `Format` documents (D3D12's layout, which
is also Vulkan's `B10G11R11_UFLOAT_PACK32` and `A2B10G10R10_UNORM_PACK32`),
using an oracle that is independent of the helper and of a CPU copy of its
table.

**The oracle is the device's own decode.** A CPU model of the helper checks the
helper against itself and proves nothing about the packing. So:

1. *Store direction.* The demo stores known component values through the
   helper into a buffer, copies the buffer into an image of the matching
   Vulkan packed format (`vkCmdCopyBufferToImage`; the byte layout of the
   format is the specification's), and reads the image back with `image_load`
   as floats (the path `texload` proves). The device decodes the bytes; the
   test asserts the decoded components equal the stored ones.
2. *Load direction.* The demo clears a packed-format image to known values with
   the device, copies it into a buffer (`vkCmdCopyImageToBuffer`), and loads it
   through the helper with `buffer_load_format_*`; the loaded components must
   equal the cleared ones.
3. Component values are distinct per channel so no permutation of the fields
   collides: for `R11G11B10Float`, `(1.0, 2.0, 4.0)`, whose packed word under
   the D3D12 layout is `0x8820_03C0` (`f11(1.0) = 0x3C0`, `f11(2.0) = 0x400`,
   `f10(4.0) = 0x220`), and for `R10G10B10A2Unorm` four values that differ
   (1023, 512, 256 and 1 of 3).

This is proof for a *host-encoded* V# only. It proves that code 36 as the host
writes it is what the helper decodes as D3D12's layout. It cannot prove which
code a console-authored V# uses for D3D12's layout, because the question there
is what AMD's hardware means by the name, and no host-side test can ask the
hardware.

**What would settle the console question.** Any one of: (a) a later AMD guide or
a GPUOpen machine-readable table that defines the packed layouts; (b) a GFX10
device (RDNA1 or RDNA2) on which a texel buffer of each packed Vulkan format is
created and its descriptor read with `vkGetDescriptorEXT`, so `FORMAT` (word-3
bits 18:12) is the driver's own code for the layout, which Table 37 and Table 47
then name. A newer-generation device's format numbering belongs to its own ISA
document, which this RFC did not compare to Table 47, so such descriptors are
not evidence here. (b) needs a device the working rules in CONTRIBUTING.md reserve, so it
is an owner action. Until one of them is recorded in this section, all 12 packed
codes (including twin codes `43`, `44–45`, `48–49`) use Reading M provisionally
(section 7.3).

### 21.2 The ambiguity register

| # | What the public text leaves open | Where | What this RFC does | What settles it |
|---:|---|---|---|---|
| O-1 | Bit order of the packed formats | Table 47 names | Reading M for all 12 packed codes, provisional (self-consistency only until hardware check) | 21.1 |
| O-2 | Whether the 14 undocumented codes are defined, and how | Table 47 omits them | Documented gap; unbound at runtime, refused when static | A later guide, or a device readback of a texel-buffer descriptor |
| O-3 | What `DST_SEL` selecting a component the format lacks returns | Table 31, Table 37 | The helper returns 0; the host encodes `SEL_1` for the fourth component of alpha-less formats | An RDNA2 device; unreachable for a host-encoded V# |
| O-4 | Alignment of formatted ops: "element size fixed at 4 bytes" (8.1.5) or `element_size` (8.1.7) | 8.1.5, 8.1.7 | Element alignment (`address % texel_bytes == 0`): sub-4-byte typed views accept 1-/2-byte alignment and 4/8/16-byte typed views enforce 4/8/16-byte alignment (#546) | Readbacks of `R8Uint` at `+1`/`+3` and `R16Uint` at `+2` in `mubuf --tbuffer --vkhost` |
| O-5 | A store with fewer components than the format, or a load with more | Table 31 | Stores write the missing components as zero; loads follow `DST_SEL` | A D3D12-shaped caller never produces it |
| O-6 | Rounding of float narrowing in the texture unit | not stated | Round toward zero, from the D3D rules | The owner; one constant |
| O-7 | `NUM_RECORDS` units when stride is non-zero and swizzle is off | Table 33 against Table 37 | Table 37, as `buffer_record` and the emitter already do | Unreachable for a host-encoded V# |
| O-8 | Whether a custom-border sampler is legal in a descriptor buffer | Vulkan descriptor-buffer text | Assumed legal; SX3's first step is the validation run | The validation layer on the target devices. **Settled by SX3 (#283): legal**, validation-clean on the RX 7900 XT and lavapipe |
| O-9 | Table 37 leaves word-3 bits 20:19 and 27:25 unlisted | Table 37 | Written as zero by the host, read by nobody | n/a |
| O-10 | Whether the payload of an `OOB_SELECT = 3` check for a format op is dwords or bytes | Table 35 | The texel's bytes | n/a: the host encoding uses `OOB_SELECT = 0` |

Note on §6.1 `OpFDiv` precision (measured in TV3 #410 on AMD RX 7900 XT): `R10G10B10A2Unorm[3]` (2-bit UNORM `3.0 / 3.0`) evaluates `OpFDiv` to `0x3f7fffff` instead of `0x3f800000` (1 ULP below 1.0, within Vulkan's 2.5-ulp `OpFDiv` bound, round-tripping to `3`). All 38 other formats of §7.4, in-range `W = 1`, and OOB `SEL_1` read back bit-exact on AMD RX 7900 XT/XTX (RDNA3).

### 21.3 Evidence per slice

Every typed-view and sampler readback in section 11 and section 19 is a demo
run on `--device <N> --validation` and on lavapipe through
`scripts/linux-validation.sh`, and a failing validation message fails the run
(CONTRIBUTING.md). Each slice's PR states the demo's readback line and, for `gfx10-spv`,
the `Coverage:` line. The shader tests assert values against an interpreter or a
CPU reference that implements section 6 on its own (CONTRIBUTING.md "Value-based,
portable shader tests"), never a sequence of emitted operations.

## 22. Documents this change updates

Docs only: no `.rs` file changes. The README's RFC index and its directory
description, the architecture document's record table and RFC table, and a
one-line pointer in RFC 0004, RFC 0005, RFC 0008 and RFC 0011 are the
cross-references. The text changes section 18 lists land with their slices.

## 23. Risks

- **A wrong packed order.** Reading M covers all 12 packed codes provisionally
  (#374): host-authored descriptors are self-consistent, while a console-authored
  descriptor using a twin code (`43`, `44–45`, `48–49`) rests on Reading M
  until hardware readback (section 21.1, O-1) confirms or flips it.
- **A format row wrong in one code.** Each documented code has a round-trip
  and a CPU-reference case in TV1/TV2; the table is generated from one source of
  rows, and a row's test is its own.
- **Shader size.** The runtime table and the helper add a fixed cost to a
  module that uses a runtime-format op, and nothing to others. The helper must
  stay branch-light; SX and TV demos run on lavapipe to catch a module the
  driver rejects.
- **`MockHost` narrowing.** `MockHost` stops accepting a `BC1` or a depth
  format as a typed view. No in-repo test relies on it (`rg 'format: Some'` finds
  only the refusal tests), but the RFC says so.
- **Rounding disagreement with a title's expectation.** O-6.
- **Custom border colours with descriptor buffers.** O-8; the slice's first step
  is the check, with a defined fallback.
- **The A8 fallback pairing widens** from one colour to every colour with
  `r != a` (section 14.3). The route owns the check; the host's result is
  defined and the A8 border run is a slice deliverable.
