# RFC 0013 - Bindless descriptor-heap roots

Status: proposed. Landed with issue #287 as a design record only. Each slice
in section 15 is a separate issue. **HR1 has landed** (#291; section 15.1
records what it decided): the neutral API only. **G1 has landed** (#292;
section 15.2): the `gfx10-spv` root block and the guarded SMEM read, with
`RootShape`, `RootField` and `SgprBinding` now `#[non_exhaustive]` (OD-2).
**VH1 has landed** (#293; section 15.3): `VkHost` implements `set_descriptor_heaps`
and heap fields and writes slot 0's sentinels, so `Features::descriptor_heap_roots`
is `true` on `VkHost` and stays `false` on `MockHost`. **G2 has landed** (#294;
section 15.4): a T# and an S# read from a heap feed `image_load`, `image_sample`
and `image_store`, and a zero S# is sampler slot 0. **VH2 has landed** (#295;
section 15.5): separate slot budgets for RFC 0005's three arrays, the device-limit
readback in `probe`, and scrub on release. **G3 has landed** (#296; section 15.6):
image loads and explicit-LOD samples under a narrowed EXEC with wave-uniform
descriptors, and the `s_andn1/andn2_wrexec_*` arm the waterfall's retire step
needs; the demo is `texload --waterfall`. **Both owner decisions are recorded**
(issue #308; section 18): OD-2 (`#[non_exhaustive]`, taken in G1) and OD-1 (the
slot floor, approved at the proposal).

Shader Model 6.6 lets a shader index the whole CBV/SRV/UAV heap and the whole
sampler heap directly (`ResourceDescriptorHeap[i]`, `SamplerDescriptorHeap[i]`)
with no root-signature table in between. The console form of this is a root
parameter whose user-data SGPRs carry the heap's base: the shader computes the
address of a record from the base and an index it computes itself, and loads the
record with a scalar memory read. No root parameter of that kind exists in
[RFC 0008](0008-root-signature-addressing.md)'s root block, so a translation
request that names one is refused before the shader backend runs.

Evidence (a shape-only census, no content): a synthetic suite of 26,503 shader
containers was translated through an adapter layer and `gfx10-spv` at `7645b5d`,
and every output was checked with `spirv-val --target-env vulkan1.3`. 11.71% of
the records translate today. The heap-root form blocks 44.0% of them: 5,218
records refuse at it first, and an estimated 6,446 more would reach it behind
other gates (by first refusal, pixel stage 35%, vertex stage 24%, compute 15%).
The adapter refuses the form by name (`graphics root parameter kind` or
`compute root parameter kind`) before `gfx10-spv` is called. This is the largest
single block in the census, and it needs a design rather than a patch because
three layers have to agree on it: the root block, the shader lowering and the
host's heaps.

The decisions, in one place:

| # | Decision | Section |
|---:|---|---|
| D1 | A heap root is one new root-parameter kind in each of three places: `gfx10-spv`'s `RootShape`/`RootField`/`SgprBinding` (one variant each, carrying a new non-exhaustive payload type), the neutral `RootParameter` (two unit variants, `ResourceHeap` and `SamplerHeap`), and the host's push block. `emit_*_root` keeps its signatures. | 6, 9 |
| D2 | The block field is a V#-shaped `uvec4`: heap address in words 0-1 (stride 0), the heap's size in bytes in word 2, word 3 zero. A bare address cannot be bounds-checked, and the same member type keeps RFC 0008 section 6.3's member comparison unchanged. | 6.2 |
| D3 | The width of the user-data value is not an ISA fact and no public text gives it. The layout entry carries the SGPR count, so both forms are defined: one SGPR (`Ptr32`, paired with a constant high dword like `TablePtr32`) and two (`Lo`/`Hi`). | 6.3 |
| D4 | The only accepted use of a heap value is an SMEM base (`s_load_dword{,x2,x4,x8,x16}`) with an immediate and a register offset. A wave-uniform outer branch skips the load when `base == 0 || size < 4`, and inside the non-empty branch each dword is guarded branchlessly against the field's size and address wrap through a safe-address select, so an out-of-range index or zero base reads a zero record and no module dereferences unmapped memory, on lavapipe included. | 7 |
| D5 | The base points at the heap's own device-addressed buffer, whose records are exactly RFC 0008 section 4's (32 bytes for a view record, 16 for a sampler record, zeroed at creation). No record layout changes. A heap bound as a resource heap is any shader-visible heap that is not a sampler heap; the one kind that accepts buffers, sampled textures and storage textures together is `ShaderResourceView`, so that is the kind a mixed (D3D12-shaped) heap uses. | 8 |
| D6 | The host supplies the base through a new default method `set_descriptor_heaps(list, heaps)` (D3D12's call, one heap of each kind, replacing the previous pair) and a flag `Features::descriptor_heap_roots`. Binding re-resolves the field on every pipeline bind and every heap change, so a heap switch inside a list needs no re-set of the other root arguments. | 9, 10 |
| D7 | Whole-heap indexing has no bound range to check, so "a shader never reads a freed or reused image slot" (RFC 0008 section 4) is held by scrubbing: when an image slot is released, every heap record that names it is zeroed. The list keeps only the heap alive. | 8.4 |
| D8 | Out of range is defined where D3D12 leaves it undefined: an index past the heap reads the zero record (RFC 0004's null descriptor). A zero T# is slot 0, the black 1x1 image; a zero V# has size 0; a zero S# is slot 0, the point/clamp sampler. `VkHost` does not write slot 0's sentinel image and sampler today (RFC 0005 section 4.5); VH1 does, and reads it back. | 7.3, 10.4 |
| D9 | Non-uniform indexing needs no new SPIR-V capability and no new decoration: image and sampler values are already decorated `NonUniform`, and a non-uniform index is a waterfall loop in the machine code, which the emitter already translates. What blocks it today is `"masked image load"` / `"masked image sample"`: the loop narrows EXEC before the image instruction. Lifting that refusal for descriptor-uniform operations is its own slice (G3). | 11 |
| D10 | A sampler read from the sampler heap is an S# whose word 0 is a sampler-array slot, exactly as for a table. The slot rules of RFC 0005 and RFC 0012 are unchanged. | 12 |
| D11 | The slot budget of RFC 0005's fixed set has to grow before a bindless heap is useful: it is 1,024 today. Separate budgets per array, with the numbers chosen by a device readback. The budgets size the arrays; they do not gate `Features::descriptor_heap_roots`, and a device whose arrays stay small refuses a record past them by the existing slot names. | 8.3 |
| D12 | `VK_EXT_descriptor_heap` is considered and deferred: its descriptors are driver-format records written through the API, which the console's byte-copied records are not. | 5 |
| D13 | Six slices (HR1, G1, VH1, G2, VH2, G3), each under 1,000 production lines, each with a hand-encoded shader that indexes a heap dynamically (and non-uniformly in G3), run with `--device <N> --validation` and on lavapipe. | 15 |
| D14 | Typed buffer views (RFC 0012 TV2-TV4; TV1 has landed) stay deferred and compose: a V# loaded from a heap is the same object as one loaded from a table, so the heap slices neither wait for them nor block them. | 13 |

## 1. The problem

### 1.1 What exists

RFC 0008 maps a `RootSignatureDesc` to one push-constant block and nothing else
(section 2): inline constants, a V# per root descriptor, one 64-bit address per
table range and one S# table address. Each parameter has a console form in user
data; the emitter treats a 32-bit table pointer as the base of a virtual table
whose real addresses are in the block (section 6.2).

A heap root has the same console shape as a table pointer (a 32-bit value in
user data, used as the base of scalar loads) and a different meaning. A table
is a short, statically typed, statically sized window onto a heap, so the
signature knows its ranges and counts. A heap root is the whole heap, indexed by
a value the program computes, with no static count and no static kind.

Where each layer stands today:

| Layer | Where | What it does with a heap root |
|---|---|---|
| Adapter | outside this repository | Refuses the console layout entry by name before translation (`graphics root parameter kind`, `compute root parameter kind`). |
| `gfx10-spv` root block | `crates/gfx10-spv/src/spirv/root.rs` | `RootShape` has `Constants`, `Descriptor` and `Table`; `RootField` the same three; `SgprBinding` has `Constant`, `Descriptor`, `TableLo`, `TableHi`, `TablePtr32` and the three sampler-table forms. None of the three enums is `#[non_exhaustive]`. A heap root cannot be expressed. |
| `gfx10-spv` SMEM | `emit_stage/memory.rs`, `smem_address`, `smem_load` | `s_load_dword*` is lowered as one unguarded `OpConvertUToPtr` + `OpLoad` per dword from `base pair + immediate + register offset`. A table pointer is accepted as a base (`analyze_table_ptrs`, `table_ptrs`); any other read of it is refused (`"table pointer arithmetic"`, `"table pointer read as data"`, `"table pointer high word"`). There is no range selection and no bounds check on this path: RFC 0008's status line still lists "dynamic-offset virtual table indexing and root-descriptor bounds checks" as open. |
| `gfx10-spv` images | `emit_stage/image.rs`, `exec.rs` | `image_load` and `image_sample` are refused whenever the EXEC value they read is not the entry value (`"masked image load"`, `"masked image sample"`; the one exception is a fragment `image_sample` in exact WQM). |
| API | `crates/gantry-host-api` | `RootParameter` is `#[non_exhaustive]` and has no heap form. `HostGpu` has no `set_descriptor_heaps`. `RootSignatureDesc` and `RootSignatureDescEx` are public-field structs. A heap is homogeneous (`DescriptorKind`), one of `ConstantBufferView`, `ShaderResourceView`, `UnorderedAccessView`, `Sampler`. |
| `VkHost` heaps | `vkhost/heaps.rs`, `records.rs` | A shader-visible heap is one `STORAGE_BUFFER` upload buffer with a device address, zeroed at creation, `HOST_COHERENT`, with 32-byte view records and 16-byte sampler records. `set_descriptor_table` resolves one range's address and refuses the range if any slot is unwritten. |
| `VkHost` slots | `vkhost/pipelines.rs`, `texture.rs` | `TEXTURE_SLOTS = 1024`, one count for sampled images, samplers and storage images, lowered to the device's per-stage limits. |

### 1.2 What a console layout entry carries

Observed, as shape only. A console native shader layout lists root parameters.
Each entry has a kind, a root slot index, the first user-data dword it occupies
and an SGPR count. The kinds seen are inline constants, a 64-bit buffer
address, a 32-bit descriptor-table pointer, a fixed sampler, and two heap kinds:
a heap base for the CBV/SRV/UAV heap and a heap base for the sampler heap. A
separate table lists the descriptor ranges the program reads, with a register
range, a stride and a descriptor width of four or eight dwords. A program that
indexes a heap computes its own index, so it has no entry in that second table.
The width of the heap-base entry is not uniform across what was observed (some
layouts carry it as one SGPR, a test layout carried two), and section 6.3 and
the ambiguity register (A-1) treat the width as data rather than as a fact.

### 1.3 What the RFC has to settle

The issue lists them; each has a section:

1. The neutral shape in `gfx10-spv` and the API, and its width (6, 9).
2. What the base points at under "descriptors are memory" (8).
3. How the host supplies and bounds it, switches it, and keeps it alive (7, 8.4, 9, 10).
4. Non-uniform indexing (11).
5. Samplers from the sampler heap (12).
6. The interaction with RFC 0012 (13).
7. The slice plan and its evidence (15, 16).

## 2. Rules

- **The neutral semantics are D3D12's**, as in [RFC 0011](0011-neutral-formats-a8.md)
  and [RFC 0012](0012-typed-buffer-views-extended-samplers.md). Where D3D12 leaves
  a behaviour undefined and a host must pick one, the RFC picks the safest and
  says so.
- **Descriptors are memory** ([RFC 0004](0004-shader-memory-addressing.md)). A
  heap root adds no binding, no descriptor set and no `Uniform`/`StorageBuffer`
  variable. RFC 0005's fixed texture set stays the only set/binding exception.
- **Never from memory.** Every ISA, D3D12 or Vulkan claim carries a section,
  table, heading or `VUID`. Where the public text is silent or ambiguous,
  section 18 records it and names the readback that settles it. Where the only
  evidence is a shape observation of console layouts, it is labelled as one.
- **RFC 0009 holds.** No required `HostGpu` method changes. New capability is a
  default method plus a `Features` flag that defaults to `false`. A struct a
  method takes does not grow. A new variant on an existing `#[non_exhaustive]`
  enum is not a break; a new type is a new type.
- **Safe addresses only.** No shader the emitter produces dereferences an
  address outside memory the host owns, whatever index the program computes. RFC
  0004 section 5 (S5b, S5c) already states this for V#s; this RFC states it for
  heaps.
- **Slices stay under the size rule.** Each slice in section 15 is sized to stay
  under 1,000 new production lines and names its split point.

## 3. Sources

The ISA text is AMD's public *"RDNA 2" Instruction Set Architecture* reference
guide (30 November 2020, 283 pages), published as a PDF on AMD's documentation
portal. Section and table numbers are the guide's, and "p. N" is its printed page
number ("N of 283" in the page footer), not the PDF page, as in RFC 0012 section
3. The D3D12 text is Microsoft's public DirectX-Specs repository: the *HLSL
Dynamic Resources* document (`d3d/HLSL_SM_6_6_DynamicResources.md`, version 1.00,
last changed in commit `43ca2e0` on 2024-09-04) and the *D3D12 Resource Binding*
specification (`d3d/ResourceBinding.md`, commit `57558ca`, 2026-10-27), cited by
heading. The Vulkan text is the Vulkan specification's source in
`KhronosGroup/Vulkan-Docs` at commit `ec77e84` (2026-12-04), cited by `VUID`,
feature name or section anchor. The documents move; a later revision that
changes a quoted sentence is a reason to re-read the section, not to trust the
quotation.

| Fact | Where |
|---|---|
| User-data SGPRs are loaded first, packed in order, from `SPI_SHADER_PGM_RSRC2_*.user_sgpr` and `COMPUTE_PGM_RSRC2.user_sgpr`: up to 32 for pixel and vertex shaders, up to 16 for compute | ISA section 3.12.2 "SGPR Initialization" (pp. 23-25) |
| The scalar ALU "operates on one value per wavefront" | ISA section 2 (p. 5) and the scalar-ALU bullet (p. 7) |
| SMEM reads 1 to 16 dwords into SGPRs, "intended primarily for loading ALU constants and for indirect T#/S# lookup" | ISA chapter 7 introduction (p. 51) |
| SMEM `SBASE` is an SGPR pair, `OFFSET` a 21-bit signed byte immediate, `SOFFSET` an SGPR byte offset ("Set this to NULL to disable"); a 2-dword read needs an even destination, 4 or more a multiple of 4 | ISA Table 27 (p. 51) |
| `ADDR = SGPR[base] + inst_offset + { M0 or SGPR[offset] or zero }`; "the two LSBs are ignored and treated as if they were zero" | ISA section 7.2.1 (p. 52) |
| An out-of-range SMEM dword is not read | ISA section 7.5 (p. 54) |
| A V# is four SGPRs (four aligned) | ISA section 8.1.8 and Table 37 (pp. 64-65) |
| A T# is "four or eight consecutive SGPRs" | ISA section 8.2.6 and Table 45 (p. 75) |
| An S# is "four consecutive SGPRs" | ISA section 8.2.7 and Table 46 (p. 76) |
| `v_readfirstlane_b32` copies one VGPR value to one SGPR | ISA instruction list, VOP1 opcode 2 (p. 137) |
| `ResourceDescriptorHeap[uint]`, `SamplerDescriptorHeap[uint]`; the uniform default and `NonUniformResourceIndex`; root-signature flags `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` (0x400) and `SAMPLER_HEAP_DIRECTLY_INDEXED` (0x800); the `SetDescriptorHeaps` ordering rule; volatile descriptors and data | SM 6.6 document, "ResourceDescriptorHeap and SamplerDescriptorHeap", "Root Signature Changes", "SetDescriptorHeaps and Set*RootSignature", "Descriptor and Data Volatility" |
| Out-of-bounds table indexing, the heap-size limits (1,000,000 descriptors, 2,048 samplers), the initial contents of a heap, one heap of each type per `SetDescriptorHeaps` call, descriptor-table state after a heap change | Resource Binding specification, "Out of Bounds Indexing", "Levels of Hardware Support", "Limits Invariant on Hardware", "Populating Descriptor Heaps with Descriptors", "Setting Descriptor Heaps" |
| Shader memory accesses are not bounds checked unless a feature says so | Vulkan section "Shader Out-of-Bounds Memory Access" (`shaders-execution-memory-access-bounds`) |
| `NonUniform` is required on the operand that names a non-uniform resource | `VUID-RuntimeSpirv-None-10148` (invocation group) and `VUID-RuntimeSpirv-None-10149` (subgroup) |
| Physical pointers need `Aligned` and a buffer created with the device-address usage | `VUID-StandaloneSpirv-PhysicalStorageBuffer64-04708`, `-06314`; `VUID-RuntimeSpirv-PhysicalStorageBuffer64-06315`, `-11819` |
| `shaderSampledImageArrayNonUniformIndexing`, `runtimeDescriptorArray`, `descriptorBindingPartiallyBound` | Vulkan features chapter |
| `VkPhysicalDeviceDescriptorHeapFeaturesEXT::descriptorHeap`, `ResourceHeapEXT`/`SamplerHeapEXT` | Vulkan features chapter; `VUID-StandaloneSpirv-OpUntypedVariableKHR-11347` |

What the public ISA guide does **not** contain: any definition of a user-data
ABI (which SGPR holds what, how wide a pointer is, what a heap is). It says only
that user-data SGPRs are loaded from registers the driver programs. The
meaning of a console layout entry is the console runtime's convention, which this
RFC knows only from shape observation. That is why section 6.3 defines both
widths and section 18 registers the question.

The SM 6.6 document is also silent on out-of-range heap indices. It says a
non-uniform index without `NonUniformResourceIndex` "may be undefined" and
nothing about an index past the heap. The Resource Binding specification says of
a descriptor table that "out of bounds indexing of any descriptor table from the
shader results in a largely undefined memory access", which "could produce a
device reset, but no worse". This RFC reads the same for a heap index, and
defines the behaviour a host takes (section 10.4).

## 4. What the shader does

Machine-level shape of a heap access, from the ISA text above and the layout
observation of section 1.2:

1. The runtime programs the heap base into user-data SGPRs (a layout entry: one
   or two SGPRs from a given user-data dword). The hardware loads user-data
   SGPRs first, packed (section 3.12.2).
2. The program computes an index, scales it by the record size, and issues an
   SMEM load from `SGPR[base]` with the scaled offset in `SOFFSET` or the
   immediate (Table 27, section 7.2.1). The record is four dwords (V#, S#) or
   eight (T#, or a V# in a 32-byte slot) read into consecutive SGPRs (Tables 37,
   45, 46).
3. The descriptor now lives in SGPRs, which are per wave. A vector memory or
   image instruction takes it as its resource operand. So a descriptor is
   uniform across the wave by construction, and a per-lane index can reach an
   image instruction only through a loop that makes it uniform (section 11).

The ISA gives `SBASE` as an SGPR pair. A one-SGPR heap base is therefore a
convention that the program completes with a high dword it sets itself: the same
shape as the 32-bit table pointer that `TablePtr32` already handles
(RFC 0008 section 6.2), and the reason the emitter ignores the high dword the
program builds (section 6.3).

The record size is baked into the machine code as a multiplier or a shift. The
host's strides (32 bytes for a CBV/SRV/UAV record, 16 for a sampler) come from
RFC 0004 section 1 and RFC 0008 section 4, which say they are the console's. The
ISA guide fixes only that a V# and an S# are four dwords and a T# four or eight
(Tables 37, 45, 46); it does not fix the heap's stride. If the console's heap
used another stride, every indexed read would hit the wrong record. A-3
registers it with the shape-only measurement that settles it.

## 5. Options

**A. A heap root is a table with a runtime count.** Reuse `RootField::Table`
with a `uvec2` address and make the count part of the signature. Rejected: the
heap's size is not part of a signature (it is whatever heap the list set), and a
table range also carries a static kind and static count that a heap root does
not have. Making the emitter synthesise a range select over an unknown count
puts a runtime bound in a place that has none.

**B. A heap root is a V#-shaped field.** The block carries the heap's address
and size in bytes as a 16-byte `uvec4` identical to a root descriptor's, and the
emitter checks every access through it against the size. **Chosen.** The member
type, the block layout rule and the host's member comparison are unchanged; the
emitter's guard is the one RFC 0008 section 6.2 already specifies for a root
descriptor ("`offset + width <= word 2`, 0 for a load outside it"). That check
exists for `s_buffer_load_*` through a V# in SGPRs (RFC 0004 S5b) and not for a
raw `s_load_*` through a base pair, so this RFC's G1 implements it for the heap
base, as a select rather than a branch (section 7.2).

**C. A bare `uvec2` plus a fixed maximum.** Check against a constant ceiling
(D3D12's heap sizes, 1,000,000 records and 2,048 samplers; the host's own
bound is section 17.1's) and skip the size word. Rejected: a heap smaller than the ceiling would let an index inside the
ceiling and outside the heap read whatever the allocator placed next to it,
which breaks the safe-address rule. Padding every heap to the ceiling (32 MB
for a view heap) is the only way to make it sound, and costs more than the four
dwords it saves.

**D. `VK_EXT_descriptor_heap`.** The Vulkan specification now has descriptor
heaps (`VkPhysicalDeviceDescriptorHeapFeaturesEXT::descriptorHeap`,
`ResourceHeapEXT`/`SamplerHeapEXT` variables). Deferred, with these reasons:
its descriptors are driver-format records created through the API, so the
host would have to translate each console record into one and the shader would
reach them through an untyped heap variable, not through the console's bytes.
That is RFC 0004's model B (resources bound by the host, shaders that need
reflection), which RFC 0004 section 3 rejects for bindless use, and it breaks
the byte-copied records RFC 0005 section 4.2 relies on (`copy_descriptors`). It
also changes RFC 0005's fixed set. This RFC does not claim any device offers it;
section 20 names it as the thing to revisit if a target device and the
translation of console records ever make it worth a second path.

**E. Translate heap reads in the adapter.** Rewrite each heap index into a
table index before translation. Rejected: the index is a value the program
computes at run time; there is nothing static to rewrite.

## 6. The neutral shape

### 6.1 `gfx10-spv`

One new variant on each of three enums, each carrying a new `#[non_exhaustive]`
payload type, so that later heap forms are not a second break:

```rust
// crates/gfx10-spv/src/spirv/root.rs (sketch, not code in this change)
#[non_exhaustive] pub enum HeapKind { Resource, Sampler }
#[non_exhaustive] pub enum HeapBinding { Ptr32 { field: usize }, Lo { field: usize }, Hi { field: usize } }

pub enum RootShape { /* Constants, Descriptor, Table, */ Heap(HeapKind) }
pub enum RootField { /* Constants, Descriptor, Table, */ Heap { at: u32, kind: HeapKind } }
pub enum SgprBinding { /* Constant, Descriptor, TableLo, ..., */ Heap(HeapBinding) }
```

`RootShape`, `RootField` and `SgprBinding` become `#[non_exhaustive]` in the
same slice (G1), so this is the last time their variants break an exhaustive
match. That is a one-time source break for a caller that matches them
exhaustively (constructing values is unaffected, and `RootBlock` and
`StageRoot` keep their public fields, because no field is added to either: a
heap root is an entry in `fields`, not a new field). `gfx10-spv` is a path
dependency of this workspace, so the break lands with a pin bump on the
consumer's side, the pattern RFC 0011 section 9 used. It is an owner decision
(OD-2): the alternative, three new parallel types, keeps every old match
compiling and adds a second place that has to learn each future kind.

`emit_compute_root`, `emit_vertex_root` and `emit_fragment_root` keep their
signatures: they take a `StageRoot`, which carries the block and the bindings.
A heap root arrives in them as data.

### 6.2 The block field

`RootBlock::layout` places a heap root like a root descriptor: round the current
dword up to a multiple of 4, take 4 dwords, in parameter order.
`RootBlock::members()` reports one `UVec4` at that offset, so RFC 0008 section
6.3's member comparison (count, `Offset`, type) needs no change and the block
check cannot tell a heap root from a root descriptor. The field's contents are
the V# that RFC 0008 section 2.1 already defines:

| Word | Content |
|---:|---|
| 0 | heap address, bits 31:0 |
| 1 | heap address, bits 47:32 in bits 15:0; bits 29:16 (the stride) zero |
| 2 | the heap's size in bytes: `count * stride` (32 or 16), at most `u32::MAX`; zero for "no heap" |
| 3 | zero |

The size is in bytes, not records, so the emitter's check is the one it already
has for a raw V#. A heap is at most `MAX_HEAP_SLOTS` slots of 32 bytes (section 17.1: 2^22,
134,217,728 bytes; the first slices capped it at 1,000,000), so the field never
overflows: a `u32` holds 2^27 - 1 such records.

Budget. A heap root costs 0 dwords in D3D12's 64-dword root-signature limit
(RFC 0008 section 2.3), because D3D12 expresses it as a root-signature flag, not
a parameter (section 9.4), and 4 dwords of the host's block, aligned to 4. Two
heap roots plus nothing else are 8 dwords of a 32-dword block (the 128-byte
minimum Vulkan guarantees), so a signature that also has a root descriptor, a
couple of tables and a static sampler table can reach the existing
`"root signature exceeds push constants"` refusal sooner than its D3D12 cost
suggests. RFC 0008 section 7.4's boundary examples get one more row (section 14).

### 6.3 SGPR bindings and the width

The layout entry's SGPR count selects the binding, and nothing else is guessed:

| Console SGPRs | Bindings | Meaning |
|---:|---|---|
| 1 | `Heap(Ptr32)` on the SGPR | A 32-bit value that is only ever the low half of an SMEM base pair. The host's address is the base; the console value is never copied into the block, as for `TablePtr32`. The pair's high SGPR must be a constant the program sets (`s_mov_b32`, `s_movk_i32`), exactly the condition `TablePtr32` states, and the emitter ignores its value. |
| 2 | `Heap(Lo)` on the first, `Heap(Hi)` on the second | A 64-bit address whose halves are the block's words 0 and 1. A pair load through them is a load from the host's address. |
| any other | refused: `"root heap width"` | |

Two SGPRs could mean either a 64-bit address or a 32-bit pointer plus an
unrelated value. The RFC treats the second SGPR as the high half and registers
the doubt (A-1). If it is anything else, the program's use of it will be an
operation other than an SMEM base, and section 7.2's refusals reject it by name.

`resolve_bindings` adds a `PushSource::HeapPtr { member_index }` (for `Ptr32`)
next to the existing `TablePtr` and `Extract` sources; `Lo` and `Hi` are
`Extract` lanes 0 and 1, like a root descriptor's.

> **As built (G1).** `Lo` is not an `Extract`: a pair loaded through plain
> extracted lanes would take the unguarded raw-address path and reach neither
> the field's size nor the safe-address select, against D4. `Ptr32` and `Lo`
> both resolve to `PushSource::HeapPtr { member_index }` and `Hi` to a new
> `PushSource::HeapHi { member_index }`; the emitter keeps them in the same
> pointer class as a table pointer, never reads their values, and takes the
> base and the size from the field in both forms. The "root heap width"
> refusal is decided per heap field in `resolve_bindings`, because a binding is
> per SGPR and the console's count is the number of SGPRs naming one field:
> exactly one `Ptr32`, or exactly one `Lo` and one `Hi`; any other set is
> `"root heap width"`. A field with no binding is accepted (the program never
> reads it).

## 7. Lowering

### 7.1 Which instructions

The accepted uses of a heap value are the SMEM loads `s_load_dword`, `s_load_dwordx2`,
`s_load_dwordx4`, `s_load_dwordx8` and `s_load_dwordx16`, with the immediate and
the register offset the ISA defines (Table 27, section 7.2.1). The pointer
analysis that `analyze_table_ptrs` does for `TablePtr32` (propagating a 1-SGPR
value across `s_mov_b32` copies and uniform phis) is generalised to a second
class of pointer, so a heap pointer and a table pointer never mix. Every other
read of a heap value is refused, each with its own name so a census can count
them apart from the table refusals:

| Case | `ShaderError::Unsupported { what }` |
|---|---|
| a heap pointer is the operand of arithmetic or a compare, including the `s_add_u32`/`s_addc_u32` pair that adds an index to a pointer before the load | `"heap pointer arithmetic"` |
| a heap pointer is stored, moved to a VGPR or read by anything but SMEM | `"heap pointer read as data"` |
| the high half of a one-SGPR pair is not a program constant | `"heap pointer high word"` |
| an SGPR count other than 1 or 2 | `"root heap width"` |
| a heap register offset that is itself a heap pointer | `"heap pointer arithmetic"` |

Pointer arithmetic is refused rather than folded because the table machinery
refuses it and a fold is a lowering of its own, with a carry. If the census
shows the form is common (A-2), folding `s_add_u32 / s_addc_u32` of a heap
pointer and an SGPR into an offset is a follow-up with its own readback; the
refusal name is what makes that measurable.

### 7.2 The guard

An SMEM access through a heap root loads `n` dwords (1 to 16). Let `neg` be the
sign bit of the immediate, and let `o` be the 64-bit unsigned sum of the
immediate when its sign bit is clear (the 21-bit signed field, so below 2^20; low
two bits cleared) and the register offset (32 bits, low two bits cleared); the
ISA says the two LSBs of every component are ignored (section 7.2.1). Both terms
are below 2^32, so `o` cannot wrap. A negative immediate is out of range whatever the
register offset adds back, as RFC 0004 section 5 (S5b) specifies for a V#: the
test is `neg`, not the size of a sign-extended sum, because a sum that wraps
(`-4 + 8`, or `-4` against a register offset of 4) would otherwise land inside
the heap.

For dword `i` of the access, with `size` the field's word 2 zero-extended to 64
bits, the predicate is written so no step can wrap:

```text
heap_valid = (base != 0) && (size >= 4)           // wave-uniform (push constant)
in_range   = !neg && o < size                     // so size - o cannot underflow
ok_i       = in_range && (size - o) >= 4*i + 4    // 4*i + 4 is at most 64
target_i   = base + o + 4*i
allowed_i  = ok_i && target_i >= base
```

`heap_valid` is false when `base == 0` (even if the size word is non-zero) or
when `size < 4` (no dword can fit). Inside the valid-heap branch, `allowed_i` is
false for every dword when `neg` is set, when `o >= size`, for the dwords of an
access that straddles the end, and if `base + o + 4*i` wraps past 64 bits. The
load of dword `i` is, in SPIR-V terms:

```text
if (heap_valid) {                                 // wave-uniform outer branch
    address_i = select(allowed_i, target_i, base) // branchless safe-address select
    loaded_i  = OpLoad (OpConvertUToPtr address_i)
    val_i     = select(allowed_i, loaded_i, 0)
}
result_i = phi(val_i from load, 0 from out)
```

**Uniform outer branch plus branchless inner select (#191).** `OpConvertUToPtr`
and `OpLoad` sit inside an `OpSelectionMerge` /
`OpBranchConditional(heap_valid, load, out)` block gated **only** on the
wave-uniform push-constant predicate `heap_valid = (base != 0) && (size >= 4)`,
with `OpPhi` merging `val_i` and `0`. Inside `load`, the per-dword predicate
`allowed_i` is deliberately **not** branched on: it only drives
`select(allowed_i, target_i, base)` and `select(allowed_i, loaded_i, 0)`.

Splitting the two guards avoids a Lavapipe 25.2.8 / LLVM 20.1.2 failure mode
(recorded in RFC 0004 and RFC 0017; Mesa issue 16515): if the branch condition
included the potentially divergent `allowed_i`, NIR/LLVM can propagate
`allowed_i == true` into `load`, simplify `select(allowed_i, target_i, base)`
to bare `target_i`, and if-convert the divergent branch into a SIMD masked load
that dereferences unmapped `target_i` (`base + 4 GiB`) for masked-off lanes.
With `allowed_i` kept branchless inside `load`, a bound heap (`heap_valid ==
true`) always addresses either an in-bounds dword or the backed `base` (at
least 4 bytes when `size >= 4`). When `base == 0` (or `size < 4`), `heap_valid`
is wave-uniform `false` so the outer branch skips `load` entirely and never
dereferences address `0` (on Lavapipe, zero-base safety rests on `heap_valid`
being wave-uniform so llvmpipe skips `load` for the whole wave rather than
speculating a masked load from address `0`; `VkHost`'s §10.2 unset refusal
remains in place as defense in depth).

The check is per dword, like S5b: dword `i` of an instruction that straddles the
end returns its in-range dwords and zero for the rest. RFC 0004 section 5 (S5b)
and ISA section 7.5 ("the operation is not performed for any Dwords that are
out-of-range") say the same of a V#-bounded SMEM read; the ISA text is about
buffer-bounded reads, so this is the host's rule, not a hardware measurement.

The base is masked to a dword (`& 0xFFFF_FFFC`) like every SMEM base, and the
host guarantees it is aligned already, so the mask never changes a valid
address.

### 7.3 Out of range is the zero record

A load that fails the guard returns zero for every dword it covers. The records
that follow from all-zero SGPRs are already defined (RFC 0004 and RFC 0005):

| Read as | Zero record means |
|---|---|
| V# | base 0 and size 0: every access through it fails its bounds check and returns 0 or is dropped (RFC 0004 section 5, S5b/S5c). The null base is never dereferenced because those checks are guarded already. |
| T# | image slot 0: the safe black 1x1 image (RFC 0005 section 4.2). Its extent words are zero, which the shader reads as a 1x1 extent (`width - 1`, `height - 1` are 0), so an `image_load` outside it returns zero. |
| S# | sampler slot 0: the point/clamp sampler (RFC 0005 section 4.2). |

**Precondition: slot 0 must exist.** RFC 0005 section 4.5 says the sentinel image
and sampler "are not written yet", so a shader must not read slot 0 today, and
the table path never does (the runtime refuses the null T#/S# that would name
it). A heap root reads slot 0 by design, so VH1 writes it before any heap
demo can claim a defined result: a 1x1 black image in the sampled-image array, a
1x1 black image in the storage-image array (reads only; the `EXEC && slot != 0`
guard on storage writes already keeps slot 0 unwritten by a shader) and a
point/clamp sampler in the sampler array, each in the layout of its array and
never handed out. VH1's demo reads each back through a root-constant slot index,
with no heap in the path, using the existing `image_load`, `image_sample` and
`image_load` on a storage view programs.

So an index past the heap, an index at an unwritten slot and an index at a slot
the host scrubbed (section 8.4) all read the same null descriptor. D3D12 leaves
all three undefined ("could produce a device reset, but no worse"); a null
descriptor is a strictly safer refinement of that.

### 7.4 Using the loaded record

Once the dwords are in SGPRs the path is the existing one. A T# in eight SGPRs
feeds `image_load`/`image_sample` through RFC 0005's word-0 slot and the extent
words; an S# feeds `image_sample`'s sampler operand through its word 0; a V#
feeds `s_buffer_load_*` and `buffer_*` through RFC 0004's S5b/S5c checks. The
dword loaded into SGPRs is an ordinary SSA value, so RFC 0008's refusals for a
sampler operand that is "a literal S# not named as a static sampler"
(`"literal sampler descriptor"`) do not fire: its words come from a load, as in
the table path.

### 7.5 What the emitter does not need

- No new capability: the physical-pointer capabilities and extension are already
  declared by any module that has an `s_load`.
- No new push-block member kind (section 6.2).
- No new set or binding.
- No reflection: a heap root is a block field.

## 8. What the base points at

### 8.1 The heap's own buffer

RFC 0008 section 4: a shader-visible `VkHost` heap is one `STORAGE_BUFFER`
upload buffer. The allocator always ORs in the device-address usage (RFC 0004
section 3; `VUID-RuntimeSpirv-PhysicalStorageBuffer64-11819` requires it for
a physical access). `create_descriptor_heap` already refuses a buffer address
that is zero or not dword-aligned. The buffer is zeroed at creation, and every
record is 32 bytes (CBV, SRV, UAV) or 16 (sampler). The field's base is the
heap's address, its size is `count * stride`, so **no record layout changes**
and no heap is rewritten to be indexed. A heap that is only a copy source (not
shader visible) cannot be bound.

Because the address is the heap's, the whole heap is addressable by a shader:
indices from 0 to `count - 1`, including slots no `write_descriptors` ever
touched. Unwritten slots read as zero (section 7.3), which is why binding a heap
must not require every slot to be written (the opposite of
`set_descriptor_table`, whose "descriptor range is not written" row protects a
range a signature said it would read).

### 8.2 Which heaps qualify

D3D12 has one `CBV_SRV_UAV` heap holding all three. `HostGpu` heaps have one
`DescriptorKind` each, but `check_write` (`vkhost/heaps.rs`) already accepts, in
a `ShaderResourceView` heap, a buffer (`Descriptor::Buffer`), a sampled texture
(`Descriptor::Texture`, needing `sampled` usage) and a storage texture
(`Descriptor::StorageTexture`, needing `unordered_access`). A
`ConstantBufferView` heap accepts buffers only; an `UnorderedAccessView` heap
accepts buffers and textures as storage images, not sampled textures. So:

- **A resource heap is any shader-visible heap that is not a `Sampler` heap.** The
  host does not restrict the kind, because every non-sampler record is a 32-byte
  console record and the shader decodes it by use.
- **A mixed heap is a `ShaderResourceView` heap.** It is the only kind that holds
  the three record types a D3D12 heap holds. The RFC does not add a
  `DescriptorKind` variant for it: the records already coexist, and a variant
  would change `class()` in `roots.rs`, the table-range kind rule, the copy
  rule and `MockHost`. The cost is that a CBV or UAV *table range* over such a
  heap is still refused by `set_descriptor_table` (the range's kind must equal
  the heap's): bindless indexing is unaffected, and a caller who also needs
  typed tables over the same heap is a follow-up (section 20).
- **A sampler heap is a `Sampler` heap.** Binding the wrong class is
  `InvalidArgument("descriptor heap kind")`.

What a record read as the wrong type does. A shader that loads a V# and uses it
as a T# reads the V#'s base-low word as an image-array slot. In D3D12 this is
undefined (the Resource Binding specification: a descriptor accessed as the wrong
type has "behavior undefined and could result in device reset"). On `VkHost` the
index would be outside the image array. The emitter does not clamp a slot today
(the host writes every T# word 0, so the table path cannot produce one out of
range). A heap path can, through a title's own type confusion, and the result is
a bad descriptor index on the device, which is the same class of outcome. The RFC
accepts it for the first slices, as D3D12 does, and registers it (A-10, R-3);
section 20 names the hardening (a specialisation-constant clamp of heap-derived
slots) as a follow-up, to be taken if the readback shows a device does worse than
lose the device.

### 8.3 The slot budget

A T# in a heap is an index into RFC 0005's image array, and a bindless heap can
name many more textures than a table does. `TEXTURE_SLOTS = 1024`, and
`texture::layout` takes one count for sampled images, samplers and storage
images, lowered by the device's per-stage limits and the descriptor-buffer
ranges. Bindless needs, at least:

- **Samplers**: D3D12 caps a shader-visible sampler heap at 2,048 (Resource
  Binding, "Limits Invariant on Hardware"), and equal sampler descriptions share
  one slot (RFC 0005 section 4.6), so the array has to hold 2,048 distinct
  samplers plus the null slot to cover a full D3D12-sized sampler heap.
- **Sampled and storage images**: a floor and a cap chosen by readback. The
  Resource Binding specification lists 1,000,000 as the heap size for tier 3
  (the host's heap cap was the same until section 17.1 raised it to 2^22 slots,
  `MAX_HEAP_SLOTS`); a heap that large would name more views than any device
  holds in one array.

The decision is that the three arrays get separate budgets (`fixed_layout`
already takes three counts), the slice that makes the change reads the device's
limits with `probe` and records the numbers. `Features::descriptor_heap_roots`
does not depend on them (section 9.3): VH1 sets it with the existing 1,024-slot
arrays, and a heap record past a budget is refused by the slot names at the
write. VH2 raises the budgets: the sampler array to hold 2,048 distinct
descriptions plus slot 0 (2,049 slots), and the image arrays to at least the
floor. The floor is an owner decision (OD-1, approved at the proposal: 16,384; see
section 18); the cap follows the device, and a device that cannot reach the floor
reports the budget it has through `probe` and keeps working, by name, and the
floor is not lowered to fit it. The refusal names do not change
(`"image slots exhausted"`, `"sampler slots exhausted"`, `"storage slots
exhausted"`). The device limits are not recalled here: A-9 is the readback.

> (VH2, #295, as landed.) `VkHost` asks for `texture::SlotCounts::BINDLESS`
> (16,384 sampled images, 2,049 samplers, 16,384 storage images) and each array
> takes what its own limits hold: the per-stage limit of its descriptor type,
> `maxSamplerAllocationCount` for samplers (one live `VkSampler` per slot), and the
> descriptor-buffer range measured from the binding's own offset, so a larger
> image array moves the sampler binding along the buffer and can leave it no
> room. The layout settles by shrinking: an array that fits nothing halves itself
> and every array before it in binding order, and the others take what fits.
> `VkHost::texture_slot_counts` reports the result (an inherent method, because
> `HostGpu` is frozen) and `texture::SlotCounts::shortfalls` names each array that
> is below the proposal, with the refusal name its slots answer. `probe` prints
> the limits and the budget before binding offsets. The numbers are in section
> 15.5.

### 8.4 Lifetime: the whole-heap rule

RFC 0008 section 4 holds that "a shader never reads a freed or reused image
slot". For a table it checks the bound range's current records whenever the list
records, ends or is submitted (`range_live`, `Heap::admits`): the heap alive,
every slot written, every T#'s view alive. A heap root has no bound range. Checking
every record of a heap of up to `MAX_HEAP_SLOTS` (4,194,304) slots on every list is not affordable,
and D3D12 does not ask for it: a heap may hold stale descriptors the shader never
reads.

The hazard is real, not theoretical. A view destroyed after its T# was written
leaves word 0 naming an image slot. The slot returns to the free list once the
GPU has finished with the view, and a later view takes it. A stale record then
reads another view's image (or a different image dimension in the same binding).

The rule, **scrub on release**:

1. The host keeps, per image slot, the set of heap records that currently name
   it (a reverse index maintained by `write_descriptors`, `copy_descriptors`
   and heap destruction; it holds one entry per live T# record, not per slot).
2. When an image slot is released (the retire step that today returns it to the
   free list), every record in its set is overwritten with zero. A scrubbed record
   is the null descriptor (section 7.3).
3. The write is a plain store into the heap's persistent mapping. It races with
   a submission that is reading *another* record of the same heap harmlessly, and
   with one reading *that* record at worst yields a torn record: the shader that
   reads a record whose view was destroyed was already outside D3D12's contract.

A sampler record needs nothing: an S# already holds one use of its sampler slot
until it is overwritten or its heap is destroyed (RFC 0008 section 4), so a
sampler slot cannot be freed under a record.

> (VH2, #295, as landed.) The reverse index is `vkhost/scrub.rs`, owned by the
> texture set and kept under its lock (the lock the slots are released under;
> heaps live under the submission lock, so the index holds each shader-visible
> heap's mapped base, valid until the heap leaves the index first). It indexes a
> record when `write_descriptors` writes a T# or `copy_descriptors` copies one,
> drops it on overwrite and on heap destruction, and indexes staging heaps too:
> they have no memory to zero, but a stale T# there must not be copied into a
> shader-visible heap after its slot was released, so a copy of a record the index
> no longer knows copies an unwritten record. The scrub runs where a slot is
> actually freed (the host timeline has passed its retirement), before any
> descriptor can take the slot, so the invariant below holds from the moment a
> slot is reusable. Between a view's destruction and that point records still name
> the slot, which the GPU may be reading: D3D12's own window (a descriptor of a
> destroyed resource is undefined to read), and why the scrub waits for the
> release. Image and storage-image slots are scrubbed; sampler slots need nothing,
> as above. A record the host's own write path has overwritten is never zeroed
> afterwards, because the index entry went with it.

The list's part is small. `set_descriptor_heaps` records `Used::Heap(heap)` for
each heap it names, like a table's `Used::Range`, so destroying a bound heap
answers `InvalidHandle` for the rest of that recording, and a submit with a dead
heap is refused. Nothing else is checked per record. The scrub invariant is what
replaces `admits` for heaps: **at any time, every nonzero T# word 0 in a
shader-visible heap names a live image slot.**

Residency. Vulkan has no residency call for a buffer reached by device address,
and none is needed: the address is valid while the buffer is alive and bound,
and `destroy_descriptor_heap` already retires the buffer against the last
submission. A heap bound by a list that has not yet executed is read when it
runs, not when it was bound, as the SM 6.6 document requires of heap-indexed
descriptors ("must both be considered volatile").

### 8.5 Alignment and the 48-bit rule

A V#'s base is 48 bits; a heap whose address plus size does not fit is refused at
bind time as `Unsupported("buffer address above 48 bits")`, the name RFC 0008
uses for a buffer view or root descriptor that does not fit. The size is at most
`u32::MAX` by construction (section 6.2). The base is dword-aligned (the existing
creation check) and 4-byte alignment is all the SMEM loads need (section 7.2.1).

## 9. Host API

### 9.1 `RootParameter::ResourceHeap` and `RootParameter::SamplerHeap`

`RootParameter` is `#[non_exhaustive]`, so two new unit variants are not a
break (RFC 0009 section 2.4: enums expected to grow are non-exhaustive, structs
do not grow). They have no register and no register space, because D3D12 has no
register for a directly indexed heap: the SM 6.6 document says the heaps are
reached "without requiring resource binding locations or mapping through root
signature descriptor tables". They take a root-parameter index like any other
parameter, because the console layout gives each heap root a root slot and the
neutral signature must keep the numbering the caller's `set_root_*` calls use. A
`set_root_constants`, `set_root_descriptor` or `set_descriptor_table` call that
names one is the existing `InvalidArgument("root parameter kind mismatch")`.
There is no `set_root_heap`: the heap comes from `set_descriptor_heaps`
(section 9.2), as in D3D12.

Why variants and not a flags field on `RootSignatureDesc`. `RootSignatureDesc`
and `RootSignatureDescEx` are public-field structs (RFC 0009 section 2.4), so a
`flags` field would be a signature change, and both structs would need it. The
variants flow through `create_root_signature` and `create_root_signature_ex`
unchanged and keep the position the console layout gave them. At most one of
each kind per signature: a second `ResourceHeap` or `SamplerHeap` is
`InvalidArgument("duplicate heap root")`, a shared row that costs no device
call.

### 9.2 `HostGpu::set_descriptor_heaps`

One new default method, in RFC 0009's pattern:

```rust
// crates/gantry-host-api/src/host.rs (sketch)
fn set_descriptor_heaps(&self, list: CommandListId, heaps: &[DescriptorHeapId]) -> GpuResult<()> {
    let _ = (list, heaps);
    Err(GpuError::Unsupported("descriptor heap roots"))
}
```

It is D3D12's `SetDescriptorHeaps` (Resource Binding, "Setting Descriptor Heaps"):
"all the heaps being used are set in a single call (and all previously set heaps
are unset by the call). At most one heap of each type ... can be set in the
call". A heap whose kind is `Sampler` is the sampler heap; any other kind is the
resource heap. A slice that names two of one class is
`InvalidArgument("descriptor heaps of one kind")`. An empty slice unsets both. A
heap must be shader visible (`InvalidArgument("descriptor heap is not shader
visible")`, `MockHost`'s string for a root binding of a staging heap) and alive
(`InvalidHandle`). It records into a graphics or compute list. No new type
appears: a slice of existing ids is the argument, so nothing public can grow
later.

### 9.3 `Features`

One flag, appended after the last growth flag and `false` in both presets (RFC
0009 section 2.3): `descriptor_heap_roots`. It means that `ResourceHeap` and
`SamplerHeap` are accepted and `set_descriptor_heaps` works. A host sets it only
in the change that implements the method. It does not promise a slot count or the OD-1 floor (section 8.3, approved in section 18); a
heap that names more views than the arrays hold is refused by the existing
slot names when the records are written.

### 9.4 The D3D12 leg

The two variants map to root-signature flags, not parameters: `ResourceHeap` to
`D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` (0x400) and
`SamplerHeap` to `D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED`
(0x800). A D3D12 host skips them when numbering the D3D12 parameters and costs
them 0 dwords. The flags "are not allowed on local root signatures"
and "only allowed on a device supporting this feature" (SM 6.6 document, "Root
Signature Changes"), which a D3D12 host reports through the same
`descriptor_heap_roots` flag. `set_descriptor_heaps` is `SetDescriptorHeaps`.
The SM 6.6 ordering rule, "SetDescriptorHeaps must be called ... before a call
to SetGraphicsRootSignature or SetComputeRootSignature that uses either ...
flag", and the rule that it "may not be called after SetGraphicsRootSignature or
SetComputeRootSignature with different heap pointers before a Draw or Dispatch",
are D3D12's. `VkHost` is more permissive (section 10.2), so a caller that
follows D3D12's order works on both.

### 9.5 `MockHost`, the recorder and the growth test

`MockHost` opts in to nothing (RFC 0009 section 2.5; RFC 0012 section 17 for the
sampler groups): its `Features` literal sets `descriptor_heap_roots` to `false`
explicitly, it keeps the default method, and a signature with a heap variant is
`Unsupported("descriptor heap roots")` from `create_root_signature`, in the
position of a per-parameter row. The shared row `duplicate heap root` is
device-free, lives in one function in the API crate and is tested there, so
`MockHost` is not needed to keep it honest (the pattern of `SamplerDescEx::check`).
`RecordingHost` forwards `set_descriptor_heaps` through `outside(...)` like
`create_root_signature_ex`, and returns `TraceError::Unrecordable` for a
signature with a heap variant; no trace schema changes. `tests/growth.rs` pins
the default list, which goes from 23 to 24 names with `set_descriptor_heaps`
appended in declaration order (the required list stays 63).

## 10. Binding, switching and lifetime on `VkHost`

### 10.1 What `set_descriptor_heaps` does

It runs the rows of section 9.2, stores the pair in the list's recording state
and marks each heap `Used::Heap`. Then, if a pipeline is bound and its signature
has heap parameters, it rewrites those fields in the shadow (section 10.2) and
pushes their dwords, as every `set_root_*` call does. `begin_command_list` and
`reset_command_list` clear the pair, so a recording starts with no heap set, as
D3D12's "descriptor table state is undefined at the beginning of a command list"
leaves no heap to assume.

### 10.2 The field and the shadow

RFC 0008 section 7.2 keeps a CPU shadow of the block per list and pushes each
write. A heap field is written by exactly two events:

1. `set_descriptor_heaps` (the field of the class that changed).
2. A pipeline bind whose signature has heap parameters. The bind that zeroes the
   shadow for a different signature then writes the S# table address; it also
   writes each heap field from the pair set at that moment. A bind of the **same**
   signature, which keeps the shadow and the caller's other root arguments, also
   rewrites the heap fields: a re-bind after a heap switch is D3D12's
   set-the-root-signature-again step and must pick up the new heap, whereas the
   other fields are the caller's to keep.

No `set_root_*` call can write a heap field, and nothing else does.

The field is `{ address bits 31:0, address bits 47:32, count * stride, 0 }`
(section 6.2). With no heap of the class set, the field is zero.

**Heap switch inside a list.** D3D12 requires that heaps be set before the root
signature and not changed between the signature and the next draw (section 9.4).
`VkHost` accepts any order and any switch, because the field is rewritten and
pushed on every change: a dispatch before and a dispatch after a switch read
their own heap. The tables (`uvec2` per range) a list bound before the switch are
heap addresses of the heaps they named and stay valid; D3D12 calls table state
"undefined ... after descriptor heaps are changed", which is a weaker promise
than `VkHost` keeps. A caller that follows D3D12's rule (set the heaps, then the signature and tables, and no switch before the draw) works on both; a caller that relies on `VkHost`'s keeping a table across a switch works only here, and VH1's switch demo is written to say so.

**The unset refusal.** A draw or dispatch whose bound signature has a heap
parameter of a class with no heap set is `InvalidArgument("descriptor heap is
not set")`, the sibling of `"descriptor table is not bound"` (RFC 0008 section
7.3). It is checked at the draw, not at the bind, because D3D12 lets a caller set
the heaps after the root signature. It remains defense in depth alongside the
emitter's branch guard (section 7.2), which itself skips the load and returns
zero if a caller or non-`VkHost` host supplies a zero base.

### 10.3 Lifetime and residency

- The heap is `Used::Heap`, like a table's range: destroying it answers
  `InvalidHandle` for the rest of that recording and a submit that names it is
  refused. The destroyed heap's buffer is retired against the last submission,
  as today.
- Records are read when the list runs, not when the heap was bound (section 8.4).
  A `write_descriptors` between recording and execution is seen by the GPU, as in
  D3D12 ("descriptor and data volatility"); `descriptors_written` is the
  existing no-op on coherent upload memory.
- The per-record liveness of a T#'s view is the scrub of section 8.4, not a check.

### 10.4 Out of range, against D3D12

D3D12 leaves an out-of-range index undefined and says the worst case is a
device reset (section 3). `VkHost` defines it: the zero record (section 7.3). That
is not a claim the console behaves so; it is a choice that makes a program that
D3D12 calls undefined safe on this host. The check is the shader's, because
Vulkan does not bounds-check a physical-pointer load ("Shader accesses to memory
are not automatically bounds checked by the implementation. Applications must not
execute operations that would access out of bounds memory locations unless some
form of bounds checking is enabled or behavior is otherwise explicitly defined"),
so the emitted guard is the only protection there is.

## 11. Non-uniform indexing

### 11.1 What D3D12 says

"By default, indexing into the resource or sampler heap is considered uniform.
If the index is not uniform, you must use the `NonUniformResourceIndex`
intrinsic on the index. If the index is not uniform and `NonUniformResourceIndex`
is not used, The result may be undefined." (SM 6.6 document, "ResourceDescriptorHeap
and SamplerDescriptorHeap".) The Resource Binding specification adds that
independent indices in a quad "will impact performance".

### 11.2 What the machine does

A descriptor is in SGPRs (section 4), so it is per wave. A per-lane index can
reach an image or buffer-resource instruction only if the program makes it
uniform first. The ISA gives the primitive: `v_readfirstlane_b32` copies one VGPR
value to one SGPR (p. 137). A compiler that sees a `NonUniformResourceIndex`
therefore emits a loop: read the first active lane's index into an SGPR, compare
it with every lane's index, narrow EXEC to the lanes that match, load the
descriptor with the now-uniform index, run the instruction, remove those lanes
and repeat until none is left. What a console compiler emits for it is not
public: A-4 registers it, and its measurement is the shape-only count of loops
around a heap load.

### 11.3 What SPIR-V needs

Nothing new. The Vulkan rule (`VUID-RuntimeSpirv-None-10148` for an effective subgroup size
of 1, `VUID-RuntimeSpirv-subgroupSize-10149` for a larger one) says that when a resource is not uniform within the invocation
group the operand that names it "must be decorated with `NonUniform`", and the
`shaderSampledImageArrayNonUniformIndexing` feature (and the SPIR-V
`SampledImageArrayNonUniformIndexing` and `ShaderNonUniform` capabilities) lets
a sampled image or sampler array be indexed non-uniformly. The emitter already
declares those capabilities for any module with an image or sampler instruction,
and decorates every loaded image, sampled image, sampler and slot id `NonUniform`
(RFC 0005 section 4.3; `emit_stage/mod.rs`, "Bindless slots are not dynamically
uniform"). The T# and S# a heap load produces feed the same slot path, so they
are already decorated.

What a heap record load itself needs is a different question. The record is read
through a `PhysicalStorageBuffer` pointer, which is an ordinary value, not a
descriptor: the `VUID`s above are phrased about "a resource", and a physical
pointer is not one of the descriptor types the capability list names. This reading
is the RFC's, not the specification's explicit statement, so A-5 registers it with
a readback (`spirv-val --target-env vulkan1.3` and the validation layer, clean on
AMD RX 7900 XT/XTX (RDNA3) and on lavapipe, on every module the heap demos build). The loads carry
`Aligned 4` as every physical load does (`VUID-StandaloneSpirv-PhysicalStorageBuffer64-04708`,
`-06314`).

Vector memory through a heap-derived V# needs no new rule either: `buffer_*` loads
and stores under a narrowed EXEC are already predicated (S4c), and
`s_buffer_load_*` is scalar. A non-uniform **buffer** index through a waterfall
loop therefore translates once G1 and VH1 land.

### 11.4 What blocks images: the masked refusal

`image_load` and `image_sample` are refused when the EXEC they read is not the
entry value (`memory_guard_needed`, `exec.rs`; `"masked image load"` and
`"masked image sample"`, `image.rs`). The stated reason is that "the descriptor
load and the fetch run for the whole wave, so a narrowed EXEC would let
masked-off lanes touch a descriptor they did not select". A waterfall loop is
exactly a narrowed EXEC around an image instruction, so a non-uniform image index
is refused today whatever the heap root does. That is the gap G3 closes, and the
reason D9 says "no change in `gfx10-spv` beyond accepting the binding" is true
for uniform indexing and for buffers only.

G3's condition is narrow. An image instruction under a narrowed EXEC is accepted
when:

1. every SGPR of its resource and sampler operands is wave-uniform by
   construction: it comes from an SMEM load whose base, immediate and register
   offset are themselves uniform (a root value, a constant, a `v_readfirstlane_b32`
   or `v_readlane_b32` result, scalar ALU on those), so masked-off lanes read the
   same descriptor as the active ones and "touch a descriptor they did not
   select" cannot happen;
2. the instruction's own coordinates are made safe for masked-off lanes by the
   existing clamp and extent select (`image_load` clamps with `UMin` and selects
   zero outside the extent);
3. the destination write is the existing EXEC `OpSelect`, so masked-off lanes keep
   their old value;
4. an implicit-LOD sample under a narrowed, non-WQM EXEC is accepted since
   #380 under RFC 0007 section 6.6's recorded assumption (inactive lanes in
   an active quad contribute their coordinates), when its descriptors are
   wave-uniform and every coordinate is helper-exact by section 6.5's rule;
   otherwise it is refused as `masked image sample helper lane` (coordinate
   not proved) or `masked image sample` (descriptor not wave-uniform).
   Explicit-LOD forms (`image_sample_l`, `_lz`, `_d`) and `image_load` were
   G3's first scope; zero-derivative `image_gather4*` (mip 0; fragment non-`_lz`
   remains refused) and `image_load_mip` (bounds-clamped `load_mip_helpers` and
   EXEC-selected writes) follow the same wave-uniform descriptor rule since
   #423.

If a console compiler's loop narrows EXEC with a form the emitter does not
translate, the refusal is by its own name, and A-4's census says which.

## 12. Samplers from the sampler heap

An S# is four dwords (Table 46). The heap's records are 16 bytes
(RFC 0008 section 4), so a sampler load is `s_load_dwordx4` from the sampler heap
field at `index * 16`, guarded as in section 7.2 against the sampler heap's size.
Word 0 is a sampler-array slot (RFC 0005 section 4.2), which the shader uses as
the index into binding 1, `NonUniform`-decorated as every sampler already is.
Nothing about the slot changes:

- Equal descriptions share one slot (RFC 0005 section 4.6; RFC 0012 section 15),
  so a 2,048-record sampler heap (D3D12's limit) is at most 2,048 slots, plus slot
  0, which is the point/clamp sentinel a zero S# reads (section 7.3).
- A sampler heap accepts `Descriptor::Sampler` and `Descriptor::SamplerEx` alike,
  with every row RFC 0012 added (reduction, border colour, the custom-colour
  budget), because each heap write goes through `check_sampler`.
- A heap-loaded S# is not a static sampler. A static sampler is keyed by
  `(shader_register, register_space)` and comes from the signature's S# table
  (RFC 0008 section 5); the two never mix in one operand, and the
  `"literal sampler descriptor"` and `"static sampler register"` refusals are
  untouched because the S# of a heap load is read from memory, not assembled from
  literals.
- The pairing rules (P6 view format, P8 A8 border) are the caller's, as RFC 0012
  section 14 says; a heap cannot know which view a sample meets, so it adds none.

## 13. Interaction with RFC 0012

**Extended samplers (SX1-SX3).** Compose with no change: section 12.

**Typed buffer views (TV1 landed, TV2-TV4 open).** A typed V# loaded from a heap is
the same value as one loaded from a table, so the typed-view slices neither wait
for this RFC nor block it. TV1 (#278) already translates `tbuffer_*` with a static
`FORMAT` from whatever V# the program holds, a heap-loaded one included. Until TV3
lands, `write_descriptors` refuses a typed view (`Unsupported("typed buffer
view")`), so a heap cannot hold a typed record the host wrote, and the emitter
still refuses `buffer_*_format_*` by name (TV2). A heap root program that uses a
typed buffer is therefore refused at the first instruction that decodes a format
the emitter does not yet translate, not at the heap load. The census share that
needs typed views is a separate count from the 44.0% this RFC addresses and is not
unlocked by it. RFC 0012 section 9.4's "unbound resource" rule and section 4's V#
word-3 layout need no change for a heap, because the heap's records are written by
the same encoder.

**The slot budget.** RFC 0012 section 14.2 counts custom-border samplers against
`maxCustomBorderColorSamplers`. A sampler heap that wrote many distinct custom
colours reaches `"custom border colour samplers exhausted"` at the write, not at
the shader.

## 14. Refusals

New rows, in the order they run. "Both" is `MockHost` (with its flag false) and
`VkHost`; section 9.5 explains the mock's stance.

| Where | Case | Error | Host |
|---|---|---|---|
| `create_root_signature`, `_ex` | a `ResourceHeap` or `SamplerHeap` parameter on a host whose `descriptor_heap_roots` is false | `Unsupported("descriptor heap roots")` | both |
| | two `ResourceHeap`, or two `SamplerHeap`, in one signature | `InvalidArgument("duplicate heap root")` | both when the flag is true; shared function |
| | the block (heap fields cost 4 dwords each, aligned to 4) exceeds `maxPushConstantsSize` | `Unsupported("root signature exceeds push constants")` | VkHost |
| `set_descriptor_heaps` | a host without the capability | `Unsupported("descriptor heap roots")` | both |
| | a destroyed or unknown heap | `InvalidHandle` | VkHost |
| | a heap that is not shader visible | `InvalidArgument("descriptor heap is not shader visible")` | VkHost |
| | two heaps of one class (two sampler heaps, or two non-sampler heaps) | `InvalidArgument("descriptor heaps of one kind")` | VkHost |
| | a list that is not recording a graphics or compute list | the existing recording-state rows | VkHost |
| | a heap whose address plus size does not fit a V#'s 48 bits | `Unsupported("buffer address above 48 bits")` | VkHost |
| `set_root_*` | a heap parameter named by a root binding | `InvalidArgument("root parameter kind mismatch")` (existing) | both |
| draw, dispatch | a signature with a heap parameter whose class has no heap set | `InvalidArgument("descriptor heap is not set")` | VkHost |
| any recording call after it | a bound heap destroyed | `InvalidHandle` | VkHost |
| translation | an SGPR count other than 1 or 2 | `"root heap width"` | emitter |
| | a heap pointer used as arithmetic or compare operand | `"heap pointer arithmetic"` | emitter |
| | a heap pointer used other than as an SMEM base | `"heap pointer read as data"` | emitter |
| | a one-SGPR heap pointer whose high dword is not a program constant | `"heap pointer high word"` | emitter |
| | a heap-root binding naming a field that is not a heap field, or a heap field bound as another kind | `"root field kind"` (existing) | emitter |
| | a narrowed-EXEC image instruction before G3, or after it with a descriptor that is not wave-uniform, or an implicit-LOD sample under a narrowed non-WQM EXEC whose coordinates are not proved helper-exact (RFC 0007 section 6.6), or any other masked image form | `"masked image load"` / `"masked image sample"` (descriptor not wave-uniform) / `"masked image sample helper lane"` (coordinates not proved helper-exact) (existing; #380, #423) | emitter |
| | `s_andn1/andn2_wrexec_b32` in a wave64 module (it would leave `exec_hi` alone) | `"wave64 wrexec b32"` (G3) | emitter |
| | a wave32 `s_mov_b32 sN, exec_lo` mask save | `"raw mask read"` (existing) | emitter |

Boundary shapes for the slices' tests (RFC 0008 section 7.4's form), on a
128-byte device (32 dwords), with no static samplers (a signature with one adds the 2-dword
S# table address last, RFC 0008 section 2.2, which moves each total below up by 2):

- `[Constants { 24 }, ResourceHeap, SamplerHeap]` is 24, then 4 at dwords 24-27,
  then 4 at 28-31: exactly 32 dwords, accepted. Its D3D12 cost is 24.
- `[Constants { 25 }, ResourceHeap]` rounds the heap field to dword 28 and ends at
  32: accepted. Adding `SamplerHeap` ends at 36: `"root signature exceeds push
  constants"`, with a D3D12 cost still of 25.
- `[ResourceHeap, ResourceHeap]` is `"duplicate heap root"` before any budget row.

## 15. Slice plan

Six slices. Each is sized to stay under 1,000 new production lines (the figure is
an estimate; a slice that finds it will not says so in its PR and names where it
splits). Each has a `Demo:` line (`--device <N> --validation`, and lavapipe through
`scripts/linux-validation.sh` for every headless demo, as CONTRIBUTING.md requires).
Hand-encoded shaders are machine words written out by hand from the ISA encoding
(the provenance rule), and each is also a test under `spirv/tests/` with an
interpreter reference (CONTRIBUTING.md "Value-based, portable shader tests").

| Slice | Content | Demo and readback |
|---|---|---|
| **HR1** (landed, #291; API, about 250 lines) | Section 9: `RootParameter::{ResourceHeap, SamplerHeap}`, the default `set_descriptor_heaps`, `Features::descriptor_heap_roots` (false everywhere), the shared `duplicate heap root` row, `MockHost`'s refusal, `RecordingHost`, `tests/growth.rs` (24 defaults), `tests/heap_roots.rs`. No `VkHost` behaviour change beyond answering the new names. | `resources --vkhost --device <N> --validation`: `create_root_signature([ResourceHeap])` and `set_descriptor_heaps` answer `Unsupported("descriptor heap roots")`; the flag reads false. API crate: every refusal row asserted by its string, and the same through `Box<dyn HostGpu>`. |
| **G1** (landed, #292; `gfx10-spv`, about 700 lines) | Sections 6-7: `HeapKind`, `HeapBinding`, the three variants and `#[non_exhaustive]`, `RootBlock::layout`/`members`/`validate`/`resolve_bindings`, the heap-pointer analysis, the guarded per-dword SMEM load with the safe-address select, the refusal names. Buffers only: images wait for G2. | `smem --heap` (a flag of the existing `smem` demo, not a new binary; its lavapipe run is in `scripts/linux-validation.sh`): a plain buffer is the heap (a hand-filled 8-record, 256-byte region where record `i` dword `j` is `0xA000 + 16 * i + j`), the block's `uvec4` is filled by hand. The program computes `soffset` from a root constant and loads `s_load_dword`, `x2`, `x4`, `x8` and `x16`. Readbacks: index 3 returns record 3's dwords; index 7 `x8` returns the last record exactly; index 7 `x16` returns eight dwords then eight zeros (a straddle, per dword); index 8, index 1000, and index `0x07FF_FFFF` (a byte offset of about 4 GiB, in space and unmapped) return zeros; a negative immediate returns zeros, at the exact boundaries `-4` against a register offset of 0, 4 and 8 (the cases where a sign-extended sum would wrap into the heap) and the most negative immediate (`-2^20`); `soffset = 0x42` reads offset `0x40` (low bits ignored); a field with size 0 and a valid base returns zeros. Both forms of section 6.3 run, against three field sizes (the whole heap, 0 and 100 bytes), each read compared with a CPU model of section 7.2 written apart from the emitter. Lavapipe runs the same under `GALLIUM_OVERRIDE_CPU_CAPS=avx` and `sse2` five times each, since the select, not a guard, is what keeps the unmapped read from faulting. Unit tests (`tests/heap.rs`): every refusal name of section 7.1, the member list of section 6.2, and the bindings of section 6.3; the readbacks run again against the interpreter, which also fails any physical load outside the heap. |
| **VH1** (landed, #293; `VkHost`, about 600 lines) | Section 10: `set_descriptor_heaps`, `Used::Heap`, the shadow rewrite on heap change and pipeline bind, the unset refusal, the 48-bit row, `descriptor_heap_roots = true`, the block layout for heap fields (`root_layout_of` and `Class` rows), the `MockHost` stance, and the slot 0 sentinels of section 7.3. | A new `--heap` mode of `resources --vkhost`, in place of the binary `heaproot` this row first named (a flag on an existing demo keeps the binary list small, so each remaining slice extends an existing demo): `[ResourceHeap, Constants { 2 }, Uav]` through `HostGpu` (the two constants are the index and the output slot); an SRV heap of ten slots, eight written with `write_descriptors` as buffer views; a translated module (G1) reads record `idx` and loads through the V# into a root-descriptor output. Readbacks: each of the eight records, an unwritten slot (zero, no refusal) and one past the heap (zero); a heap switch inside one list (dispatch against heap A, `set_descriptor_heaps(B)`, re-bind the same pipeline, dispatch again) reads A's then B's values; the same switch with no re-bind (dispatch, `set_descriptor_heaps(B)`, dispatch) reads B's values on the second dispatch, because the heap change itself rewrites and pushes the field; a dispatch before any heap is set, and after `set_descriptor_heaps(&[])`, is `"descriptor heap is not set"` (the draw and indirect forms are unit-tested, since the demo has no graphics pipeline); destroying a bound heap while recording is `InvalidHandle`; a non-uniform **buffer** index through a hand-encoded waterfall loop (`v_readfirstlane_b32`, `v_cmp_eq_u32`, `s_and_saveexec_b64`, `buffer_load_dword`, `s_cbranch_execnz`) reads each lane's own record. The sentinel readbacks are zero by construction: the sentinel images are cleared to zero, so the demo shows that the read executes validation-clean, not that a different value would be seen. Slot 0 readbacks (no heap in the path): the sampled sentinel `image_load` reads zero and its `image_sample` against sampler slot 0 reads the black value the demo prints (A-7), the storage sentinel `image_load` reads zero. AMD RX 7900 XT/XTX (RDNA3) and lavapipe, validation-clean. |
| **G2** (landed, #294; `gfx10-spv`, about 20 production lines and 350 of tests) | T#/S# through a heap load, uniform index: the heap-derived record feeding `image_load`, `image_sample`, `image_store` and the S# operand, the interaction with the `"literal sampler descriptor"` and slot paths, tests that a loaded T# and a loaded S# decode as the table path does. | `texsample --vkhost --heap` (a flag of the existing `texsample` demo, in `linux-validation.sh`), in place of the binary `heapimg` this row first named: an SRV heap holding two buffers, two sampled textures and a storage texture, and a sampler heap; indices from root constants. Readbacks: each texture's texel (exact for point sampling, a CPU model within one 8-bit step for bilinear), the storage write, a zero record reading as slot 0 (the sentinel's value is printed, A-7), an index past the heap reading the same, and a sampler index past the heap reading slot 0's point/clamp. |
| **VH2** (landed, #295; `VkHost`, about 500 lines) | Sections 8.3 and 8.4: separate slot budgets and the device-limit readback in `probe`, the reverse index and the scrub, copy and destroy maintenance. | `texsample --vkhost --heap --scrub` (in place of `heapimg --scrub`): write a T# for view V into heap slot 5, destroy V, wait for the GPU, create W (it reuses V's slot), then index record 5 from a shader: it reads the null record, not W's image (asserted: W's texel colour differs from what is read). `probe` prints the per-stage sampled-image, sampler and storage-image limits and the budgets chosen on each device (A-9). 2,048 distinct sampler descriptions fill the sampler array (slot 0 plus 2,048 is its 2,049 slots), and the next distinct description, written into a further record of a larger sampler heap, is `"sampler slots exhausted"`; if `probe` shows a device cannot reach 2,049, the demo fills the array it has and the refusal appears one description after that count. |
| **G3** (landed, #296; `gfx10-spv`, about 250 production lines) | Section 11.4: image instructions under a narrowed EXEC with wave-uniform descriptors, explicit-LOD forms and `image_load` first. | A `--waterfall` mode of `texload` (in place of the binary `heapnu` this row first named): 32 invocations, each picks a heap index (0 to 7) by its own lane index through a waterfall loop: four indices name four textures, two name unwritten slots and two lie past the heap, so lanes at indices 0 to 3 read their own texture's texel (the row first said every lane reads one of four textures) and the rest read slot 0's zero; a program whose descriptor holds a lane mask in two of its dwords (the saved mask of an `s_and_saveexec_b64` that lands inside the T#) is refused by `"masked image load"`: that is the shape the uniformity proof rejects (an index that skips the loop but still comes from `v_readfirstlane_b32` is uniform and translates, so it is not a refusal fixture). AMD RX 7900 XT/XTX (RDNA3) and lavapipe where the subgroup width the module requests is available (`Unsupported("subgroup operations")` otherwise is printed as `SKIPPED`, as `waveops` does). The loop to hand-encode is the one A-4 measured: `v_readfirstlane_b32`, `v_cmpx_eq_u32` (it writes EXEC itself), the loads and the image instruction, `s_andn2_wrexec_b32` (or `_b64`) to retire the finished lanes and `s_cbranch_execnz` to exit; G3 adds the `s_andn1/andn2_wrexec_b32/b64` arm (section 15.6). |

### 15.1 HR1 as landed (#291)

HR1 implements section 9's API and section 14's signature and `set_descriptor_heaps`
rows that a host without the capability can answer. The points the RFC left to
the slice, each chosen by the rules above:

- **The shared row.** `RootParameter::check_heap_roots(parameters)` (an
  associated function, device-free) is the one place `InvalidArgument("duplicate
  heap root")` is decided: a second `ResourceHeap`, or a second `SamplerHeap`,
  whatever lies between them. `RootParameter::is_heap_root` names the two forms.
  A host that accepts heap roots (VH1) runs the check once over the whole slice,
  ahead of its budget rows, and `create_root_signature_ex` takes the same
  parameters, so the same function serves both forms. `tests/heap_roots.rs`
  asserts it by name.
- **Order of the two refusals.** A host with `descriptor_heap_roots` false
  refuses a heap root with `Unsupported("descriptor heap roots")` in parameter
  position, like every per-parameter row, so a `Constants { 0 }` before it
  answers `"root constants size"` first and two heap roots answer the
  capability, not the duplicate row (section 14's "both when the flag is
  true"). `MockHost` and `VkHost` both do this; `VkHost`'s refusal is in
  `root_layout_of`, which `create_root_signature` and
  `create_root_signature_ex` share. A host that has no extended samplers
  answers `create_root_signature_ex` with `Unsupported("extended samplers")`
  before it looks at any parameter, because that default is the method's own
  capability row.
- **Amendments.** Section 17's RFC 0009 note is made here (capability name,
  flag, 24 defaults). RFC 0008 section 7.3's two `Unsupported("descriptor heap
  roots")` rows and the rest of section 17's RFC 0008 and RFC 0005 notes land
  with the slices that implement them (G1, VH1, VH2, G2): until VH1 no host
  accepts a heap root, so the rows have nothing to describe yet.
- **`MockHost`** sets `descriptor_heap_roots: false` explicitly and keeps the
  default `set_descriptor_heaps`; the refusal reaches no stored state.
- **`RecordingHost`** forwards `set_descriptor_heaps` through `outside(...)`.
  `create_root_signature` already did, so a signature with a heap root is
  unrecordable without a schema change.
- **`tests/growth.rs`** pins 24 default methods (`set_descriptor_heaps`
  appended after `create_root_signature_ex`) and calls the new one through
  `Box<dyn HostGpu>` and on `MockHost`; the required list stays 63.
- **Demo.** `resources --vkhost` prints the readback of section 15's row: the
  flag reads false, five heap-root signature shapes and the extended form answer
  the capability's name, and `set_descriptor_heaps` answers it for an empty set,
  for a resource heap, a sampler heap and one of each, leaving its list
  recording.

### 15.2 G1 as landed (#292)

G1 implements sections 6 and 7 in `gfx10-spv`: `HeapKind`, `HeapBinding`,
`RootShape::Heap`, `RootField::Heap`, `SgprBinding::Heap`, the guarded read and
its refusal names. The points the RFC left to the slice, each chosen by the
rules above:

- **OD-2 is taken as recommended, and the owner approved it (section 18).**
  `RootShape`, `RootField` and `SgprBinding`
  are `#[non_exhaustive]` in this slice, and so are the two new payload types
  (`HeapKind`, `HeapBinding`). That is a one-time source break for a caller
  that matches the first three exhaustively (constructing values is not
  affected, and `RootBlock` and `StageRoot` keep their public fields). The
  break is taken at the next downstream pin bump; nothing in this repository
  matches them exhaustively outside `gfx10-spv` itself.
- **The two-SGPR form is guarded too.** Section 6.3's "`Lo` and `Hi` are
  `Extract` lanes" would have sent a pair load through the raw-address path, so
  `Lo` resolves to the same `HeapPtr` source as `Ptr32` and `Hi` to `HeapHi`
  (section 6.3, "As built"). The pair's high dword must be a program constant,
  or the heap root's own `Hi` SGPR; any other value is `"heap pointer high
  word"`, and a pointer of another class or another heap root there is
  `"heap pointer read as data"`.
- **One pointer analysis for both classes.** `analyze_table_ptrs` became
  `analyze_root_ptrs`: its lattice values carry a class (`Table`, `Heap`,
  `HeapHi`) and the member they resolve to, so a table pointer and a heap
  pointer never mix. A phi that meets two classes (or a pointer and a
  non-pointer) is not a pointer and is refused as data, by the name of the
  class of the pointer it met. Every site that named the table refusals now
  asks the class, so the table names are unchanged.
- **One dead arm of a mask phi is accepted.** A shader may keep a saved EXEC
  mask in the pointer's register across an `if`/`else`; the `else` block's phi
  then holds the pointer on the edge that skipped `then`. When that edge is an
  `s_cbranch_execz` after an `s_and_saveexec` that ran with a non-zero EXEC, the
  block restores `saved & ~exec`, and the phi is consumed only past the
  `s_cbranch_execz` that skips `else`, no wave can take the path: the arm is
  emitted as `false` and the pointer is never read
  (`emit_stage/analysis/ptr_arms.rs`). Every other shape keeps the refusal.
- **The immediate's sign is static.** The 21-bit immediate is an instruction
  field, so `neg` of section 7.2 is known when the module is emitted: a negative
  immediate defines every destination as zero and loads nothing. The guard
  arithmetic is emitted only for a non-negative immediate, with `o` in 64 bits.
- **Where the constants come from.** The 64-bit byte offsets `0, 4, ..., 64`
  and the address-high mask are added to the module's constants once a heap
  pointer exists, so a module without a heap root is byte for byte what it was.
- **A stricter test oracle than the module.** The interpreter in
  `tests/root.rs` records every physical address a module loads, and
  `tests/heap.rs` fails a module that loads anything except the heap's base or
  a dword that ends inside the field's size, so the safe-address rule is
  asserted, not just the values read.
- **Amendments.** Section 17's notes for G1 are made in RFC 0008 (sections 2.1,
  2.3 and 6.2, and the status line's open item, closed for the heap path only:
  a raw `s_load` through a table pointer or a plain SGPR pair still has no
  bound) and RFC 0004 (section 5). The README, `architecture.md`, `demos.md` and
  CONTRIBUTING.md carry the demo and the counts.
- **Demo.** `smem --heap --device <N> --validation` originally printed `102 reads
  (2 forms x 3 sizes x 17 cases) match the model`; after #191 added the
  wave-uniform `base != 0 && size >= 4` outer branch and two zero-base fields
  (`{base=0, size=0}` and `{base=0, size=256}`), it prints `170 reads (2 forms x
  5 fields x 17 cases) match the model`. Lavapipe runs the same under the default
  and under `GALLIUM_OVERRIDE_CPU_CAPS=avx` and `sse2`, five runs each, with the
  validation layer in CI (the masked-load speculation record lives in RFC 0004
  and RFC 0017; keeping the per-dword `allowed` select branchless inside the
  uniform outer branch prevents Mesa 25.2.8 / LLVM 20.1.2 from simplifying the
  select away on divergent out-of-range lanes).

### 15.3 VH1 as landed (#293)

VH1 implements sections 8, 10 and 14 in `VkHost` and writes section 7.3's sentinels.
The points the RFC left to the slice, each chosen by the rules above:

- **The flag is unconditional.** A heap root is a block field holding a heap's own
  device address and size, so it needs no device feature (the heap's buffer already
  has an address, RFC 0004): `Features::descriptor_heap_roots` is `true` on every
  `VkHost`. `MockHost` keeps `false` and its refusal (section 9.5): it opts in to
  nothing.
- **Row order of `set_descriptor_heaps`.** The list rows (not recording, a destroyed
  handle in the list, a copy list) run first, then per heap in slice order
  `InvalidHandle`, "not shader visible", the one-per-class row over the whole slice,
  and last the 48-bit row. The section 14 table lists the rows without an order; this
  is the order, and the unit tests pin it. The class row cannot name a third class,
  so the emitter-side "descriptor heap kind" refusal is unreachable here.
- **`Used::Heap`.** Each heap a call names is marked used and checked again on every
  later recording call, the end and the submission (`Locked::live`), like a table
  range. A heap a later `set_descriptor_heaps` replaced stays named: the draws
  recorded while it was set still read it.
- **State.** The pair is `RootState::heaps`, cleared with the rest by
  `begin_command_list` and `reset_command_list`. `bind` writes the heap fields from
  the pair after zeroing (a different signature) or keeping (the same one) the
  shadow, so a re-bind of the same signature rewrites them; `set_descriptor_heaps`
  rewrites the fields of the bound signature and pushes exactly the span they cover.
  With no pipeline bound nothing is pushed, and the next bind writes them. The
  unset check is at the draw, dispatch and indirect dispatch (`UNSET_HEAP`), after the
  unbound-table row.
- **Block layout.** `Field::Heap { at, class }` is a `uvec4` member at a multiple of 4,
  cost 0 D3D12 dwords. `root_layout_of` runs the shared `duplicate heap root` row
  (`RootParameter::check_heap_roots`) after each parameter's own rows and before the
  register-overlap, 64-dword and push-budget rows.
- **Slot 0 sentinels.** The texture set is written at creation: a 1x1 `R8G8B8A8_UNORM`
  image cleared to zero in `SHADER_READ_ONLY_OPTIMAL` at binding 0, another in `GENERAL`
  at binding 2, and a point/clamp sampler at binding 1, all at slot 0, in one
  submission that is waited on. They are 2D views: the arrays are aliased across
  dimensions, so a 1D, 3D or cube access of slot 0 is outside what this RFC claims.
- **The storage sentinel cannot be read by translation.** No emitter lowering reads
  binding 2 (`image_load` reads binding 0 and `image_store` is guarded off slot 0), so
  the section 15 row's "storage sentinel `image_load` reads zero" is a hand-written
  `OpImageRead` module in the demo, not a translated program.
- **Demo.** The row's "no heap in the path" is read as no *written* record: the T# and
  S# come from unwritten slots of a heap root (zero records), the case G2 will
  translate. The waterfall needs a 32-lane subgroup with size control, BALLOT and
  SHUFFLE and prints `SKIPPED` without them (lavapipe may). The waterfall words are
  also `spirv/tests/heap.rs`'s test, run against `eval_spirv_wave` (a multi-lane
  interpreter that gained `OpGroupNonUniformBallotFindLSB` and `Broadcast`), where
  records 6 and 7 are past the heap and each lane's own record is read.
- **Demo binary.** `--heap` is a mode of `resources --vkhost`, as the slice rows of
  section 15 say: no slice adds a demo binary (`heaproot` and its siblings are not
  built), to keep the demo binary list compact.

### 15.4 G2 as landed (#294)

G2 is mostly proof: section 7.4 already says a T# or S# loaded from a heap is an
ordinary SGPR value, and G1's guarded read plus the table path's image lowering
made it work. Where the RFC was silent or wrong, the points below are what its rules
imply.

- **A zero S# is sampler slot 0, so the emitter no longer guards it.** Section 7.3
  and D8 make a zero record a defined descriptor (slot 0, whose sampler is VH1's
  point/clamp one). The emitter's sample helpers returned zero without indexing
  whenever either word 0 was zero, which made a zero S# read as zero instead of as
  the point/clamp sample (a zero S# with a real T# is the case a heap index past the
  sampler heap produces). The sampler half of that guard is removed
  (`emit_null_guard_fn` takes `None` for the sampler in both sample call sites). The
  image half stays: a zero T# returns zero without indexing the array. That is
  value-equal to sampling slot 0's sentinel image (one zero texel), so the guard is
  an optimisation here and the demo prints the value (A-7: zeros).
- **No "literal sampler descriptor" interaction needed.** The RFC row asks for it;
  the emitter has no such path today (RFC 0008 section 7.3 lists the refusal as an
  emitter row, but sampler operands are read from SGPRs as a slot in every case), so
  nothing changes there and a heap-loaded S# takes the same lowering as a
  table-loaded one. The unit tests run the same instructions through both and
  compare.
- **Extent is the record's.** The T#'s extent words, not the image's, bound
  `image_load` (`texsample --heap` loads past the record's 4x4 extent and reads
  zero). A view whose record claims a smaller extent than its image reads only
  that extent.
- **The storage sentinel stays untranslated** (section 15.3): `image_store` through a
  zero T# is skipped by the `EXEC && slot != 0` guard rather than written to
  slot 0's storage sentinel, and the demo reads the storage texture back to show
  every other texel keeps its fill.
- **Narrowed EXEC.** A heap-loaded T# under a narrowed EXEC was refused as
  `"masked image load"`, as a table-loaded one is; G3 (section 15.6) lifts it for
  wave-uniform descriptors. `spirv/tests/heap_waterfall.rs` and `texsample --vkhost --heap` now
  assert the name for a descriptor with a lane mask in two dwords.
- **Tests.** `spirv/tests/heap_image.rs` runs `image_load`, `image_sample` and
  `image_store` programs through a heap root and the same instructions through
  `TablePtr32` and `SamplerTablePtr32` and compares them with a CPU model of RFC 0005
  section 4's decode; the table path is the second implementation of the slice.
  Every module is validated with `spirv-val --target-env vulkan1.3` where
  `GANTRY_SPV_DIR` is set.
- **Demo.** `texsample --vkhost --heap`: a `ShaderResourceView` heap of two V#s, two
  sampled textures, a storage texture and an unwritten slot, and a sampler heap of
  nearest/clamp, bilinear/clamp, nearest/repeat and an unwritten slot, with
  `[ResourceHeap, SamplerHeap, Constants { 5 }, Uav]`. The demo reads back exact point
  samples, bilinear samples within one 8-bit step, loads, three stores (two V#
  texels and a zero V#), three stores through zero T#s that write nothing, and a repeat
  sampler against three index choices (one past the heap, an unwritten record, a far
  index) that all clamp where it wraps. On lavapipe the zero-V# store row (a V# of
  zeros feeding an `image_store`) is skipped by name, because llvmpipe's JIT faults
  on the guarded load's address (the masked-load class CONTRIBUTING.md describes) when the
  loaded texel feeds an image write; the same zero V# read into a `buffer_store` runs
  there in `resources --vkhost --heap`, and the unit test covers the row. It adds no binary: it is a flag of the
  existing demo, as sections 15.1-15.3 do for theirs.

### 15.5 VH2 as landed (#295)

- **Budgets.** `texture::layout_counts(device, descriptor_buffer, limits, wanted)`
  takes a `SlotCounts` and returns the counts the layout holds. `fit_counts` is the
  device-free arithmetic (per-array minimum of the wanted count, the per-stage
  limit, `maxSamplerAllocationCount` for samplers and the range left after the
  binding's own offset), and `shrink` is the settle step described in section 8.3.
  The old single-count `layout` is unchanged. `maxSamplerAllocationCount` is new
  to the fit: a sampler slot is a live `VkSampler`, so the array cannot hold more
  slots than the device allows samplers.
- **Scrub.** As described in section 8.4. `TextureSlots` now reports the image and
  storage-image slots it frees (`take_freed`) and the set scrubs them. The
  maintenance points are `write_descriptors` (a T# record is indexed, an
  overwritten one dropped), `copy_descriptors` (a destination record is indexed
  with its source's slot, and a source record the index has forgotten copies as
  unwritten) and `destroy_descriptor_heap` and `Drop` (the heap leaves the index
  before its memory is released).
- **Probe numbers (A-9).** `probe` was run on devices 0 to 2 of the development
  machine: the RX 7900 XTX, the integrated GPU and the RX 7900 XT. All three report
  per-stage sampled-image, sampler and storage-image limits of 4,294,967,295,
  `maxSamplerAllocationCount` 1,048,576, descriptor-buffer descriptors of 32 bytes
  (sampled image), 16 bytes (sampler) and 32 bytes (storage image), and resource and
  sampler descriptor-buffer ranges of 4,294,967,295. Every array therefore reaches
  the proposal on all three: the budget before binding offsets is 16,384 images,
  2,049 samplers and 16,384 storage images, and `texsample --vkhost --heap --scrub`
  on AMD RX 7900 XT/XTX (RDNA3) reads `texture_slot_counts` as the same three numbers after the
  offsets. Lavapipe's numbers arrive from CI's run of `scripts/linux-validation.sh`
  (the demo prints them in its `device:` line and names an array that falls short);
  they are not recalled here.
- **OD-1 is approved (section 18).** The numbers above are what the three measured
  devices reach, and 16,384 / 2,049 / 16,384 is the floor the owner approved at the
  proposal; this slice asks for those numbers and takes what a device reaches. The
  code needed no change when the approval was recorded (`SlotCounts::BINDLESS` is
  the one constant); a device that falls short is named by `probe` and by the demo's
  `device:` line, and the floor is not lowered for it.
- **R-5, the cost.** At the measured descriptor sizes the three arrays hold
  16,384 x 32 + 2,049 x 16 + 16,384 x 32 = 1,081,360 bytes (about 1.03 MiB) of
  descriptor buffer, written once at creation for slot 0 and per slot afterwards;
  against 1,024 slots per array the buffer grew by about 1 MiB.
- **R-4, torn records.** The scrub is a plain store through the mapping under the
  texture-set lock, as section 8.4 says. A list reading the record concurrently is
  outside the contract, and the demo does not race it: it waits for the GPU
  before the release.
- **Demo.** `texsample --vkhost --heap --scrub` (a flag of the existing
  `texsample`, in `scripts/linux-validation.sh`): a view V is written as a T# into
  a shader-visible heap record, copied within the heap and through a staging heap,
  and a storage view S into another; a raw peek program (words 0 to 3 of a record)
  and an `image_load` program read each back. V, S and a view held only by a heap
  destroyed before the release are destroyed, the GPU is waited for, and a view W
  takes V's slot (asserted through `VkHost::image_slot`) when its T# is written:
  the records of V (three) and S read zero bytes and a zero load, where an
  unscrubbed record would read W's texel (different from V's and from zero, which
  the demo asserts, so the zero reading means the scrub ran); a copy of a scrubbed
  record and of the stale staging record copies a zero record; W's own record and a
  live view's record are untouched. Disabling the scrub makes the run fail at the
  first record of V. Then every usable sampler slot (`samplers - 1`: 2,048 on the
  RX 7900 XT) is filled with a distinct description through one sampler heap, the
  next distinct description is `"sampler slots exhausted"`, and a sample through the
  last record wraps where slot 0's sampler clamps.

### 15.6 G3 as landed (#296)

- **The retire step.** `s_andn2_wrexec_b32/b64` (SOP1 opcodes 71 for `_b32` and 58
  for `_b64` in the RDNA 2 ISA guide) writes `EXEC = SGPR & ~EXEC` and its destination with the same
  value; `s_andn1_wrexec_*` (70 and 57) writes `~SGPR & EXEC`. The emitter
  reads the source mask pair and the old EXEC as the per-invocation booleans it
  already keeps, so the arm is one `LogicalAnd` and `LogicalNot` and a copy of the
  result to EXEC and the destination. A `b32` form in a wave64 module is refused
  by name (`"wave64 wrexec b32"`: it would leave `exec_hi` alone). Their results
  are mask-typed (`alu_spec::result_type`), and they join the saved-mask writers
  the SCC and mask-high analyses already know. `SCC` is `EXEC != 0` where
  the unlaunched-lane model proves the unlaunched bits of the result zero and is
  refused as `"scc after arithmetic"` otherwise (section 20).
- **The uniformity proof.** `exec::lane_varying_values` is a fixpoint over the
  program: VGPRs and VGPR inputs, EXEC, VCC, ordinary `Ty::Bool` mask dwords
  and their `mask_high` high halves, anything a non-scalar instruction writes to
  an SGPR (a VOPC into an SGPR pair, `v_readlane` / `v_readfirstlane` aside)
  and any scalar result with a varying operand or phi argument is lane-varying;
  `v_readfirstlane_b32` and `v_readlane_b32` (with a wave-uniform selector)
  results are uniform, and since #483 `Reg::Scc`, mask-to-integer bit scans /
  popcounts (`s_ff1_i32_b*`, `s_bcnt1_i32_b*`, `s_flbit_i32_*`), and `Ty::U32`
  ballot materializations stay wave-uniform (allowing `s_ff1` + `v_readlane`
  waterfalls and `SCC`-driven `s_cselect_b32` descriptor loads while keeping
  `Ty::Bool` mask dwords strictly lane-varying). An image instruction under a
  narrowed EXEC (`memory_guard_needed`) is accepted when it is an
  `image_load`, `image_load_mip`, `image_get_resinfo` (#483), an explicit-LOD
  sample (`lod`, `lod_zero` or `grad`), or a non-Fragment `image_sample` / `_c`
  / `_o` / `_c_o` (#483, which lowers to `OpImageSampleExplicitLod` at LOD
  `0.0`), and every dword of its resource and sampler registers has a recorded
  read that is not lane-varying. A T# the program loads through a heap root
  with a readfirstlane or `s_ff1` + `v_readlane` index is uniform by this rule;
  one with a saved lane mask in two of its dwords is not.
- **What the RFC left to the slice.** Section 11.4's condition 1 names the base,
  immediate and register offset of the SMEM load; the proof above is on the
  loaded dwords, which is the same set once a loaded dword is never lane-varying
  unless its address operands are (the SMEM emitter's address is scalar). The
  census does not say whether wave32 loops save EXEC with `s_mov_b32 exec_lo` or
  `s_mov_b64`; the emitter refuses the dword form by name rather than guess
  (section 20), so the demo's wave32 prologue saves EXEC with `s_mov_b64` and
  retires with `_b32`, a shape the emitter accepts. "A-4 settled" below is about the
  loop's form, not a claim that every wave32 census loop translates. The demo-row claim that "a
  divergent-index program that skips the loop is refused" was wrong: such a
  program reads its index through `v_readfirstlane_b32`, which is uniform, and
  translates, so the refusal fixture is a lane mask inside the descriptor.
- **Control dependence.** `lane_varying_values` follows data only: a phi is
  varying when an argument is. A branch the machine takes is always wave-uniform
  (`s_cbranch_*` tests SCC, VCC or EXEC, none of them per-lane in the ISA), and a
  branch on a per-lane value is not reachable here: SCC from a lane mask is a
  "scc after arithmetic" / "raw mask read" refusal, and a scalar op on a
  VALU-written SGPR is varying by the rule above, so a phi that merges two uniform
  values across a branch stays uniform.
- **Tests.** `spirv/tests/heap_waterfall.rs` runs the loop in `eval_spirv_wave_images`
  (a lockstep wave interpreter that also executes `OpImageFetch` and
  `OpImageSampleExplicitLod` against hand-built images) in wave32 and wave64,
  with the `s_andn2_wrexec` and the ISA's SCC exit, an `image_sample_lz` with a heap
  S#, masked-off lanes keeping their old value and clamping their coordinates,
  `s_andn1`, a partial wave of 20 launched lanes, and every refusal by name (a lane
  mask in a descriptor, implicit LOD, the wave32 `s_mov_b32` save, the SCC exit on a
  partial wave, a `_b32` retire in wave64). Each loop's per-lane results are compared with a CPU model written
  apart from the emitter, and the modules are validated with `spirv-val` when
  `GANTRY_SPV_DIR` is set.
- **Demo.** `texload --waterfall` (a flag of the existing `texload`, in
  `scripts/linux-validation.sh` under the wave-state guard): 32 invocations,
  lane `l` picks heap index `l & 7` and texel `(l & 3, l >> 2)`; four textures
  with distinct texels at heap slots 0-3, two unwritten slots and two indices past
  the heap. Each lane's own texel reads back exactly; lanes outside the 4x4 extent,
  at an unwritten slot or past the heap read zero (slot 0's sentinel). It also
  asserts the lane-mask descriptor's refusal. A device without the 32-lane
  subgroup with size control, BALLOT and SHUFFLE, or whose host refuses the module,
  prints `SKIPPED`.
- **A-4 settled.** The loop is the `v_cmpx_eq_u32` + `s_andn2_wrexec_b32` +
  `s_cbranch_execnz` form, as the census measured; section 11.2's `v_cmp` +
  `s_and_saveexec_b64` guess is the form `resources --vkhost --heap` still runs for
  buffers.

Order: HR1, then G1, then VH1 (the first end-to-end run, and the first
non-uniform one, for buffers); G2 after G1 and VH1 (its demo needs VH1's slot 0 sentinels); VH2 after VH1; G3 after G2. HR1 and
G1 touch different crates and can run in parallel. The adapter's own slice (a
translation request that names a heap root) lives outside this repository and
opens when G1 and VH1 have landed; its census rerun is the number that settles
A-2.

## 16. Evidence

Every slice's readback is a demo run on `--device <N> --validation` and on lavapipe
through `scripts/linux-validation.sh`, and a failing validation message fails the
run (CONTRIBUTING.md). Each slice's PR states the demo's readback line and, for
`gfx10-spv`, the `Coverage:` line. The shader tests assert values against an
interpreter or a CPU reference that implements section 7 on its own, never a
sequence of emitted operations.

Two things the RFC wants proven by observation and not by argument:

- **The branchless inner safe-address select keeps an unmapped read from
  faulting on lavapipe.** G1's demo includes the index `0x07FF_FFFF` (and #191
  adds `{base=0, size=0}` and `{base=0, size=256}`), and its lavapipe run
  repeats under `GALLIUM_OVERRIDE_CPU_CAPS=avx` and `sse2` (the settings under
  which RFC 0004 / RFC 0017 record the Mesa 25.2.8 / LLVM 20.1.2 masked-load
  fault for a divergent guarded load), five runs each. If any run faults, the
  guard design is wrong and must be amended.
- **The scrub is observable.** VH2's reuse test fails if the record still names
  the reused slot.

The ambiguity register (section 18) lists which readback settles which item.

## 17. Amendments

These land with the slice that makes them true, each as a short note beside the
text it changes (the blockquote-note convention those RFCs already use). This RFC
changes none of their text, apart from the one-line pointers of section 19.

**RFC 0008.**

- Section 2.1: a `ResourceHeap`/`SamplerHeap` row: a `uvec4` V# at a multiple of 4,
  `set_descriptor_heaps`' heap address and `count * stride` size (G1, VH1). The
  note is in RFC 0008 since G1; the host's half lands with VH1.
- Section 2.3 (budget): heap roots cost 0 D3D12 dwords and 4 aligned block dwords
  (made in G1).
- Section 6.2 (lowering): a heap-root bullet next to Table: the SMEM-base-only rule,
  the guarded per-dword read and its names; and the status line's "root-descriptor
  bounds checks" open item is closed for the heap path by G1 (made in G1).
- Section 7.2 (recording): heap fields rewritten on a heap change and on every pipeline
  bind, including a re-bind of the same signature (made in VH1).
- Section 7.3: the rows of section 14 above.
- Section 4 (heap records): the scrub invariant of section 8.4 (VH2), and a note
  that a shader-visible heap can be read whole by a heap root (made in VH2).

**RFC 0005.**

- Section 4.2: a T#/S# may be read from a heap by index; slot 0 is what a zero
  record, a scrubbed record and an out-of-range index read (made in G2; a zero S#
  is sampler slot 0 and the emitter no longer returns zero for it, section 15.4).
- Section 4.5 and 4.7: the sentinel image and sampler of slot 0 are written (VH1), so
  "a shader must not read slot 0" no longer holds; the three arrays' budgets are
  separate and set from the device's limits (made in VH2).
- Section 6 ("Null descriptors"): "a zero T# ... the runtime refuses both" is the
  runtime's translation-time rule for a descriptor it is handed; a zero record the
  shader reads from a heap is not refused, it is slot 0.

**RFC 0009.**

- Section 3 (the groups) and 2.5: a further capability name, `"descriptor heap roots"`
  (`MockHost` opts in to nothing).

**RFC 0004.**

- Section 5: a pointer that a heap base is the same kind of value as a table base, with
  a bound (made in G1).

**RFC 0012.**

- Section 20 ("Deferred") and section 9.4: a pointer that heap-loaded V#s compose
  with the typed-view slices (section 13 above).

### 17.1 The heap bound (#326)

`VkHost` capped a heap at 1,000,000 slots (`MAX_HEAP_SLOTS`), D3D12's tier-1
size, so that a heap this host creates is one a D3D12 host can create. That was
a parity choice, not a device limit: a shader-visible heap is one buffer of
32-byte records (RFC 0008 section 4), and nothing in the host or the emitter
depends on the number. A console-class caller needs a CBV/SRV/UAV heap of
1,245,184 slots, so the cap moves to the layout's own limits.

- **`Features::max_descriptor_heap_size`** is `max_heap_slots(max_buffer_bytes)`:
  the device's largest buffer divided by the 32-byte stride, at most
  `MAX_HEAP_SLOTS = 1 << 22` = 4,194,304 slots (128 MiB of records). A sampler
  heap's 16-byte records are half the bytes, so the same count always fits and
  sampler heaps keep one bound with the view heaps; the sampler *slot* budgets
  (section 8.3) are unchanged.
- **Why a bound at all.** A buffer limit of 4 GiB (RDNA3 reports it) would let a
  caller ask for 134 million records and, with them, a host shadow of the same
  number of `Option<Record>` (`Heap::records`, a few dozen bytes a slot, allocated
  by `Heap::new` before the buffer). 2^22 is 3.4 times the heap the caller needs
  and four times D3D12's, keeps the shadow in the low hundreds of megabytes,
  and is a power of two the readback demo can name. It is a safety bound the
  emitter and the layout do not need: raise it where a heap needs more, after
  checking the three widths below.
- **No index or byte size overflows `u32` below 2^27 slots.** (1) The heap root's
  size word (section 6.2) is `count * 32` bytes in a `u32`: 2^22 slots is
  2^27 bytes, and a compile-time assertion beside `MAX_HEAP_SLOTS` keeps the
  product within `u32::MAX`; `heap_pair` still refuses a size above it and an
  end above the 48-bit address limit. (2) The emitted guard (`emit_stage/heap.rs`,
  section 7.2) compares in 64 bits: the register offset and the immediate are
  zero-extended and added as `u64`, the size word is zero-extended, and `size -
  offset` may wrap when `offset >= size`, but that case is already false in
  the `offset < size` conjunct every dword's select requires, so the wrapped
  value is never used; the only 32-bit arithmetic is the program's own, `index << 5` in an SGPR, which
  is exact for an index below 2^27 and wraps as it would on the console above
  it. (3) A V#'s `NUM_RECORDS` is 32 bits (RFC 0004), and the heap root's size
  word is the same width, which is why the bound is a `u32` count of bytes and
  not of records; the host's own V# builder (`buffer_record`) already refuses a
  view whose record count does not fit (`"buffer view size"`).
- **What does not change.** The record layout and strides, the heap root's field,
  the guard, `check_heap`'s rows (an empty heap is `InvalidArgument`, one past
  the limit `OutOfMemory`, the same on `MockHost`) and the scrub. A device whose
  buffer limit is below the caller's heap still refuses it as `OutOfMemory`,
  which is the capability the caller reads from `Features`.

Evidence: unit tests of `max_heap_slots` and `check_heap` at and past the bound
(`vkhost/tests_heaps.rs`), the size word at the bound (`vkhost/tests_roots.rs`),
and `resources --vkhost --heap`, which creates a shader-visible heap of 1,245,184
slots and reads records at the first slot, either side of the old 1,000,000 cap
and at the last two slots through a heap root, with zero for the slots between
and past the end, on `--device <N> --validation`.

## 18. Ambiguity register and owner decisions

Each open item has what this RFC does and the readback that settles it. Console
shape items are settled by shape-only counts (no content, no title names); ISA items
by a device readback; Vulkan items by a validation run.

| # | What is open | Where | What this RFC does | What settles it |
|---:|---|---|---|---|
| A-1 | The width of a console heap-base entry: one SGPR, or two (an observed layout carried one; a test layout carried two) | section 1.2, 6.3 | Defines both; refuses any other count (`"root heap width"`); treats a second SGPR as the high half | A shape-only histogram of heap-base layout entries by SGPR count across the synthetic suite; no device needed |
| A-2 | How console code forms the record address: SMEM base plus `soffset`/immediate (accepted), pointer arithmetic before the load (refused), or something else (VGPR loads) | section 7.1 | Accepts the first; names the others so they can be counted | The refusal histogram by `what` string after G1 and the adapter's slice: each of `"heap pointer arithmetic"`, `"heap pointer read as data"` and `"heap pointer high word"` is a count. A large `"heap pointer arithmetic"` share opens the folding follow-up |
| A-3 | The stride baked into code: 32 bytes for a view record and 16 for a sampler record (the host's), or another (the public ISA fixes only four dwords for a V# and an S#, four or eight for a T#) | section 4 | Keeps the host's strides | A shape-only count of the scale applied to the index SGPR that feeds a heap load's `soffset` (a shift or a multiply the translator can read off its own pointer lattice), by record class. A scale other than 5 or 4 would reopen RFC 0008 section 4 |
| A-4 | What a console compiler emits for a non-uniform index: the loop's exact instruction forms (`v_readfirstlane_b32`, `v_cmp`, `s_and_saveexec_b32` versus `v_cmpx`, loop exit tests) | section 11.2 | Tests G3 on one common shape | A shape-only count of loops around a heap load by instruction form; G3's hand-encoded program covers the forms the emitter translates and the rest are refused by name |
| A-5 | Whether `NonUniform` is needed or harmful on a `PhysicalStorageBuffer` pointer loaded through a divergent address (the `VUID`s are phrased about "a resource") | section 11.3 | Adds none | `spirv-val --target-env vulkan1.3` and the validation layer clean on every heap demo module on AMD RX 7900 XT/XTX (RDNA3) and lavapipe. Clean is evidence for those drivers, not a proof for all |
| A-6 | An out-of-range heap index: D3D12 leaves it undefined; the RFC defines the zero record | section 10.4 | A host decision | G1's and VH1's out-of-range readbacks (zeros) prove the implementation; no hardware measurement is possible or wanted |
| A-7 | What a D3D12 null descriptor returns against slot 0's value (the Resource Binding specification says defined values exist and calls them out of scope there) | section 7.3 | A zero record is slot 0, whatever it reads | G2's readback prints what slot 0 samples to, and the value is compared with D3D12's documented null-view defaults when the owner supplies them |
| A-8 | Whether the console's SMEM bound for a heap-sized access is per dword or per instruction (ISA section 7.5 describes the per-dword form for a buffer-bounded read) | section 7.2 | Per dword, like S5b | The ISA text; a device readback is not possible for a software-checked heap |
| A-9 | The device limits that bound the slot arrays: per-stage sampled images, samplers, storage images, and the descriptor-buffer ranges | section 8.3 | No number is asserted | `probe` readback on devices 0-2 and lavapipe (VH2). **Answered for devices 0-2 by VH2 (section 15.5)**: every limit and range is 4,294,967,295, `maxSamplerAllocationCount` 1,048,576, descriptors 32/16/32 bytes; lavapipe's numbers come from CI |
| A-10 | What a V# read as a T# (an image-array index that is an address) does on each device: lose the device, or read a junk descriptor | section 8.2 | Accepted, as D3D12's wrong-type access is undefined; hardening is deferred | An owner-run readback on AMD RX 7900 XT/XTX (RDNA3) and lavapipe with the module and a deliberately out-of-range index, under the validation layer and, where available, robustness features. If a device does worse than lose itself, section 20's clamp becomes a slice |
| A-11 | Whether console code ever reads a heap through a vector load and `v_readfirstlane` instead of SMEM | section 7.1 | Refused as `"heap pointer read as data"` | The same refusal histogram as A-2 |

**Answers to A-1 to A-4 (shape-only census; counts, no content).** Method: a
static analysis of the 26,503 shader containers of the evidence above (24,448
native programs in 24,253 of them, 91.5%, have a heap root entry; 0 failed to
build and 0 panicked), tracking every value derived from a heap root and
counting the SMEM loads whose base derives from one (333,690 sites: 205,098
resource heap, 128,592 sampler heap). Counts are static, per site, loop or
program, not execution-weighted.

| # | Answer | Effect on this RFC |
|---:|---|---|
| A-1 | Every one of the 45,118 heap entries is one SGPR (2 SGPRs: 0; any other count: 0), in every stage. The layout cannot supply a second SGPR: for 20,670 of 22,713 resource-heap entries the next user-data dword is the sampler-heap entry, and the sampler-heap entry is followed by no entry. The pair's high dword is a program constant zero at 333,689 of the 333,690 sites. The single exception is a pair whose high dword is a phi of a constant and a pair copy, which section 7.1 refuses as `"heap pointer high word"` | Row 1 of section 6.3 (`Heap(Ptr32)`, the table-pointer shape) is the form the synthetic suite uses. The two-SGPR row and `"root heap width"` are defined and tested but not exercised by the synthetic suite |
| A-2 | All 333,690 sites are an SMEM base plus a register `soffset` and/or an immediate: 205,098 resource-heap sites always through an SGPR `soffset`; 128,592 sampler-heap sites, of which 119,649 (93.0%) are immediate-only and 8,943 register-indexed. Scalar pointer arithmetic before the load, a read by VALU or vector memory, a use as an `soffset` or a descriptor, and a base through `v_readfirstlane`: 0 each. Widths: resource heap `x8` 146,407 and `x4` 58,691; sampler heap `x4` 128,592 | Section 7.1's accepted form is the synthetic suite's form. `"heap pointer arithmetic"` and `"heap pointer read as data"` count 0; no folding follow-up is indicated (section 20). A-11 is 0. One program merges a heap pointer with a non-heap one at a phi, which is refused as data |
| A-3 | The index scale read off each load's `soffset`: resource heap 32 bytes (shift 5) at all 189,788 sites that resolve, and sampler heap 16 bytes (shift 4) at all 8,943 register-indexed sites; no other scale occurs. The 15,310 resource sites whose index ends at a phi are consistent with it (698 of them, 0.34% of resource sites, have an integer arm at scale 1, which is a value scaled before the phi or a stale arm). Records are read 8 dwords wide (146,407 sites) or 4 (58,691), and sampler records 4 wide. Of the 119,649 immediate-only sampler loads, 75,703 (63.3%) sit at an odd multiple of 16, which a 32-byte stride cannot produce | The host's strides, 32 and 16 bytes, stand; RFC 0008 section 4 is not reopened (R-1 is retired for the resolved sites) |
| A-4 | 70,165 loops contain a heap load whose index came through `v_readfirstlane_b32`/`v_readlane_b32` (2,894 of 24,448 programs, 11.8%; 73,347 of 333,690 sites, 22.0%). 67,110 (95.6%) are one shape: `v_readfirstlane_b32`, `v_cmpx_eq_u32` (which writes EXEC itself), the load and its use, `s_andn2_wrexec_b32` or `_b64` (the retire step) and an `s_cbranch_execnz` exit; 3,017 are the two-index variant (a resource then a sampler index in one loop); 38 are large multi-block loops that are not waterfalls. The `v_cmp_*` + `s_and_saveexec_*` form appears in none of the canonical loops. 308 readfirstlane-fed loads sit in no loop at all (a scalarised index without a waterfall) | G3's hand-encoded loop is the `v_cmpx` form with `s_andn2_wrexec` and `s_cbranch_execnz`, not the `v_cmp` + `s_and_saveexec` form section 11.2 guessed (section 15's G3 row says so). G3 added the `s_andn2_wrexec_*` arm (section 15.6) |

Owner decisions.

- **OD-1: the slot budgets. Approved** at the RFC proposal: a floor of 16,384
  sampled-image slots and 16,384 storage-image slots, and a sampler array of at
  least 2,049 (2,048 distinct descriptions plus slot 0). A device that cannot reach
  the floor reports so by name (`probe`, and the demo's `device:` line); the floor
  is not lowered to fit it. VH2 (section 15.5) implements the numbers and reads
  back that all three devices measured reach them.
- **OD-2: the `gfx10-spv` break. Approved**: `RootShape`, `RootField` and
  `SgprBinding` (and the new `HeapKind` and `HeapBinding`) are `#[non_exhaustive]`,
  a one-time source break for exhaustive matches, taken in G1 (#292, PR #299),
  against three parallel types.

Provenance of OD-1 and OD-2: the maintainer gave both approvals on 2026-12-09, in
the session that orchestrates this work, and the orchestrator first noted them in
the bodies of issues #292 and #295. An issue-body note by the shared account does
not authenticate itself, so issue #308 and its PR record them here; the PR is the
place for the maintainer to confirm or correct them, and a correction would be a
change to this section.
- **OD-3: `VK_EXT_descriptor_heap`.** Deferred here (section 5); revisit if a target
  device offers it and a translation of console records into its descriptors is
  worth a second path.

## 19. Documents this change updates

Docs only: no `.rs` file changes. The README's RFC index, its directory
description and its status table; the architecture document's RFC table; and a
one-line pointer in RFC 0004, RFC 0005, RFC 0008, RFC 0009 and RFC 0012. The text
changes section 17 lists land with their slices.

## 20. Deferred

Each is named so that it is refused by a stable string or has no field.

- **A clamp on heap-derived image and sampler slots.** A specialisation constant
  carrying the array size, with `OpUMin` on every slot read from a heap record
  (A-10). Needed only if the readback shows a device does worse than lose itself.
- **A resource heap that also backs CBV and UAV table ranges.** A `ShaderResourceView`
  heap is the mixed heap (section 8.2), and `set_descriptor_table` still requires
  a range's kind to equal the heap's. A new `DescriptorKind` variant, or a relaxed
  table rule, is a separate change.
- **Folding `s_add_u32`/`s_addc_u32` pointer arithmetic into the offset.** Opens
  if A-2 shows it is common.
- **GPU-side descriptor copies** (Resource Binding, "Copying Descriptors on the GPU
  Timeline", tier 4) and descriptor heaps on bundles.
- **Other masked image forms beyond section 11.4's scope**: G3 accepts
  `image_load` and explicit-LOD `image_sample*`; since #380 an implicit-LOD
  `image_sample`/`image_get_lod` under a narrowed non-WQM EXEC is also
  accepted under RFC 0007 section 6.6's conditions (wave-uniform
  descriptors, helper-exact coordinates), else `masked image sample helper
  lane` / `masked image sample`; since #423 zero-derivative `image_gather4*`
  (fragment non-`_lz` remains refused) and `image_load_mip` are also accepted
  with wave-uniform descriptors; since #483 non-Fragment `image_sample` /
  `_c` / `_o` / `_c_o` (which lower to `OpImageSampleExplicitLod(..., Lod, 0.0)`)
  and `image_get_resinfo` are also accepted with wave-uniform descriptors.
  `image_store` and the image atomics keep their prior refusals under a
  narrowed EXEC.
- **`s_mov_b32 sN, exec_lo` and `s_mov_b32 exec_lo, sN`** as the wave32 mask copy
  of a waterfall's prologue and epilogue. The emitter moves mask pairs only with
  `s_mov_b64` (RFC 0006 section 4); the dword form is refused by name
  (`"raw mask read"`), asserted in `spirv/tests/heap_waterfall.rs`. A-4 did not
  split the canonical loops by this form.
- **`SCC` after `s_andn2_wrexec_*`** when the launched lanes are a strict part of
  the wave, or in `_b64` of a wave32 module: the unlaunched bits of the new
  mask are not modelled, so a live SCC is refused as `"scc after arithmetic"`.
- **`VK_EXT_descriptor_heap`** (section 5).
- **Heaps over `MAX_HEAP_SLOTS`** (2^22 = 4,194,304, section 17.1), which D3D12
  tier 3 allows a driver to try. A heap of 1,000,000 to 4,194,304 slots is no
  longer deferred (#326).

## 21. Risks

- **R-1: a wrong stride.** If the console's records in a heap are not 32 and 16
  bytes, every indexed read hits the wrong record. A-3 measures it before the
  adapter's slice depends on it.
- **R-2: the 44.0% is a ceiling, not a forecast.** It counts records that refuse
  at a heap root first or would reach one. The share that translates after this
  RFC also depends on the other gates behind it, on how the synthetic suite forms the
  address (A-2), and on non-uniform images (G3).
- **R-3: type confusion reads a bad image-array index.** Section 8.2 and A-10.
- **R-4: a torn record during the scrub.** A scrubbed record is written while a
  submission may read the same heap. The shader that reads that record was
  already reading a stale one; a torn read yields a mix of old and zero words.
  The T#'s extent and slot fields are in different words, so a mix can name a
  live slot with a stale extent, which the extent clamp in the image path
  contains (`image_load` clamps and selects zero outside the extent). Revisit if
  VH2's readback shows otherwise.
- **R-5: descriptor-buffer memory.** Budgets of tens of thousands of images and a
  sampler array of 2,049 cost descriptor-buffer bytes on every device; VH2 reads
  the descriptor sizes and ranges from the device and reports the cost
  (about 1.03 MiB at the measured sizes, section 15.5).
- **R-6: the lavapipe select.** The safe-address select assumes llvmpipe does not
  fault on an unconditional load of an in-heap address. Section 16 runs that on
  purpose.
- **R-7: the push block.** Two heap roots are 8 dwords of 32. A signature that
  also has root descriptors, tables and static samplers can be refused sooner on a
  128-byte device than its D3D12 cost suggests (section 6.2).
- **R-8: the `gfx10-spv` break.** OD-2, taken in G1. The adapter takes a pin bump.
- **R-9: the heap is read at execution time.** A caller that rewrites records
  between recording and execution changes what the shader sees. That is D3D12's
  volatile-descriptor rule, not a host defect, but a demo that relies on it would
  be wrong; none does.
- **R-10: slot 0 is unwritten until VH1.** A heap demo that reads a zero record
  before VH1 reads an unwritten descriptor, which is undefined. No slice before
  VH1 runs one: HR1 adds no read, G1's demo is buffers only and slot 0 belongs to
  images and samplers.
