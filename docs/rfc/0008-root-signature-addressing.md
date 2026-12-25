# RFC 0008 - Root signatures on the address ABI

Status: host side implemented; compute, vertex, and fragment `StageRoot` /
`RootBlock` / `SgprBinding` emission implemented (#214, #246, #248). VkHost
slice 4 (#159) implements sections 2, 3, 5, 6.3 and 7 in `crates/gantry-host/src/vkhost/` (`roots.rs`,
`shaders.rs`, `pipelines.rs`), #161 the first draw and dispatch, and G1
(#177) section 4's heap records and the table addresses they give
`set_descriptor_table` (`heaps.rs`, `records.rs`); `resources --vkhost` is
the device proof. #214 added `RootBlock`, `SgprBinding`, and
`emit_compute_root` in `crates/gfx10-spv/src/spirv/` (`root.rs`,
`emit_stage/compute.rs`), and #246/#248 generalized `StageRoot` to
`emit_vertex_root` and `emit_fragment_root` (`emit_stage/graphics.rs`) with
explicit user-SGPR bindings and 1-SGPR `TablePtr32` / `SamplerTablePtr32`
lowering onto `s_load_dword*`, plus #372 (`SgprBinding::StaticSampler`) and
#482 (`StaticSamplerSite` on `EmitOptions`); `texstore`, `raymarch`,
`texsample --vkhost --static`, and `gfxstage` are the device proofs. #240 added structured `BufferView` V# encoding/decoding, #210/#216/
#254/#262 extended T# records across binding 2 storage images and `1D..CubeArray`/
`R32Uint` views, and #238 added `VkHost` subgroup capability checks. Still open:
dynamic-offset virtual table indexing and root-descriptor bounds checks for
arbitrary `global_*`/`s_load_*` lowering of section 6.2 (RFC 0013 G1, #292, bounds
the `s_load_*` reads through a descriptor-heap root only, section 6.2's heap
bullet; G2, #294, feeds a T# and S# loaded that way to `image_load`, `image_sample` and `image_store` exactly as a table-loaded record), and the `MockHost`
half of section 7.3 (`shared_root_signature_refusals` and the mock refusing a
root binding without a pipeline), which needs a `gantry-host-api` change.
Maps the
`HostGpu` root signature in `crates/gantry-host-api` onto the address ABI of
[RFC 0004](0004-shader-memory-addressing.md) and the fixed texture set of
[RFC 0005](0005-texture-binding.md). Replaces "descriptor sets" in the
root-signature row of [RFC 0002](0002-vulkan-host-backend.md) section 5.
Section 4 supersedes RFC 0002 section 5.5 and RFC 0004 section 3 on where
`HostGpu` heaps live.

## 1. The mismatch

`HostGpu` uses D3D12's root-signature model. A `RootSignatureDesc` is an
ordered list of `RootParameter::{Constants, Cbv, Srv, Uav, Table}` plus
`static_samplers`. A command list binds the parameters with
`set_root_constants`, `set_root_descriptor` and `set_descriptor_table`. Every
parameter names a `shader_register`/`register_space`, which DXIL uses to find
it on `D3d12Host`.

Translated shaders have no registers. RFC 0004 section 3 makes console
descriptors memory: the shader receives raw device addresses in push
constants and dereferences them with `OpConvertUToPtr`. RFC 0005 adds exactly
one set/binding, the fixed texture set, because SPIR-V cannot turn bytes into
an image or a sampler.

The obvious Vulkan lowering of a root signature (one descriptor set per
table, one binding per register) is RFC 0004's model B. RFC 0004 section 3
allows model B only for a non-bindless root-constant block, and even then
only as a push constant or a uniform buffer. This RFC uses push constants for
root constants and addresses or buffer descriptors for everything else, so
the first VkHost slice does not invent its own lowering.

RFC 0004 section 1 records that the sampled compute shaders use no root
CBVs/SRVs/UAVs and eight user-data dwords. The other parameter kinds are
still mapped here, so every `RootSignatureDesc` gets exactly one VkHost
layout or a named refusal.

## 2. Decision

**A VkHost root signature is a push-constant block and nothing else.** The
block is a list of typed fields, computed from the `RootSignatureDesc` alone
(section 2.2). Constants are inline. Each root descriptor is a buffer
descriptor (a V#) that carries its size. Each table range is a 64-bit
address. Static samplers reach RFC 0005's sampler array through an S# table
whose address is the last field. No root parameter becomes a descriptor set,
a binding, a uniform buffer or a dynamic offset. The translated module
declares the same typed fields, and VkHost checks every one (section 6.3). A
signature that does not fit the device's push-constant budget is refused by
name, and there is no spill buffer (section 2.4).

### 2.1 One field per parameter

| Source | Push-block member | Dwords | Starts at | Value |
|---|---|---:|---|---|
| `Constants { dword_count }` | `dword_count` × `u32` | n | any dword | `set_root_constants`: `data` from the field's first dword. A shorter `data` writes only a prefix. |
| `Cbv` / `Srv` / `Uav` | one `uvec4`: a V# | 4 | a multiple of 4 | `set_root_descriptor`: word 0 = `address` bits 31:0; word 1 = `address` bits 47:32 (stride 0); word 2 = `size` in bytes; word 3 = 0 |
| `Table { ranges }` | one `uvec2` per range | 2 per range | even | `set_descriptor_table`: range *i*'s address, which is the heap's address + `ranges[i].first` × the section 4 stride, low dword first |
| `static_samplers`, when non-empty | one `uvec2` | 2 | even | set by `create_root_signature`: the address of the signature's S# table (section 5) |

A root descriptor uses the same V# encoding as a heap buffer record (section
4), with the size taken from `RootDescriptor::size`. Every access through it
is checked against word 2 (section 6.2), as RFC 0004 section 5 (S5b, S5c)
checks a V#. The three root-descriptor kinds are identical on VkHost.
`D3d12Host` binds the address and ignores `size`, because D3D12 does not
bounds-check root descriptors. VkHost therefore differs from D3D12 only on
accesses that are out of bounds, where D3D12 behaviour is undefined.

> RFC 0013 (G1, #292, `gfx10-spv`; VH1 for the host) adds a row for `ResourceHeap`
> and `SamplerHeap`: one `uvec4` V# at a multiple of 4, laid out like a root
> descriptor and reported by `RootBlock::members()` as the same `UVec4` member,
> so the member comparison of section 6.3 cannot tell them apart. Word 0 is the
> heap's address bits 31:0, word 1 its bits 47:32 (stride 0), word 2 the heap's
> size in bytes (`count * stride`), word 3 zero. A heap root has no
> `set_root_*` call: the host writes the field from `set_descriptor_heaps` (VH1,
> section 7.2's note).

A table holds one address per range, not one base plus offsets. `HostGpu`
heaps are homogeneous (one `DescriptorKind` each), so a table with an SRV
range and a UAV range names two heaps, and only one address per range can
express that. Section 6.2 shows how a translated shader still sees one
contiguous table.

### 2.2 Order, alignment and size

VkHost computes the field list once, in `create_root_signature`:

1. Start at dword 0 and walk `parameters` in root-parameter order.
2. A `Constants` block's `u32` members start at the current dword. A V#
   rounds the current dword up to a multiple of 4. A `uvec2` (a table range
   or the S# table address) rounds it up to an even number.
3. If `static_samplers` is non-empty, append the S# table address after the
   last parameter.
4. A skipped dword is padding. It has no member and holds zero.
5. The block size is the final dword count. The push-constant range is bytes
   `[0, 4 * max(size, 1))` (section 6.3 explains the one-dword minimum),
   with stage flags `VERTEX | FRAGMENT | COMPUTE`, the three `ShaderStage`
   values, so one `vkCmdPushConstants` serves every stage.

The alignments are Vulkan's standard block-layout base alignments: 8 bytes
for `uvec2` and 16 bytes for `uvec4`. Using them keeps the module valid
without relaxed or scalar block layout. Every member is also 4-byte aligned,
as `VkPushConstantRange` requires.

Worked example: `[Constants { dword_count: 3 }, Uav, Table { [Srv x 4,
Uav x 1] }]` plus one static sampler.

| Dwords | Member | Field |
|---|---|---|
| 0-2 | 3 × `u32` | the three constants |
| 3 | none | padding |
| 4-7 | `uvec4` | root UAV V# |
| 8-9 | `uvec2` | table range 0: address of the first SRV heap slot |
| 10-11 | `uvec2` | table range 1: address of the first UAV heap slot |
| 12-13 | `uvec2` | S# table address |

The block is 14 dwords (56 bytes). The same signature's D3D12 cost is
3 + 2 + 1 = 6 dwords, because static samplers cost nothing.

### 2.3 Budget

Every signature is checked against two costs:

- **D3D12 cost (both hosts).** A `Constants` block costs `dword_count`, a
  root descriptor 2, a table 1 and a static sampler 0. The total must be at
  most 64 dwords, D3D12's root-signature limit. VkHost applies the same rule,
  so this limit refuses the same signatures on both hosts.
- **Block size (VkHost only).** The section 2.2 size must be at most
  `maxPushConstantsSize / 4` dwords. Vulkan guarantees 128 bytes (32 dwords).
  Root descriptors (4 dwords plus alignment) and tables (2 dwords per range)
  cost more here than in D3D12, so a signature can pass the first check and
  fail this one.

> RFC 0013 G1: a heap root costs 0 D3D12 dwords (D3D12 spells it as a
> root-signature flag, not a parameter) and 4 block dwords at a multiple of 4,
> which counts toward the block-size check above: on a 128-byte block
> `[Constants { 24 }, ResourceHeap, SamplerHeap]` fills all 32 dwords and
> `[Constants { 25 }, ResourceHeap, SamplerHeap]` needs 36.

VkHost reports `Features::max_root_constants_dwords` as
`min(maxPushConstantsSize / 4, 64)`. A single `Constants` block may fill the
whole block, but never exceeds what D3D12 allows. `D3d12Host` reports 64, so
VkHost's limit is never the larger of the two.

### 2.4 Overflow: refuse, no indirection buffer

If the block exceeds `maxPushConstantsSize`, `create_root_signature` returns
`GpuError::Unsupported("root signature exceeds push constants")` before it
creates any Vulkan object. The same refusal covers one `Constants` block
that is larger than the budget on its own. VkHost does not spill to an
indirection buffer.

A spill buffer (the first fields inline, the rest in memory behind one
address) is rejected for two reasons. First, every field kind would need two
lowerings, one from push constants and one from memory, and the emitter and
VkHost would have to agree on a split point for each signature. Second,
section 6.3 could no longer check the module's fields against one block.
Refusing keeps one path. The D3D12 limit (64 dwords) already bounds every
signature on both hosts.

## 3. Registers

Registers do not reach SPIR-V. They decide the DXIL binding on `D3d12Host`,
the shared overlap check below, and the static-sampler lookup (section 5).

- **Classes.** `Constants` and `Cbv` use class `b`, `Srv` uses `t`, `Uav`
  uses `u`, and static samplers use `s`. A table range uses the class of its
  `DescriptorKind`.
- **Root parameters and static samplers.** Each occupies one register,
  `shader_register`, in its class and in `register_space`.
- **Tables.** `TableRange` has only a `kind` and a `count`, so the registers
  are implicit. Within one table, ranges of the same class are consecutive
  from the table's `shader_register`, all in its `register_space`. A range of
  kind K starts at `shader_register` plus the counts of the earlier ranges of
  kind K. So `[Srv x 4, Uav x 1]` at register 0 is `t0-t3` and `u0`, and
  `[Srv x 4, Srv x 1]` (two heaps) is `t0-t3` and `t4`. The descriptor order
  inside the table, which a translated shader indexes (section 6.2), is the
  range order.
- **What one table cannot hold.** A gap (`t0-t3` and `t8`) has to be two
  parameters. Different register spaces have to be different parameters. A
  nonzero `register_space` is allowed.
- **Shared refusals.** Two register ranges of the same class in the same
  space must not overlap. That rules out two parameters at the same
  `(shader_register, register_space)` in one class, a table range covering a
  root parameter's register, and two static samplers at one register. Any of
  these returns `InvalidArgument("root register overlap")`; D3D12 rejects the
  same signatures. A range whose last register would pass `u32::MAX` returns
  `InvalidArgument("root register range")`.

## 4. What a table address points at

A shader-visible VkHost heap is plain device-addressable memory (`Allocator`
always provides `Buffer.address`) holding console-format records. As RFC
0004 section 3 says, tables are written verbatim and the shader does the
address arithmetic. A heap that is not shader visible is a CPU array, used
only as a copy source.

**This supersedes two earlier statements for `HostGpu` heaps:** RFC 0002
section 5.5 ("V3 builds the descriptor path on descriptor buffers") and RFC
0004 section 3 ("`DescriptorBuffer`/`Heap` (V3a) become the host side of the
console descriptor model"). The reason is that V3a's `Heap` in
`descriptors.rs` holds driver-format descriptors, which a pipeline binds
through a set layout. A console record is plain bytes that the translated
shader loads through an address. Writing records into a descriptor buffer
would add a binding the shader never uses. V3a keeps exactly one job: RFC
0005's image and sampler arrays, which SPIR-V can only load from a binding.
VkHost still reports `Features::descriptor_buffers = true`, because that
field is defined as "descriptor heaps may live in buffer memory and be
addressed by GPU address", which these heaps do. It does not mean
`VK_EXT_descriptor_buffer`.

The stride and record format are the console's. The only shaders that read a
VkHost heap are translated console shaders. They decode a V# as RFC 0004
section 5 (S5b, S5c) describes, and a T# or S# as RFC 0005 section 4.4
describes:

| Heap kind | Stride | `Descriptor` | Record |
|---|---:|---|---|
| CBV, SRV, UAV | 32 bytes | `Buffer(view)`, raw, structured (`#240`), or typed ([RFC 0012](0012-typed-buffer-views-extended-samplers.md) TV3, `#410`) | A V# in bytes 0-15. Word 0 is address bits 31:0. Word 1 is address bits 47:32 with 14-bit `STRIDE` in bits 29:16 (`0` for raw, `1..=0x3FFF` for structured, `texel_bytes` for typed). Word 2 is `NUM_RECORDS`: `size` in bytes when raw, `size / stride` when structured, or `size / texel_bytes` when typed. Word 3 is `0` (`OOB_SELECT = 0`) for raw/structured, or `0x0100_0000 \| (code << 12) \| dst_sel` (`0xFAC` with alpha, `0x3AC` with `W = SEL_1` without) for typed. Bytes 16-31 are zero. |
| SRV | 32 bytes | `Texture(view)` | A translated T# (RFC 0005 section 4.2). Word 0 is the view's image-array slot (`binding 0`). Words 1-3 hold the extent of the view's mip (`n - 1` in 14-bit fields), `RESOURCE_LEVEL` 1, identity `DST_SEL`, one level and `TYPE` 8–13 (`1D`..`CubeArray`); `FORMAT` is 0. Word 4 holds `depth - 1` / `layer_count - 1` (`0` for single-layer 1D/2D/Cube); words 5-7 are zero. |
| SRV, UAV | 32 bytes | `StorageTexture(view)` (or `Texture(view)` on UAV) | A translated T# for a storage view (`unordered_access` required, #210/#216/#254/#262). Word 0 is the view's storage-image-array slot (`binding 2`). Words 1-7 match `Texture(view)` (`FORMAT` is `0` for float/unorm/snorm or `0x14` for `R32Uint`). |
| Sampler | 16 bytes | `Sampler(desc)` | A translated S#. Word 0 is the sampler-array slot. Words 1-3 are zero. |

V# word 3 keeps 0 (`OOB_SELECT = 0`) for raw and structured views (RFC 0012
section 4.2), while typed views (RFC 0012 TV3, #410) write `FORMAT`,
`DST_SEL`, `RESOURCE_LEVEL = 1`, and `OOB_SELECT = 0` per RFC 0012 section 10.
The T#'s `FORMAT` field follows the same rule (#177): VkHost builds the T# from
a view, whose format is authoritative (RFC 0005 section 4.2), and the emitter
reads only word 0 and the extent fields (RFC 0005 section 4.3), except `0x14` for
`R32Uint` storage views.

S# words 1-3 have a different producer here than in RFC 0005. RFC 0005
section 4.2 keeps the title's words 1-3 because a title wrote that S#.
VkHost builds its S# from a `SamplerDesc`, so there are no title words to
keep, and it writes zeros. The shader reads only word 0 (RFC 0005 section
4.2), so the two are equivalent to the shader.

- `write_descriptors` encodes records into the heap buffer.
- `copy_descriptors` copies the encoded bytes, so a copied T# or S# keeps its
  slot (RFC 0005 section 4.2).
- `descriptors_written` makes the range visible: a flush for non-coherent
  memory, a no-op for coherent memory, an upload copy for a device-local
  heap.

On VkHost (#177) a shader-visible heap is one upload buffer (`STORAGE_BUFFER`
plus the device address every buffer has), zeroed at creation and written
through its persistent `HOST_COHERENT` mapping, so `descriptors_written` is
the coherent no-op. A staging heap has no memory. A table range's `uvec2` is
`heap address + first * stride`, low dword first. Each record keeps what
word 0 names: a T# needs its view alive (destroying the view lets the slot
go, and a table over the stale record is refused with `InvalidHandle`, as
`MockHost` refuses it), and an S# holds one use of its sampler slot until the
record is overwritten or the heap is destroyed, retired against the last
submission. The shader reads a table's records when the list runs, not when
the table was bound, so the list keeps each range it bound and checks the
range's current records whenever it records, ends or is submitted: the heap
alive, every slot written, every T#'s view alive. A record rewritten to a
live view is read as written; one rewritten to a view that is then
destroyed, a slot a copy emptied, or a destroyed heap answers
`InvalidHandle`, so a shader never reads a freed or reused image slot.

Image and sampler slots live in RFC 0005's fixed set (set 0, bindings 0 and
1), written through `descriptors.rs`. A texture view owns one image slot from
its first write until the view is destroyed and the GPU has finished with it
(`Retired`). Equal `SamplerDesc`s share one sampler slot (RFC 0005 section
4.6).

> [RFC 0013](0013-bindless-descriptor-heap-roots.md) adds `ResourceHeap` and `SamplerHeap` root parameters (a `uvec4` field holding a heap base and size, 0 D3D12 dwords) and `set_descriptor_heaps`; its section 17 lists the changes it makes here when its slices land.
>
> (RFC 0013 VH2, #295) A shader-visible heap can also be read whole by a heap root, which has no bound range for the list to check. The rule that replaces `admits` for it is scrub on release (RFC 0013 section 8.4): the host indexes every record that holds a T# by the image or storage-image slot its word 0 names, and when that slot is released (the view is destroyed and the GPU has finished with it) every such record, in every heap, shader-visible or staging, is overwritten with zero, which a shader reads as slot 0, the null descriptor. A copy of a T# the index no longer knows (one released since it was written) copies an unwritten record. So once a slot is released no shader-visible heap record names it. A table over a stale record is still refused with `InvalidHandle` as above; the scrub is what protects a read the table path does not check.

## 5. Static samplers

A D3D12 static sampler sits at a shader register and needs no heap. A
translated shader has no sampler registers. It passes a 4-dword S# to
`image_sample` and reads the sampler-array slot from word 0 (RFC 0005 section
4.3). So a static sampler becomes a slot, an S# and an index:

1. In `create_root_signature`, VkHost builds a `VkSampler` for each
   `StaticSampler::desc`, sharing equal descriptions as section 4 describes,
   and takes a sampler-array slot for it in RFC 0005's binding 1.
2. It writes a read-only S# table that the signature owns. Entry *i* sits at
   byte `16 * i` and is the translated S# of `static_samplers[i]`: word 0 is
   the slot and words 1-3 are zero.
3. The table's address is the last field of the block (section 2.2).
4. The table and its slots are released with the signature, once the GPU has
   finished with it.

> RFC 0012 SX1 (#281): `create_root_signature_ex` takes `StaticSamplerEx` entries (`SamplerDescEx` instead of `SamplerDesc`) and does exactly the above: the same register rows and overlap rule, the same slots (an extended sampler that is `from_legacy` of a legacy one shares its slot), the same S# table. Static and heap samplers accept the same descriptions. The new refusals are named in section 7.3's note.

> RFC 0012 SX2 (#282): a static sampler with `Min` or `Max` reduction is accepted where `Features::sampler_reduction` is true and is `Unsupported("sampler reduction")` (P3) where it is false, through the same `check_sampler` as a slot and a heap S#; a reduction with a `compare` is `InvalidArgument("sampler reduction with compare")` (P1) everywhere.

**Index rule.** A static sampler's index is its position in
`static_samplers`, and the key that finds it is its register. The
translation request (section 6.1) names, for each sampler operand that the
console code built for a static sampler, the `(shader_register,
register_space)` that operand was compiled against. The emitter looks that
register up among the `static_samplers` registers it receives with the
field list. The overlap rule in section 3 makes the match unique. The
emitter then replaces the operand's four S# dwords with a 16-byte load from
`S# table address + 16 * i`. A register with no entry is refused
(`ShaderError::Unsupported("static sampler register")`). An S# assembled
from literals that the request does not name as a static sampler has no
slot. That is RFC 0005 section 6's untranslated descriptor, and it is
refused (`"literal sampler descriptor"`), not read as a slot.

> (#372) The binding form that landed names the group by its SGPRs, not by
> a D3D12 register: `SgprBinding::StaticSampler { index, count, dword }`
> binds `s[n..n + 4]` with `dword` 0..4, and the emitter loads word 0 of
> entry `index` from the table at the image instruction. The contract is
> per register group: a bound group *is* that static sampler at every
> image use, the program's writes to it are ignored for sampling, and a
> program that builds a dynamic S# in those registers must not bind them.
> `count` is caller-supplied and is not checked against the signature or
> the host's table — a wrong count passes the index check while the load
> trusts `index`; that is a known limitation, recorded here rather than
> fixed by a wider binding. The refusals are `"static sampler index"`,
> `"static sampler dword"`, `"static sampler width"`,
> `"static sampler partially bound"` and `"static sampler read"` (a group
> read by anything other than its exact sampler operand, the same
> instruction's T# operand included).

> (#482) `EmitOptions::with_static_sampler_sites` adds the per-instruction-site
> override `StaticSamplerSite { block, inst, index, count }` for `image_sample*`,
> `image_gather4*`, and `image_get_lod` sites whose `sampler` SGPRs are reused
> elsewhere in the shader (ALU, SMEM, buffer `V#`, texture `T#`, or another
> static/dynamic sampler) or when all 106 physical SGPRs are occupied. It
> requires `RootBlock::sampler_table`, checks `index < count`, validates the
> `(block, inst)` target site and its 4-dword scalar `sampler` operand, rejects
> duplicate sites or sites whose `sampler` group already carries
> `SgprBinding::StaticSampler`, skips sampler-only SGPR liveness (`live_values`)
> and `NonUniform` slot decoration (`header.rs`) at the site, treats the
> overridden `sampler` operand as wave-uniform (`masked_image_refused`) and
> helper-faithful (`image_load_operands_faithful`), and lowers via
> `static_sampler_words` (loading word 0 slot and word 1 `SAMPLER_FLOAT_ONLY`)
> with zero SGPR bindings consumed. Refusals: `"sampler table"`,
> `"static sampler index"`, `"static sampler site"`, and
> `"duplicate static sampler site"`.

So RFC 0005's fixed texture set stays the only set/binding exception. The
`VkSampler` lives in binding 1, and the shader reaches it through an address
in push constants plus a slot in a descriptor value.

## 6. Shader-side contract

### 6.1 Where the field layout comes from

- **The field list.** One pure function maps a `RootSignatureDesc` to its
  field list by section 2.2: offset, member type, parameter index and range
  index, plus the `static_samplers` registers in order. The VkHost slice puts
  this function in `gantry-host`. The emitter receives the function's
  output as plain data, so `gfx10-spv` gains no dependency.
- **The console user-data map.** The runtime supplies this map from the
  shader container, outside this repository, as it does for `Io`. For each
  user-data SGPR the shader reads, the map gives the root parameter, and the
  dword of that parameter's console form, that the SGPR holds. For each
  static-sampler operand, it gives the operand's register. There is no
  container parser here, so tests and demos build the map by hand.
- **Today's case.** `emit_compute(.., push_dwords, ..)` is the special case
  `[Constants { push_dwords }]` with the identity map (SGPR `s<k>` is
  constant dword *k*), and it keeps working unchanged.

### 6.2 How the emitter lowers each field

The emitter declares the push block with one member per field, at the field
list's offsets, and lowers each console user-data read through the map:

- **Constants.** The SGPR is the `u32` member.
- **Root descriptor.** The `uvec4` V# member. An instruction that takes a V#
  (`s_buffer_load_*`, `buffer_load/store_*`) gets its four words and the
  RFC 0004 S5b/S5c check against word 2. An instruction that takes a 64-bit
  address derived from the descriptor (`global_*`, `s_load_*`) gets words 0-1
  and the same check: `offset + width <= word 2`, 0 for a load outside it, no
  write for a store outside it. A use the emitter cannot tie to one of these
  checks is refused (`"root descriptor access"`). So no access through a
  root descriptor goes unchecked.
- **Table.** On the console a table is a 32-bit pointer in user data (RFC
  0002 section 5.5). That 32-bit value is never copied into the block; the
  block holds one 64-bit address per range. The emitter treats the mapped
  SGPR as the base of a virtual, contiguous table:
  1. The console byte offset `o` (the immediate plus any register offset)
     selects descriptor `d = o / stride`.
  2. Range *i* is the one with `C_i <= d < C_i + count_i`, where `C_i` is
     the sum of the earlier ranges' counts.
  3. The load reads `range i's address + (d - C_i) * stride + o % stride`.

  When `o` is dynamic, the range choice is a select over the table's
  ranges. A `d` at or past the total count reads a zero record. As a V#,
  that is size 0, so every access through it returns 0 (RFC 0004). As a T#
  or S#, it names RFC 0005's slot-0 sentinel. The emitter ignores whatever
  high dword the console code builds for the pointer. A pointer used other than as a load base is refused (`"table
  pointer"`): stored to memory, compared, or added with a carry the emitter
  cannot fold into `o`.
- **Heap root** (RFC 0013 G1). The `uvec4` V#-shaped member is bound to the
  user-data SGPRs of the console's heap-base entry: one SGPR (`Ptr32`, the low
  half of an SMEM base pair whose high SGPR the program sets to a constant, like
  a table pointer) or two (`Lo` and `Hi`); any other count is `"root heap
  width"`. The only accepted use of the pointer is the base of
  `s_load_dword{,x2,x4,x8,x16}` with an immediate and a register offset, guarded
  by a wave-uniform outer branch on `base != 0 && size >= 4` and a branchless
  per-dword safe-address select inside it (#191): with `o` the sum of the two
  offsets (low two bits cleared) and `size` the field's word 2, dword `i` is
  read when the base is non-zero, the immediate is non-negative, `o < size`,
  `size - o >= 4 * i + 4`, and `base + o + 4 * i >= base`, and is 0 otherwise,
  so no access dereferences a zero base or unmapped address outside the heap.
  Arithmetic or a compare on the pointer is `"heap pointer arithmetic"`, any
  other read `"heap pointer read as data"`, and a pair whose high dword is not
  a program constant `"heap pointer high word"`. This is the one `s_load_*`
  path that is bounded today; a raw `s_load_*` through a root descriptor, a
  table pointer or a plain SGPR pair is not.
- **S# table.** A sampler operand named as a static sampler loads entry *i*
  (section 5). (#372) The landed form binds the operand's SGPR group
  (`SgprBinding::StaticSampler`): the group *is* that sampler at every
  image use and its SGPR values are otherwise unread (writes ignored), so
  a program building a dynamic S# in those registers must not bind them;
  `count` is caller-supplied and unchecked against the signature (section
  5's limitation).
- **Anything else.** A user-data read the map does not cover is refused
  (`"root field"`). So is a read whose width or alignment does not fit its
  field, such as a 64-bit read across two fields or a read of padding.

### 6.3 What VkHost checks at pipeline creation

- **Fields.** The module must declare exactly one `PushConstant` variable: a
  `Block` struct whose members are the field list, compared by count, by
  `Offset` and by type. That means `u32` for each constant dword, `uvec4`
  for each root descriptor, `uvec2` for each table range and for the S#
  table, and no member for padding. An empty layout is one `u32` at offset
  0, because `VkPushConstantRange` cannot be empty and the emitter always
  declares at least one member. Any difference returns
  `GpuError::InvalidArgument("shader root fields do not match the root
  signature")`. This checks every field, not only the size, so a module
  translated against another layout cannot pass by having the same dword
  count. Today's emitter declares `max(push_dwords, 1)` `u32` members at
  `Offset 4 * i`, which is exactly the `[Constants { push_dwords }]` list.
- **Bindings.** The only `DescriptorSet`/`Binding` decorations allowed are
  RFC 0005's set 0, binding 0 (image array) and binding 1 (sampler array).
  Any other returns `GpuError::Unsupported("shader declares a descriptor
  binding")`, and so does one of those two whose variable is not RFC 0005's
  type (a `UniformConstant` runtime array of sampled images, or of
  samplers), which the fixed layout could not serve. **No buffer ever gets a set, a binding, a
  `Uniform`/`StorageBuffer` variable or a dynamic offset. That covers root
  CBVs, SRVs and UAVs, table ranges and heaps.**
- **How VkHost reads the module.** It scans the module's words: the
  `PushConstant` variable, its struct's members and their `Offset`
  decorations, and the `OpDecorate` instructions. Like the emitter, this
  needs no SPIR-V crate.
- **The pipeline layout.** VkHost creates the `VkPipelineLayout` when it
  creates the pipeline. The layout holds the signature's push range. If the
  scan finds set 0, the layout also gets RFC 0005's set 0 layout, and the
  pipeline gets the descriptor-buffer flag (RFC 0005 section 4.5). Both
  stages of a graphics pipeline read the same block, because
  `RootSignatureDesc` has no per-stage visibility.
- **DXIL.** `D3d12Host` consumes DXIL with a D3D12 root signature built from
  the same description, and there the registers are the binding. VkHost
  refuses `ShaderCode::Dxil` with
  `GpuError::Unsupported("dxil shader on VkHost")`. Under RFC 0002 section
  5.1 the Vulkan host consumes SPIR-V emitted from console code, and VkHost
  has no DXIL translator.

## 7. Shared lowering and refusals

### 7.1 One description, two hosts

| `HostGpu` | `D3d12Host` | `VkHost` |
|---|---|---|
| `Constants { n }` | 32-bit constants: `n` values at its register/space | `n` × `u32` |
| `Cbv` / `Srv` / `Uav` | root CBV/SRV/UAV at its register/space; `size` unused | one V# (`uvec4`) with `size` in word 2 |
| `Table { ranges }` | a descriptor table, one D3D12 range per `TableRange`, registers as in section 3 | one 64-bit address (`uvec2`) per range |
| `static_samplers` | one D3D12 static sampler per entry | RFC 0005 sampler slots plus one S# table address |
| `set_root_*` | the matching `Set{Compute,Graphics}Root*` call | write into the CPU shadow of the block |

### 7.2 Recording

VkHost keeps a CPU shadow of the block in each command list's recording
state:

- `set_root_constants` writes the constants. `set_root_descriptor` writes the
  four V# words. `set_descriptor_table` writes each range's address.
- Each write is pushed when it is made: a pipeline bind records one
  `vkCmdPushConstants` of the whole shadow through the bound pipeline's
  layout, and each `set_root_*` pushes the dwords it wrote, so the block on
  the command buffer always equals the shadow and the first draw or dispatch
  needs no push of its own. (#159 chose this over one push at the first
  draw: the slice has no draw, and the per-call push is what the validation
  layer checks against each layout.)
- Binding a pipeline whose signature differs from the previous one zeroes
  the shadow and then writes the new signature's stored S# table address
  into its field, so a later draw never reads a null S# table. D3D12
  likewise invalidates root arguments when the root signature changes, so
  the caller must set the other fields again. Binding a pipeline with the
  same signature keeps the shadow.
- A root binding made before any pipeline is bound has no layout and is
  refused. The mock accepts it today; making the mock refuse it too needs a
  `gantry-host-api` change, which #159 left out of scope.
- A bind records the pipeline and its signature as used by the list, like a
  buffer a copy names: destroying either answers `InvalidHandle` for the
  rest of that recording, and a pipeline whose signature is already
  destroyed cannot be bound (the root bindings would check against it, and
  its S# table is gone). The pipeline itself keeps a copy of the block, so it
  survives its signature otherwise, as on D3D12.

> (RFC 0013 VH1) A heap root's `uvec4` is written from the list's heap pair, not
> by a `set_root_*` call: `set_descriptor_heaps` rewrites the fields of the bound
> signature and pushes the span they cover, and every pipeline bind, including a
> bind of the same signature, rewrites them after the shadow is zeroed or kept. The
> pair is cleared by `begin_command_list` and `reset_command_list`; a draw or
> dispatch whose signature has a heap root of a class with no heap set answers
> `InvalidArgument("descriptor heap is not set")`, and each heap named is a
> `Used::Heap`, so destroying it while recording answers `InvalidHandle`.

### 7.3 Refusals

Every check runs before the host creates an API object or records a command.
Both hosts run the shared `create_root_signature` rows first, with the same
strings, in this order:

1. For each parameter in order, its own rows: constants size, empty table,
   sampler/view mix, register range. This matches `MockHost`'s loop.
2. For each static sampler in order: register range, border colour.
3. The rows that span the whole signature: register overlap, then the D3D12
   total.

VkHost's own rows run after the shared ones and can only add refusals.
Strings marked "mock" are ones `MockHost` already returns. It returns no
other `create_root_signature` row yet, so today it accepts a signature whose
registers overlap. That is a gap against this table, not `MockHost` policy:
the overlap row is shared, and D3D12 refuses the same signatures, so the
runtime's D3D12 root-signature adapter cannot take one for boot.
The `shared_root_signature_refusals` test below closes the gap.
Until it lands, the conformance suite keeps its own signatures overlap-free
([#149](https://github.com/jdominick05/gantry/issues/149)), and
`tests/forwarding_host.rs` checks every signature the portable cases create
against section 3.

`D3d12Host` lives in an external host runtime, so the subset claim is checked
against `MockHost`, which implements exactly the shared rows. A
`shared_root_signature_refusals` test in
`crates/gantry-host-api/tests/mock_host.rs` is to run every shared row
against `MockHost`, asserting the string. VkHost slice 4 (#159) runs every
row against VkHost's field-list function device-free
(`vkhost/tests_roots.rs`), asserting each string and the order; the mock
test needs a `gantry-host-api` change and is still open.

| Where | Case | Error | Host |
|---|---|---|---|
| `create_root_signature` | `Constants` with `dword_count` 0 | `InvalidArgument("root constants size")` (mock) | both |
| | `Table` with no ranges, or a range with count 0 | `InvalidArgument("empty descriptor table")` (mock) | both |
| | `Table` that mixes `Sampler` ranges with view ranges, which D3D12 forbids | `Unsupported("descriptor table mixes samplers and views")` | both |
| | a register range past `u32::MAX` | `InvalidArgument("root register range")` | both |
| | overlapping registers (section 3) | `InvalidArgument("root register overlap")` | both |
| | D3D12 cost above 64 dwords | `Unsupported("root signature exceeds 64 dwords")` | both |
| | a block larger than `maxPushConstantsSize`, including one `Constants` block above the budget | `Unsupported("root signature exceeds push constants")` | VkHost |
| `create_root_signature`, `write_descriptors` | a static or heap sampler with `AddressMode::Border`. A console S# carries its border colour in word 3 (`BORDER_COLOR_TYPE`, RFC 0005 section 4.4), which is how RFC 0005 maps it. `SamplerDesc` has no colour field, so no host can know the colour, and none may invent one. (Stale since #254 and #262 added the three built-in colours; RFC 0012 SX3 (#283) adds the custom float colour through `SamplerBorder::CustomFloat`, refused by `Unsupported("sampler custom border colour")` where `Features::sampler_custom_border_colors` is false and by `Unsupported("custom border colour samplers exhausted")` past `Features::max_custom_border_colors` live samplers; a S# word 3 `BORDER_COLOR_TYPE` 3 stays refused.) | `Unsupported("sampler border colour")` | both |
| | a static sampler, sampler heap or texture view on a device without RFC 0005 section 4.5's five features (`texture::check_features`) | `Unsupported("texture binding features")` | VkHost |
| | no free RFC 0005 slot for a sampler or a texture view | `Unsupported("sampler slots exhausted")` / `("image slots exhausted")` | VkHost |
| | a sampler outside RFC 0005 section 4.4: `max_anisotropy` other than 1, a `compare`, or `MirrorOnce` | `Unsupported("sampler anisotropy")` / `("sampler compare")` / `("sampler mirror once")` | VkHost |
| | a LOD bias past `maxSamplerLodBias`, or a LOD range Vulkan refuses (`min_lod > max_lod`, a NaN) | `Unsupported("sampler lod bias")` / `("sampler lod range")` | VkHost |
| `write_descriptors` | a structured buffer view with `size % stride != 0` or `stride > 0x3FFF` (`#240`); or a typed buffer view violating [RFC 0012](0012-typed-buffer-views-extended-samplers.md) section 8 rows 1–9 (TV3, `#410`, where `Features::typed_buffer_views` is `true` on both hosts; `"typed buffer view"` applies only when the flag is `false`). | `InvalidArgument("structured buffer view size")` / `Unsupported("structured buffer stride")` / RFC 0012 section 8 rows 1–9 | both (`stride` cap `VkHost`) |
| | a buffer view address that is not 4-byte aligned | `InvalidArgument("buffer view alignment")` | VkHost |
| | a buffer view address above 48 bits, or a `size` above `u32::MAX` (the V# field widths) | `Unsupported("buffer address above 48 bits")` / `("buffer view size")` | VkHost |
| | a texture view in a UAV heap: there are no storage images | `Unsupported("storage image descriptor")` | VkHost |
| | a texture view outside RFC 0005 section 6 (format, dimension, mips, layers) | RFC 0005's named refusal (`"texture slot needs a sampled view"`, `"texture slot view"`, `"texture slot format"`) | VkHost |
| | a texture view whose mip is wider or taller than a T#'s 14-bit extent fields hold (16384) | `Unsupported("texture descriptor extent")` | VkHost |
| `set_root_*` | more constants than `max_root_constants_dwords` | `OutOfRange` (mock) | both |
| | wrong parameter kind, too many constants for the parameter, wrong table shape, empty root descriptor, heap not shader visible, unwritten range, unknown parameter | the mock's strings: `"root parameter kind mismatch"`, `"root constants exceed the signature"`, `"descriptor table does not match the signature"`, `"empty root descriptor"`, `"descriptor heap is not shader visible"`, `"descriptor range is not written"`, `"root parameter does not exist"` | both |
| | a root binding before any pipeline is bound (for `set_descriptor_table`, after the mock's rows, the heap's included) | `InvalidArgument("root binding without a pipeline")` | VkHost |
| | a root descriptor address that is not 4-byte aligned (RFC 0004 loads are `Aligned 4`) | `InvalidArgument("root descriptor alignment")` | VkHost |
| | a root descriptor address above 48 bits, or a `size` above `u32::MAX` | `Unsupported("buffer address above 48 bits")` / `("root descriptor size")` | VkHost |
| draw, dispatch | a signature with a table that no `set_descriptor_table` wrote since the signature was bound: its field is still zero (#177) | `InvalidArgument("descriptor table is not bound")` | VkHost |
| pipeline creation | `ShaderCode::Dxil` | `Unsupported("dxil shader on VkHost")` | VkHost |
| | words that are not one whole SPIR-V 1.0-1.6 module | `InvalidArgument("malformed spir-v")` | VkHost |
| | no entry point with the stage's execution model and the requested name | `InvalidArgument("shader entry point")` | VkHost |
| | push-block members that differ from the field list | `InvalidArgument("shader root fields do not match the root signature")` | VkHost |
| | any `DescriptorSet`/`Binding` other than RFC 0005's set 0, bindings 0-1 | `Unsupported("shader declares a descriptor binding")` | VkHost |
| | a module that uses subgroup operations or built-ins: its exact wave width (RFC 0006 section 4.6) cannot be requested through `HostGpu` | `Unsupported("subgroup operations")` | VkHost |
| | set 0 on a device without RFC 0005's five features | `Unsupported("texture binding features")` | VkHost |
| | graphics state the device cannot take | `Unsupported("render target count")` / `("render target format")` / `("render target blend")` / `("sample count")` / `("independent blend", also for targets that differ only in their colour write mask, #331)` / `("depth format")` / `("wireframe fill")` / `("depth clamp")` / `("vertex element limits")`; two attributes at one location `InvalidArgument("duplicate vertex location")` | VkHost |
| | a stencil state (`DepthState::stencil`, #344) on a pipeline whose `depth_format` is absent or has no stencil plane, on a graphics pipeline (in `MockHost`'s order after the depth-format row) or on a mesh pipeline | `InvalidArgument("stencil state without a stencil format")` | `MockHost` (graphics) and `VkHost` (graphics and mesh); a mesh pipeline on `MockHost` answers `Unsupported("mesh shaders")` |
| `set_stencil_reference` | a list that is not recording; a list that is not a graphics list (#344) | `InvalidArgument("command list is not recording")` / `("command list kind does not allow this")` | VkHost; `MockHost` answers `Unsupported("stencil reference")` |
| | a depth bounds test (`DepthState::depth_bounds_test`, #360) on a pipeline whose `depth_format` is absent, on a graphics pipeline (in `MockHost`'s order after the stencil row) or on a mesh pipeline | `InvalidArgument("depth bounds without a depth format")` | `MockHost` (graphics) and `VkHost` (graphics and mesh); a mesh pipeline on `MockHost` answers `Unsupported("mesh shaders")` |
| | graphics state the device cannot take, the bounds and conservative rows (#360) | `Unsupported("depth bounds")` (no core `depthBounds` feature) / `Unsupported("conservative rasterization")` (no `VK_EXT_conservative_rasterization`, or point/line topologies without `conservativePointAndLineRasterization`) / `Unsupported("conservative rasterization mode")` (any mode but off and overestimate) | VkHost; `MockHost` refuses a conservative pipeline with `Unsupported("conservative rasterization")` |
| `set_depth_bounds` | a list that is not recording; a list that is not a graphics list; a range outside `[0, 1]` or inverted (#360) | `InvalidArgument("command list is not recording")` / `("command list kind does not allow this")` / `("depth bounds range")` | VkHost where the device has `depthBounds`; `MockHost` and a device without the feature answer `Unsupported("depth bounds")` |
| translation (`ShaderError::Unsupported`) | a user-data read outside the map, or one that does not fit its field | `"root field"` | emitter |
| | a root-descriptor access with no bounds check | `"root descriptor access"` | emitter |
| | a table pointer used other than as a load base | `"table pointer"` | emitter |
| | a static-sampler operand whose register is not in `static_samplers` | `"static sampler register"` | emitter |
| | a literal S# not named as a static sampler | `"literal sampler descriptor"` | emitter |

> [!NOTE]
> The table above records the initial V5 (#159) refusal boundary. Later slices lifted several `VkHost` rows while keeping the rest:
> - **Samplers:** `BorderColor` (`AddressMode::Border`), `compare`, and `max_anisotropy > 1` (within `maxSamplerAnisotropy`) are now supported (`"sampler anisotropy"` now refuses only `0` or over-limit values); `AddressMode::MirrorOnce` is supported on a device with `samplerMirrorClampToEdge` (`Features::sampler_mirror_once`, #274), and `"sampler mirror once"` now refuses only on a device without it; `"sampler lod bias"` and `"sampler lod range"` remain refused. (RFC 0012 SX1, #281) A static or heap sampler may be a `SamplerDescEx` with separate min/mag filters; the shared rows are `InvalidArgument("sampler reduction with compare")` and `InvalidArgument("sampler border colour")`, run before the `VkHost` rows `Unsupported("sampler reduction")` and `Unsupported("sampler custom border colour")` (a reduction is refused only where `Features::sampler_reduction` is false, SX2 #282; a custom colour only where `Features::sampler_custom_border_colors` is false, SX3 #283), and a host without `Features::extended_samplers` answers `Unsupported("extended samplers")` to `create_root_signature_ex` and to `Descriptor::SamplerEx`.
> - **Descriptors & textures:** `#210`/`#216` added `Descriptor::StorageTexture` and binding 2 (`"shader declares a descriptor binding"` allows set 0 bindings `0..=2`); `#240` added structured `BufferView`s (`stride: 1..=0x3FFF`, `size % stride == 0`; `"structured buffer stride"` refuses `> 0x3FFF`, while `"typed buffer view"` remains refused); `#254`/`#262` added `1D`/`1DArray`/`2DArray`/`3D`/`Cube`/`CubeArray` views, multi-mip sampled views, depth-only `D32Float`/`D16Unorm` views, and `R32Uint` storage views.
> - **Subgroups (`#238`):** `VkHost` checks and enables subgroup operations and optional `subgroup_size` when supported by the device, refusing only missing subgroup features/widths (`"subgroup operations"` / `"subgroup size"`).

The mock returns `"root constants size"` today for a block above its limit
too. Under this RFC that case is a total-budget refusal, and the mock is to
be updated to match. Until it is, VkHost keeps the mock's
`InvalidArgument("root constants size")` for one `Constants` block above 64
dwords, so the two hosts refuse it in one category; a block of up to 64 that
does not fit the push constants is VkHost's `"root signature exceeds push
constants"`.

### 7.4 Boundary shapes for the slice's tests

- `[Constants { 32 }, Cbv x 17]` costs 32 + 34 = 66 D3D12 dwords. Both hosts
  refuse it with `"root signature exceeds 64 dwords"`.
- A `Table` with 16 SRV ranges and no static samplers is exactly 32 dwords,
  so it fits a 128-byte device. Adding one static sampler adds the 2-dword
  S# table address, making 34, and VkHost refuses it with `"root signature
  exceeds push constants"`. The D3D12 cost stays 1.
- `[Constants { 40 }]` on a 128-byte device passes the D3D12 check (40) but
  not the block check (40 > 32). VkHost refuses it with the same `"root
  signature exceeds push constants"`.

## 8. Proof for the VkHost slice

- **Device-free unit tests** for the field-list function: the section 2.2
  worked example's offsets, member types and padding; V# fields at multiples
  of 4; both budgets at the limit and one past it; and every
  `create_root_signature` row in section 7.3, asserted by its string.
- **`shared_root_signature_refusals`** on `MockHost` and VkHost (section
  7.3).
- **Emitter tests**: the push-block members a module declares for the worked
  example, and each section 7.3 emitter refusal, asserted by its string.
- **A demo** that creates `[Constants { 2 }, Uav]` through `HostGpu`. That
  is constants at dwords 0-1, padding at 2-3 and the root UAV's V# at 4-7.
  The demo dispatches a translated module that stores a constant through the
  V# and drops a store past `size`, then reads both back with
  `--validation`. Add it to `scripts/linux-validation.sh`, as CONTRIBUTING.md
  requires for a new headless demo.

RFC 0004's `address` demo proves the push-constant address path this RFC
builds on. It does not exercise any of this RFC's layout.

## 9. Risks

- **The user-data map is outside this repository**, like `Io`. A wrong map
  is a wrong translation. The `"root field"` refusal catches a map only when
  its shape mismatches a field.
- **Graphics stages share one block.** On the console the vertex and pixel
  stages have separate user-data SGPRs. The map is per module, so each stage
  can map its own SGPRs onto the shared fields. A pair that needs fields the
  signature does not have is a signature problem, not a reason for a
  descriptor binding.
- **The 48-bit V# base.** A device address above 48 bits cannot be written
  into a V#. Such a buffer view or root descriptor is refused, never masked.
