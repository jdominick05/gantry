# RFC 0017 - Lowering the ray node-test instructions

Status: proposed. Lands with issue #339 as a design record only: no code, no
test, no demo and no `Features` field changes in this change. Each slice in
section 11 is a separate issue that opens after this RFC merges, and the
slices that emit arithmetic (BV2 and BV3) open only after owner decision OD-1
(section 13) names the authority for the node layout. (#457 adds an explicit
opt-in pre-traversal `BvhMode::StubMiss` via `EmitOptions` and
`emit_*_with_options` in `emit_stage/bvh.rs`, exercised by `texload --bvh-stub`,
while leaving default `BvhMode::Refuse` and BV0–BV4 untouched.)

GFX10.3 (RDNA2) has hardware for ray tracing, and the way AMD exposes it is
unusual: there is no traversal unit. Traversal is an ordinary loop in the
shader, and the hardware is two vector-memory instructions,
`image_bvh_intersect_ray` and `image_bvh64_intersect_ray`, each of which
fetches **one** BVH node from memory and tests the ray against it. `gfx10-spv`
decodes both (`gfx10/opcodes.rs` 0x0e6 and 0x0e7, the address counts of 11, 8,
12 and 9 dwords in `gfx10/fields.rs`) and refuses both by name at emission
([RFC 0016](0016-gfx10-reference-interpreter.md) section 15 lists ray tracing
as deferred). A program of this class builds its own BVH with compute programs
and walks it itself, calling the node test once per node. Such a program is an
ordinary compute program whose only unusual instruction is a memory read with
a small amount of arithmetic after it, and it can be translated to plain
SPIR-V arithmetic that runs on any Vulkan 1.3 device, with no ray-tracing
extension, no acceleration-structure build and no change to `HostGpu`.

This RFC settles:

- **What the instruction reads and writes**, from AMD's public guide: the four
  address forms, the T# fields, the two result forms, and the encoding
  restrictions the translator must enforce.
- **What the public guide does not say.** It documents the operands and the
  descriptor and says nothing about the bytes of a BVH node, the encoding of a
  node pointer, the value that marks a missed child, the sort's tie rule, the
  rounding of the box test, or the triangle algorithm. Section 3.1 lists them
  and section 13 registers each as an ambiguity with a named handling. This is
  the section a reviewer should read first.
- **The lowering**: one out-of-line SPIR-V helper per module, reading the node
  through the T# base on the translator's existing guarded device-address
  path, per lane, with no wave semantics.
- **The proof**: hand-built BVHs in memory with answers fixed by a model that
  the RFC states, interpreter unit tests, and a device demo that reads the
  results back exactly on `--device <N> --validation`; and what "exact" means
  while no hardware oracle exists.
- **The slice plan** under the production-line budget, and the later,
  separate native ray-query RFC this one deliberately does not write.

The decisions, in one place:

| # | Decision | Section |
|---:|---|---|
| D1 | The lowering is software: both opcodes become integer and `f32` arithmetic on node bytes read from memory. It needs no ray-tracing extension, so it runs wherever the module's other requirements are met (Vulkan 1.3 and the `PhysicalStorageBuffer64` path every global access already uses). | 6 |
| D2 | A native `VK_KHR_ray_query` mapping is out of scope. A program that traverses its own BVH has no acceleration-structure build to intercept; the Vulkan structure is opaque; and a traversal loop would have to be recognised and its nodes rebuilt as geometry. That is a separate RFC, and section 12 names its open problems. | 12 |
| D3 | Only what the public guide states is normative. Every behaviour it does not state is either a **model** choice, written here, labelled `model` and never claimed as hardware behaviour, or a **refusal** by name. The vocabulary is `Guide`, `Inferred`, `Model` and `Silent` (section 2). | 2, 13 |
| D4 | The node layout, the pointer encoding and the other silent facts are collected in one table, `BvhSpec` (section 5.1), whose cells are empty until an authority fills them. BV1 (which translates nothing) does not need a filled cell; BV2 and BV3 do. Which source may fill a cell is an owner decision (OD-1). No cell is filled from memory, from a third-party driver tree or from any title's data. | 5.1, 13 |
| D5 | The instruction restrictions of section 8.2.10 are refused at translation time by name: `dmask` other than `0xf`, `d16`, `r128` clear, `unorm` clear, `dim` other than 0, `tfe` and `lwe`. A T# loaded under a narrowed EXEC with lane-varying words is refused, as for `image_load`. | 4.2, 6.8 |
| D6 | One lowering for all four forms. `image_bvh64_intersect_ray` and the A16 forms differ only in how the operands are read (section 4.1); the node test is one helper over a 64-bit pointer, a ray and a descriptor. An A16 direction widens exactly from f16 to f32 before the test; whether the hardware tests in f16 is open question Q-8. | 4.1, 6.2 |
| D7 | No float operation of the node test ever sees, or produces, a NaN, an infinity or a zero whose sign matters. Vulkan lets a module that does not declare `SignedZeroInfNanPreserve` assume, for every float operation including `OpFAdd`, `OpFSub` and `OpFMul`, that its operands and its result are not NaN or infinity and that the sign of a zero is insignificant, and `NoContraction` does not lift that. So each add, subtract and multiply of the model is a **checked primitive** (section 5.6): the special operand classes and the ranges in which the result could overflow or underflow are decided by integer operations on the bit patterns, the result words of those cases are integer constants, and the float operation itself runs, on operands the integer rule has already made safe, only where its exact result is a finite normal number (or, for an add, a finite value whose zero or denormal result is mapped to `+0` by its bits). The float operations are `OpFAdd`, `OpFSub`, `OpFMul` decorated `NoContraction`. The result is then reproducible bit for bit by a Rust model with no float-control mode declared, and the lowering needs no device property beyond Vulkan 1.3. | 5.6, 6.5 |
| D8 | Memory is read only, per lane, through a guarded `PhysicalStorageBuffer64` load at `base + node offset`, guarded by the T# `Size` field. A pointer past `Size` takes no access and writes the model's invalid result (OD-3). A lane outside EXEC reads nothing and keeps its destination. | 6.4 |
| D9 | Wave semantics: none. A lane's four results depend on that lane's operands and the bytes it reads, and on nothing from another lane, so the instruction needs neither the wave-state mode of RFC 0006 nor a subgroup size. | 6.3 |
| D10 | The proof is a model written in this RFC (section 5), a Rust implementation of it beside the tests, hand-built BVHs of known answers, and a demo, `texload --bvh`, which reads results back bit for bit. It proves the lowering equals the model. It does not prove the model equals the hardware, and the PR text and the demo's printed line say so until an authority or a hardware oracle exists. | 8 |
| D11 | The slices are BV0 to BV4. BV0 is not code: it is the authority decision and the transcription of the guide's tables. BV1 is the dispatch, the static refusals and the empty `BvhSpec`: it translates nothing. BV2 (the helper, the guard and the box node) and BV3 (the triangle node) each stay under 1,000 production lines. The demo is a flag on an existing binary, so the demo binary list is not expanded. | 11 |

## 1. The problem

### 1.1 What exists

`gfx10::decode` knows both opcodes. The decoder's MIMG arm gives them
`dmask.count_ones()` result dwords (four, when the program is valid), an
address range of `image_addr_dwords` dwords, and a four-dword resource
(`r128`), and `ir.rs`'s register effects read the address range and the
resource and write the four result dwords like any image read, so
`ir::build` accepts a program that contains either opcode. The emitter's
family dispatch (`spirv/emit_stage/mod.rs`) sends a name to `mimg_inst`
(`spirv/emit_stage/image.rs`) only when `parse_mimg` knows it, and `parse_mimg`
returns `None` for these two, so the dispatch's last arm refuses the program
with `ShaderError::Unsupported` whose `what` is the opcode's name. Nothing else in the repository mentions
ray tracing except RFC 0016's deferred list and one line of RFC 0007's
non-goals.

### 1.2 What the instruction is, in one paragraph

The program places a node pointer, a ray (extent, origin, direction and the
reciprocal direction) in consecutive VGPRs, a four-dword descriptor in
consecutive SGPRs, and issues the instruction. The hardware fetches the node
the pointer names from the BVH the descriptor locates, then, if the node is a
box node, tests the ray against four child boxes, sorts the children by
distance and returns their pointers; if it is a triangle node, tests the ray
against one triangle and returns the intersection parameters. Four dwords come
back to four consecutive VGPRs either way. The program, not the hardware,
decides what the pointers mean next: it pushes the returned child pointers on
a stack it keeps in LDS or scratch, pops one, and issues the instruction
again. The whole traversal is shader code, which is why this can be lowered
without a ray-tracing API.

### 1.3 A premise to correct

It is tempting to say that RDNA2's BVH is "a raw, known BVH4 node format", so
reading it is just arithmetic. The first half is true of the hardware. It is
not true of the public documentation: the guide documents the instruction and
its descriptor, and not one byte of a node (section 3.1). That is a
documentation gap, not an engineering one, and it decides the structure of
this RFC. The operand and descriptor handling can be written and tested now.
The arithmetic needs a source for the node layout, and where that source comes
from is a provenance decision that belongs to the owner (OD-1), not something
a design document may settle by recollection.

### 1.4 What this RFC is not

- It is not a native ray-tracing path (D2, section 12).
- It is not a translation of the DXR API. Nothing here changes `HostGpu`,
  `VkHost` or the root-signature model.
- It is not an optimisation. The node test runs on shader ALUs. A traversal
  that calls it per node costs more than a Ray Accelerator would; section 14
  records that the cost is unmeasured and what would measure it.
- It does not set a requirement on any title, and it carries no shader data.
  Suite statements are shape-only, and this RFC makes none beyond the one
  that asks BV0 for a count (section 11).

## 2. Rules

1. **Provenance.** The ISA text is AMD's public documentation, cited by
   section and printed page, paraphrased here, with the few short quotations marked as such. No third-party
   driver, runtime or emulator source is read to fill a gap, and none is
   copied. Where a fact is missing, the RFC says it is missing.
2. **Four strengths of statement.** `Guide`: the public guide says it, and the
   citation follows. `Inferred`: it follows from guide text by a stated step,
   and the step is shown. `Model`: this RFC chooses it so that a lowering and a
   test can agree, and the hardware may differ. `Silent`: the guide does not say
   and the RFC does not choose; the item is refused, or sits in the register
   (section 13) with its handling.
3. **A `Model` is never described as the ISA.** The PR bodies of BV2 and BV3,
   the demo's printed line and the interpreter record all say `model`.
4. **Refusals are by name** and are `ShaderError::Unsupported { what }`
   strings, asserted in tests.
5. **Tests assert values** against a second implementation (the Rust model),
   not opcode sequences, as the project's value-based rule requires. The emitted
   module must pass `spirv-val --target-env vulkan1.3`.
6. **No title data.** Test BVHs are hand-built from coordinates written in the
   test.

## 3. Sources

ISA text is AMD's public *"RDNA 2" Instruction Set Architecture* reference
guide (30 November 2020, 283 pages), the document RFC 0016 cites. "p. N" is
the guide's printed page. Vulkan text is the Vulkan specification, cited by
section name. The RDNA3 guide (February 2023) is the other public document
that carries these opcodes; its text was **not** available while this RFC was
written, so no RDNA3 section number appears here and every statement about
RDNA3 is unverified (Q-13). BV0 reads it.

| Fact | Where |
|---|---|
| The two opcodes are the guide's ray-tracing support: "These instructions receive ray data from the VGPRs and fetch BVH (Bounding Volume Hierarchy) from memory". A box node performs four ray/box tests, "sorts the 4 children based on intersection distance and returns the child pointers and hit status"; a triangle node performs one ray/triangle test and "returns the intersection point and triangle ID" | section 8.2.10 (p. 80) |
| The two opcodes "are identical, except that the '64' version supports a 64-bit address while the normal version supports only a 32bit address"; `A16` shrinks "some (but not all) of the address components to 16 bits": `ray_dir` and `ray_inv_dir` | section 8.2.10 (p. 80) |
| The instruction forms: `vgpr_d[4]`, `vgpr_a[11]`, `sgpr_r[4]`; with `A16=1`, `vgpr_a[8]`; the 64-bit forms `vgpr_a[12]` and, with `A16=1`, `vgpr_a[9]` | section 8.2.10 (p. 80) |
| The VGPR contents of the four forms, Table 48 | section 8.2.10 (pp. 80-81); the same layouts, written as lists, in section 12.16 opcodes 230 and 231 (pp. 222-223) |
| Results: for a box node "the 4 pointers of the children boxes in intersection time sorted order", for a triangle node "the intersection time and triangle ID" | section 8.2.10 (p. 81) and section 12.16, opcode 230 (p. 222) |
| `sgpr_r[4]` is the descriptor; the instruction is encoded with `use_128bit_resource=1` | section 8.2.10 (p. 81) |
| Restrictions: `DMASK` 0xf, `D16` 0, `R128` 1 ("256 bit T#s are not supported"), `UNRM` 1, `DIM` 0 ("BVH textures are 1D"), `LWE` 0, `TFE` 0, `SSAMP` 0 ("just a placeholder, since samplers are not used"); "the return order settings of the BVH ops are ignored instead they use the in-order read return queue" | section 8.2.10 (p. 81) |
| The T# of these opcodes "is different from other image instructions": Table 49, ten fields over 128 bits (section 4.3) | section 8.2.10 (pp. 81-82) |
| Table 50, the triangle return modes | section 8.2.10 (p. 82) |
| The 64-bit opcode "allows support for very large BVHs (larger than 32 GBs)" | section 12.16, opcode 231 (p. 223) |
| EXEC "affects vector-ALU, vector-memory, LDS, GDS, and export instructions"; a memory violation is fatal and not precise | RFC 0016 section 3 (guide sections 3.3 and 3.11) |
| Out-of-range buffer reads return zero (buffers only; the guide gives no such rule for these opcodes) | RFC 0016 section 3 (guide section 8.1.5) |
| `OpFAdd`, `OpFSub` and `OpFMul` are correctly rounded in Vulkan, but only for operands and results the module is allowed to produce: when a module does not declare `SignedZeroInfNanPreserve` for a bit width, the implementation may assume for every float operation of that width, these three included, that its operands and its result are not NaN and not infinity and that the sign of a zero is insignificant (the `NotNaN`, `NotInf` and `NSZ` fast-math flags); denormals may be flushed unless a preserve mode is declared | Vulkan, *Precision and Operation of SPIR-V Instructions*; SPIR-V, *Floating-Point Fast Math Mode*; RFC 0016 section 3; CONTRIBUTING.md "NaN results assume the driver keeps NaNs" |
| `NoContraction` forbids fusing an add and a multiply | SPIR-V specification, decorations |
| `PhysicalStorageBuffer64` loads are not bounds checked | Vulkan, *Shader Out-of-Bounds Memory Access*; RFC 0004 |
| Console descriptors are memory and translated shaders receive device addresses | RFC 0004 sections 1 and 3; CONTRIBUTING.md, "The decision that ties the two crates together" |

### 3.1 What the public guide does not say

This is the section a reviewer should read first. For these two opcodes the
RDNA2 guide does **not** say:

1. **The bytes of a node.** There is no table of a box node or a triangle node
   anywhere in the guide: not the size, not the child pointers' position, not
   the form of a child's bounds (full precision or reduced), not a triangle's
   vertex order or id field. The guide
   speaks only of "box nodes" and "triangle nodes", and says a box node is
   tested against "4 children" without saying how they are stored.
2. **The node pointer.** It is a `u32` (or a `u64` in the 64-bit form). The
   guide does not say how it names a node type, whether it is a byte address,
   an index or a multiple of a granule, whether it is relative to the T# base,
   or what its low bits mean. The only constraints in the text are that the T#
   `Size` field counts nodes ("Number of nodes minus 1 in the BVH texture used
   to enforce bounds checking") and the 64-bit form exists for BVHs "larger
   than 32 GBs" (section 5.2 derives what that implies).
3. **The marker of a missed child.** A box result is "child pointers and hit
   status", in four dwords. How a miss is encoded inside the four dwords is not
   stated.
4. **The sort order's tie rule, and what sorting disabled returns.** "Intersection
   time sorted order" is all the guide says. T# bit 63 says whether the result
   "need[s] to be sorted"; the order when it is not is unstated.
5. **The box arithmetic.** The guide does not give the test, the rounding of
   its operations, whether the interval is clipped to `[0, ray_extent]`, nor
   what "Number of ULPs to be added during ray-box test" is added to (a bound, a
   distance, the interval).
6. **The triangle algorithm and the meaning of its outputs.** It names
   `t_num`, `t_denom`, `I_num`, `J_num`, `triangle_id` and `hit_status`, and
   gives no formula, no sign convention, no culling rule, no handling of a
   back face, an edge or a degenerate triangle, and no value for the dwords
   of a miss.
7. **NaN, infinity and degenerate-ray behaviour**, in either test, and the
   effect of the `MODE` register's denormal and rounding fields on them.
8. **What an out-of-range pointer, a pointer to unmapped memory or a node
   of another type returns.** The guide says `Size` is "used to enforce bounds
   checking" and not what is enforced.
9. **Whether A16 changes the arithmetic's precision**, or only the register
   encoding of the direction.
10. **Whether the console's part matches the PC part's guide.** RFC 0016's
    ambiguity A-2 is the precedent: the guide is for the PC architecture, and
    the console is GFX10.3-class.
11. **What the 64-bit opcode returns for a box node.** Its node pointer is 64
    bits wide and its result is the same four dwords. Four 64-bit child
    pointers do not fit, so a child pointer is not a full pointer, or is
    relative to something, or the form returns less than it takes; the guide
    gives only the input side.

A note on the extract. The text extract of Table 49 interleaves its columns:
field names, bit ranges, sizes and descriptions are printed in an order that
does not line up row by row. Section 4.3's table was rebuilt by pairing the
ten names, the ten bit ranges and the ten descriptions in order, and the
pairing is checked by the widths (40, 15, 8, 1, 42, 14, 1, 2, 1, 4) summing
to 128 and by each description matching its field's meaning. BV0 re-checks the
pairing against the printed table, because a wrong pairing here would be a
shared mistake no differential could catch (RFC 0016 section 7.6).

## 4. The instruction

### 4.1 The four forms

The address operand is a range of VGPRs. The two opcodes, with and without
`A16`, give four layouts. Slot numbers are positions in the range. `f32`
unless stated.

| Slot | `bvh`, A16 = 0 (11 dwords) | `bvh`, A16 = 1 (8) | `bvh64`, A16 = 0 (12) | `bvh64`, A16 = 1 (9) |
|---:|---|---|---|---|
| 0 | node pointer (u32) | node pointer (u32) | node pointer [31:0] | node pointer [31:0] |
| 1 | ray extent | ray extent | node pointer [63:32] | node pointer [63:32] |
| 2 | origin x | origin x | ray extent | ray extent |
| 3 | origin y | origin y | origin x | origin x |
| 4 | origin z | origin z | origin y | origin y |
| 5 | dir x | dir x [15:0], dir y [31:16] (f16) | origin z | origin z |
| 6 | dir y | dir z [15:0], inv dir x [31:16] (f16) | dir x | dir x [15:0], dir y [31:16] (f16) |
| 7 | dir z | inv dir y [15:0], inv dir z [31:16] (f16) | dir y | dir z [15:0], inv dir x [31:16] (f16) |
| 8 | inv dir x | | dir z | inv dir y [15:0], inv dir z [31:16] (f16) |
| 9 | inv dir y | | inv dir x | |
| 10 | inv dir z | | inv dir y | |
| 11 | | | inv dir z | |

The table is section 12.16's list form (opcodes 230 and 231, pp. 222-223),
checked against Table 48 (pp. 80-81) as far as that extract is legible. The
low-half-first order of the packed halves is Table 48's ("[15:0] = ray_dir.x,
[31:16] = ray_dir.y"). The decoder's counts (11, 8, 12, 9) agree.

The destination is four consecutive VGPRs, always four: `dmask` is 0xf by
restriction, and the decoder's result width, `dmask.count_ones()`, is then 4.

**The non-sequential-address form.** The decoder also produces the NSA form
of MIMG (RFC 0005, #236). The guide does not forbid it for these opcodes and
does not mention it (Q-15). The lowering reads each slot through the operand
list, so a program in NSA form needs nothing extra, and it is accepted.

**`ray_inv_dir` is an operand, not computed.** The instruction takes both the
direction and its reciprocal. `Inferred`: the box test uses the reciprocal
(a multiply in place of a divide per slab) and the triangle test uses the
direction. The hardware does not check that they are consistent; the model
does not either (Q-10 covers a zero direction).

### 4.2 The encoding restrictions, and their refusals

Section 8.2.10 (p. 81) restricts the encoding. A translator that ignores a
restriction would silently translate a program the hardware would not have run
as written, so each is checked from the decoded fields and refused by name:

| Field | Required | Refusal (`what`) |
|---|---|---|
| `dmask` | `0xf` | `bvh dmask` |
| `d16` | clear | `bvh d16` |
| `r128` | set | `bvh r128` |
| `unorm` | set | `bvh unorm` |
| `dim` | 0 | `bvh dim` |
| `tfe` or `lwe` | clear | `bvh tfe lwe` |
| the T# is four SGPRs read under a narrowed EXEC with lane-varying words | wave-uniform | `bvh masked descriptor` (the `masked_image_refused` predicate) |
| a T# whose words are all translation-time constants and whose type nibble is not 8 | type 8 | `bvh descriptor type` |

`SSAMP` is a placeholder and is not decoded for a non-sampling opcode. The
guide's "return order settings are ignored" is a statement about the
hardware's queue, not an operand, and needs nothing. Like every load in the
translator, the instruction's `s_waitcnt` is dropped: the result registers are
defined when the instruction issues.

### 4.3 The T#

Table 49 (pp. 81-82), rebuilt as section 3.1 describes. The resource is four
SGPRs, 128 bits.

| Bits | Width | Field | What the guide says |
|---|---:|---|---|
| 39:0 | 40 | base address | "Base address of the BVH texture, 256 byte aligned" |
| 54:40 | 15 | reserved | set to zero |
| 62:55 | 8 | box growing amount | "Number of ULPs to be added during ray-box test, encoded as unsigned integer" |
| 63 | 1 | box sorting enable | "Whether the ray-box test result need to be sorted" |
| 105:64 | 42 | size | "Number of nodes minus 1 in the BVH texture used to enforce bounds checking" |
| 119:106 | 14 | reserved | set to zero |
| 120 | 1 | triangle return mode | 0: `{t_num, t_denom, triangle_id, hit_status}`; 1: `{t_num, t_denom, I_num, J_num}` |
| 122:121 | 2 | reserved | set to zero |
| 123 | 1 | big page | resource page usage; 0 no override, 1 "a whole resource is only using pages that are >= 64KB in size" |
| 127:124 | 4 | type | set to 0x8 |

What the lowering reads: the base, the growing amount, the sort flag, the size
and the return mode. `big_page` is a memory-system hint with no arithmetic
effect (`Inferred`) and is ignored. The 40-bit base holds the address shifted
right by eight, since the guide calls the base 256-byte aligned and a 48-bit
address needs 40 bits at that granularity (`Inferred`; Q-3). The base is an
address in the space the program's other addresses use, so the translated
shader dereferences it as it dereferences a V# base or a `global_*` address
(RFC 0004), and mapping it to a device address is the caller's job as for
every descriptor.

### 4.4 The two result forms

Table 50 (p. 82). Dwords are `u32` or `f32` as shown.

| Dword | Return mode 0 | Return mode 1 |
|---:|---|---|
| 0 | `t_num` (f32) | `t_num` (f32) |
| 1 | `t_denom` (f32) | `t_denom` (f32) |
| 2 | `triangle_id` (u32) | `I_num` (f32) |
| 3 | `hit_status` (u32, "boolean value") | `J_num` (f32) |

For a box node the four dwords are the four child pointers, in sorted order
(section 5.3); for the 64-bit opcode what a 32-bit dword can hold of a 64-bit
pointer is open (section 3.1 item 11, Q-20). Which form the four dwords have is the node's type, not an
operand, so the same instruction yields either. How a pointer encodes its node's
type is `Silent` (section 3.1 item 2): a program knows which form to expect from
how it built the node, and the lowering learns the type from the `type_of` cell
of section 5.1, not from anything the guide says.

## 5. The model

This section defines what the lowering computes. Every item is labelled by
section 2's four strengths. Nothing here is a claim about silicon beyond a
`Guide` line.

### 5.1 `BvhSpec`: the cells that are empty

The lowering and the model take one record of the facts the guide does not
state. Each cell names its authority status. A cell with no authority is
**empty**, and an emitting slice needs its cells filled.

| Cell | Meaning | Status | Needed by |
|---|---|---|---|
| `granule` | bytes per pointer unit, and whether the pointer is relative to the T# base | `Silent`; constraint in 5.2 | BV2 |
| `type_of(ptr)` | the node type a pointer encodes (box, triangle, others) and how | `Silent` | BV2 |
| `addr_of(ptr)` | the pointer's address part | `Silent` | BV2 |
| `index_of(ptr)` | the node number that the T# `Size` bound (nodes minus 1) is compared with; it may differ from `addr_of(ptr)` divided by a node size, since nodes of different types may have different sizes | `Silent`; Q-21 | BV2 |
| `empty_child(i)` | how a box node stores a child slot that has no child (a node with fewer than four children), and whether the test, the sort and the result treat it as a miss | `Silent`; Q-21; model default in 5.3 | BV2 |
| `box_size`, `box_child(i)`, `box_bounds(i)` | the size of a box node, where child `i`'s pointer and bounds sit, the bounds' number format | `Silent` | BV2 |
| `tri_size`, `tri_vertex(k)`, `tri_id` | the size of a triangle node, vertex positions, the id field | `Silent` | BV3 |
| `miss_pointer` | what a child that is not hit is returned as | `Silent` | BV2 |
| `tie_rule` | the order of two children at equal distance | `Silent`; model default in 5.3 | BV2 |
| `unsorted_order` | the order when sorting is off | `Silent`; model default in 5.3 | BV2 |
| `grow_rule` | what the growing amount is added to, and whether an allowance beyond it is added (the model's `A`, section 5.3) | `Silent`; model default in 5.3 | BV2 |
| `tri_formula` | the triangle test and the meaning of `t_num`, `t_denom`, `I_num`, `J_num`, `hit_status` | `Silent`; model default in 5.4 | BV3 |
| `invalid` | the four dwords returned for a pointer past `Size`, a pointer of an unknown type, or a descriptor of a wrong type | `Silent`; OD-3 | BV2 |

The record is a `const` table in `gfx10-spv` (BV1 adds the type with every cell empty; the
values come with the authority). A second `BvhSpec` can exist for a different
authority reading, and the interpreter record (section 7) selects one by a
`variant` exactly as RFC 0016 selects among contested slots. The point of the
table is that a wrong cell is a one-line, reviewable change in one place.

### 5.2 The pointer, and the one constraint the guide gives

`Silent` in full. Two statements in the guide constrain any authority:

1. The T# size counts nodes, so a pointer names a node by an index in units
   the hardware can bound against `Size` (`Inferred` from "Number of nodes
   minus 1 ... bounds checking").
2. The 64-bit opcode exists for BVHs "larger than 32 GBs" (p. 223), and the
   32-bit opcode reaches a smaller range. `Inferred`: a 32-bit pointer reaches
   at most 32 GiB, which is 2^35 bytes. A pointer that is a plain unit index
   over 2^32 units would make the unit 8 bytes. A pointer that spends its low
   bits on a type tag and indexes the rest would make the unit larger by the
   tag's range. Both readings are consistent with the text and neither follows.

Any source offered under OD-1 must satisfy both, and a lowering that computes
`base + addr_of(ptr)` with a unit that does not reach 32 GiB from a 32-bit
pointer is, by the `Inferred` step above, inconsistent with the guide, and a reviewer should ask the source to explain it. The 64-bit opcode's
pointer is `u64` in two VGPRs and uses the same fields (`Inferred` from "This
instruction allows support for very large BVHs ... See IMAGE_BVH_INTERSECT_RAY
for basic information"); whether its high half is relative to the same base is
Q-3.

### 5.3 The box node

`Guide`: four children are tested, the children are returned as pointers in
"intersection time sorted order", and the T# bit 63 says whether the result is
sorted. Everything below is `Model` unless marked, and every `Model` line is a
cell of `BvhSpec` that an authority may overwrite. Every add, subtract and
multiply below is a **checked primitive** (`add`, `sub`, `mul`) and every
compare, minimum and maximum is on a **key**; both are defined in section 5.6,
which also holds the ordered rules for NaN, infinity and zero. A float
operation never sees a special value (D7).

**Test (Model).** For each child with bounds `[lo, hi]` per axis, and the ray
`(o, inv, extent)`, after the input rules R1 and R2 of section 5.6 have not
decided a miss:

```
for each axis a:  t0 = mul(sub(lo[a], o[a]), inv[a]);  t1 = mul(sub(hi[a], o[a]), inv[a])
                  if t0 or t1 is NAN: the axis is skipped (R3)
                  else near[a] = min(t0, t1);  far[a] = max(t0, t1)       (on keys)
tnear = max(+0, near[a] over the axes not skipped)
tfar  = min(far[a] over the axes not skipped)       (+inf when every axis is skipped)
tnear_g = key(tnear) lowered by g + A steps, not below key(+0)
tfar_g  = key(tfar)  raised  by g + A steps, not above key(+inf)
hit   = tnear_g <= min(tfar_g, key(extent))          (on keys)
```

This is the slab method, the one a pair of operands "origin" and "reciprocal
direction" are the inputs of (`Inferred` that the operands are used this way;
the clipping to `[0, extent]` is `Model`: the guide gives `ray_extent` and does
not say the box test uses it, Q-6). `min` and `max` are integer operations on
keys, not `OpFMin`/`OpFMax`, so no NaN reaches them.

**Growing (Model).** The 8-bit amount `g` is added to the interval as `g`
steps of the key of section 5.6, **plus a fixed allowance `A` of 4 steps that
is always applied, also when `g` is 0**. `tfar` moves up by `g + A` and
saturates at `+inf`; `tnear` moves down by `g + A` but never below the key of
`+0`, because `tnear` is already clipped at the ray's origin and growing a box
must not start its interval before the ray does. The steps happen in key
space, so a step that passes through the denormal keys and through zero needs
no float conversion and no flush rule. `extent` clips the grown `tfar`, so
growth never reaches past `extent`.

Why an allowance. The slab products are rounded independently: the
subtraction, the multiplication and the program's own reciprocal each carry
up to half a unit of error, so for the same ray an enclosed triangle's entry
and exit distances can come out reversed by a step. With `A = 0` a box that
tightly encloses a triangle can be rejected while the triangle test, which is
a different computation, accepts it, and a traversal then drops a hit. Three
roundings are at most three steps of relative error, so `A = 4` makes the box
test conservative over ordinary finite inputs. This is `Model`: it is this
RFC's choice, tested by the regression pair of section 8.2 and the traversal
stage of section 8.4, and it is not claimed to bound the error for every
input (operands near the range classes of section 5.6, and a triangle test
that accepts a ray a few steps outside the true triangle, are outside it).
`Silent`: whether the hardware widens the bounds, the distances or the
interval, and by how much (`grow_rule`, Q-6). A `g` of 0 is the plain test
plus `A`, and it is the only value the demo's first sweep uses. The "ULP" here
is the key step, this RFC's own choice for the model. It is not RFC 0016's
A-7, which adopts Vulkan's definition, the distance between the floats that
bracket `x`: the two differ at powers of two, where the spacing changes.

**Order (Model).** Hits sort ascending by `tnear` (the key before growth,
`max(+0, near)`), ties broken by child index ascending (a stable sort). The
sort is a four-element network of compare-exchanges on `(key, index)` pairs, so
equal keys cannot swap. Misses sort after every hit and among themselves in
child index order. With the sort flag clear, the result is the children in index
order, hits and misses in place (`Model`; the guide says only "need to be
sorted"). A slot that holds no child (`empty_child`, section 5.1) is a miss: its
bounds are not read and it takes no part in the test.

**Result (Model).** The four dwords are, in order, the child pointers of the
sorted children, with a missed child replaced by `miss_pointer`. The model's
`miss_pointer` is `0xFFFFFFFF` (OD-3's recommendation, the same value as
`invalid`), and the guide says only that the result carries "child pointers
and hit status".

### 5.4 The triangle node

`Guide`: one ray/triangle test; the result is `{t_num, t_denom, triangle_id,
hit_status}` or `{t_num, t_denom, I_num, J_num}` by T# bit 120. The names
`t_num` and `t_denom` say that `t` is a fraction, and `I_num`, `J_num` that two
barycentric coordinates are numerators over, `Inferred`, the same denominator.

**Test (Model).** The model is a watertight ray/triangle test of the kind
published as "Watertight Ray/Triangle Intersection" (Woop, Benthin and Wald,
2013), which the interface shape suggests: translate the vertices by the
origin, permute the axes so the direction's largest component is the third,
shear to make the ray the +z axis (with shear constants formed by multiplying with the supplied `ray_inv_dir` component of the permuted axis, never by dividing: the model contains no division), form three scaled edge functions, and
return the scaled hit distance over their sum. `t_num` is the scaled distance
`T`, `t_denom` is the sum of the three edge functions `U + V + W`, and
`I_num`, `J_num` are two of the edge functions; the third coordinate is
`t_denom - I_num - J_num`. `hit_status` is 1 when the edge functions do not
disagree in sign, `t_denom` is non-zero and the distance is in `[0, extent]`
(`t_num` and `t_denom` of the same sign and `|t_num| <= extent * |t_denom|`),
else 0, every comparison on keys and the product `extent * |t_denom|` a `mul`.
That product is the distance test's upper bound, and an infinite bound is a
valid value, not an invalid intermediate: an `extent` of `+inf` (an unbounded
ray) or a product that overflows by section 5.6's range class gives the
infinity word, whose key is the highest, so a finite `|t_num|` always passes it.
A back face is a hit with a negative `t_denom` and the numerators
negated; no culling exists in the instruction's operands, so the model culls
nothing (Q-7). The dominant axis is the one whose `|dir|` has the largest key,
the lowest index on a tie.

All of that is `Model`, written from a public algorithm and not from the
hardware: the guide says neither that the hardware is watertight nor that the
numerators are these. It is chosen because it has the one property a
traversal's correctness depends on and a plain Moller-Trumbore test lacks: two
triangles sharing an edge cannot both miss a ray that crosses it (the
watertight property, tested in section 8.2). Every add, subtract and multiply
of the test is a checked primitive of section 5.6, so a NaN, an infinity or an
overflow in the chain is a defined word and never a float result. The
published algorithm's rare double-precision fallback for an edge function that
is exactly zero is **not** modelled (it is an accuracy aid; section 5.6 and
Q-7 carry it). The input rules T1 and T2 of section 5.6 run first.

**Result (Model).** `triangle_id` is the id field of the node (`tri_id`,
Silent). The four result words are `u32` values: the primitives' words, so a
zero is `0x00000000` (never `0x80000000`), a NaN is the one canonical NaN
`0x7FC00000`, an infinity is `0x7F800000` or `0xFF800000`, and every other
word is a finite normal `f32`'s bits. A miss returns the computed words with
`hit_status = 0`, except that a miss decided by T1 or T2 returns `0x00000000`
in the `t_num`, `t_denom`, `I_num` and `J_num` positions; the guide does not
say a miss defines any of them (Q-7).

### 5.5 Rounding and precision

`Guide`: nothing for these opcodes. The guide states per-opcode precision for
VALU float instructions ("0.5ULP", "1ULP"; RFC 0016 section 3) and states
none for the node tests. `Model`: where a primitive executes a float
operation, it is the correctly rounded (nearest even) `OpFAdd`, `OpFSub` or
`OpFMul` that Vulkan guarantees for the operands and results section 5.6
leaves it, each decorated `NoContraction` so a driver cannot fuse a multiply
and an add into one rounding. No division appears: `ray_inv_dir` is an
operand, and the triangle test's shear constants are products with it
(section 5.4). An A16 direction widens exactly (every f16 is an exact f32), so
an A16 program's model result equals the A32 program's for the widened
operands (Q-8).

### 5.6 Checked arithmetic, special values and the order of rules

A traversal loop presents special values routinely: a ray with a zero
direction component has an infinite reciprocal there, and `0 * inf` is NaN. The
guide is silent (section 3.1 item 7), so the model fixes the rules, and they are
`Model`. They are also where a float-control mode would otherwise matter. A
module that declares no `SignedZeroInfNanPreserve` may assume, for every float
operation, that its operands and its result are not NaN or infinity and that
the sign of a zero is insignificant (section 3), and that includes add,
subtract and multiply. Deciding a case by looking at a float result's bits is
therefore not enough: the result of `0 * inf`, and the result of a product
that overflows, are not defined values in such a module. So the cases are
decided **before** the float operation, from the operand bits and exponents,
and their result words are integer constants.

**Classes.** From the bit pattern only: *NaN* (exponent field all ones,
mantissa non-zero), *Inf* (the same with a zero mantissa, either sign), *Zero*
(exponent field zero, either sign, any mantissa: this makes a denormal a zero,
the flush `v_mul_legacy_f32` already applies, and `-0` a zero), and *Fin* (any
other value, with unbiased exponent `e` = exponent field minus 127).

**Canonical words.** Zero is `0x00000000` (`+0`, always), NaN is `0x7FC00000`,
and the infinities are `0x7F800000` and `0xFF800000`. A primitive's special
cases return one of these as an integer constant. No float operation produces
a word that reaches a result or a decision unless the table below marks the
row.

**Keys.** `key(x)` of a canonical word flips all the bits of a negative word and
sets the top bit of a non-negative one, so integer order is float order, with
`-inf` lowest and `+inf` highest. A raw input is passed through `canon` first
(Zero class to `0x00000000`; nothing else changes), so `-0` and `+0` and every
denormal share one key. `min`, `max` and "less than or equal" are `OpUMin`,
`OpUMax` and `OpULessThanEqual` on keys. A NaN has no key; every rule below
removes a NaN before a key is formed.

**The primitives.** First matching row decides. `sub(a, b)` is `add(a, b)` with
the sign bit of `b` flipped by an integer exclusive-or.

| Op | Row | Condition | Result |
|---|---:|---|---|
| `mul(a, b)` | 1 | either is NaN | NaN word |
| | 2 | one is Zero and the other Inf | NaN word |
| | 3 | either is Inf (the other not Zero) | Inf, sign = xor of the signs |
| | 4 | either is Zero | `+0` |
| | 5 | both Fin and `e(a) + e(b) >= 127` | Inf, sign = xor of the signs (overflow class) |
| | 6 | both Fin and `e(a) + e(b) <= -127` | `+0` (underflow class) |
| | 7 | otherwise | `OpFMul`; with `e(a) + e(b)` in `[-126, 126]` the exact product is at least `2^-126` and below the largest finite number, so the result is a finite normal number |
| `add(a, b)` | 1 | either is NaN | NaN word |
| | 2 | both Inf | the same Inf if the signs agree, else the NaN word |
| | 3 | one is Inf | that Inf |
| | 4 | both Zero | `+0` |
| | 5 | one is Zero | the other word, unchanged |
| | 6 | both Fin and either has `e >= 126` | Inf with the sign of the operand of larger `e` (of `a` on a tie) (range class) |
| | 7 | otherwise | `OpFAdd`; the sum is finite (each operand is below 2^126). If its exponent field is zero (an exact cancellation, or a denormal that a device may or may not flush; either way its sign is not trusted) the word is `+0`, else the result's bits |

Rows 5 and 6 of `mul` and row 6 of `add` are range classes of the model: they
include a sliver of products and sums, within one binade of the limits, that
the hardware would still represent. They are fixed by the integer rule so
that no float operation executes near an overflow, and they are cells an
authority may change (Q-9).

**How the float operation stays safe.** The helper's arithmetic is straight-line (section
6.3): it computes the float operation unconditionally and selects the row's
word by integer. The operands of the float operation are themselves selected
by integer: they are the real operands when the row is 7, and `1.0, 1.0` (for a
`mul`) or `+0.0, +0.0` (for an `add`) otherwise. So no `OpFAdd`, `OpFSub` or
`OpFMul` in a module ever has a NaN, an infinity or a pair whose result is not
finite, and no float result's special value or zero sign is ever read. The
interpreter-based test of section 8.2 asserts exactly this on every float
operation it executes.

**Rules of a box child, in order; the first that applies decides.**

| Rule | Condition | Effect |
|---|---|---|
| R1 | a NaN in `extent`, in any origin component, in any `ray_inv_dir` component, or in any of the child's six bounds | the child is a miss; no skip rule applies to a NaN input |
| R2 | an Inf in an origin component | the child is a miss (Q-10; it would make `inf - inf`) |
| R3 | in an axis, `mul` returns the NaN word (this arises only from a Zero times an Inf, since R1 removed NaN inputs and R2 an infinite origin, and `sub` of a bound and a finite origin cannot be NaN) | that axis is skipped: it neither raises `tnear` nor lowers `tfar`. A ray that lies in a slab's plane is not rejected by it, and nothing with a finite bound on another axis is accepted by it |
| R4 | otherwise | the slab interval of section 5.3, clipped at `+0` below and, after growth, at `extent` above; every axis skipped gives `[+0, extent]`, a hit |
| R5 | `hit` is false | the child is a miss |

An `extent` of `+inf` is legal. A denormal or `-0` extent is `+0`, so only a
box that contains the origin is hit. A NaN anywhere makes a miss, never a
hit.

**Rules of a triangle, in order.**

| Rule | Condition | Effect |
|---|---|---|
| T1 | a NaN in `extent`, the origin, the direction, `ray_inv_dir`'s dominant component, or any vertex coordinate | `hit_status = 0` and the four words `0x00000000` |
| T2 | an Inf in the origin, the direction or a vertex coordinate, or a dominant-axis `ray_inv_dir` that is Inf or Zero (a zero or denormal direction) | the same |
| T3 | otherwise | the chain of checked primitives of section 5.4; a NaN word, or an Inf word anywhere but the upper bound of the distance test, at a decision (a sign, a zero test, a comparison) makes `hit_status = 0`; an Inf word as that bound passes a finite `|t_num|`; the result words are the chain's words |

The `ray_inv_dir` components of the two non-dominant axes are not read by the
triangle test, so an axis-parallel ray, whose reciprocals are infinite there,
is an ordinary input to it.

Each rule is a cell a source may overwrite. The model's purpose is that a hit
in the ordinary case is correct and the degenerate cases are defined and
reproducible, not that they match the silicon.

### 5.7 An out-of-range or unrecognised node

`Guide`: `Size` "is used to enforce bounds checking". `Silent`: what is
returned. `Model`: if `index_of(ptr) > Size` (the `index_of` cell of section 5.1), the instruction reads no memory
and writes `invalid`; if the pointer's type is one the table does not define,
it writes `invalid`; so does a descriptor whose type nibble is not 8 (a
runtime check, since the words are values; the static form is section 4.2's
refusal). `invalid` is four dwords of `0xFFFFFFFF` (OD-3, and the section's
trap: in return mode 0, dword 3 is `hit_status`, and an all-ones dword reads
as true; BV2 decides between all-ones and a per-mode value before it ships).

A pointer inside `Size` that names memory the caller never mapped is not
bounds-checked by Vulkan (RFC 0004; Vulkan, *Shader Out-of-Bounds Memory
Access*), and the guide says a memory violation is fatal. The lowering does
not claim to catch it; the guard is the `Size` field only (D8).

## 6. The lowering in `gfx10-spv`

### 6.1 Where it goes

A new file `spirv/emit_stage/bvh.rs` beside `image.rs`. `parse_mimg` gains
`MimgOp::BvhIntersect { wide: bool }` for the two names, and `mimg_inst`
dispatches it. The static refusals of section 4.2 sit at the dispatch, before
any operand is read. The decoder is unchanged (it already gives the operand
ranges, `a16`, `r128` and `unorm`). The compute, vertex, fragment and mesh
stages all accept the instruction: it uses no stage-specific state.

### 6.2 Reading the operands

One routine reads the node pointer (one dword, or two for the wide form and
joined into a `u64`), the extent, three origin components, and the direction
and reciprocal direction, in the order of section 4.1's table. An A16 form
unpacks the three packed dwords: for each half, an exact f16-to-f32 widening
done on the integer bit pattern (the sign, a re-biased exponent and a shifted
mantissa, with the f16 subnormals normalised), the form RFC 0015's
`half_to_f32` already uses, so no `Float16` capability and no
`UnpackHalf2x16` rounding question arises. The descriptor reads four SGPRs
(`read_sgpr_u32`, with `undefined` reported as for image loads).

### 6.3 One helper per module, called per site

A node test is several hundred operations once each checked primitive of section 5.6 is counted. Emitting it at every call site
multiplies the module by the number of call sites in a traversal that unrolls
or inlines. The translator already solves this for the image helpers
(`emit_noncube_sample_helper`, `emit_cube_sample_helper`): an `OpFunction`
emitted once and called with `OpFunctionCall`. The BVH helper takes the
pointer (`u64`), the ray (ten `f32`: the extent, the origin, the direction and the reciprocal direction, three each, or their A16 widening already done), and
the T#'s decoded fields (base `u64`, size, growth, sort flag, return mode),
and returns a `struct` of four `u32`. A module with no BVH site declares no
helper, so every existing module's words are unchanged (asserted by the
existing words-equal tests and by BV1's and BV2's own).

The helper is a pure function of its arguments and of memory: its result does
not depend on EXEC, the subgroup or any other invocation. That is the whole
of D9. The call site applies the EXEC rule, the same as every vector-memory
instruction: a lane outside EXEC does not call it and keeps its four
destination registers (the existing masked-store/destination-merge machinery;
`uses_exec` and `memory_guard_needed` decide as for `image_load`).

### 6.4 Memory

The helper converts `base + addr_of(ptr)` to a pointer with `OpConvertUToPtr`
(`PhysicalStorageBuffer`, as `global_*` does), and loads dwords of the node
with 4-byte alignment, guarded by one branch on the section 5.7 check so that
no load executes for an out-of-range pointer. The guard is a branch around the
access, not a select after it: the access never executes, which is the form
RFC 0004's guarded loads take, because lavapipe faults on the speculative
non-canonical load. That protection is not
reliable on every lavapipe configuration: under reduced CPU capabilities the
JIT can lower the branch to a masked load that still dereferences an
out-of-space address (CONTRIBUTING.md, "Known fidelity gaps"). The guard is therefore
asserted by an emitter test on addresses, and no demo sends such an address to
lavapipe (section 8.2). Node bytes are read as `u32` and bit-cast to `f32` where
the model treats them as floats, which is exact. The loads are plain loads:
the ISA reads through the texture path and a program that traverses a BVH
that the same dispatch is still writing races on hardware as well, so no
extra coherence decoration is added (Q-18).

The address arithmetic is `u64` and uses `OpIAdd` on the pair, no `f32`; a
pointer whose `addr_of` plus `base` wraps the 48-bit space is treated like the
V# wrap RFC 0004 guards (out of range, `invalid`).

### 6.5 Float exactness

The helper's only float operations are the `OpFAdd`, `OpFSub` and `OpFMul`
inside the checked primitives of section 5.6, each with `NoContraction`, and each
fed operands the primitive has selected by integer so that its exact result is a
finite number (D7). Everything else is integer arithmetic on bit patterns: the
classes, the canonical words, the keys, the growth steps, the sort network and
the selection of each row's word. The four result words are built as `u32`
values by integer selects and stored as `u32`; the helper never reads the bits
of a float result for a special value or a zero's sign, because a module that
does not declare `SignedZeroInfNanPreserve` is allowed to make those
unspecified. The words are exact, so the Rust model reproduces them bit for
bit, which is what the tests assert, on a device that follows the specification
and with no float-control mode.

Capabilities: `Int64` and `PhysicalStorageBuffer64` (already declared by
every module with a global access) and nothing else; in particular not
`Float16`, `SignedZeroInfNanPreserve`, `DenormPreserve` or a ray-tracing
capability, and no float-control execution mode. The alternative, declaring
`SignedZeroInfNanPreserve` for 32-bit floats where
`shaderSignedZeroInfNanPreserveFloat32` holds, would let the range classes go
but would make the lowering a device requirement and refuse it elsewhere; it is
recorded in Q-17 and not chosen. The one structural assertion BV2 makes is that
the module declares no float-control mode, because that absence is what the
checked primitives exist to make safe.

### 6.6 The destination

Dwords 0 to 3 of the result go to the four destination VGPRs through the
existing result writer. `s_waitcnt` is ignored. The destination of the opcode
overlapping a source is the program's problem as for any VMEM instruction (a
load's destination may overlap its address; the result lands after the
operands are read, which is how the SSA IR already reads it).

### 6.7 Refusals

| `what` | When |
|---|---|
| `bvh dmask`, `bvh d16`, `bvh r128`, `bvh unorm`, `bvh dim`, `bvh tfe lwe` | section 4.2 |
| `bvh masked descriptor` | the T# is lane-varying under a narrowed EXEC |
| `bvh descriptor type` | constant T# with a type nibble other than 8 |
| `bvh node spec` | the `BvhSpec` has an empty cell the site needs: every site that passes the static checks until BV2, and afterwards a site only for a node type whose cells are still empty (the triangle node until BV3) |
| `raw mask read` | a descriptor or operand SGPR holding a mask (as `image_load`) |

No other form is refused: A16 and the 64-bit pointer are supported from BV2 (the 64-bit opcode's box result is Q-20),
the NSA form is accepted, and the stages are not restricted.

## 7. The interpreter record

[RFC 0016](0016-gfx10-reference-interpreter.md) specifies the reference
interpreter, and its section 15 defers ray tracing. When its memory slice (RI3)
and its image slice (RT1) land, this RFC's instruction becomes one record each
for `image_bvh_intersect_ray` and `image_bvh64_intersect_ray` under RFC 0016's
section 5.2:

| Field | Value |
|---|---|
| name | `image_bvh_intersect_ray`, `image_bvh64_intersect_ray` |
| guide reference | section 8.2.10, Tables 48 to 50 (pp. 80-82); section 12.16, opcodes 230 and 231 (pp. 222-223) |
| authority | `Guide` for the operand layout, the restrictions, the T# fields and the result forms; `GuideSilent` for everything in section 5, each with its `BvhSpec` cell and the decision that filled it |
| variant | the `BvhSpec` the case names |
| memory | a declared read-only region holding the node bytes; the descriptor is four SGPRs the case supplies; an access outside a region is a `Fault`, except `Size` |
| outcome | an out-of-range pointer is the `invalid` result and not a `Fault` |
| strict-mode counter | `VM_CNT` increment, decrement in order (section 8.2.10: "in-order read return queue") |

Until RI3 exists, BV2 and BV3 carry the model as a std-only function in the
`gfx10-spv` test tree (`spirv/tests/bvh.rs`), written from this RFC and not
from the emitter, with the same inputs and outputs the interpreter record will
have. That is the shared-convention risk RFC 0016 names (section 7.6): the
model and the emitter agree because the RFC says so, and they are both wrong if
the RFC is. The risk is real and it is the reason D10 says what the demo does
not prove.

## 8. The tests

### 8.1 The model

`spirv/tests/bvh.rs` holds the model of section 5 as `fn box_test(spec, node,
ray, desc) -> [u32; 4]` and `fn tri_test(...)`, written over the same
checked primitives and keys as the helper (section 5.6, with `f32` used only where a row says `OpFAdd`/`OpFMul`), plus BVH builders that write nodes into a
`Vec<u8>` through the `BvhSpec`'s own accessors. The builders take plain
coordinates and ids. The test interpreter of `spirv/tests/mod.rs` runs
single-invocation modules with physical storage memory, `OpFunctionCall`,
`OpPhi`, `OpSelect`, bitwise, integer and float operations and GLSL `Fma`.
What the helper needs beyond that (BV2 checks it opcode by opcode, for example
`OpUMin`, `OpUMax`, a struct return and `OpConvertUToPtr` of a `u64`) is added
in the slice that needs it, and counted.

### 8.2 The cases

Each case is a hand-built BVH in memory with an answer the model fixes. A
case runs through both the model and the emitted module (on the test
interpreter) and compares four dwords bit for bit. The cases are written in
terms of the model's coordinates, never a title's.

**Box nodes.**

| Case | What it checks |
|---|---|
| one child hit | three children miss, one hits: the hit child's pointer is first, three `miss_pointer`s follow |
| four hits, ordered | four boxes along the ray at distinct distances, children stored out of order: the result is by `tnear` |
| four hits, reversed | the same boxes stored in the reverse order: the result is identical |
| tie | two boxes entered at the same `tnear` (the same face plane), children stored in both orders: the lower child index first, as the model says |
| tie with a miss between | a miss between two tied hits: misses sort last |
| all miss | four `miss_pointer`s |
| ray inside a box | origin inside: `tnear` is 0, hit |
| box behind the origin | `tfar < 0`: miss |
| box beyond `extent` | `tnear > extent`: miss; and `tnear == extent`: hit |
| zero-thickness box | `lo == hi` on one axis, ray crossing it: hit; ray parallel to it and off its plane: miss |
| axis-parallel ray on a slab boundary | direction 0 on an axis, the origin exactly on `lo`: `mul` of a zero and an infinity is the NaN word (row 2), the axis is skipped (R3), the ray hits |
| axis-parallel ray off the slab | direction 0, origin outside `[lo, hi]` on that axis: miss |
| infinite reciprocal | `inv` of `+inf` and `-inf` with an origin inside and outside |
| NaN ray | a NaN in the origin or the extent: every child misses (R1) |
| NaN reciprocal | a NaN in one `ray_inv_dir` component, the others finite and the ray otherwise hitting: every child misses (R1) |
| NaN bound, infinite origin | a NaN in one child's bounds: that child misses and the others are unchanged (R1); an infinite origin component: every child misses (R2) |
| infinite bound | `lo = -inf` or `hi = +inf` on an axis with a finite origin: the box is a half-space on that axis and the result equals the model's |
| range classes | bounds and reciprocals whose exponents sum to 127 and to -127 (rows 5 and 6 of `mul`), and operands of exponent 126 for `sub` (row 6 of `add`): the result is the model's, which is an overflow to Inf, an underflow to zero and a range-class Inf, even where the device could represent the number |
| denormal operands | a denormal origin and a denormal bound: the section 5.6 flush, result equals the model's |
| sort flag clear | the four-hit case with the flag clear: children in index order |
| growing amount | `g` = 0, 1 and 255 on a box the ray misses by exactly `g + A`, `g + A + 1` and `g + A + 2` key steps and by a large margin: a hit exactly when the gap is at most `g + A`; and a ray inside a box with `g` = 255, where `tnear` stays at `+0` and never goes below it |
| a tight box around a triangle | origin `(0, 0, 0)`, direction `(3, 7, 47)` with `ray_inv_dir` the correctly rounded `f32` reciprocals, extent 2, a box with `lo = (3, 7, 47)` and `hi = (4, 8, 47)` (the bounds of the triangle `(3, 7, 47)`, `(4, 7, 47)`, `(3, 8, 47)`): with `A = 0` the slab products give `tnear` one key step above `tfar` and the box is rejected, so the case fails a model with no allowance; with `A = 4` the box is a hit, and it is also a ray of the traversal stage (section 8.4) |
| full-width pointers | the four child pointers are read back unchanged (bit patterns with the high bits set), so a pointer is never altered |

**Triangle nodes.**

| Case | What it checks |
|---|---|
| interior hit | a ray through the centroid: `hit_status` 1, `t_num / t_denom` equals the model distance |
| miss | a ray past an edge: `hit_status` 0 |
| edge hit and shared edge | two triangles sharing an edge, a fan of 4096 rays across it from a grid of origins: for every ray at least one triangle reports a hit (watertight), and the sum of hits equals the model's |
| vertex hit | a ray through a shared vertex of a fan of six: at least one hit |
| back face | the same triangle seen from both sides: `hit_status` 1 both times, `t_denom` of opposite sign (the model culls nothing) |
| ray parallel to the plane | `t_denom` is zero: `hit_status` 0 |
| degenerate triangle | zero area, collinear vertices: `hit_status` 0 |
| behind and beyond | `t < 0` and `t > extent`: `hit_status` 0 |
| return mode 1 | the interior hit, mode 1: `I_num`, `J_num` equal the model's, and `t_denom - I_num - J_num` is the third coordinate |
| NaN ray, infinite vertex | a NaN in the ray or a vertex: `hit_status` 0 and four `0x00000000` words (T1); an infinite vertex or origin: the same (T2); a zero direction: the same |
| infinite extent | a unit ray along +z from `(0.5, 0.5, 0)` with `extent = +inf` against the triangle `(0, 0, 1)`, `(2, 0, 1)`, `(0, 2, 1)`: `hit_status` 1 with finite `t_num`, `t_denom` and edge words, equal to the same ray with a large finite extent; a ray with `extent = +inf` that misses the plane or the triangle still misses |
| zero and NaN words | a ray through an edge so that an edge function cancels exactly: its word is `0x00000000`, never `0x80000000`; a chain whose product overflows: the word is the infinity constant, `hit_status` 0 |

**Plumbing and forms.**

| Case | What it checks |
|---|---|
| A16 equals A32 | for rays whose direction components are exactly f16, the A16 form's result equals the A32 form's, for a box node and a triangle node |
| 64-bit equals 32-bit | a pointer whose high half is 0 gives the 32-bit opcode's result for triangle nodes, and for box nodes under the model's reading that a child pointer is a 32-bit value (Q-20) |
| a pointer past `Size` | `invalid`, and the guard proven by addresses: BV2 adds to the test interpreter a log of every physical load address (an address list, not an opcode sequence), and the case asserts that the log holds nothing outside the BVH's declared region, so an emitter that loads before the guard, or selects after loading, fails. The interpreter returns zero for an unmapped load, so the value alone cannot show it. On a device the case runs a pointer past `Size` whose address stays inside the 48-bit space, with the BVH at the end of its buffer; validation does not see a load through a `PhysicalStorageBuffer64` pointer (section 3), so this half proves only that the demo's results and the `invalid` words are right. The address that leaves the 48-bit space stays in the interpreter test and is never sent to lavapipe: CONTRIBUTING.md documents that lavapipe 25.2.8 under `GALLIUM_OVERRIDE_CPU_CAPS=avx` or `sse2` can fault on such an address even behind a bounds guard, and `mubuf` likewise substitutes an in-space, size-zero descriptor on a `llvmpipe`/`lavapipe` device and prints a line saying so. `texload --bvh` does the same substitution, by device name, and prints it, so the lavapipe CI run stays safe |
| no special float operation | on every case of this section, including the degenerate ones, the test interpreter's float add, subtract and multiply (BV2 adds the check, counted) assert that both operands and the result are finite; this is the property D7 claims and the only check that fails when a rule of section 5.6 lets a special value reach a float operation |
| the unknown-node policy | a pointer whose type the table does not define: `invalid` |
| EXEC | a lane outside EXEC keeps its four destination registers; a lane inside gets its own result; two lanes with different pointers get different results |
| wave width | the same program in wave32 and wave64 gives each lane the same four dwords |
| each refusal | all rows of section 4.2, asserted by name |
| module validity | every accepted module passes `spirv-val --target-env vulkan1.3` (`GANTRY_SPV_DIR`) |
| words unchanged | a module without the opcode has the same words as before the slice |

### 8.3 Interpreter unit tests

When RFC 0016's interpreter exists, the same cases become `case v1` files
under its `cases/` tree, hand-written, with the node bytes in a region and the
descriptor in SGPRs, and a mutation test: an interpreter with the tie rule
inverted, the sort off, or the miss pointer changed must make the matching
case diverge (RFC 0016 D13). Until then the model of section 8.1 is the oracle,
and the interpreter's unit tests are the model's own: the cases above run
against the model with a second, independently written naive form of each
algorithm (a four-way insertion sort in place of the network; the same slab
test with a different loop order) so that an error in the model's structure,
not only the emitter's, shows up.

### 8.4 The device demo

`texload --bvh` (a flag on the existing binary, so the CI demo list changes
by one line in `scripts/linux-validation.sh` only). It assembles, by hand and word for word, a wave32 compute program run as
64 invocations (two waves), each of which loads a ray (from a V# buffer), takes the T# from
four SGPRs that the program loads with `s_load_dwordx4` from a descriptor buffer (as `texload`
already loads its T#), issues `image_bvh_intersect_ray` and stores the four result
dwords to a UAV. The host
builds a BVH of eight box nodes and eight triangle nodes in a buffer that the
T# base points at, with the base 256-byte aligned (the demo asserts it), and a
64-ray set that covers section 8.2's boxes and triangles in order. The readback
is compared bit for bit with the model for all 64 lanes; a second run uses the
A16 form and the 64-bit form on the same rays. It prints one line:

```
device: ... | bvh model=<spec> exact=64/64 a16=64/64 wide=64/64 walk=64/64 model_only=true
```

and exits non-zero on any difference or validation error. `model_only=true` is
the D10 statement in the line itself. Lavapipe runs it from
`scripts/linux-validation.sh`; no feature beyond what `texload` already needs
is required, which is D1's claim made testable. A device without 64-bit
integer support is the same `SKIPPED:` as other demos.

**The traversal stage (BV3, once the triangle node lands).** A second program
of the same shape walks a hand-built two-level BVH: one root box node whose
four children are four box nodes, each of whose four children is a triangle
node (five box nodes and sixteen triangles in one buffer, with one T#). Each of the 64 invocations loads one ray, keeps a per-lane stack of node
pointers in scratch (`scratch_*`, bounded), pops a pointer, issues the
instruction, pushes the returned pointers that are not `miss_pointer` when the
node was a box, records the `triangle_id` of a triangle node whose `hit_status`
is 1, and loops until the stack is empty. The 64 rays are chosen so that some
hit nothing, some hit one triangle, some cross a shared edge, some lie in
a box's slab plane and one is the tight-box pair of section 8.2. The host computes each ray's expected set of hit triangle
ids by running the model's triangle test over all sixteen triangles directly,
with no box test and no stack, and compares it with the set the program
reported, for all 64 lanes. A box test that wrongly rejects a child that
contains a hit triangle, or a stack that drops a child, makes a set differ.
The set comparison checks the model and the emitter over these rays; it does
not prove the box test conservative for every input (section 5.3).
The printed line gains a `walk=64/64` field, which is `0/0` until BV3.

### 8.5 What the tests cannot catch

A model written from this RFC and an emitter written from this RFC agree
because both follow it. They cannot catch a `Model` line that differs from the
silicon: the tie rule, the miss pointer, the growth rule, the triangle's
numerators, the NaN rule, the range classes and the flush. Two checks come
closer to a program's behaviour, and both are about a program, not the
instruction: the traversal stage of section 8.4, which compares what a walk
over the box tests reports with the triangle test run alone, and the
watertight property. They show that, over the rays they use, the model's box test does not reject a
child that holds a triangle the model's triangle test hits, and that its triangle
test leaves no gap on a shared edge; they do not prove either for every input. A model that is wrong but consistent with
itself still passes them, so they test the model's internal agreement and not
the hardware. No Vulkan shader issues this opcode, so a PC device cannot run
it through the host. RFC 0016 section 9 scouts a raw-ISA compute route on an
RDNA2-family integrated part that was not run on a device and says nothing
about these opcodes; whether it could issue them is unknown here and is part of
OD-1(c). Section 13's OD-1 is the way out.

## 9. Interaction with other RFCs

- **RFC 0004 (addressing).** The T# base is a device address; the access is
  the existing guarded `PhysicalStorageBuffer` load. No new addressing rule.
- **RFC 0005, 0013 (descriptors, heaps).** A T# may be four SGPRs from a
  scalar load through a heap root (RFC 0013 G1), so a program that loads its
  BVH descriptor from a heap needs nothing new. A T# the program builds with
  `s_mov` needs nothing new.
- **RFC 0006 (wave state).** Not used (D9). A traversal loop's divergence is
  the program's EXEC handling, which the translator already lowers.
- **RFC 0016 (interpreter).** Section 7. This RFC adds a record, and its
  section 15 item is lifted when BV2 lands.

## 10. Alternatives considered

- **Lower into `OpRayQueryProceedKHR` one instruction at a time.** Rejected
  (D2): the Vulkan structure is opaque and one instruction is one node, not a
  traversal. The mapping would have to recognise the loop around it.
- **Emit the test inline at each site.** Rejected (6.3): module size.
- **Use `OpFMin`/`OpFMax`, float compares and float arithmetic on special
  operands.** Rejected (5.6, 6.5): their NaN, infinity and signed-zero
  behaviour depends on `SignedZeroInfNanPreserve`, which a module that does not
  declare it gives up and a Vulkan 1.3 device may not offer.
- **Declare `SignedZeroInfNanPreserve` and drop the range classes.** Not chosen
  (Q-17): it needs `shaderSignedZeroInfNanPreserveFloat32` on the device, which
  makes the lowering a device requirement, against D1. The integer rules cost
  operations (R2) and no device property. The two can coexist later: a
  declared mode would only let the range classes go.
- **Use `Float16` for the A16 form.** Rejected (6.2): an exact integer widening
  needs no capability and settles the rounding question.
- **Wait for the authority and write nothing.** Rejected in part: BV1 carries the
  static refusals, which the guide does document, and fails safe
  (`bvh node spec`) until BV2.
- **Fill the cells from memory of how drivers lay out nodes.** Rejected
  absolutely (rule 1, D4): a layout recalled from an unnamed source cannot be
  checked, cannot be cited and cannot be distinguished from an invention.

## 11. Slices

Each slice is under 1,000 production lines, where "production" follows
diff-size budgets (`src/` of `gfx10-spv` counts; `tests/`, `spirv/tests/`
and `src/bin/` demo code do not). Sizes are estimates.

| Slice | Content | Size (est.) | Split point |
|---|---|---:|---|
| BV0 | Not code. The owner names the authority for the cells (OD-1) and the `invalid` policy (OD-3). A docs PR transcribes the RDNA2 tables of section 4 against the printed pages, re-checks section 4.3's pairing, reads the RDNA3 guide and records each of Q-1 to Q-21 as `Guide`, `Inferred`, `Model` or still `Silent`, and fills the `BvhSpec` cells that the authority pins. The PR also asks for the shape-only count of programs in the owner's suite that contain either opcode, so BV2 is prioritised against RFC 0013 and RFC 0014's census counts. | 0 | |
| BV1 | `MimgOp::BvhIntersect` in `parse_mimg` and its dispatch arm, the static refusals of section 4.2, the `BvhSpec` type with every cell empty and `bvh node spec` for every site that passes the checks. Tests assert each refusal by name, that an accepted shape is refused as `bvh node spec`, and that modules without the opcode keep their words. No node semantics, no helper. | 150 | |
| BV2 | The first emitting slice; needs OD-1 for the pointer cells and the box cells. The operand reader for all four forms with the exact A16 widening, the T# decode, the per-module helper with the `Size` guard, the EXEC merge and the `invalid` policy (OD-3), the node reader, the four slab tests, growth, the sort network and `miss_pointer`; the model, the builders and the box cases of section 8.2; `texload --bvh`'s box half. | 900 | growth and the unsorted order to BV2b; the A16 form to BV2c |
| BV3 | The triangle node: the watertight model, both return modes, the NaN and degenerate rules; the triangle cases; the demo's triangle half and its traversal stage. Needs OD-1. | 700 | return mode 1 to BV3b |
| BV4 | The device proof and the documents: the demo's final form and its `scripts/linux-validation.sh` entry, `CONTRIBUTING.md`'s demo-table row, the README status row and `docs/architecture.md` row updated from "proposed", RFC 0016 section 15 lifted, `docs/demos.md`. | 250 | |

Order. BV0 first and BV1 in parallel with it (BV1 needs no authority; BV0 does
not need BV1). BV2 needs both. BV3 needs BV2's helper and a filled triangle
cell set, so it follows BV2. Prior to BV1–BV4, #457 lands explicit opt-in
`BvhMode::StubMiss` (`EmitOptions` + `emit_*_with_options` + `emit_stage/bvh.rs`),
enforcing section 4.2 static restrictions and emitting EXEC-masked `[0xFFFF_FFFF; 4]`
(OD-3 miss sentinel) while leaving default `BvhMode::Refuse` and BV0–BV4 untouched;
when BV2–BV4 land later, they plug into `emit_stage/bvh.rs` and `BvhMode` without
altering `BvhMode::Refuse` or `BvhMode::StubMiss`. Each production slice's PR carries a `Demo:` line (`texload --bvh
--device <N> --validation` with the observed line), a `Coverage:` line for the
`gfx10-spv` files it touches, and `Reuses:` and `Removes:`. A slice that adds
helper code states in its PR that the result is `model_only`.

## 12. Later: native ray queries

Not part of this RFC. A separate RFC, written after this one and after a
title-independent decision that hardware ray-tracing speed is worth the
cost, would map a traversal to `VK_KHR_ray_query` over a Vulkan acceleration
structure built with `VK_KHR_acceleration_structure`. Its open problems are
the reason it is not here:

- **The opaque layout.** A Vulkan acceleration structure is built by the
  driver from geometry; its bytes are not the program's nodes, and a program
  that reads or writes its own nodes (it does: it built them) cannot be given
  the driver's.
- **Recognising a traversal.** The program's loop is a stack machine over node
  pointers in LDS or scratch. Mapping it to one `rayQueryProceed` loop needs a
  pattern match on control flow and memory that is fragile in the presence of
  any program variation, with a refusal when it fails.
- **Rebuilding geometry.** A native build needs triangles, instances and
  transforms. The program's nodes hold bounds and triangle vertices in a
  hardware format; the host would read them back (a stall, and a copy per
  frame for a dynamic scene) and rebuild, and any program-visible node
  that is not geometry (a custom leaf) would not survive.
- **Semantics that differ.** The program's own traversal order, its early
  exits and its custom intersection decisions are not those of a ray query.

This RFC's software lowering is the permanent fallback for any device with
no ray-tracing extension, and the reference the native path would be compared
with.

## 13. Ambiguity register and owner decisions

| # | What is open | Where | What this RFC does | What settles it |
|---:|---|---|---|---|
| Q-1 | The node layouts: sizes, child pointer and bound positions, bound format, vertex layout, id field | 3.1(1), 5.1 | empty `BvhSpec` cells; BV2/BV3 blocked | OD-1 |
| Q-2 | The node pointer: type bits, address part, granule, base-relative | 3.1(2), 5.2 | empty cells; the 32 GiB constraint | OD-1 |
| Q-3 | The T# base: that the 40-bit field holds `address >> 8`; whether the 64-bit pointer is base-relative | 4.3, 5.2 | `Inferred`; a cell | OD-1 |
| Q-4 | The missed-child marker and where box "hit status" lives | 5.3 | `Model`: `0xFFFFFFFF` | OD-1, OD-3 |
| Q-5 | The tie rule and the unsorted order | 5.3 | `Model`: stable by index; index order | OD-1 |
| Q-6 | The box test's exact form: clipping to `[0, extent]`, the growth's target and direction, the model's allowance `A`, NaN handling | 5.3, 5.6 | `Model`: slab, 5.3 | OD-1 |
| Q-7 | The triangle formula, the meaning of the numerators, culling, miss values, edge and degenerate handling | 5.4 | `Model`: a watertight test, no culling | OD-1 |
| Q-8 | Whether A16 changes the arithmetic's precision | 5.5 | exact widening; same as A32 | OD-1 |
| Q-9 | The denormal behaviour of the unit and the `MODE` fields' effect; the range at which a product or a sum overflows or underflows | 5.6 | `Model`: a denormal is zero and zero results are `+0`; the range classes of 5.6 | OD-1 |
| Q-10 | A zero direction, a direction inconsistent with its reciprocal, infinite origin | 4.1, 5.6 | `Model`: no consistency check | OD-1 |
| Q-11 | The result of an out-of-range pointer; a pointer into unmapped memory | 5.7 | `invalid`; the `Size` guard only | OD-3 |
| Q-12 | Node types beyond box and triangle | 5.1, 5.7 | `invalid` for any other type | OD-1 |
| Q-13 | What the RDNA3 guide adds or changes, and whether it carries these opcodes at all; the RDNA3 text was unavailable | 3 | unverified; BV0 reads it | BV0 |
| Q-14 | Whether wave64 issue order is observable | 6.3 | none: no cross-lane effect | none known |
| Q-15 | Whether the NSA form is legal for these opcodes | 4.1 | accepted | OD-1 |
| Q-16 | Whether the console part matches the PC guide | 3.1(10) | the guide is read as the console's (RFC 0016 A-2) | an owner-trusted source |
| Q-17 | Whether the lowering needs `SignedZeroInfNanPreserve` (Vulkan lets a module that does not declare it assume no NaN, no infinity and an insignificant zero sign for every float operation, add, subtract and multiply included) | 5.6, 6.5 | no mode is declared and none is needed: each operation is a checked primitive whose special and out-of-range cases are decided on integers and whose float operation sees only safe operands (D7). The alternative, declaring the mode where `shaderSignedZeroInfNanPreserveFloat32` holds, is recorded and not chosen (section 10) | none; revisit if the cost in R2 is too high |
| Q-18 | Visibility of a BVH written earlier in the same dispatch | 6.4 | the same as other loads; a race on hardware too | none |
| Q-19 | The `box growing amount` default a program uses | 5.3 | `g` = 0 in the demo | the program's own descriptor |
| Q-20 | What the 64-bit opcode returns for a box node, whose pointers cannot fit four dwords at 64 bits | 3.1(11), 4.4 | `Model`: 32-bit child pointers | OD-1 |
| Q-21 | The number a pointer is bounded by (`index_of`, against T# `Size`), and how a box node stores a child slot with no child | 5.1, 5.3, 5.7 | `Model`: an empty slot is a miss; `index_of` an empty cell | OD-1 |

Owner decisions.

- **OD-1: the authority for the empty cells.** The cells of section 5.1 need
  a source this repository may rely on. The candidates, none chosen here:
  (a) a later AMD document, for example the RDNA3 guide's text if it carries
  node tables, which BV0 reads first and which would be cited like the RDNA2
  guide; (b) AMD-published open-source ray-tracing runtime code, if the owner
  decides it is a permitted source, in which case the decision should record
  that it is read for facts only, that the node tables are written in this
  RFC in its own words, and that no code is copied (the project's provenance
  rule: design observations go in an RFC as prose); (c) a measurement on hardware, which no
  Vulkan path provides on a PC device and which the owner would have to arrange
  outside the repository; (d) shape-only observations of console programs,
  which can say how a program uses node values (counts of node-type bits, stack
  depths) and cannot say what the instruction does. The RFC recommends (a)
  first and a recorded decision on (b) only if (a) is empty. Third-party
  drivers, emulators and runtime reimplementations are not candidates: their
  sources are not read, per the provenance rules.
- **OD-2: what the claim is.** Whether the lowering ships as
  **model-conformant** (D10: reproducible against this RFC's model, labelled
  `model_only`) or waits until an authority fills the cells so it can claim
  hardware equivalence for the documented ordinary cases. The RFC recommends
  the first, with the label, because a traversal loop's correctness needs the
  ordinary box and triangle cases right and the degenerate ones defined.
- **OD-3: the `invalid` result.** All-ones in every mode, or a per-mode value
  with `hit_status` 0 (section 5.7). The RFC recommends a per-mode value for
  triangle return mode 0's dword 3 only if the node's type can be known before
  the check; since it cannot for a bad pointer, the recommendation is all-ones
  and a documented hazard, to be revisited when OD-1 supplies the box
  marker.
- **OD-4: the demo's home.** `texload --bvh` (recommended, keeping the demo
  binary list compact) or a new binary.
- **OD-5: the census question.** Whether the shape-only count BV0 asks for is
  worth running before BV2 (it orders the work against RFC 0013 and 0014).

## 14. Risks

| # | Risk | Mitigation |
|---:|---|---|
| R1 | The model is wrong and the readback is exact against it. | D10 and `model_only` in every PR and in the demo's line; the cells are one table; OD-1 for the authority. A wrong model produces a wrong picture, which is the only oracle available (8.5). |
| R2 | The emitted module is large and slow: a node test is several hundred operations (each checked primitive of 5.6 is some tens of integer operations) and a traversal makes millions of calls. | One helper per module (6.3); the cost is unmeasured and no speed is claimed. BV4 may print the demo's wall time on `--device <N>` as information, never as a gate. A native path is the later RFC. |
| R3 | A lane-varying T# (a waterfall) is refused, so a program that selects the BVH per lane fails. | `bvh masked descriptor` is by name and the waterfall of RFC 0013 G3 is the precedent for lifting it; the synthetic suite count of section 11 says whether it matters. |
| R4 | A driver treats `NoContraction` or the integer-key compares differently, or uses its `NotInf`/`NotNaN`/`NSZ` latitude. | The compares are integer; the float ops are only `OpFAdd`, `OpFSub` and `OpFMul`, and they never see a special value or an overflowing pair (5.6), so the latitude has nothing to act on; the demo reads back bit for bit on two drivers (AMD RX 7900 XT/XTX (RDNA3) and lavapipe), and the interpreter check of 8.2 asserts the operand property directly. |
| R5 | The decoder's operand counts or field bits are wrong for a form (the same shared-convention risk). | BV0 re-checks them against the printed tables; the guide's A16 forms are the only source for the counts, which RFC 0016's agreement tests (section 4.1 there) will also pin when they exist. |
| R6 | A `PhysicalStorageBuffer` load of a bad pointer faults the device (lavapipe does; a GPU may). | The guard is a branch on `Size` (6.4); a pointer inside `Size` that names unmapped memory is the program's fatal violation on hardware too. |
| R7 | The model's flush and NaN rules differ from the unit's on inputs a real scene produces (a ray along an axis). | Those cases are tested explicitly (8.2) and are the first thing a hardware oracle or authority would check; they are cells. |
| R8 | The RDNA3 guide changes the layout of the instruction for a part the console does not have. | The console is GFX10.3-class; RDNA3 is read for additions only (BV0), and Q-16 stays open. |

## 15. Documents this change updates

Docs only: no `.rs` file changes. The README's RFC range (`0002-0017`) and a
status row for ray node tests; the architecture document's RFC table; one
sentence in RFC 0016's section 15 where ray tracing is listed as deferred,
pointing here. CONTRIBUTING.md is not edited here: its demo table
changes in the slices that make it untrue (BV1 to BV4).
