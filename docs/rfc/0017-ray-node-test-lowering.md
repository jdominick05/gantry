# RFC 0017 - Lowering the ray node-test instructions

Status: implemented (`model_only=true`, BV0–BV4 landed; BV0 owner decisions
OD-1–OD-5 and verified clean-room `PublicSpec` node-layout cells recorded
2026-12-25; BV1–BV3 landed `BvhSpec::rdna2_public_spec()`, software
`box16`/`box32`/triangle lowering, and `texload --bvh` with 2-level walk; BV4
amended D7/D8 with opt-in `BvhAddressMode::GuestVaHook`, opt-in
`BvhFloatMode::NativeFloatPreserve` gated on
`Features::shader_signed_zero_inf_nan_preserve_float32`, `--bvh-bench`
informational GPU timestamp measurement, and Lavapipe CI gating).
Default `BvhMode::Refuse` preserves exact opcode-name refusals for existing
callers; `BvhMode::StubMiss` (`texload --bvh-stub`) and
`BvhMode::Software(BvhSpec)` (`texload --bvh`) remain explicit opt-ins via
`EmitOptions`.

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
| D3 | Only what AMD's public ISA guides state is normative ISA behaviour (`Guide`). Architectural data-layout facts verified from an OD-1-approved MIT-licensed public AMD specification are tagged `PublicSpec`. Every remaining behaviour is either an `Inferred` consequence, a **model** choice written here (`Model`, labelled `model_only` per OD-2 and never claimed as silicon behaviour), or `Silent` / refused by name (section 2). | 2, 13 |
| D4 | The node layout, the pointer encoding and the other facts omitted by the ISA guides are collected in one table, `BvhSpec` (section 5.1). BV0 records OD-1 (2026-12-25) and populates only the cells pinned by a verified, citable public AMD source (`PublicSpec`), satisfying section 5.2's 32 GiB constraint; unpinned cells stay `Model` or `Silent`. No cell is filled from memory, from a third-party driver or emulator tree, from proprietary SDK material or from any title's data. | 5.1, 13 |
| D5 | The instruction restrictions of section 8.2.10 are refused at translation time by name: `dmask` other than `0xf`, `d16`, `r128` clear, `unorm` clear, `dim` other than 0, `tfe` and `lwe`. A T# loaded under a narrowed EXEC with lane-varying words is refused, as for `image_load`. | 4.2, 6.8 |
| D6 | One lowering for all four forms. `image_bvh64_intersect_ray` and the A16 forms differ only in how the operands are read (section 4.1); the node test is one helper over a 64-bit pointer, a ray and a descriptor. An A16 direction widens exactly from f16 to f32 before the test; whether the hardware tests in f16 is open question Q-8. | 4.1, 6.2 |
| D7 | **Default (`BvhFloatMode::CheckedPortable`):** No float operation of the node test ever sees, or produces, a NaN, an infinity or a zero whose sign matters. Vulkan lets a module that does not declare `SignedZeroInfNanPreserve` assume, for every float operation including `OpFAdd`, `OpFSub` and `OpFMul`, that its operands and its result are not NaN or infinity and that the sign of a zero is insignificant, and `NoContraction` does not lift that. So each add, subtract and multiply of the default model is a **checked primitive** (section 5.6) decorated `NoContraction`, reproducible bit for bit by a Rust model with no float-control mode declared and requiring no device property beyond Vulkan 1.3. **BV4 amendment — opt-in `BvhFloatMode::NativeFloatPreserve`:** revisiting Q-17 per R2, callers may opt in when `HostGpu::features().shader_signed_zero_inf_nan_preserve_float32` holds (`VkPhysicalDeviceFloatControlsProperties::shaderSignedZeroInfNanPreserveFloat32`). In that mode the module declares core SPIR-V 1.6 `Capability SignedZeroInfNanPreserve` and `ExecutionMode SignedZeroInfNanPreserve <entry> 32` (zero extra SPIR-V extensions in Vulkan 1.2+/1.3) and emits direct `NoContraction` `OpFAdd`/`OpFSub`/`OpFMul` (dropping section 5.6's checked range classes while keeping all `Size`/EXEC/type guards, R1–R5/T1–T3 rules, `-0`/subnormal key canonicalization, and `box16`/`box32`/triangle layouts intact). | 5.6, 6.5 |
| D8 | **Default (`BvhAddressMode::Direct`):** Memory is read only, per lane, through a guarded `PhysicalStorageBuffer64` load at `base + node offset`, guarded by the T# `Size` field and a 48-bit canonical range check. A pointer past `Size` takes no access and writes the model's invalid result (OD-3). A lane outside EXEC reads nothing and keeps its destination. **BV4 amendment — opt-in `BvhAddressMode::GuestVaHook`:** when a shader chases dynamic 2-level child BLAS pointers stored in GPU memory that host-side static T#-base rebasing cannot express, callers may opt in to emit one `DontInline` `OpFunction` named `"gantry_bvh_translate_va"` (via `OpName`) with exact signature `(guest_va: u64, byte_len: u32) -> u64`. The default clean-room body returns `guest_va` when non-zero and `[guest_va, guest_va + byte_len]` stays within 48-bit canonical range, or `0` on out-of-range/overflow; a downstream runtime or SPIR-V pass replaces only this single function's body to perform per-ray guest-VA to host-BDA lookup. The T# `Size` and 48-bit canonical checks run **before** calling `gantry_bvh_translate_va(node_byte_addr, node_byte_size)`, and a `0` return value branches to `invalid` (`[0xFFFF_FFFF; 4]`) with **zero physical loads**. | 6.4 |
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
   section and printed page, paraphrased here, with the few short quotations
   marked as such. Under owner decision OD-1 (2026-12-25), where AMD's public
   RDNA2 and RDNA3 ISA guides are silent on BVH node byte layouts and pointer
   encodings, architectural data-layout facts may be verified from AMD's
   MIT-licensed public GPUOpen Ray Tracing Library (`GPUOpen-Drivers/gpurt`,
   pinned commit and files cited in section 3 and `THIRD_PARTY.md`), read for
   facts only and transcribed here strictly in own-words prose and tables with
   **zero copied code**. No third-party driver, runtime, emulator, proprietary
   SDK or title source is read to fill a gap, and none is copied. Where a fact
   is still unpinned by those public AMD sources, the RFC says so explicitly.
2. **Five strengths of statement.**
   - `Guide`: AMD's public RDNA2 or RDNA3 ISA reference guide states it, and
     the section/table/page citation follows.
   - `PublicSpec`: an architectural data-layout, pointer-encoding or sentinel
     fact verified from AMD's MIT-licensed public GPUOpen specification source
     approved under OD-1 (`GPUOpen-Drivers/gpurt`, pinned commit cited in
     section 3), transcribed as own-words prose and tables with exact file
     citations and zero copied code. `PublicSpec` distinguishes AMD-published
     hardware-interface layouts from both normative ISA-guide text (`Guide`)
     and this RFC's chosen software arithmetic (`Model`).
   - `Inferred`: it follows from `Guide` or `PublicSpec` text by a stated step,
     and the step is shown.
   - `Model`: this RFC chooses it so that a lowering and a test can agree, and
     the hardware may differ.
   - `Silent`: neither `Guide` nor `PublicSpec` pins it and this RFC does not
     claim it as hardware behaviour; the item is refused or sits in the
     register (section 13) with its handling.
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
section name.

BV0 (2026-12-25) also verified two additional public AMD sources under OD-1:

1. **OD-1(a) — AMD *"RDNA3" Instruction Set Architecture* Reference Guide**
   (February 2023, AMD GPUOpen public PDF:
   `https://gpuopen.com/download/rdna3-shader-instruction-set-architecture-feb-2023.pdf`).
   Verified for Q-13: section 10.9 (*Ray Tracing*, subsections 10.9.1–10.9.3)
   carries both opcodes, confirms the same encoding restrictions, explicitly
   documents BVH with NSA (10.9.2), and preserves the 128-bit T# layout while
   assigning former reserved bit 119 to `Pointer Flags` on RDNA3 (10.9.3;
   remains reserved `0` on GFX10.3/RDNA2). Like the RDNA2 guide, the RDNA3
   guide contains **no BVH node byte-layout tables, pointer bit-field tables,
   or miss-sentinel values**, exhausting option (a) for section 5.1's empty
   cells.
2. **OD-1(b) — AMD GPUOpen Ray Tracing Library (`GPUOpen-Drivers/gpurt`)**
   (archived read-only public GitHub repository:
   `https://github.com/GPUOpen-Drivers/gpurt`, `dev` branch commit
   `7b226d48b46b7e92fec3b9ecc5712e5bf2bf3dd9`, 2025-04-29). **License:**
   MIT License (`LICENSE`: `Copyright (c) 2022 GPUOpen Drivers`; per-file
   notices `Copyright (c) 2018-2025` / `Copyright (c) 2024-2025 Advanced Micro
   Devices, Inc.`). Fully compatible with Gantry's MIT license; consulted
   strictly for GFX10 (RTIP 1.0/1.1) architectural data-layout facts
   (`PublicSpec`), transcribed below in own-words prose and tables with zero
   copied code, and recorded in [`THIRD_PARTY.md`](../../THIRD_PARTY.md).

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
| RDNA3 carries `IMAGE_BVH_INTERSECT_RAY` and `IMAGE_BVH64_INTERSECT_RAY` with the same 4-dword return and static restrictions (`DMASK` 0xf, `D16` 0, `R128` 1, `UNRM` 1, `DIM` 0, `LWE` 0, `TFE` 0, `SSAMP` 0), lists `IMAGE_BVH` as an instruction clause type, documents NSA with 5 VGPR groups (`A16=0`) or 4 VGPR groups (`A16=1`), and preserves Table 49's T# layout while assigning bit 119 to `Pointer Flags` on RDNA3 (`118:106` and `122:121` reserved); no node byte-layout tables are included | RDNA3 ISA guide (Feb 2023), section 5.2 and section 10.9 (10.9.1–10.9.3) |
| GFX10 (RTIP 1.0/1.1) node pointer encoding: low 3 bits `ptr[2:0]` hold the node type (`0..3` triangle, `4` box16, `5` box32, `6` user instance, `7` user procedural); `ptr[31:3]` (32-bit) / `ptr[63:3]` (64-bit) index 64-byte granules relative to `T#.base_address * 256` (`fetch_addr = base_address * 256 + node_addr * 64`); `BOX_EXPANSION_DEFAULT_AMOUNT = 6` | `GPUOpen-Drivers/gpurt` (`7b226d48`), `src/shadersClean/common/ShaderDefs.hlsli` (`PublicSpec`) |
| GFX10 box node layouts: `box32` is 128 bytes (4 `u32` child pointers at offsets `0..12`, four `f32` AABBs of `min.xyz`/`max.xyz` at offsets `16..111`, 4 trailing metadata/padding dwords at `112..127`); `box16` is 64 bytes (4 `u32` child pointers at `0..12`, four 12-byte packed `f16` AABBs at `16, 28, 40, 52`, each 3 dwords storing `(min.x, min.y)`, `(min.z, max.x)`, `(max.y, max.z)` low-half first) | `GPUOpen-Drivers/gpurt` (`7b226d48`), `src/shadersClean/common/gfx10/BoxNode1_0.hlsli`, `BoxNode1_0.hlsl`, `src/shadersClean/common/BoundingBox.hlsl` (`PublicSpec`) |
| GFX10 triangle node layout: 64 bytes (`v0..v3` `f32` triples at offsets `0, 12, 24, 36`; sideband dwords at `48, 52, 56`; `triangle_id` `u32` at offset `60` holding four 8-bit per-triangle fields with 2-bit `I_SRC` `[1:0]` and `J_SRC` `[3:2]` barycentric selectors); `triangle 0` uses `(v0, v1, v2)`, `triangle 1` uses `(v1, v3, v2)` | `GPUOpen-Drivers/gpurt` (`7b226d48`), `src/shadersClean/common/gfx10/TriangleNode1_0.hlsli`, `src/shadersClean/common/Common.hlsl` (`PublicSpec`) |
| GFX10 user-defined nodes (`6` instance, 128 B; `7` procedural, 64 B), missed-child / empty-child sentinel `0xFFFF_FFFF` (`INVALID_NODE`), 32-bit child pointer width (`NODE_PTR_SIZE = 4`) returned for box nodes under 64-bit traversal, RTIP 1.1 user-node return `[-1, -1, -1, -1]` (`0xFFFF_FFFF`), and mode-1 barycentric swizzle via `triangle_id` `I_SRC`/`J_SRC` | `GPUOpen-Drivers/gpurt` (`7b226d48`), `src/shadersClean/common/NodePointers.hlsli`, `Common.hlsli`, `gfx10/InstanceNode1_0.hlsli`, `gfx10/ProceduralNode1_0.hlsli`, `src/shaders/BuildQBVH.hlsl`, `src/shaders/IntersectCommon.hlsl` (`PublicSpec`) |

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

A note on the extract and BV0 verification. The text extract of RDNA2 Table 49
interleaves its columns: field names, bit ranges, sizes and descriptions are
printed in an order that does not line up row by row. Section 4.3's table was
rebuilt by pairing the ten names, the ten bit ranges and the ten descriptions
in order, and BV0 (2026-12-25) re-checked that pairing against RDNA2 Table 49
(pp. 81–82), RDNA2 Tables 48 and 50, `gfx10/fields.rs` address counts
(11, 8, 12, 9), and RDNA3 section 10.9.3 (where bit 119 becomes `Pointer Flags`
and the remaining nine ranges match verbatim; widths 40, 15, 8, 1, 42, 14, 1,
2, 1, 4 sum to 128). Section 3.1 above continues to catalogue what the **ISA
guides alone** omit; section 5.1 records which of those items are now pinned as
`PublicSpec` under OD-1(b) and which remain `Model` or `Silent`.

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
of MIMG (RFC 0005, #236). The RDNA2 guide does not forbid it for these opcodes
and does not mention it; the RDNA3 guide (section 10.9.2, *Using BVH with NSA*)
documents it explicitly as 5 VGPR groups when `A16 = 0` (`node_pointer`,
`ray_extent`, `ray_origin`, `ray_dir`, `ray_inv_dir`) and 4 VGPR groups when
`A16 = 1` (packing `ray_dir` and `ray_inv_dir` together; Q-15, with Q-16 open
for console parity). The lowering reads each slot through the operand list, so
a program in NSA form needs nothing extra, and it is accepted.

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

Table 49 (pp. 81-82), rebuilt and verified in BV0 against RDNA2 Table 49 and
RDNA3 section 10.9.3 (where bit 119 becomes `Pointer Flags`; on GFX10.3/RDNA2
bits `119:106` remain reserved and set to zero). The resource is four SGPRs,
128 bits.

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

For a box node the four dwords are the four 32-bit child pointers, in sorted
order (section 5.3); for the 64-bit opcode, `PublicSpec` (`BoxNode1_0.hlsli`,
`NodePointers.hlsli`, `IntersectCommon.hlsl`) confirms that box nodes store
32-bit child pointers (`NODE_PTR_SIZE = 4`), so `image_bvh64_intersect_ray`
returns those same four 32-bit child pointers (or `0xFFFF_FFFF` for misses) in
its four destination dwords (Q-20). Which form the four dwords have is the
node's type, not an operand, so the same instruction yields either. The ISA
guides do not state how a pointer encodes its node's type (section 3.1 item 2);
under OD-1(b), `PublicSpec` (`ShaderDefs.hlsli`) supplies the low 3-bit
`type_of(ptr)` tag in section 5.1.

## 5. The model

This section defines what the lowering computes. Every item is labelled by
section 2's four strengths. Nothing here is a claim about silicon beyond a
`Guide` line.

### 5.1 `BvhSpec`: populated and remaining cells

The lowering and the model take one record of the facts the ISA guides do not
state. Each cell names its provenance strength (section 2) and exact verified
citation. Under OD-1 (2026-12-25), BV0 populates only the architectural
data-layout, pointer-encoding and miss-sentinel cells pinned by
`GPUOpen-Drivers/gpurt` (`7b226d48b46b7e92fec3b9ecc5712e5bf2bf3dd9`, MIT,
`PublicSpec`); unpinned arithmetic, bounds-comparison and provisional sentinel
cells remain explicitly `Model` (labelled `model_only` per OD-2).

| Cell | Meaning / BV0 specification | Status | Needed by |
|---|---|---|---|
| `granule` | **64 bytes** per pointer address unit; relative to `T#.base_address * 256` (`fetch_addr = (base_address << 8) + ((ptr >> 3) << 6)`). Satisfies section 5.2's 32 GiB constraint (`2^29 * 64 B = 32 GiB`). | `PublicSpec` (`ShaderDefs.hlsli`) | BV2 |
| `type_of(ptr)` | Low 3 bits `ptr[2:0]`: `0` = triangle 0, `1` = triangle 1, `2` = triangle 2, `3` = triangle 3, `4` = `box16`, `5` = `box32`, `6` = user instance, `7` = user procedural. **Scope (Q-12):** tags `6` and `7` are recorded here for decoding only and **explicitly return `invalid` in BV2/BV3** (matching RTIP 1.1 hardware note in `IntersectCommon.hlsl`); BV2/BV3 implement only `box16`, `box32` and triangle nodes. | `PublicSpec` (`ShaderDefs.hlsli`, `Common.hlsli`, `IntersectCommon.hlsl`) | BV2 |
| `addr_of(ptr)` | Byte offset from `T#.base_address * 256`: `(ptr & !0x7) << 3` (29 address bits `ptr[31:3]` for `image_bvh_intersect_ray`; 61 address bits `ptr[63:3]` for `image_bvh64_intersect_ray`). When `T#.base_address == 0` in the 64-bit form, `(bvh_va >> 3) + ptr32` addresses the node directly. | `PublicSpec` (`ShaderDefs.hlsli`, `IntersectCommon.hlsl`) | BV2 |
| `index_of(ptr)` | 64-byte granule index `ptr >> 3` compared against T# `Size` (42-bit "number of nodes minus 1", matching `48 - 6 = 42` bits of 64-byte granules in a 48-bit VA space). For 128-byte `box32` nodes spanning two 64-byte granules, the software guard checks that both `index_of(ptr)` and `index_of(ptr) + 1` do not exceed `Size` (with overflow checked) so no half-node read can cross the end of the BVH. | `Model`, constrained by `Guide` (Table 49) + `PublicSpec` (`NodePointers.hlsli`); exact silicon comparator unverified (Q-21) | BV2 |
| `empty_child(i)` | Unused child slot stores pointer `0xFFFF_FFFF` (`INVALID_NODE`); builders may leave its bounds zeroed rather than inverted (`BuildQBVH.hlsl`). Treated as a miss without reading/testing its bounds, outputting `miss_pointer` (`0xFFFF_FFFF`) and sorting after all hits. | `PublicSpec` (`Common.hlsli`, `BuildQBVH.hlsl`) + `Model` for skip-bounds rule (Q-21) | BV2 |
| `box_size`, `box_child(i)`, `box_bounds(i)` | Two formats (detailed tables below): `box32` (tag `5`) is **128 bytes** — four `u32` child pointers at `0, 4, 8, 12`, four `f32` `(min.xyz, max.xyz)` AABBs of 24 bytes each at `16, 40, 64, 88`, and 4 trailing metadata/padding dwords at `112..127` (ignored on RDNA2). `box16` (tag `4`) is **64 bytes** — four `u32` child pointers at `0, 4, 8, 12` and four 12-byte packed `f16` AABBs at `16, 28, 40, 52` (`w0 = [min.x, min.y]`, `w1 = [min.z, max.x]`, `w2 = [max.y, max.z]`, low 16 bits first, widened exactly to `f32`). | `PublicSpec` (`gfx10/BoxNode1_0.hlsli`, `BoxNode1_0.hlsl`, `BoundingBox.hlsl`) | BV2 |
| `tri_size`, `tri_vertex(k)`, `tri_id` | **64 bytes** total (detailed table below): `v0..v3` (`f32` triples, 12 bytes each) at offsets `0, 12, 24, 36`; sideband dwords at `48, 52, 56` (or `v4` at `48..59` for 4-triangle compression, see note below); `triangle_id` `u32` at offset `60` holding four 8-bit per-triangle fields (`[1:0] = I_SRC`, `[3:2] = J_SRC` per triangle `0..3`). Tag `0` tests `(v0, v1, v2)`; tag `1` tests `(v1, v3, v2)`; tags `2`/`3` map `(v2, v3, v4)` / `(v2, v4, v0)` (`Inferred` from `Common.hlsl` vertex table; see Q-7). | `PublicSpec` (`gfx10/TriangleNode1_0.hlsli`, `Common.hlsl`); tags `2`/`3` `v4` usage `Inferred`/`Model` (Q-7) | BV3 |
| `miss_pointer` | **`0xFFFF_FFFF`** (`INVALID_NODE`), written into missed child slots of a box-node result. Distinct cell from `invalid`. | `PublicSpec` (`Common.hlsli`, `IntersectCommon.hlsl`) | BV2 |
| `tie_rule` | Ascending child index `0..3` (stable compare-exchange network on `(key, index)`). | `Model` (unpinned by ISA guides; `IntersectCommon.hlsl` software sort uses strict `<`, Q-5) | BV2 |
| `unsorted_order` | Child index order `0..3`, hits and `0xFFFF_FFFF` misses in place. | `Model` (`Guide` omits order; `ShaderDefs.hlsli` marks disabled sort order undefined, Q-5) | BV2 |
| `grow_rule` | Key-space widening by `g + A` (`A = 4`, section 5.3), clipped by `[+0, extent]`. | `Model` (`Guide` states 8-bit ULP count; `ShaderDefs.hlsli` notes `BOX_EXPANSION_DEFAULT_AMOUNT = 6` and `IntersectCommon.hlsl` uses `1 + g * 2^-24` in software fallback, not a silicon spec, Q-6) | BV2 |
| `tri_formula` | Checked watertight test (section 5.4), no culling, mode-1 barycentric swizzle by `triangle_id` byte `ptr[2:0]` (`I_SRC`/`J_SRC` selecting from `{t_denom - I - J, I, J}`), front-face `t_denom >= 0`, mode-0 `triangle_id` from offset 60. | `PublicSpec` for mode-1 `I_SRC`/`J_SRC` swizzle and sign convention (`IntersectCommon.hlsl`, `TraceRay1_1.hlsl`); `Model` for watertight arithmetic, rounding, NaN and miss dwords (Q-7) | BV3 |
| `invalid` | **`[0xFFFF_FFFF; 4]`** for out-of-range pointer (`index_of(ptr) > Size`), wrong runtime descriptor type (`type != 8`), or out-of-scope node types (`6` instance, `7` procedural). Distinct from `miss_pointer`. | `Model` (**provisional**, OD-3; `PublicSpec` corroborates `[-1; 4]` for user-defined nodes `6`/`7` in `IntersectCommon.hlsl`; triangle mode-0 `hit_status` hazard remains open for BV2/BV3) | BV2 |

#### Clean-room byte layouts (`PublicSpec`, GFX10 / RTIP 1.0–1.1)

Transcribed in prose and tables from the verified `GPUOpen-Drivers/gpurt`
(`7b226d48`) headers cited above, with zero copied code. All multi-byte fields
are little-endian.

**`box32` (tag `5`, 128 bytes):**

| Byte offset | Size | Field | Type |
|---:|---:|---|---|
| `0` | 4 | `child0` | `u32` child node pointer (`0xFFFF_FFFF` if empty) |
| `4` | 4 | `child1` | `u32` child node pointer |
| `8` | 4 | `child2` | `u32` child node pointer |
| `12` | 4 | `child3` | `u32` child node pointer |
| `16` | 12 | `bbox0_min` | `[f32; 3]` (`x, y, z`) |
| `28` | 12 | `bbox0_max` | `[f32; 3]` (`x, y, z`) |
| `40` | 12 | `bbox1_min` | `[f32; 3]` (`x, y, z`) |
| `52` | 12 | `bbox1_max` | `[f32; 3]` (`x, y, z`) |
| `64` | 12 | `bbox2_min` | `[f32; 3]` (`x, y, z`) |
| `76` | 12 | `bbox2_max` | `[f32; 3]` (`x, y, z`) |
| `88` | 12 | `bbox3_min` | `[f32; 3]` (`x, y, z`) |
| `100` | 12 | `bbox3_max` | `[f32; 3]` (`x, y, z`) |
| `112` | 16 | metadata / padding | 4 `u32` dwords (`flags` reserved on RDNA2, `num_primitives`, 2 padding dwords; ignored by RDNA2 box test) |

**`box16` (tag `4`, 64 bytes):**

| Byte offset | Size | Field | Type |
|---:|---:|---|---|
| `0` | 4 | `child0` | `u32` child node pointer (`0xFFFF_FFFF` if empty) |
| `4` | 4 | `child1` | `u32` child node pointer |
| `8` | 4 | `child2` | `u32` child node pointer |
| `12` | 4 | `child3` | `u32` child node pointer |
| `16` | 12 | `bbox0` | 3 packed `u32` dwords (`f16` pairs, low 16 bits first) |
| `28` | 12 | `bbox1` | 3 packed `u32` dwords |
| `40` | 12 | `bbox2` | 3 packed `u32` dwords |
| `52` | 12 | `bbox3` | 3 packed `u32` dwords |

Each 12-byte `box16` bounding box packs six IEEE 754 binary16 values across
three `u32` dwords: word 0 holds `min.x` in `[15:0]` and `min.y` in `[31:16]`;
word 1 holds `min.z` in `[15:0]` and `max.x` in `[31:16]`; word 2 holds `max.y`
in `[15:0]` and `max.z` in `[31:16]`. Every `f16` bound widens exactly to `f32`
by integer bit conversion (section 6.2).

**`triangle` (tags `0..3`, 64 bytes):**

| Byte offset | Size | Field | Type |
|---:|---:|---|---|
| `0` | 12 | `v0` | `[f32; 3]` (`x, y, z`) |
| `12` | 12 | `v1` | `[f32; 3]` (`x, y, z`) |
| `24` | 12 | `v2` | `[f32; 3]` (`x, y, z`) |
| `36` | 12 | `v3` | `[f32; 3]` (`x, y, z`) |
| `48` | 12 | sideband / `v4` | In GPURT 2-triangle compression: `geometry_index_and_flags` (`48`), `primitive_index_0` (`52`), `primitive_index_1` (`56`), unused by the hardware test; in 4-triangle compression (`Common.hlsl` vertex table), `v4` (`[f32; 3]`) occupies `48..59` for tags `2` and `3` |
| `60` | 4 | `triangle_id` | `u32` carrying four 8-bit fields, byte `t = ptr[2:0]` at `[8t+7 : 8t]`: `[1:0] = I_SRC`, `[3:2] = J_SRC`, `[7:4]` = RDNA3/RTIP 2.0 culling flags (unused on RDNA2) |

Vertex triples by node type tag `ptr[2:0]`: tag `0` tests `(v0, v1, v2)` and
tag `1` tests `(v1, v3, v2)` (`PublicSpec`, `Common.hlsl`); tags `2` and `3`
correspond to `(v2, v3, v4)` and `(v2, v4, v0)` in `Common.hlsl`'s packed
vertex-mapping table (`Inferred` for hardware 4-triangle nodes, while GPURT's
RTIP 1.1 builder emits only tags `0` and `1`).

The record is a `const` table in `gfx10-spv` (BV1 adds the type with every cell empty; BV2 and BV3 populate it from this table). A second `BvhSpec` can exist for a different
authority reading, and the interpreter record (section 7) selects one by a
`variant` exactly as RFC 0016 selects among contested slots. The point of the
table is that a wrong cell is a one-line, reviewable change in one place.

### 5.2 The pointer, and the 32 GiB constraint

`Guide` gives two constraints on any pointer authority:

1. The T# `Size` field (42 bits, bits `105:64`) counts nodes minus 1 for bounds
   checking (`Inferred`: a pointer names a node by a granule index the hardware
   can bound against `Size`).
2. The 64-bit opcode exists for BVHs "larger than 32 GBs" (p. 223), and the
   32-bit opcode reaches a smaller range (`Inferred`: a 32-bit pointer reaches
   at most 32 GiB = `2^35` bytes).

`PublicSpec` (`ShaderDefs.hlsli`, `NodePointers.hlsli`, `IntersectCommon.hlsl`)
pins the pointer encoding and satisfies both constraints exactly:

- **32-bit opcode (`image_bvh_intersect_ray`):** `ptr[2:0]` is the 3-bit node
  type tag (`0..7`), and `ptr[31:3]` is a 29-bit index in 64-byte (`2^6`-byte)
  granules relative to `T#.base_address * 256`:
  `fetch_addr = (T#.base_address << 8) + ((ptr & !0x7) << 3)`.
  Maximum reachable span from a 32-bit pointer:
  `2^29 granules * 64 bytes/granule = 2^35 bytes = 32 GiB` — an exact match
  for the guide's 32 GiB boundary.
- **64-bit opcode (`image_bvh64_intersect_ray`):** `ptr[2:0]` is the same 3-bit
  type tag, and `ptr[63:3]` is a 61-bit index in 64-byte granules added to
  `T#.base_address * 256`:
  `fetch_addr = (T#.base_address << 8) + ((ptr & !0x7) << 3)`. When a program
  sets `T#.base_address = 0`, forming `ptr = (bvh_va >> 3) + ptr32` produces an
  absolute 64-bit node pointer directly.
- **42-bit `Size` width check (`Inferred`/`Model`, Q-21):** A 48-bit GPU
  virtual address space divided by the 64-byte granule contains
  `2^48 / 2^6 = 2^42` granules — matching the exact 42-bit width of T# `Size`
  (`105:64`). The software model therefore bounds `index_of(ptr) = ptr >> 3`
  (and `index_of(ptr) + 1` for 128-byte `box32` nodes) against `Size`, while
  marking the exact silicon comparator `Model` because neither the ISA guide
  nor `gpurt` states it directly.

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
decided a miss and the box is not inverted (`key(canon(lo[a])) > key(canon(hi[a]))`
on any axis `a` rejects the child as a miss, while equal canonical bounds such as
`[+0.0, -0.0]` remain valid zero-thickness boxes):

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

**Result (`PublicSpec` + `Model`).** The four dwords are, in order, the 32-bit
child pointers of the sorted children, with a missed or empty child replaced by
`miss_pointer` (`0xFFFF_FFFF`, `PublicSpec`, `Common.hlsli` /
`IntersectCommon.hlsl`). `miss_pointer` is a separate cell from `invalid`
(section 5.7, OD-3), even though both currently use `0xFFFF_FFFF`. The ISA
guide says only that the result carries "child pointers and hit status".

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

**Result (`PublicSpec` + `Model`).** `triangle_id` is the `u32` at byte offset
60 of the triangle node (`tri_id`, `PublicSpec`, `TriangleNode1_0.hlsli`),
returned in dword 2 under return mode 0. Under return mode 1, `PublicSpec`
(`IntersectCommon.hlsl`) selects the two barycentric numerators returned in
dwords 2 and 3 from `{t_denom - I_num - J_num, I_num, J_num}` using the 2-bit
`I_SRC` (`[1:0]`) and `J_SRC` (`[3:2]`) fields inside byte `ptr[2:0]` of
`triangle_id` (an identity swizzle is `I_SRC = 1, J_SRC = 2`; selector `3` is
out-of-range and treated as `Model` zero or clamped in BV3). The four result
words are `u32` values: the primitives' words, so a zero is `0x00000000` (never
`0x80000000`), a NaN is the one canonical NaN `0x7FC00000`, an infinity is
`0x7F800000` or `0xFF800000`, and every other word is a finite normal `f32`'s
bits. In return mode 0, a miss returns the computed words with `hit_status = 0`,
except that a miss decided by T1 or T2 returns `0x00000000` in all four words.
In return mode 1, because there is no `hit_status` dword and shaders test
`0.0 <= t_num / t_denom < extent` without inspecting barycentrics, any miss
(whether T1/T2 or T3) returns `{+Inf, 1.0, 0.0, 0.0}`
(`[0x7F80_0000, 0x3F80_0000, 0, 0]`). Before computing the degree-2 edge
functions `U`, `V`, `W`, when the maximum biased exponent `exp_m` of the six
sheared XY coordinates satisfies `0 < exp_m < 97` (`max(|x|, |y|) < 2^-30`),
those six coordinates are rescaled by the exact power of two `2^(127 - exp_m)`
(leaving `z` unscaled and normal/large scales `exp_m >= 97` bit-identical) so
tiny quantized BLAS coordinates (such as `2^-113`) do not underflow edge
products to zero while keeping all ratios, signs, and watertightness invariant.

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
| T1 | a NaN in `extent`, the origin, the direction, `ray_inv_dir`'s dominant component, or any vertex coordinate | mode 0: `hit_status = 0` and `[0; 4]`; mode 1: `[+Inf, 1.0, 0.0, 0.0]` |
| T2 | an Inf in the origin, the direction or a vertex coordinate, or a dominant-axis `ray_inv_dir` that is Inf or Zero (a zero or denormal direction) | the same |
| T3 | otherwise | the chain of checked primitives of section 5.4 (with conditional power-of-two XY rescale for tiny scales `0 < exp_m < 97`); a NaN word, or an Inf word anywhere but the upper bound of the distance test, at a decision (a sign, a zero test, a comparison) makes `hit_status = 0`; an Inf word as that bound passes a finite `|t_num|`; mode 0 returns the chain's words with `hit_status`, and mode 1 returns `[+Inf, 1.0, 0.0, 0.0]` on miss |

The `ray_inv_dir` components of the two non-dominant axes are not read by the
triangle test, so an axis-parallel ray, whose reciprocals are infinite there,
is an ordinary input to it.

Each rule is a cell a source may overwrite. The model's purpose is that a hit
in the ordinary case is correct and the degenerate cases are defined and
reproducible, not that they match the silicon.

### 5.7 An out-of-range or unrecognised node

`Guide`: `Size` "is used to enforce bounds checking". `Silent`: what is
returned. `Model` (**provisional**, OD-3): if `index_of(ptr) > Size` (or, for a
128-byte `box32` node, `index_of(ptr) + 1 > Size` or overflows), the
instruction reads no memory and writes `invalid`; if the pointer's type is an
out-of-scope user node (`6` instance or `7` procedural, Q-12) or otherwise
unimplemented, it writes `invalid` (`PublicSpec` in `IntersectCommon.hlsl`
likewise records that RTIP 1.1 hardware returns all-ones for user-defined
nodes); so does a descriptor whose type nibble is not 8 (a runtime check, since
the words are values; the static form is section 4.2's refusal). `invalid` is
provisionally four dwords of `0xFFFF_FFFF` (OD-3), distinct from box
`miss_pointer` (`PublicSpec`, `0xFFFF_FFFF`), with the explicit hazard that in
triangle return mode 0 dword 3 is `hit_status` and an all-ones dword reads as
true; BV2/BV3 keep OD-3 provisional until revisited or adjudicated against
hardware.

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

**Dynamic VA-translation hook (`BvhAddressMode::GuestVaHook`, BV4 amendment to D8).**
Host-side static T#-base rebasing handles single-allocation BVHs, but cannot
express dynamic per-ray child BLAS pointers stored in GPU memory during 2-level
traversal. Under opt-in `EmitOptions::with_bvh_address_mode(BvhAddressMode::GuestVaHook)`
(active only when `BvhMode::Software` emits a BVH helper; `Direct` stays
byte-identical), the emitter declares one `DontInline` `OpFunction` named
`"gantry_bvh_translate_va"` (via `OpName`) with exact signature
`(guest_va: u64, byte_len: u32) -> u64`. Its default clean-room body returns
`guest_va` when non-zero and `[guest_va, guest_va + byte_len]` stays non-empty
and within 48-bit canonical range (`<= 2^48`), or `0` on out-of-range/overflow.
The T# `Size`, 48-bit canonical, node-type, descriptor-type, and EXEC guards
execute **before** calling `gantry_bvh_translate_va(node_addr, node_bytes)`,
and the helper branches on `translated_addr != 0` **after** the call: if the
hook returns `0` (unmapped/OOB sentinel), the helper returns `invalid`
(`[0xFFFF_FFFF; 4]`) with zero physical loads. Downstream hosts replace only
this single function's body rather than patching `OpConvertUToPtr` sites.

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

Capabilities: under default `BvhFloatMode::CheckedPortable`, `Int64` and
`PhysicalStorageBuffer64` (already declared by every module with a global
access) and nothing else; in particular not `Float16`,
`SignedZeroInfNanPreserve`, `DenormPreserve` or a ray-tracing capability, and
no float-control execution mode. Under opt-in
`BvhFloatMode::NativeFloatPreserve` (BV4 amendment to D7/Q-17), the module
declares core SPIR-V 1.6 `Capability SignedZeroInfNanPreserve` (`4466`) and
`ExecutionMode SignedZeroInfNanPreserve <entry> 32` (`4461`, requiring zero
extra SPIR-V extensions in Vulkan 1.2+/1.3), replaces the checked integer
wrappers
with direct `NoContraction` `OpFAdd`/`OpFSub`/`OpFMul`, canonicalizes
`-0`/subnormal key inputs in box tests and `-0`/subnormal/NaN final triangle
scalars so watertightness and miss words remain deterministic across FTZ and
non-FTZ GPUs, and leaves all `Size`/EXEC/type guards and `box16`/`box32`/triangle
layouts unchanged. Because `gfx10-spv` knows neither host crate, callers gate
`NativeFloatPreserve` on `HostGpu::features().shader_signed_zero_inf_nan_preserve_float32`
(populated by `VkHost` from
`VkPhysicalDeviceVulkan12Properties::shaderSignedZeroInfNanPreserveFloat32`,
`false` on `MockHost`), and `VkHost` refuses any SPIR-V module declaring 32-bit
`SignedZeroInfNanPreserve` with
`GpuError::Unsupported("signed zero inf nan preserve float32")` when the device
lacks it. Because `NativeFloatPreserve` declares `SignedZeroInfNanPreserve 32`
without `DenormPreserve` or `DenormFlushToZero`, subnormal inputs follow the
device's native f32 denormal policy (for example FTZ on AMD RDNA3 vs. preserved
denormals on CPU/Lavapipe), whereas default `CheckedPortable` guarantees
identical cross-driver bits on subnormal and range-boundary inputs alike.
`texload --bvh --bvh-float-mode native` prints a named `SKIPPED:`
line and falls back to `CheckedPortable` where absent, so Lavapipe CI stays
gated on `CheckedPortable`.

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
| authority | `Guide` for the operand layout, the restrictions, the T# fields and the result forms; `GuideSilent` for everything in section 5, citing the `PublicSpec` (`GPUOpen-Drivers/gpurt`, OD-1) or `Model` (`model_only`, OD-2) cell and the decision that filled it |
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
  as the default (Q-17): it needs `shaderSignedZeroInfNanPreserveFloat32` on the
  device, which would break D1's zero-feature baseline. Adopted in BV4 as an
  **opt-in** `BvhFloatMode::NativeFloatPreserve` gated on
  `Features::shader_signed_zero_inf_nan_preserve_float32`, while keeping
  `BvhFloatMode::CheckedPortable` as the byte-identical default.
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
| BV0 | **Recorded (2026-12-25, docs only).** Owner decisions OD-1 through OD-5 recorded in section 13. RDNA2 Tables 48–50 and `gfx10/fields.rs` address counts verified; RDNA3 ISA guide (Feb 2023, §5.2 and §10.9.1–10.9.3) verified for Q-13/Q-15 (confirming OD-1(a) has no node layouts); MIT-licensed `GPUOpen-Drivers/gpurt` (`7b226d48`) verified under OD-1(b) and recorded in `THIRD_PARTY.md` and section 3; `PublicSpec` cells populated in section 5.1 (satisfying section 5.2's 32 GiB constraint), Q-1..Q-21 updated, and unpinned cells kept explicitly `Model` (`model_only`, OD-2) or provisional (`invalid`, OD-3). | 0 | |
| BV1 | **Landed.** `MimgOp::BvhIntersect` in `parse_mimg` and its dispatch arm, the static refusals of section 4.2, the `BvhSpec` type with every cell empty and `bvh node spec` for every site that passes the checks. Tests assert each refusal by name, that an accepted shape is refused as `bvh node spec`, and that modules without the opcode keep their words. No node semantics, no helper. | 150 | |
| BV2 | **Landed.** The first emitting slice; needs OD-1 for the pointer cells and the box cells. The operand reader for all four forms with the exact A16 widening, the T# decode, the per-module helper with the `Size` guard, the EXEC merge and the `invalid` policy (OD-3), the node reader, the four slab tests, growth, the sort network and `miss_pointer`; the model, the builders and the box cases of section 8.2; `texload --bvh`'s box half. | 900 | growth and the unsorted order to BV2b; the A16 form to BV2c |
| BV3 | **Landed.** The triangle node: the watertight model, both return modes, the NaN and degenerate rules; the triangle cases; the demo's triangle half and its traversal stage. Needs OD-1. | 700 | return mode 1 to BV3b |
| BV4 | **Landed.** Final CI wiring (`scripts/linux-validation.sh` gating `texload --bvh --validation`), `BvhAddressMode::GuestVaHook` (`gantry_bvh_translate_va` hook with pre-hook `Size`/48-bit guards and `0 -> invalid` zero-load check), opt-in `BvhFloatMode::NativeFloatPreserve` gated on `Features::shader_signed_zero_inf_nan_preserve_float32` (`VkHost` + `MockHost` + growth tests), `texload --bvh --bvh-float-mode <checked|native>` and `--bvh-bench` GPU timestamp benchmark, and status updates across `README.md`, `docs/architecture.md`, `docs/demos.md`, and RFC 0016 §15. | 250 | |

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

| # | What is open | Where | BV0 status & handling (2026-12-25) | What settles remaining gap |
|---:|---|---|---|---|
| Q-1 | The node layouts: sizes, child pointer and bound positions, bound format, vertex layout, id field | 3.1(1), 5.1 | **`PublicSpec`** (`BoxNode1_0.hlsli`, `BoundingBox.hlsl`, `TriangleNode1_0.hlsli`): `box32` (128 B), `box16` (64 B, packed `f16` pairs), `triangle` (64 B, `v0..v3`, `tri_id` at offset 60) populated in §5.1. | Hardware oracle for silicon confirmation (Q-16) |
| Q-2 | The node pointer: type bits, address part, granule, base-relative | 3.1(2), 5.2 | **`PublicSpec`** (`ShaderDefs.hlsli`): `ptr[2:0]` = 3-bit type tag, `ptr[31:3]` / `ptr[63:3]` = 64-byte granule index relative to `T#.base_address * 256`; satisfies §5.2 32 GiB constraint (`2^29 * 64 B = 32 GiB`). | Hardware oracle |
| Q-3 | The T# base: that the 40-bit field holds `address >> 8`; whether the 64-bit pointer is base-relative | 4.3, 5.2 | **`PublicSpec`** (`ShaderDefs.hlsli`, `IntersectCommon.hlsl`): `fetch_addr = (T#.base_address << 8) + ((ptr & !0x7) << 3)` for both 32-bit and 64-bit forms; with `base_address = 0`, 64-bit `ptr = (bvh_va >> 3) + ptr32` addresses memory directly. | Hardware oracle |
| Q-4 | The missed-child marker and where box "hit status" lives | 5.3 | **`PublicSpec`** (`Common.hlsli`, `IntersectCommon.hlsl`): missed box child returns `miss_pointer = 0xFFFF_FFFF` (`INVALID_NODE`). Distinct from provisional `invalid` (OD-3). | Settled for `miss_pointer`; OD-3 revisits `invalid` |
| Q-5 | The tie rule and the unsorted order | 5.3 | **`Model`** (stable ascending child index `0..3` on ties; slot index order `0..3` when sort disabled). Unpinned by ISA guides (`ShaderDefs.hlsli` marks disabled order undefined; `IntersectCommon.hlsl` uses `<` software sort). | Hardware oracle |
| Q-6 | The box test's exact form: clipping to `[0, extent]`, the growth's target and direction, the model's allowance `A`, NaN handling | 5.3, 5.6 | **`Model`** (checked slab test clipped to `[+0, extent]`, key-space growth `g + A` with `A = 4`; `gpurt` software fallback uses `1 + g * 2^-24` and `BOX_EXPANSION_DEFAULT_AMOUNT = 6`, not a normative silicon formula). | Hardware oracle |
| Q-7 | The triangle formula, the meaning of the numerators, culling, miss values, edge and degenerate handling | 5.4 | **`PublicSpec` + `Model`**: `PublicSpec` pins `v0..v3`, tags `0`/`1` vertex triples, mode-1 `I_SRC`/`J_SRC` barycentric swizzle, and front-face `t_denom >= 0` (`Common.hlsl`, `IntersectCommon.hlsl`, `TraceRay1_1.hlsl`); watertight arithmetic, no-culling default, miss words, edge/degenerate handling, and `Inferred` `v4` layout for tags `2`/`3` remain **`Model`**. | Hardware oracle |
| Q-8 | Whether A16 changes the arithmetic's precision | 5.5 | **`Model`**: exact f16-to-f32 integer widening, same result as A32; unpinned by ISA guides and `gpurt`. | Hardware oracle |
| Q-9 | The denormal behaviour of the unit and the `MODE` fields' effect; the range at which a product or a sum overflows or underflows | 5.6 | **`Model`**: denormals flush to `+0`, zero results canonical `+0`, checked range classes of §5.6; unpinned. | Hardware oracle |
| Q-10 | A zero direction, a direction inconsistent with its reciprocal, infinite origin | 4.1, 5.6 | **`Model`**: no consistency check between `dir` and `inv_dir`; infinite origin misses; unpinned. | Hardware oracle |
| Q-11 | The result of an out-of-range pointer; a pointer into unmapped memory | 5.7 | **`Model` (provisional, OD-3)**: `[0xFFFF_FFFF; 4]` on `index_of(ptr) > Size`, guarded by `Size` only; triangle return mode 0 `hit_status` hazard remains open. | Hardware oracle / OD-3 revisit |
| Q-12 | Node types beyond box and triangle | 5.1, 5.7 | **`PublicSpec` + explicit scope decision**: tags `6` (user instance, 128 B) and `7` (user procedural, 64 B) are recorded (`ShaderDefs.hlsli`, `InstanceNode1_0.hlsli`, `ProceduralNode1_0.hlsli`), and **explicitly return `invalid` (`[0xFFFF_FFFF; 4]`) in BV2/BV3** (matching RTIP 1.1 hardware note in `IntersectCommon.hlsl`) so BV2/BV3 remain scoped strictly to `box16`, `box32` and triangle nodes. | Separate future RFC if instance/procedural traversal is ever lowered |
| Q-13 | What the RDNA3 guide adds or changes, and whether it carries these opcodes at all | 3 | **Resolved (`Guide`)**: RDNA3 ISA guide (Feb 2023, §5.2, §10.9.1–10.9.3) carries both opcodes with identical restrictions and operand counts, documents NSA (§10.9.2), assigns T# bit 119 to `Pointer Flags` on RDNA3 (§10.9.3; remains reserved `0` on GFX10.3/RDNA2), and contains no node byte-layout tables (exhausting OD-1(a)). | Closed |
| Q-14 | Whether wave64 issue order is observable | 6.3 | **`Model`**: none (no cross-lane effect). | None known |
| Q-15 | Whether the NSA form is legal for these opcodes | 4.1 | **`Guide`** (RDNA3 §10.9.2 explicitly documents BVH with NSA in 5 groups for `A16=0` and 4 groups for `A16=1`); accepted by the lowering. | Q-16 for console parity |
| Q-16 | Whether the console part matches the PC guide | 3.1(10) | **Open**: PC guides and `PublicSpec` are read as the GFX10.3 target (RFC 0016 A-2). | An owner-trusted console source or hardware oracle |
| Q-17 | Whether the lowering needs `SignedZeroInfNanPreserve` (Vulkan lets a module that does not declare it assume no NaN, no infinity and an insignificant zero sign for every float operation, add, subtract and multiply included) | 5.6, 6.5 | **Resolved (D7, amended BV4)**: default `BvhFloatMode::CheckedPortable` declares no float-control mode and requires zero device features beyond Vulkan 1.3; opt-in `BvhFloatMode::NativeFloatPreserve` emits SPIR-V 1.6 `SignedZeroInfNanPreserve 32` when `Features::shader_signed_zero_inf_nan_preserve_float32` holds and drops section 5.6's range classes, with differential interpreter tests and `--bvh-bench` timestamp measurement. | Closed |
| Q-18 | Visibility of a BVH written earlier in the same dispatch | 6.4 | **`Model`**: plain loads like other memory accesses; a same-dispatch race on hardware too. | None |
| Q-19 | The `box growing amount` default a program uses | 5.3 | **`PublicSpec` note + `Model`**: `ShaderDefs.hlsli` defines `BOX_EXPANSION_DEFAULT_AMOUNT = 6`; lowering reads T# bits `62:55` dynamically, and the demo's first sweep uses `g = 0` alongside explicit growth cases (`0, 1, 255`). | Each program's own T# |
| Q-20 | What the 64-bit opcode returns for a box node, whose pointers cannot fit four dwords at 64 bits | 3.1(11), 4.4 | **Resolved (`PublicSpec`)**: `box16` and `box32` store 32-bit child pointers (`NODE_PTR_SIZE = 4` in `NodePointers.hlsli`, `BoxNode1_0.hlsli`), so `image_bvh64_intersect_ray` on a box node returns those four 32-bit child pointers (with `0xFFFF_FFFF` for misses) in its four destination dwords (`IntersectCommon.hlsl`). | Closed |
| Q-21 | The number a pointer is bounded by (`index_of`, against T# `Size`), and how a box node stores a child slot with no child | 5.1, 5.3, 5.7 | **`Model` (`index_of`) + `PublicSpec`/`Model` (`empty_child`)**: `index_of(ptr) = ptr >> 3` (matching 42-bit T# `Size` = `48 - 6` bits of 64-byte granule indices, checking both granules for 128-byte `box32`); empty child slot stores `0xFFFF_FFFF` (`PublicSpec`, `BuildQBVH.hlsl`) and is treated as a miss without testing its bounds, sorting after hits (`Model`). | Hardware oracle for exact `Size` comparator |

Owner decisions (recorded **2026-12-25**, BV0 / issue #167):

- **OD-1 (Decided 2026-12-25): clean-room authority for `BvhSpec` cells.**
  Adopted in two ordered steps:
  - **(a) Public AMD ISA guides first (`Guide`):** AMD *"RDNA 2" Instruction
    Set Architecture* (30 November 2020, §8.2.10, Tables 48–50, §12.16) and AMD
    *"RDNA3" Instruction Set Architecture* (February 2023,
    `https://gpuopen.com/download/rdna3-shader-instruction-set-architecture-feb-2023.pdf`,
    §5.2 and §10.9.1–10.9.3). Both are verified and confirmed empty for BVH
    node byte layouts, pointer bit fields, and miss sentinels (Q-13).
  - **(b) Conditional fallback to AMD-published MIT-licensed GPURT
    specification (`PublicSpec`):** Because (a) is empty for node layouts,
    AMD's archived public repository `https://github.com/GPUOpen-Drivers/gpurt`
    at commit `7b226d48b46b7e92fec3b9ecc5712e5bf2bf3dd9` (`dev` branch,
    2025-04-29; MIT License, `Copyright (c) 2022 GPUOpen Drivers` /
    `Copyright (c) 2018-2025` and `2024-2025 Advanced Micro Devices, Inc.`) is
    approved strictly as a **facts-only** reference for GFX10 (RTIP 1.0/1.1)
    architectural data layouts, pointer encodings, and sentinels. All facts are
    transcribed in this RFC's own-words prose and tables with exact file
    citations and **zero copied code**, and recorded in `THIRD_PARTY.md` and
    section 3.
  - **Excluded:** Options (c) hardware measurement and (d) shape-only program
    observations remain excluded as cell authorities. Third-party drivers,
    emulators, runtime reimplementations, proprietary SDKs, and title data are
    strictly forbidden and were not consulted.
- **OD-2 (Decided 2026-12-25): claim and labeling (`model_only`).** The
  lowering ships as **model-conformant** (D10), explicitly labelled
  `model_only=true` in PR bodies, demo output lines, and interpreter records
  until a hardware oracle verifies silicon behaviour for the `Model` cells
  (arithmetic, rounding, growth, tie-breaking, NaN/denormal rules, `Size`
  comparator).
- **OD-3 (Decided 2026-12-25, provisional): the `invalid` result.** All-ones
  (`[0xFFFF_FFFF; 4]`) is recorded as **provisional** for out-of-range
  pointers, runtime wrong descriptor types, and out-of-scope user node types
  `6`/`7`. It is kept explicitly separate from box-node `miss_pointer`
  (`0xFFFF_FFFF`, `PublicSpec`), and the triangle return mode 0 hazard (dword 3
  `hit_status` reading `0xFFFF_FFFF` as true on an out-of-range pointer or bad
  descriptor) remains documented and open to revisit in BV2/BV3 or against a
  hardware oracle.
- **OD-4 (Decided 2026-12-25): demo home.** `texload --bvh`, keeping the demo
  binary list compact (alongside the already-landed `texload --bvh-stub`).
- **OD-5 (Decided 2026-12-25): census disposition.** **Closed — no title-suite
  census is required before BV2.** BV1–BV4 proceed on the clean-room schedule
  without gating on external shader-suite counts.

## 14. Risks

| # | Risk | Mitigation |
|---:|---|---|
| R1 | The model is wrong and the readback is exact against it. | D10 and `model_only` in every PR and in the demo's line; the cells are one table; OD-1 for the authority. A wrong model produces a wrong picture, which is the only oracle available (8.5). |
| R2 | The emitted module is large and slow: a node test is several hundred operations (each checked primitive of 5.6 is some tens of integer operations) and a traversal makes millions of calls. | One helper per module (6.3) plus opt-in `BvhFloatMode::NativeFloatPreserve` (BV4, gated on `shader_signed_zero_inf_nan_preserve_float32`). `texload --bvh --bvh-bench` prints median GPU microseconds for both modes as information, never as a CI gate. A native path is the later RFC. |
| R3 | A lane-varying T# (a waterfall) is refused, so a program that selects the BVH per lane fails. | `bvh masked descriptor` is by name and the waterfall of RFC 0013 G3 is the precedent for lifting it; the synthetic suite count of section 11 says whether it matters. |
| R4 | A driver treats `NoContraction` or the integer-key compares differently, or uses its `NotInf`/`NotNaN`/`NSZ` latitude. | The compares are integer; the float ops are only `OpFAdd`, `OpFSub` and `OpFMul`, and they never see a special value or an overflowing pair (5.6), so the latitude has nothing to act on; the demo reads back bit for bit on two drivers (AMD RX 7900 XT/XTX (RDNA3) and lavapipe), and the interpreter check of 8.2 asserts the operand property directly. |
| R5 | The decoder's operand counts or field bits are wrong for a form (the same shared-convention risk). | BV0 verified `gfx10/fields.rs` counts (11, 8, 12, 9) against RDNA2 Tables 48–50 and RDNA3 §10.9; RFC 0016's agreement tests (section 4.1 there) will also pin field bits independently when they exist. |
| R6 | A `PhysicalStorageBuffer` load of a bad pointer faults the device (lavapipe does; a GPU may). | The guard is a branch on `Size` (6.4); a pointer inside `Size` that names unmapped memory is the program's fatal violation on hardware too. |
| R7 | The model's flush and NaN rules differ from the unit's on inputs a real scene produces (a ray along an axis). | Those cases are tested explicitly (8.2) and are the first thing a hardware oracle or authority would check; they are cells. |
| R8 | The RDNA3 guide changes the layout of the instruction for a part the console does not have. | BV0 verified RDNA3 §10.9.3 changes only bit 119 (`Pointer Flags`), which stays reserved `0` for GFX10.3/RDNA2; Q-16 stays open for console parity. |

## 15. Documents this change updates

Docs only: no `.rs` file changes. Initial RFC landing updated the README's RFC
range (`0002-0017`), the architecture document's RFC table, and RFC 0016's
section 15 ray-tracing bullet. BV0 (issue #167, 2026-12-25) updates this RFC,
`THIRD_PARTY.md` (adding the MIT-licensed `GPUOpen-Drivers/gpurt` facts-only
provenance row), the RFC 0017 row of `docs/architecture.md`, and the ray
tracing bullet of RFC 0016 section 15 to record that BV0 owner decisions are
recorded while BV1–BV4 have not yet landed. CONTRIBUTING.md is not edited here:
its demo table changes in the slices that make it untrue (BV1 to BV4).

## 16. Opt-in diagnostic telemetry (`BvhTelemetry`, #218)

A sibling default-off `BvhTelemetry` mode on `EmitOptions` (separate from
`BvhSpec` so node-layout completeness and `rdna2_public_spec()` remain
untouched, and requiring no `gantry-host-api` change) exposes opt-in
per-module software BVH intersection counters:

- `BvhTelemetry::Off` (default): emitted SPIR-V is byte-identical to output
  without telemetry (no extra helper parameter, no atomic helper, zero runtime
  cost). Non-BVH modules and `BvhMode::{Refuse, StubMiss}` also stay
  byte-identical even if `CountersAt` is set.
- `BvhTelemetry::CountersAt { field, lo_dword }`: reads a 64-bit buffer device
  address from `RootField::Constants` field `field` at dwords
  `[lo_dword, lo_dword + 1]` at each `call_bvh_helper` site and passes it as a
  trailing `u64` parameter to the software BVH helper.

When `bda != 0` and the lane is EXEC-active, the helper increments a fixed
`u32[16]` (`64`-byte) counter block via Device-scope relaxed `OpAtomicIAdd`
(reusing `guarded_phys_atomic_helper`):

| Slot | Byte offset | Meaning |
|---:|---:|---|
| 0 | 0 | `box16_tests`: non-empty `box16` child slab tests (empty `u32::MAX` slots skipped) |
| 1 | 4 | `box32_tests`: non-empty `box32` child slab tests (empty `u32::MAX` slots skipped) |
| 2 | 8 | `tri_tests`: triangle node tests entered (including T1/T2 bad-ray entries) |
| 3 | 12 | `tri_hits`: triangle node tests where `hit` is true |
| 4 | 16 | `box_hits`: non-empty box child slab tests that hit |
| 5 | 20 | `invalid_nodes`: active lanes reaching `invalid_blk` (OOB, wrong T# type, tags `6`/`7`) or `GuestVaHook` returning `0` |
| 6 | 24 | `tri_bad_or_degenerate`: active lanes in `tri_tests` where T1/T2 input guards failed or `t_denom == 0.0` |
| 7 | 28 | `translate_invalid_nodes`: active lanes where `GuestVaHook` returned `0` (a subset of `invalid_nodes`) |
| 8 | 32 | `box_inverted_bounds_rejected`: non-empty box child tests with valid ray and non-NaN bounds rejected because canonical `min > max` on at least one axis |
| 9 | 36 | `box_hit_child_box`: `box_hits` whose child pointer tag matches `box16_node_type` or `box_node_type` |
| 10 | 40 | `box_hit_child_tri`: `box_hits` whose child pointer tag lies in `tri_node_type..tri_node_type + 4` |
| 11 | 44 | `box_hit_child_instance`: `box_hits` whose child pointer tag is `6` (using `type_shift` and `type_mask`) |
| 12 | 48 | `box_hit_child_other`: `box_hits` whose child pointer tag is none of box, triangle, or instance |
| 13 | 52 | `box_nan_bounds_rejected`: non-empty box child tests with valid ray rejected because at least one bound is NaN |
| 14 | 56 | `box_ray_bad_rejected`: non-empty box child tests rejected by R1 ray input guards |
| 15 | 60 | `box_miss_slab`: non-empty box child tests with valid ray and valid non-inverted bounds that missed the slab test |

The box outcome and hit-child counters satisfy exact partition invariants:
- `box_hits + box_miss_slab + box_inverted_bounds_rejected + box_nan_bounds_rejected + box_ray_bad_rejected == box16_tests + box32_tests`
- `box_hit_child_box + box_hit_child_tri + box_hit_child_instance + box_hit_child_other == box_hits`

Passing a `0` BDA is a strict no-op (zero atomic writes). Masked-off EXEC lanes
never increment any counter. `texload --bvh --bvh-telemetry` verifies exact
GPU counter readbacks against synthetic `box16`, `box32` (including inverted
`[+65504, -65504]` / `[+FLT_MAX, -FLT_MAX]` bounds, NaN bounds, degenerate
boxes, negative and parallel rays, and all four child-tag classes), triangle
hit/miss/NaN, invalid tag `6`/`7`, OOB, wrong T# type, and zero-BDA cases with
zero Vulkan validation errors.

### 16.1 Ray samples

Counters cannot tell empty nodes from wrong rays or a wrong root.
`BvhTelemetry::CountersAndRaySamplesAt { field, lo_dword, sample_offset,
shader_tag }` keeps the counters above and also records whole rays in a region
that starts `sample_offset` bytes after the same device address. The layout,
arming rules and decoder are public in `gfx10_spv::spirv::bvh_samples`.

- One invocation is one ray. It decides at its first active intersection,
  keeps the decision in a `Private` word, and records up to 32 consecutive
  intersections. Up to 16 invocations get a slot. Whole rays are followed
  because one isolated test usually shows only the root.
- The host arms with a header whose arm word holds a 12-bit generation and the
  number of rays. Arming `n` rays fills slots `0..n`. Each record names its
  generation and ends with a checksum, so re-arming needs no clear and an
  incomplete or doubly written record is detected.
- First come alone lets one wave take every slot. The header also holds a
  stride and an asked count: while armed, each invocation takes the next number
  from the count, and with a stride `n >= 2` only multiples of `n` ask for a
  slot. The choice uses neither invocation ids, which say nothing about a ray
  list, nor ray data, which could be identical for every ray.
- Slots are shared, so the header also holds an only tag: when it is not 0,
  invocations of other shaders take no number and no slot, and the count is
  that shader's alone.
- The count goes on after the slots are full, so the host can pick a better
  stride. It is exact only when no work was running while the header was
  written and all of it has finished at the read; it is modulo 2^32.
- A shader can read a half-written header. Slot and generation come from one
  atomic add to the arm word, and the stride and count only gate it, so the
  result is at worst wrong spacing or a miscount, never an out-of-range address
  or a record under another generation.
- The recorder is one out-of-line function with no loops and no result. The BVH
  helper gains one call and no blocks, so control flow and results are those of
  `CountersAt`.
- Disarmed, each intersection costs the call and a `Private` load, and the
  first one of an invocation one atomic load. Armed, that first one adds an
  atomic load of the stride and of the only tag and an atomic add to the
  count, plus an add to the arm word for a picked invocation while a slot is
  free. Node memory is read only for a recorded step, after translation: a
  box32 node whole, so that all its child bounds are there, and the first 16
  words of any other valid node.
- `Off`, `CountersAt`, `StubMiss` and non-BVH modules are unchanged by the
  recorder. A change to the recorder's words moves `SPIRV_BVH_EPOCH` (12: the
  only tag and whole box32 nodes).
