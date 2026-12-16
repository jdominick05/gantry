# RFC 0014 - Mesh shaders (S8): MeshEXT translation and host mesh pipelines

Status: proposed. Landed with issue #289 as a design record only: no code, no
test and no `Features` field changes in that change. Each slice in section 12
is a separate issue that opens after this RFC merges. Slice H1 (the
`gantry-host-api` growth of section 7.1) has landed as #311 and slice H2 (the
`gantry-host` bring-up and device-free checks of sections 7.2 and 7.3) as
#314; slice H3 (the pipelines and draws of sections 7.3 to 7.5, and the flag)
has landed; slice S8a (the one-wave translator of sections 5.1 to 5.10 and 6) and slice S8b (the join form of section 5.4, a group of several waves) have landed as well, the 16-bit parameter rows of RFC 0015 reach the mesh stage (#330), slice S8c (the wave-state mode of section 5.2, #334) has landed, slice S8d (LDS and `s_barrier`, section 5.9, #343) has landed, and the late election of section 5.4 (#362) has landed, as has the B form of section 5.4 (#378, section 12.11); sections 12.2 to 12.11 record what they decided.

[RFC 0003](0003-spirv-backend.md) names S8 "mesh/NGG, in design" and
[RFC 0009](0009-hostgpu-api-growth.md) landed the mesh entry points as
default methods that no host implements. This RFC settles both halves before
any code is written:

- **The translator half.** How a GFX10.3 mesh-stage program becomes a SPIR-V
  `MeshEXT` module: the workgroup, the lane and the thread index, the group id,
  the output allocation request, the position, parameter and primitive
  exports, culling, and what stays refused.
- **The host half.** How `VkHost` creates and draws mesh pipelines on
  `VK_EXT_mesh_shader`, including indirect draws with count buffers, under
  RFC 0009's growth rules.

The two halves meet at one SPIR-V module and one fragment stage, and they ship
in an order where the host comes first (sections 12 and 13), because every translator
slice proves itself by a readback on a device.

The decisions, in one place:

| # | Decision | Section |
|---:|---|---|
| D1 | One mesh program becomes one `MeshEXT` entry point with no task stage. The program's thread group is the workgroup: `LocalSize` is the container's group size, `OutputVertices` and `OutputPrimitivesEXT` are the container's maxima, the topology is triangles. Every group size and count the evidence shows fits Vulkan's required minimum limits. | 5.1 |
| D2 | One function, `thread_index`, defines which invocation is which lane of which wave. In **lane-local mode** the waves are virtual: `wave = LocalInvocationIndex / W`, `lane = LocalInvocationIndex % W`, and no subgroup requirement exists. In **wave-state mode** (RFC 0006) the waves are real: `SubgroupId`, `SubgroupLocalInvocationId`, an exact subgroup size and full subgroups. Every export slot and every program-visible index comes from the same function. | 5.2, 10 |
| D3 | The group id is the row-major flattening of `WorkgroupId` over `NumWorkgroups`, times the group size, read as uniform. | 5.3 |
| D4 | `s_sendmsg` of message 9 (the allocation request) becomes `OpSetMeshOutputsEXT`, with the counts taken from `M0[9:0]` and `M0[22:12]` and clamped to the declared maxima. A group of one wave sets the counts where the program sends them. A group of several waves publishes the counts, from the lane 0 of the one sending wave, through one `Workgroup` word and sets them at the join every invocation reaches. The sending wave may also be elected late (#362): a guard block whose thread-index equality leaves EXEC non-empty in exactly one wave, with the same publish-and-join lowering and the arm's primitive export replayed at the join. Anything else is refused by name. | 5.4 |
| D5 | `exp pos0` and `exp param<n>` write the per-vertex output arrays at the invocation's thread index, under the lane's EXEC bit and a `thread_index < vertex_count` guard. `param<n>` is `Location n`, the same row the vertex stage uses. | 5.5 |
| D6 | `exp prim` writes `PrimitiveTriangleIndicesEXT` and `CullPrimitiveEXT` at the thread index, under EXEC and a `thread_index < primitive_count` guard. Every primitive slot in `[0, primitive_count)` is initialised culled after the counts are set, by a strided loop that covers counts above the group size, so a lane that never exports leaves a defined, culled slot. The bit layout of the exported word is **not in AMD's public guide**; the decoder's layout is adopted provisionally (D6 in sections 4.3 and 5.6, open item O1). | 5.6, 4.3 |
| D7 | Per-primitive attributes, unconfigured `pos1`-`pos3` (default `PositionOutputs == None`), any other export target and any topology but triangles are refused by name. Opt-in per-vertex `exp pos1..pos3` (`PointSize`, dense `ClipDistance`/`CullDistance`) via `ParamWidths::with_position_outputs` landed in #456 (refusing per-vertex `Layer`/`ViewportIndex` as `"mesh output semantic"` per `VUID-Layer-Layer-07039`/`07060`). | 6 |
| D8 | LDS and `s_barrier` lower in the mesh stage as in compute (slice S8d, landed): `ds_*` onto one `Workgroup` array sized by the container's allocation, `s_barrier` to one `OpControlBarrier` of the group. A barrier in a group of several waves must be on every path of the program and outside every loop body (exactly once per invocation), or it is `mesh barrier placement`; the host refuses a module whose `Workgroup` bytes pass the device's limits, or whose `Workgroup` type it cannot size, as `mesh shared memory`. A shape-only census at the post-S8c head put the barrier first among the refusals of about 6,400 mesh programs and LDS first among 4. | 5.9 |
| D9 | `HostGpu` grows by two default methods and one description, all answering `Unsupported("mesh shaders")`: `create_mesh_pipeline_ex` over `MeshPipelineDescEx` (the SX1 precedent, because `MeshPipelineDesc` has public fields and RFC 0009 section 2.4 forbids adding one) and `draw_mesh_tasks_indirect` over the existing `IndirectArgs`. `create_mesh_pipeline` and `draw_mesh_tasks` keep their landed names and signatures. | 7.1 |
| D10 | `Features::mesh_shaders` is true on `VkHost` when the device offers `VK_EXT_mesh_shader`, reports `meshShader`, and meets the 128-invocation, 128-vertex, 128-primitive floor. The flag turned true in H3, the slice that implements all three mesh methods (it equals `Context`'s enabled `meshShader`); H2 reported the same device conditions through `probe` and `VkHost::mesh_limits()` while the flag stayed false. A pipeline that pins a subgroup size is a separate check, refused by name where the stage cannot carry it. | 7.2, 7.3, 12 |
| D11 | The mesh stage pairs with the existing fragment stage through the existing location contract. The fragment translator changes nothing. | 8 |
| D12 | Amplification (task) shaders are deferred. `MeshPipelineDesc.task` set answers `Unsupported("task shaders")`. | 9 |
| D13 | Lavapipe exposes `VK_EXT_mesh_shader` (Mesa 23.2.1 onward), so host slices and lane-local translator slices run in CI. A wave-state program needs an exact subgroup size that lavapipe's mesh stage cannot give, so those demos print a named `SKIPPED:` line there. | 11 |
| D14 | Three host slices (H1-H3) and four translator slices (S8a-S8d), each under 1,000 production lines, each with a `--device <N> --validation` readback of a hand-encoded mesh program. No new demo binary: every slice extends an existing one. | 12 |

## 1. The problem

### 1.1 The evidence

Shape-only figures from a synthetic suite of 26,503 console shader containers,
translated through an adapter layer and `gfx10-spv` at a pinned revision, with
every output `spirv-val` checked against Vulkan 1.3. 11.71% (3,104 records)
translate today. The first refusal of each record, ranked:

| Gap | Records | Share |
|---|---:|---:|
| SM 6.6 heap root parameters | 11,664 | 44.0% |
| **Mesh-stage programs** | **9,282** | **35.0%** |
| 16-bit pixel inputs and vertex outputs (4,797 pixel, 482 vertex) | 5,279 | 19.9% |
| Inline constant samplers in compute | 1,891 | 7.1% |
| Loop CFG shapes | 1,744 | 6.6% |
| Barycentric forms | 1,311 | 5.0% |
| Primitive id in vertex shaders | 915 | 3.5% |
| DPP with inactive lanes | 748 | 2.8% |
| SMEM register `soffset` | 601 | 2.3% |
| `s_setreg_imm32_b32` | 278 | 1.1% |
| Geometry-stage programs (not this RFC) | 195 | 0.7% |

The mesh programs are all genuine D3D12 `ms_6_6`: a thread group of 128 lanes,
at most 128 output vertices and 128 output primitives, triangle output, lane
*n* exports vertex *n* and primitive *n* through `exp pos`, `exp param` and
`exp prim`, no per-primitive output attributes, LDS in only 5 programs and no
amplification shaders. A captured gameplay frame had 3,523 mesh executions
among 4,809 indirect executions: 73% of its indirect executions are mesh
draws, so the indirect path (section 7.5) is not an extra. It is the main
path.

What the census does not say, and this RFC does not promise: the figures count
each record once at its first refusal, so a mesh record that clears this gate
meets whatever refusal sits behind it, and the census records no estimate for
that (its "behind a gate" count for mesh is 0 because the stage gate stops the
record before any other check runs). Heap root parameters (44.0%, designed in [RFC 0013](0013-bindless-descriptor-heap-roots.md)) and 16-bit
vertex outputs (482 vertex programs, designed in [RFC 0015](0015-16-bit-shader-io.md)) overlap this work; lifting the mesh gate
converts the records that have nothing else wrong with them.

### 1.2 Where the repository stops today

| Layer | Where | State |
|---|---|---|
| `HostGpu` | `crates/gantry-host-api/src/host.rs`, `create_mesh_pipeline`, `draw_mesh_tasks` | Default methods answering `Unsupported("mesh shaders")` (RFC 0009 section 4.3). No indirect form. |
| Description | `crates/gantry-host-api/src/pipeline.rs`, `MeshPipelineDesc` | Exists: optional `task`, `mesh`, `fragment`, attachments, depth, raster, samples. Public fields, no subgroup size. `ShaderStage` has `Task` and `Mesh`. |
| `Features` | `crates/gantry-host-api/src/device.rs` | `mesh_shaders: bool`, `false` in both presets and on `VkHost` and `MockHost`. |
| `MockHost` | `crates/gantry-host-api/src/mock.rs` | Opts in to nothing; refuses a mesh stage in the vertex or compute slot. `tests/growth.rs` pins both. |
| Fixtures | `crates/gantry-host-api/src/conformance/fixture.rs` | `MinimalSpirv` answers `None` for the task and mesh stages. |
| `VkHost` | `crates/gantry-host/src/vkhost/` | No mesh code. `Context` enables no mesh extension; `resources --vkhost` asserts `!features.mesh_shaders`. The shader scan (`vkhost/shaders.rs`) knows the vertex, fragment and compute execution models only. `ROOT_STAGES` and the texture-set `STAGES` are `VERTEX | FRAGMENT | COMPUTE`. |
| Draw checks | `vkhost/draws.rs`, `check_draw_indirect` | Indirect draws and count buffers exist for `DrawArgs` and `DrawIndexedArgs`. |
| I/O model | `crates/gfx10-spv/src/io.rs` | `Input::MeshGroup`, `Input::MergedWaveInfo`, `Target::Primitive` and `Target::PrimitiveParam` are declared and documented ("Mesh programs run as one NGG stage"), and nothing produces them: no code raises them and no emitter reads them. |
| Emitter | `crates/gfx10-spv/src/spirv/` | `Stage` is `Vertex`, `Fragment`, `Compute`. `StageConfig` has no mesh arm. `s_sendmsg` has no lowering. LDS in a non-compute stage is refused by name. |
| Doc comments | `spirv/mod.rs` | "S8: mesh/NGG programs (in design)." |

### 1.3 What a mesh draw is, on both sides

On the console side a mesh program is one merged-stage (NGG) wave program: it
sends an allocation request for its output counts, then every lane exports one
vertex and one primitive. On the Vulkan side the mesh stage is a compute-like
stage: a workgroup runs `OpSetMeshOutputsEXT` once, then writes
`MeshVertices`-style output arrays and a primitive index array, and fixed
function takes over. The shapes agree closely, which is why a faithful
translation is mostly a change of storage: exports become array writes.

## 2. Rules

- **The semantics are D3D12's**, as in RFC 0011 and RFC 0012. Where the AMD
  guide and D3D12 are both silent the RFC says so and decides.
- **Never from memory.** Every ISA fact below carries a section and page of AMD's
  public guide (section 3). Where the public text is silent the RFC marks the
  row "public text silent" and names the check that settles it (section 15).
- **RFC 0009 holds.** No required `HostGpu` method changes. New capability is a
  default method; a signature change is a new name.
- **Exact or refused.** A shape the translator cannot carry exactly is refused
  by a stable name before a module exists. No lossy substitute.
- **Wave-state rules are RFC 0006's.** A module with a whole-wave decision needs
  the program's exact wave width. This RFC adds no new wave-state rule; it
  decides which mesh shapes are lane-local.
- **Slices stay under the size rule.** Each slice sizes itself under 1,000 new
  production lines and names its split point (section 12).

## 3. Sources

ISA text is AMD's public *"RDNA 2" Instruction Set Architecture* reference
guide (30 November 2020, 283 pages). "p. N" is the guide's printed page.
Vulkan text is the Vulkan specification and the `SPV_EXT_mesh_shader` extension
text from Khronos' SPIR-V registry, cited by `VUID` where one exists. D3D12 text
is Microsoft's public *D3D12 Mesh Shader* specification. Lavapipe status is
Mesa's own release notes plus a probe run on the CI image (section 11).

| Fact | Where |
|---|---|
| Export target codes: 8 Z, 9 null, 12-15 position 0..3 (Table 106) or 12-16 position 0..4 (Table 56; the guide's two tables disagree on the range), **20 primitive data**, 32-63 parameter 0..31 | RDNA2 guide section 11.1, Table 56 (p. 98) and section 13.9.1, Table 106 |
| "The primitive shader may export Position and Primitive data. Before exporting, the shader must request that space be allocated in the output buffer using the ALLOC_REQ message." | section 11.3 (p. 100) |
| Exports of the same type complete in order; exports of different types can complete out of order | section 11.4 (p. 100) |
| `S_SENDMSG` message 9: "Request GS space in parameter cache. M0[9:0] = number of vertices, M0[22:12] = number of primitives" | section 12.5.1 (p. 129) |
| ES+GS wave SGPR 3 = `{TGsize[3:0], WaveInSubgroup[3:0], GSWaveID[7:0], GSPrimCount[7:0], ESVertCount[7:0]}`, so the wave's index in the group is bits 27:24 | section 3.12.2 "Geometry Shader (ES+GS)" (p. 24) |
| The combined ES+GS stage loads "a dummy non-zero value into EXEC, and the shader must calculate the real value from initialized SGPRs" | section 3.12.1, Table 6 (p. 23) |
| LDS: a workgroup may allocate up to 64 kB | section 2.3.1 "Local Data Share (LDS)" |
| Mesh limits, floor and meaning: `maxMeshWorkGroupInvocations` 128, `maxMeshWorkGroupSize` (128,128,128), `maxMeshOutputVertices` 256, `maxMeshOutputPrimitives` 256, `maxMeshOutputMemorySize` 32768, `maxMeshPayloadAndSharedMemorySize` 28672, `maxMeshOutputComponents` 128, `maxMeshWorkGroupTotalCount` 2^22, `maxMeshWorkGroupCount` (65535,65535,65535) | Vulkan, *Required Limits* table, and the limit definitions in *Limits* |
| Mesh output storage formula and primitive order | Vulkan, *Mesh Shading*, "Mesh Shader Output" and "Mesh Shader Primitive Ordering" |
| `OpSetMeshOutputsEXT`: before any `Output` write; undefined if an invocation executes it more than once or in non-uniform control flow; arguments from the first invocation of the workgroup | `SPV_EXT_mesh_shader`, "Modifications to the SPIR-V Specification" |
| Index array rules: `PrimitiveTriangleIndicesEXT` is a `uvec3` array sized `OutputPrimitivesEXT`, indexed in `[0, primitive count)`, and every value written must be in `[0, vertex count)` | `VUID-PrimitiveTriangleIndicesEXT-07053`..`07058`, `-12337` |
| `CullPrimitiveEXT`: a `bool` array sized `OutputPrimitivesEXT`, decorated `PerPrimitiveEXT`; `true` culls | `VUID-CullPrimitiveEXT-07034`..`07038`, `-10589`..`-10591` |
| `SubgroupId` and `LocalInvocationIndex` are valid in `MeshEXT`; `LocalInvocationIndex` is `z * sx * sy + y * sx + x`, with no stated tie to subgroup layout | `VUID-SubgroupId-04367`, `VUID-LocalInvocationIndex-04284`, *Built-In Variables* |
| `REQUIRE_FULL_SUBGROUPS` is valid on the mesh and task stages, needs `computeFullSubgroups` and an X size that is a multiple of the required subgroup size; a required size needs `subgroupSizeControl`, the stage in `requiredSubgroupSizeStages`, and a local size at most `requiredSubgroupSize * maxComputeWorkgroupSubgroups` | `VUID-VkPipelineShaderStageCreateInfo-flags-08988`, `-flags-02785`, `-pNext-02755`, `-02756`, `-02757` |
| Mesh pipelines carry no vertex, tessellation or geometry stage; mesh is a pre-rasterization stage | `VUID-vkCmdDrawMeshTasksEXT-stage-06480` (common mesh draw validity), *Drawing* |
| `vkCmdDrawMeshTasksIndirectEXT`, `vkCmdDrawMeshTasksIndirectCountEXT`, `VkDrawMeshTasksIndirectCommandEXT` (three `uint32_t`), stride a multiple of 4 and at least 12, count at most `maxDrawCount` and `maxDrawIndirectCount`, `drawIndirectCount` for the count form | `VUID-vkCmdDrawMeshTasksIndirectEXT-drawCount-07088`, `VUID-vkCmdDrawMeshTasksIndirectCountEXT-stride-07096`, `-maxDrawCount-07097`, `-countBuffer-02717`, `-None-04445` |
| D3D12: 128 threads per mesh group; 256 output vertices and 256 primitives; 32 KiB output; `SetMeshOutputCounts` once, in uniform flow, before any output write; no vertex stage; `DispatchMesh` group counts below 64k and a product at most 2^22; `ExecuteIndirect` with a `DISPATCH_MESH` argument of three `UINT`; `SV_CullPrimitive` is per primitive; no system-generated primitive id; pixel inputs link by semantic | D3D12 Mesh Shader specification: *Amplification shader and Mesh shader* limits, *SetMeshOutputCounts*, *Vertex Indices*, *Primitive Attributes*, *SV_CullPrimitive*, *CreatePipelineState*, *DispatchMesh*, *ExecuteIndirect*, *Signature Linkage* |
| `VK_EXT_mesh_shader` on lavapipe | Mesa 23.2.1 release notes, "New features": "VK_EXT_mesh_shader on lavapipe" |

### 3.1 What the public ISA guide does not say

This is the section a reviewer should read first. A search of the guide for
"mesh", "NGG", "edge flag", "cull" and "null primitive" finds nothing, and the
guide's primitive-shader text is two sentences (section 11.3). So the guide
does **not** state:

1. the bit layout of the word a lane exports to target 20 (how many bits each
   vertex index takes, where an edge flag or a cull bit sits);
2. the VGPR payload of a merged mesh wave (which register holds a group id);
3. what `ESVertCount` and `GSPrimCount` (SGPR 3, bits 7:0 and 15:8) hold when
   the stage is a mesh stage rather than a geometry stage;
4. which lane or wave sends the allocation request, or how many may;
5. how a mesh dispatch with a 2D or 3D group grid flattens its id.

The repository's decoder documentation (`crates/gfx10-spv/src/io.rs`, "Mesh
programs run as one NGG stage") states answers to items 1, 2 and 4: 9-bit
vertex indices at bits 0, 10 and 20, each with an edge flag above it, bit 31
culls, `param` entries with bit 7 set are per-primitive, the group id times the
group size is in `v5`, and one lane sends the counts with
`M0 = vertices | primitives << 12`. This RFC adopts that layout as the
**decoder's convention** and labels every use "decoder" rather than "AMD".
The suite census (shape only) agrees with the lane-*n*-exports-*n* part. It
cannot confirm the bit layout, and section 15 (O1) names the independent check.

## 4. The program, as the evidence and the text describe it

### 4.1 One program, one stage, one group

A mesh program is one wave program per wave of a thread group. The group is up
to 128 lanes: two wave64 waves or four wave32 waves. Every wave runs the same
code. The thread index inside the group is not delivered in a register; the
program computes it from the wave's index (SGPR 3 bits 27:24, section 3) and the
lane (`v_mbcnt_lo`/`v_mbcnt_hi`, the standard lane-index idiom already in S6b).
The group id is read from a VGPR as a uniform value (decoder, section 3.1).

### 4.2 The counts

The program requests space for `V` vertices and `P` primitives with
`s_sendmsg` message 9 and `M0 = V | P << 12` (guide, p. 129). The guide fixes
the field widths: `V` is 10 bits and `P` is 11 bits, so the request can name
more than the container's declared maxima, and the hardware's behaviour on that
is not stated. The program sends it from one wave (decoder). Exports before the
request are forbidden (guide, p. 100).

### 4.3 The exports

After the request, lane *n* with its EXEC bit set exports, in any order:

| Export | Target | Meaning | Source |
|---|---|---|---|
| `exp pos0` | 12 | vertex *n* position, `x y z w` | guide Table 106 |
| `exp param<k>` | 32+k | vertex *n* output `k`, `x y z w` | guide Table 106 |
| `exp prim` | 20 | primitive *n* index word | guide Table 106 (the target); **decoder** (the word) |

The census: lane *n* exports vertex *n* and primitive *n*; no `param` entry
has the per-primitive bit set. Exports of one type complete in order and of
different types may complete in any order (p. 100); that is all the ordering
there is, and section 5.8 shows it needs no barrier in SPIR-V.

**D6 (public text silent, provisional).** The index word's layout is the
decoder's: `index_k = (word >> (10 * k)) & 0x1FF` for `k` in 0..3, edge flag
`k` at bit `10 * k + 9` (ignored, section 14), bit 31 set means cull. The
translator emits exactly this and nothing the layout does not define. The
independent check is O1.

## 5. Translation

### 5.1 The stage, the group and the module shape (D1)

`Stage` gains `Mesh` (`ExecutionModel` `MeshEXT` = 5365). A mesh module is
SPIR-V 1.6, as every module the backend emits (`VERSION` in `spirv/mod.rs`),
which satisfies `SPV_EXT_mesh_shader`'s 1.4 floor.

| Item | Value |
|---|---|
| Extension, capability | `OpExtension "SPV_EXT_mesh_shader"`, `MeshShadingEXT`, plus `Shader`; `GroupNonUniform*` only in wave-state mode (section 5.2) |
| Execution modes | `LocalSize(g, 1, 1)` with `g` the container's group size, `OutputVertices(Vmax)`, `OutputPrimitivesEXT(Pmax)`, `OutputTrianglesEXT` |
| Per-vertex outputs | `Position` in a `Block` array of `Vmax`; one `vec4` array of `Vmax` per exported `param<k>`, `Location k` (section 8) |
| Per-primitive outputs | `PrimitiveTriangleIndicesEXT`: `uvec3[Pmax]`; `CullPrimitiveEXT`: `bool[Pmax]` with `PerPrimitiveEXT` |
| Inputs | `LocalInvocationIndex`, `WorkgroupId`, `NumWorkgroups`; `SubgroupId` and `SubgroupLocalInvocationId` in wave-state mode |
| Shared | at most one `Workgroup` word for the multi-wave allocation (section 5.4), and (S8d) one flat `Workgroup` array for the program's LDS allocation (section 5.9) |

`g`, `Vmax` and `Pmax` come from the container (D3D12's `numthreads`,
`out vertices`, `out indices`), passed in a `MeshShape` the adapter fills; the
translator does not derive them from the code. The evidence shows
`g = 128`, `Vmax = Pmax = 128`. Vulkan's floors cover them with room
(`maxMeshWorkGroupInvocations` 128, `maxMeshOutputVertices` and
`maxMeshOutputPrimitives` 256), and D3D12's own ceilings (128 threads, 256
and 256) are the same numbers, so any D3D12-valid shape is expressible on any
conformant device. What can still fail is the output memory formula (section
7.3), which depends on how many parameters a program exports.

### 5.2 Lane, wave and the thread index (D2)

Define, once, for every mesh module:

```text
thread_index(invocation) = wave_index * W + lane
```

with `W` the program's wave width (64 for wave64, else 32). The program reads
its own index through SGPR 3 and `v_mbcnt`; every export slot below is
`thread_index`, because the hardware places lane *n* of wave *w* at slot
`w * W + n` (decoder; the census's lane-*n*-exports-*n* shape).

Two ways to source `wave_index` and `lane`, chosen per module:

**Lane-local mode (the default).** The waves are virtual:

```text
wave_index = LocalInvocationIndex / W        (the value the program sees in s3[27:24])
lane       = LocalInvocationIndex % W        (what v_mbcnt with the all-ones mask yields)
thread_index = LocalInvocationIndex
```

No subgroup is involved, so the module runs at whatever subgroup size the
device picks, lavapipe's 8 included. It is exact for a program in which no
instruction decides for a whole wave: `v_mbcnt` with the inline all-ones
mask is the lane index, and a scalar branch on the wave index is uniform per
virtual wave because the wave index is. It is the shape RFC 0006 calls
lane-local. `LocalInvocationIndex` is used because Vulkan ties it to nothing
about subgroups (section 3), so `SubgroupId * W + SubgroupLocalInvocationId`
is not guaranteed to equal it, and a module that mixed the two would put a
lane's vertex in one slot and its index in another.

**Wave-state mode.** If the program has a whole-wave decision (a ballot, an EXEC
branch such as `s_cbranch_execz`, `v_readlane`, DPP, `v_mbcnt` of a real mask:
the RFC 0006 classification, unchanged), the waves are real:

```text
wave_index   = SubgroupId
lane         = SubgroupLocalInvocationId
thread_index = SubgroupId * W + SubgroupLocalInvocationId
```

The pipeline then requests `requiredSubgroupSize = W` and
`REQUIRE_FULL_SUBGROUPS` (valid on the mesh stage, section 3), which makes
`thread_index` a bijection onto `[0, g)` when `g` is a multiple of `W`. A group
size that is not a multiple of `W` in wave-state mode is refused by name
(`mesh group size`). The decision between the modes is the RFC 0006
classification of the program, computed once; the module reports it in
`SpirvModule::required_subgroup_size` exactly as a compute module does, and the
host carries it (section 7.1).

What is the same in both modes: the export slot is `thread_index`, the
program's index is `thread_index`, so a program that exports lane *n* to slot
*n* is exact whichever way the invocations are laid out.

**The `s3` read.** The program's only accepted consumers of
`Input::MergedWaveInfo` are the instructions that isolate bits 27:24 (a bit
field extract, or a shift and mask, of the whole word). Any other use (a
compare against the whole word, a read of the vertex or primitive count
fields, `TGsize`) is refused by name (`mesh wave info field`). Section 3.1
item 3 is why: the guide does not say what those fields hold for a mesh
dispatch, so the module would have to invent them.

### 5.3 The group id (D3)

`Input::MeshGroup` is `flat * g`, where

```text
flat = WorkgroupId.x
     + WorkgroupId.y * NumWorkgroups.x
     + WorkgroupId.z * NumWorkgroups.x * NumWorkgroups.y
```

For the dominant `DispatchMesh(n, 1, 1)` this is exactly `WorkgroupId.x`. For a
2D or 3D grid the flattening order is **the decoder's assumption and not in any
public text** (section 3.1 item 5); it is x-fastest, the order D3D12 and Vulkan
both launch groups in. The slice demo (section 12.1) exercises a 2D grid and
checks the flattened value, which proves the module does what this paragraph
says and nothing about whether the console does. O2 records that.

### 5.4 The allocation request (D4)

The Vulkan rule is that `OpSetMeshOutputsEXT` executes once per invocation, in
control flow uniform across the workgroup, before any `Output` write
(section 3). The console rule is that one wave sends the request, usually
under a test on the wave index, and the other waves' exports wait for it.

**Single-wave group** (`g <= W`): the send is a scalar instruction every
invocation of the one wave executes. The translator emits
`OpSetMeshOutputsEXT(V', P')` at the send, where

```text
V' = min((M0 >>  0) & 0x3FF, Vmax)
P' = min((M0 >> 12) & 0x7FF, Pmax)
if V' == 0 then P' = 0
```

The last line is the translator's too: every index written to a primitive must be
below the vertex count (`VUID-PrimitiveTriangleIndicesEXT-12337`), even for a
culled primitive, and with no vertices no index is valid, so a request for
primitives without vertices is an empty mesh. Both `OpSetMeshOutputsEXT`
operands, the initialisation loop and every guard below use this `P'`.

The clamp is the translator's: the guide leaves an over-large request
undefined, and `OpSetMeshOutputsEXT` with a count above the declared maximum is
invalid (section 3).

**Multi-wave group, the join form.** A send under a wave-index test is not
uniform across the workgroup, so it cannot hold the `OpSetMeshOutputsEXT`.
The translator instead:

1. at the send site, lets the one invocation with `lane == 0` store the
   pre-clamp `M0` into a single `Workgroup` word. The site is reached only by
   the sending wave, so the publisher is that wave's first lane, never
   `thread_index == 0` (which is in wave zero and would never reach a send
   guarded by, say, `wave_index == 1`). The accepted shapes below guarantee the
   whole sending wave reaches the site, so lane 0 of that wave is always one of
   the invocations that does;
2. at the **join**, the first block after the guarded region that every
   invocation of the group reaches, emits `OpControlBarrier` (scope
   `Workgroup`, memory semantics `AcquireRelease | WorkgroupMemory`), loads
   the word, computes `V'` and `P'` as above and emits
   `OpSetMeshOutputsEXT(V', P')`.

The join is where the console's hardware wait sits implicitly (exports stall
until the allocation is granted, p. 98). The module makes the wait explicit
with the barrier. The Workgroup word counts against
`maxMeshPayloadAndSharedMemorySize` (4 bytes of 28,672 at the floor).

Accepted shapes: exactly one static `s_sendmsg` of message 9 in the program;
in a multi-wave group its block is guarded by an equality of the wave-index
field with a constant `c` below the wave count (so exactly one wave sends, and
the condition is uniform across that wave because the wave index is); in a
single-wave group it is unconditional; every export dominated by the join. A
multi-wave send that is unconditional, or guarded by a range or inequality that
selects several waves, is refused, because each sending wave would carry its own
`M0` and the guide does not say which counts win.

**Multi-wave group, the late form (#362).** The sending wave may instead be
elected by a later guard block `G` (the send block `S`'s only predecessor):
`G` ends in `s_cbranch_execz`/`execnz` to `S` and to the join `J`, the
non-empty-EXEC path is `S`, `S` jumps to `J`, `J`'s only predecessors are
`G` and `S`, none of the three is in a loop, and `J` lies on every path
from the entry block to the end of the program (the reachability test
`mesh barrier placement` uses): a prefix guard on the wave index that lets
whole waves skip the guard and the join would execute the join's barrier
and counts set in only some waves. The EXEC the branch tests
is the old EXEC anded with a thread-index equality: `v_cmpx_eq_u32` of the
thread index (the lane within the wave -- in wave64 the completed
`v_mbcnt_lo`/`hi` count, never the low count alone -- plus the wave base:
the wave field shifted left by `log2 W`, or the masked field shifted down
by `24 - log2 W`, the same value; every vector step of that computation
under an EXEC proven true for every lane and carrying no value-changing
modifier -- SDWA, DPP, neg/abs, clamp, omod or opsel -- the feeding
compare likewise) with an inline constant `c`, or that compare into a mask
and an `s_and_saveexec` of it, with the EXEC before the compare proven true
for every lane and `c` a thread the group has. The compare then holds for
exactly the one lane with thread index `c`, so the ballot is non-empty in
exactly that lane's wave: that wave alone reaches `S` and lane 0 of it
publishes `M0` exactly as above, and every other wave reaches `J` directly.
A lane-only predicate (one lane in every wave), a range or inequality, a
constant no thread has, and an EXEC not proven full are all
`mesh alloc request placement`, because the elected wave cannot be proven
to be exactly one, or exactly one at all. Between the send and `J` the arm
may hold a channel-less `exp pos0` (which stores nothing and is dropped)
and one single-dword `exp prim`: that lane's word is snapshotted into a
second `Workgroup` word under the EXEC in force in `S` (the elected lane
alone) and replayed at `J`, after the barrier, the counts set and the
slot initialisation, under `thread_index == c` and `c < P'`, with section
5.6's decode and cull rule. Any other arm export - a channelled position
or parameter export, or a second primitive export - is `mesh arm export`,
and every export outside `S` must be dominated by `J`
(`mesh export before alloc request` otherwise), exactly as in the entry
form. Prefix guards before `G` (scalar branches, EXEC-greater regions
restored from a saved EXEC, lane-mask chains) are accepted precisely when
every invocation still reaches `G` and `J` and the EXEC at `G` is still
provable full by those rules; a wave-index prefix branch past the join is
`mesh alloc request placement`. The late form is wave-state (its
empty-EXEC branch is a whole-wave decision): the module reports
`required_subgroup_size = Some(W)` and the caller must pass it as
`MeshPipelineDescEx::subgroup_size`.

**Multi-wave group, the B form (#378, section 12.11).** The send block may
instead end in a wave-uniform branch (`s_cbranch_vccnz`/`vccz`/`scc0`/`scc1`)
whose targets are the join `J` and one arm block `B` (sole predecessor the
send block, jumping to `J`; `J`'s predecessors exactly guard, send and arm;
neither send nor arm writes EXEC; `J` holds the program's own `s_barrier`
and is on every path, none in a loop). The arm is send plus `B`: `S` stores
`value = valid = 0` under `thread == c`, `B`'s single `s_barrier` is dropped
(outside loops, with no LDS/GDS or buffer/flat/image/scalar/scratch load,
store or atomic in any block reachable from the guard, else
`mesh barrier placement`), `B` stores the primitive word then `valid = 1`
under `thread == c` into the snapshot word reusing #362's `arm_shared` plus
one new `Workgroup` word `valid`, and the join replays after the counts are
set and slots initialised under `valid && thread == c && c < P'`, the value
load inside that guard. A primitive export in `S` of this shape, or an arm
export whose EXEC is not the branch EXEC, is `mesh arm export`. Everything
else is refused by name:

| Shape | Refusal |
|---|---|
| no send, or more than one static send | `mesh alloc request missing`, `mesh alloc request twice` |
| a send under any other condition, inside a loop, or after a divergent region | `mesh alloc request placement` |
| an export reachable without passing the join | `mesh export before alloc request` |
| an arm export of the late form that is not the channel-less position export or the one single-dword primitive export | `mesh arm export` |
| any other `s_sendmsg` message | `mesh message` |

After the counts are set, every invocation initialises the primitive slots it
owns as culled with indices `(0, 0, 0)` (D6's initialisation), with a strided
loop that covers `[0, P')` whatever the group size `g`:

```text
for (i = thread_index; i < P'; i += g)       // i, the slot; g, LocalSize.x
    PrimitiveTriangleIndicesEXT[i] = (0, 0, 0);  CullPrimitiveEXT[i] = true;
```

When `P' <= g` the loop body runs at most once per invocation; when `P' > g` (a
permitted 64-invocation group allocating 128 primitives) invocation *n*
initialises slots *n* and *n + g*. Each slot has exactly one initialising
invocation, and a program export can only target slot `thread_index < g`, which
is the slot that same invocation initialised first, so the initialisation and
the export are ordered by program order within one invocation and need no
barrier. A slot at or beyond `g` can never be exported by the program (the
export slot is the thread index) and stays culled. A primitive slot is
therefore always defined: either the program's export overwrote it, or it is
culled. A vertex slot the program never exports is
**not** initialised: D3D12 leaves it undefined, a culled or unreferenced
vertex costs nothing, and an initialisation would write `V' * 16` bytes per
group for no program in the evidence (O4 records the choice).

### 5.5 Position and parameter exports (D5)

`exp pos0` becomes, for the invocation with thread index `n`, under the lane's
EXEC bit and `n < V'`:

```text
MeshVertices[n].Position = (x, y, z, w)        // flip_y negates y, as emit_vertex_root
```

`exp param<k>` becomes the same write into the `Location k` array. Channels the
export does not enable are not written; a channel never exported is undefined,
as for the vertex stage today. The guard `n < V'` is a translator rule: an
array index outside `[0, V')` is undefined in Vulkan (`VUID-...-07057` is the
primitive form; the vertex arrays follow the same rule), and the hardware's
behaviour on an export past the allocation is not stated. The translator
chooses to drop it.

`compressed` (f16 pair) exports and unconfigured `pos1`-`pos3` are refused by name
(`mesh export target`, `mesh compressed export`), as the vertex stage refuses
them. Since #456, `emit_mesh_root_with` also honours `ParamWidths::with_position_outputs`
for per-vertex `exp pos1..pos3` (`PointSize`, `ClipDistance[M]`, `CullDistance[N]`
appended as optional members to `position_block` with `OpTypeArray` deduplication
when `M == N`, and zero-fill / `init_fn` entry zero-init for partial `EN` writes;
`Layer`/`ViewportIndex`/`PackedLayerViewport` refuse upfront as `"mesh output semantic"`
because `MeshEXT` requires `PerPrimitiveEXT`, and late-form send-arm `pos1..3`
exports stay `"mesh arm export"`). [RFC 0015](0015-16-bit-shader-io.md) designs the 16-bit parameter
export over the same `Location k` rows (a half row is four widened halves in one
`vec4<f32>`); since #330 `emit_mesh_root_with` takes the caller's `ParamWidths`
and reuses its lowering (section 12.7), and the refusal has narrowed to a
compressed export on a row that is not a half row, on `pos0` or on `prim`. `VertexOptions { flip_y }` is reused unchanged as a field of
`MeshOptions`, with the same caller obligations the vertex stage has (winding
and the Y inversion are the pipeline description's business).

### 5.6 The primitive export and culling (D6)

`exp prim` becomes, for thread index `n`, under EXEC and `n < P'`:

```text
i0 = (word >>  0) & 0x1FF
i1 = (word >> 10) & 0x1FF
i2 = (word >> 20) & 0x1FF
cull = (word >> 31) != 0  ||  max(i0, i1, i2) >= V'
PrimitiveTriangleIndicesEXT[n] = cull ? (0, 0, 0) : (i0, i1, i2)
CullPrimitiveEXT[n]            = cull
```

The `max(...) >= V'` term is the translator's: Vulkan requires every index
written to be below the vertex count (`VUID-PrimitiveTriangleIndicesEXT-12337`),
the hardware's behaviour for an index past the allocation is not stated, and a
culled primitive is the one outcome that is both valid and unsurprising. The
written index is `(0, 0, 0)` when culled so the array holds a valid value even
for a culled primitive; that index is below the vertex count because a culled
write happens only under `n < P'`, and `P'` is 0 whenever `V'` is 0 (section
5.4), so no primitive index is ever written without a vertex to refer to.

A lane whose EXEC bit is clear writes nothing; its slot keeps the culled
initialisation of section 5.4. A lane that exports twice overwrites, in
program order, which is the order the guide gives same-type exports (p. 100).

### 5.7 EXEC, ordering and `done`

The export instructions are predicated by EXEC exactly as the vertex and
fragment exports are. The `done` bit and `vm` have no SPIR-V meaning and are
ignored. Because every export is a write to a distinct output array and the
only ordering the hardware gives is per type, no barrier or memory ordering is
needed between exports; the single `OpControlBarrier` of the join form exists
for the allocation, not for the exports. The fixed-function stage that follows
reads the arrays after the workgroup finishes (Vulkan, *Mesh Shader Primitive
Ordering*: primitives of one workgroup reach later stages in index order, low to
high, which is the order the console's primitive *n* implies, so blending order
is preserved).

### 5.8 Output memory

Vulkan counts all output built-ins and custom attributes against
`maxMeshOutputMemorySize` with a formula (section 3). For the shapes the
translator emits, with `Lc` the count of exported `param` locations,
`n_v = 4 * Lc + 4` (the position) and `n_p = 1` (the cull bool):

```text
(n_v) * 4 * align(Vmax, gv) + (n_p) * 4 * align(Pmax, gp)  <=  maxMeshOutputMemorySize
```

At `Vmax = Pmax = 128` with granularity 1 and the 32,768-byte floor this admits
`Lc = 14` (`60 * 4 * 128 + 4 * 128 = 31,232`) and refuses 15. D3D12's budget is
the same 32 KiB, but it does not charge the cull flag (it "does not consume
signature space"), so a D3D12 shader at the exact edge (a position and 15
four-component parameters at 128 vertices) fits D3D12 and not Vulkan. That is
risk R3. The host refuses a module over the bound by name (section 7.3) and
the translator can later omit the cull array for a program that provably never
sets bit 31 (a deferred optimisation, section 14).

### 5.9 LDS and barriers (D8)

S8d (section 12.9) lowers both the way compute does (RFC 0007): the program's
`ds_*` accesses go through the one `Workgroup` array of `ceil(lds_bytes / 4)`
dwords, with the same guarded helpers, and one `s_barrier` is one
`OpControlBarrier` (Workgroup, Workgroup, `AcquireRelease | WorkgroupMemory`)
in place. `lds_bytes` is the container's allocation (`MeshShape::lds_bytes`, 0
for none), capped at the console's 64 KiB as compute is. The device's bound is
smaller, `maxMeshSharedMemorySize` (floor 28,672 bytes, D3D12's 28 KiB, which the
guide's 64 kB LDS exceeds, so the console's size is not the limit), and counts
the 4 bytes of the join form's word too, so it is the host that checks it
(section 7.3 row 7b, `mesh shared memory`), against the `Workgroup` bytes the
module declares. Vertex and fragment programs still refuse both
(`lds in non-compute stage`, `barrier in non-compute stage`).

A barrier waits for every wave of the group, so in a group of several waves it
must execute exactly once per invocation. In a group of one wave it is
reached whatever the control flow (a one-wave group is one subgroup in
wave-state mode, and its scalar branches are uniform in lane-local mode), so
every invocation runs it the same number of times and it is accepted anywhere,
loops included. In a group of several waves the translator accepts a barrier
only in a block that lies on every path from the entry block to the end of the
program **and** outside every loop body (`cfg::Plan::loops`), so no wave-index
test, in the send block of the join form or after it, lets one wave skip it,
and no loop condition on the wave index lets one wave run it a different
number of times than another; any other placement is
`mesh barrier placement`. Post-dominance alone would not suffice: a do-while
loop whose header holds the barrier is on every path, yet a condition on the
wave index iterates it once for one wave and twice for another, which is an
invalid barrier (and can hang). A barrier behind a branch is therefore
accepted only at the branch's merge, where every wave arrives; inside one arm
it is refused, and in a multi-wave loop body it is refused outright. This is
stricter than compute, which accepts a loop barrier (the ISA's
whole-workgroup uniformity rule is not re-checked there, CONTRIBUTING.md): in the
mesh stage the virtual waves make a wave-dependent trip count expressible in
an ordinary scalar test (section 5.2), so the translator refuses it rather
than emit a module that can hang.

### 5.10 The entry point

```text
emit_mesh_root(program, io, root, bindings, shape: MeshShape, options: MeshOptions)
    -> Result<SpirvModule, ShaderError>
```

`MeshShape { group_size, max_vertices, max_primitives, lds_bytes }` comes from the
container; `MeshOptions { flip_y }` is `VertexOptions`' field. The root block
and user-SGPR bindings are RFC 0008's, unchanged. The returned
`SpirvModule` carries `required_subgroup_size` (RFC 0006 section 4.6): `None`
in lane-local mode, `Some(W)` in wave-state mode. A mesh module needs a new
`SpirvModule` field for nothing else.

## 6. Refusals the translator adds

Every name is stable (a `ShaderError::Unsupported { what }` string) and pinned by
a unit test. Existing names are not repeated.

| Name | Raised when | Slice |
|---|---|---|
| `mesh output topology` | the container's topology is not triangles | S8a |
| `mesh group size` | `g` is 0, above 256, or (wave-state mode) not a multiple of `W` | S8a, S8c |
| `mesh alloc request missing` / `twice` / `placement` | section 5.4 | S8a, S8b |
| `mesh export before alloc request` | an export not dominated by the join | S8a |
| `mesh arm export` | a late-form arm export that is neither the channel-less `pos0` nor the one single-dword `prim` between the send and the join (section 5.4) | #362 |
| `mesh message` | an `s_sendmsg` of any message but 9 | S8a |
| `mesh wave info field` | a read of `s3` other than bits 27:24 | S8a |
| `mesh export target` | an export target other than `pos0`, `param<k>`, `prim`, or an unallocated/default-off `pos1`-`pos3` | S8a, narrowed by #456 |
| `mesh output semantic` | unsupported, gapped, duplicate, over-limit, or per-vertex `Layer`/`ViewportIndex`/`PackedLayerViewport` in `PositionOutputs` | #456 |
| `mesh compressed export` | `compr` on a mesh export, except to a parameter row the caller declared a half row (`emit_mesh_root_with`, section 12.7) | S8a, narrowed by #330 |
| `16-bit row dword`, `compressed export enable` | a plain export of dword 2 or 3 of a half row, a compressed export that enables one half of a VGPR pair (RFC 0015 section 11) | #330 |
| `split half row`, `split half row conflict` | a plain export of dwords 2 or 3 to a split row whose pair is not two half rows, and any direct export to a split row's second `Location` (RFC 0015 section 13.6) | #363 |
| `mesh per-primitive attribute` | a `param` export with the per-primitive bit (decoder) | S8a |
| `lds in mesh stage`, `barrier in mesh stage` | retired by S8d: `ds_*` and `s_barrier` lower as in compute (section 5.9). A `ds_*` with no allocation, or an allocation above 64 KiB, is `lds size`, as in compute | S8a, retired by S8d |
| `mesh barrier placement` | in a group of several waves, an `s_barrier` in a block that is not on every path of the program (the send block of the join form, or behind a branch some wave does not take) or in any loop body (a wave-index loop condition can run it a different number of times per wave; section 5.9) | S8d |
| `mesh lane index mask` | retired by S8c: a `v_mbcnt` of a mask other than the all-ones constant is a whole-wave decision, so the program is wave-state (section 12.8) | S8a, retired by S8c |
| `mesh output counts` | the container's `Vmax` or `Pmax` is 0 or above 256 | S8a |
| `mesh multi-wave group` | `g` is more than one wave (raised by S8a, retired by S8b: a group of several waves takes the join form, and a send that is not one wave-index equality is `mesh alloc request placement`) | S8a |
| `mesh stage`, `mesh input in non-mesh stage` | `emit` or `emit_io` given `Stage::Mesh`; `Input::MeshGroup` or `Input::MergedWaveInfo` in a module of another stage | S8a |
| `mesh wave state` | retired by S8c: a ballot, `v_readfirstlane`/`v_readlane`, `s_cbranch_execz/execnz`/`vccz/vccnz`, DPP, `ds_swizzle`/`ds_bpermute`, lane-bool `s_wqm` (#449), and a real-mask `v_mbcnt` select wave-state mode (section 12.8). Vertex lane-bool `s_wqm` stays `wqm in non-fragment stage` | S8a, retired by S8c |

The census run after S8a reports, per name, a count of records (never names),
which settles O3 (how many programs take the join form, how many are
wave-state) and shows which refusal dominates.

## 7. The host

### 7.1 API growth (D9)

RFC 0009 section 4.3 landed `create_mesh_pipeline(&MeshPipelineDesc)` and
`draw_mesh_tasks(list, DispatchArgs)`. They keep their names and signatures:
the issue text's suggested `dispatch_mesh` names were illustrative, and a
rename would break the pinned list in `tests/growth.rs`.

The subgroup-size carrier is the one real gap. A wave-state mesh module needs an
exact subgroup size (section 5.2), `ComputePipelineDesc` carries it in
`subgroup_size` (#238), and `MeshPipelineDesc` has public fields and no
constructor, so adding a field is a signature change (RFC 0009 section 2.4).
The decision is the RFC 0012 SX1 precedent:

```rust
pub struct MeshPipelineDescEx<'a> {
    pub base: MeshPipelineDesc<'a>,
    /// Exact subgroup size for the mesh stage, or `None` for the device default.
    pub subgroup_size: Option<u32>,
}
fn create_mesh_pipeline_ex(&self, desc: &MeshPipelineDescEx<'_>) -> GpuResult<GraphicsPipelineId>
```

with `const fn new(base)` and `with_subgroup_size`, mirroring
`ComputePipelineDesc`. The default answers `Unsupported("mesh shaders")`.
`VkHost` implements `create_mesh_pipeline` as `create_mesh_pipeline_ex` with
`None`. Deriving the size from the module is not possible (the module says
"needs exact width", not which one) and a side channel would be a hidden
argument.

One new draw method completes the group:

```rust
fn draw_mesh_tasks_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()>
```

It reuses `IndirectArgs` as the indirect draws do (RFC 0009 section 4.1),
with a record of `IndirectArgs::MESH_RECORD_BYTES = 12` (three `u32`:
`groupCountX`, `groupCountY`, `groupCountZ`; the same layout as
`VkDrawMeshTasksIndirectCommandEXT` and D3D12's `D3D12_DISPATCH_MESH_ARGUMENTS`)
and a constructor `IndirectArgs::mesh_draws(address, count)`. `count_address`
and `stride` keep their meaning (`count_address` is `vkCmdDrawMeshTasksIndirectCountEXT`'s
`countBuffer` and `D3D12`'s `pCountBuffer`, both "the smaller of the stored
count and `count`"). The default answers `Unsupported("mesh shaders")`: the
method belongs to the mesh group (RFC 0009 section 2.2). A host with
`mesh_shaders` and without `indirect_draws` answers `Unsupported("indirect
draws")` for it.

No new `Features` field: `mesh_shaders` already exists, and the subgroup-size
check is per pipeline (section 7.3). `MockHost` implements none of it. The
trace recorder forwards both new methods as it forwards the two landed ones.
`docs/architecture.md` section 3.1 and `tests/growth.rs` count 24 default methods
at the time of writing (RFC 0013's HR1 raised it from 23); H1 adds two and makes
it 26, updating both.

### 7.2 Device bring-up and the gate (D10)

`Context` gains an optional `VK_EXT_mesh_shader` request following the
maintenance5 and custom-border pattern: query the extension list, query
`VkPhysicalDeviceMeshShaderFeaturesEXT` into one set of structs, enable from a
fresh one flag by flag (RFC 0002's bring-up lesson). It enables `meshShader` and
**not** `taskShader`, `multiviewMeshShader`, `primitiveFragmentShadingRateMeshShader`
or `meshShaderQueries` (D12; nothing in the evidence needs them). It records
`VkPhysicalDeviceMeshShaderPropertiesEXT` as a `MeshLimits` value.

`Features::mesh_shaders` is true when (and, per `CONTRIBUTING.md`, it turns true only
in the slice that implements the methods it covers: H3, which lands
`create_mesh_pipeline[_ex]`, `draw_mesh_tasks` and `draw_mesh_tasks_indirect`
together; H2 reads the same conditions into a host-specific `VkHost::mesh_limits()`
that `probe` prints, and leaves the flag false):

- the extension is offered and `meshShader` is reported;
- `maxMeshWorkGroupInvocations >= 128`, `maxMeshWorkGroupSize[0] >= 128`,
  `maxMeshOutputVertices >= 128` and `maxMeshOutputPrimitives >= 128` (always
  true on a conformant device, because the floors are 128 and 256; the check
  exists so a non-conformant report cannot enable a path that would fail
  later);
- the mesh bit can join the device's graphics stage sets (below).

What the two devices of this project report (a `vulkaninfo` run on 2026-12-08):

| | AMD RX 7900 XT/XTX (RDNA3) (RX 7900 XT, AMD proprietary driver 26.11.2, Vulkan 1.4.359) | Lavapipe (Mesa 26.2.4, LLVM 22.1.2, Ubuntu 26.04 in WSL2, the CI image) |
|---|---|---|
| `VK_EXT_mesh_shader` | yes | yes |
| `meshShader`, `taskShader` | true, true | true, true |
| `multiviewMeshShader`, `meshShaderQueries` | true, false | false, (not reported) |
| `maxMeshWorkGroupInvocations` | 256 | 1024 |
| `maxMeshWorkGroupSize` | 256, 256, 256 | 1024, 1024, 1024 |
| `maxMeshOutputVertices`, `maxMeshOutputPrimitives` | 256, 256 | 256, 256 |
| `maxMeshOutputMemorySize` | 32768 | 32768 |
| `maxMeshPayloadAndSharedMemorySize` | 32768 | 45056 |
| `maxMeshOutputComponents` | 128 | 128 |
| `meshOutputPerVertexGranularity`, `...PerPrimitive...` | 1, 1 | 1, 1 |
| `maxPreferredMeshWorkGroupInvocations` | 256 | 128 |
| `maxMeshWorkGroupCount`, `maxMeshWorkGroupTotalCount` | 65535 each, 67,107,840 | 65536 each |
| `prefersLocalInvocationVertexOutput`, `...Primitive...` | true, true | true, true |
| `prefersCompactVertexOutput`, `...Primitive...` | true, true | true, false |
| default, min, max subgroup size | 64, 32, 64 | 8, 8, 8 |
| `requiredSubgroupSizeStages` | fragment, compute, task, **mesh** | fragment, compute (**no mesh**) |
| `subgroupSizeControl`, `computeFullSubgroups` | true, true (S8c's demo creates the mesh pipeline with `REQUIRE_FULL_SUBGROUPS` and a required size of 64) | true, (unread: the mesh stage's absence from `requiredSubgroupSizeStages` refuses first) |
| `drawIndirectCount`, `multiDrawIndirect` | true, true | true, true |

`maxPreferredMeshWorkGroupInvocations` is a performance hint (Vulkan: "the
maximum ... preferred ... for optimal performance"), not a limit. The 128-lane
group is within it on both devices, and a device whose preferred value is below
128 still runs the group; the host does not refuse on it and does not report it
in `Features` (a numeric hint with no caller). `prefersLocalInvocationVertexOutput`
is true on both: writing vertex *n* from invocation *n* is the fast path, and
lane-local mode's `thread_index = LocalInvocationIndex` is exactly that.

`ROOT_STAGES` and the texture set's `STAGES` (both `VERTEX | FRAGMENT |
COMPUTE`) gain `MESH_BIT_EXT` when the feature is enabled, so they become values
chosen at device creation rather than constants. A stage bit the device did not
enable is invalid in a layout, which is why the change waits for H2.

### 7.3 `create_mesh_pipeline[_ex]` (D10, D12)

The checks, in order, each a stable name:

| # | Check | Refusal |
|---:|---|---|
| 1 | `Features::mesh_shaders` | `Unsupported("mesh shaders")` |
| 2 | `desc.task` is `Some` | `Unsupported("task shaders")` |
| 3 | `mesh.stage != Mesh` or `fragment.stage != Fragment` | `InvalidArgument("mesh pipeline stages")` |
| 4 | the module is not SPIR-V, or does not scan as `MeshEXT` with `OutputTrianglesEXT`, `OutputVertices` and `OutputPrimitivesEXT` | `Unsupported("mesh shader module")` |
| 5 | `LocalSize` product above `maxMeshWorkGroupInvocations` or a component above `maxMeshWorkGroupSize` | `Unsupported("mesh workgroup size")` |
| 6 | `OutputVertices` or `OutputPrimitivesEXT` above the limit | `Unsupported("mesh output counts")` |
| 7 | the output-memory bound of section 5.8 above `maxMeshOutputMemorySize` for the shapes the scan recognises | `Unsupported("mesh output memory")` |
| 7b | the `Workgroup` bytes the module declares on the entry point (the join form's word included) above `maxMeshSharedMemorySize` or `maxMeshPayloadAndSharedMemorySize` (no task stage, so no payload) | `Unsupported("mesh shared memory")` |
| 8 | `subgroup_size` is `Some(s)` and `s` is not a power of two in `[minSubgroupSize, maxSubgroupSize]`, or `subgroupSizeControl` is off, or the mesh stage is not in `requiredSubgroupSizeStages`, or `computeFullSubgroups` is off, or the group size is not a multiple of `s`, or it exceeds `s * maxComputeWorkgroupSubgroups` | `Unsupported("mesh subgroup size")` |
| 9 | the fragment stage's own checks (RFC 0011's fragment-output scan and variants) | as for `create_graphics_pipeline` |

Rows 5 and 6 are Vulkan's `VUID`s (section 3) made earlier, by name, before the
driver sees the module. The scan is the existing SPIR-V pass of `vkhost/shaders.rs`
extended to the `MeshEXT` execution model (5365), `LocalSize`/`LocalSizeId`,
`OutputVertices`, `OutputPrimitivesEXT` and `OutputTrianglesEXT`, and the
subgroup-operation capabilities it already collects. Row 8 is RFC 0006
section 4.6's check with the mesh stage as the stage; a wave-state module that
cannot get its width is refused, never split (RFC 0006 section 4.7). The result
is a `GraphicsPipelineId` with a `mesh: bool` in the pipeline record, so
`bind_graphics_pipeline` and `destroy_graphics_pipeline` cover it unchanged.
The Vulkan pipeline has `MESH` and `FRAGMENT` stages, no vertex-input or
input-assembly state, dynamic rendering state as for any graphics pipeline, and
`REQUIRE_FULL_SUBGROUPS` plus the required-size chain on the mesh stage when
`subgroup_size` is `Some`.

### 7.4 `draw_mesh_tasks`

Checks, each a stable name, in order: the list is a graphics list inside a
render pass with a bound pipeline (the existing `check_graphics_target`
rules); the pipeline is a mesh pipeline (`InvalidArgument("mesh draw on a vertex
pipeline")`); a vertex pipeline draw on a mesh pipeline answers
`InvalidArgument("vertex draw on a mesh pipeline")` in the existing `draw*`
paths; a zero count is `InvalidArgument("zero mesh dispatch")` (as `zero
dispatch`); each count above `maxMeshWorkGroupCount[i]`, or the product above
`maxMeshWorkGroupTotalCount`, is `Unsupported("mesh group count")` (as
`dispatch group count`); then the existing unbound-table and texture-set
checks. Vertex buffers bound on the list are legal and unused, as D3D12 disables
input assembly for a mesh pipeline. The command is `vkCmdDrawMeshTasksEXT`.

The D3D12 limits (each count below 64k, product at most 2^22) equal Vulkan's
floors (65535 each, 2^22), so a D3D12-valid `DispatchMesh` is valid on every
conformant device; the check matters for devices whose limit is smaller than the
floor, which conformance forbids, and for the counts a caller computes.

### 7.5 `draw_mesh_tasks_indirect` and count buffers

`check_draw_indirect` already validates alignment, stride, usage, range and the
count form for `DrawArgs` and `DrawIndexedArgs`. The mesh form is the same plan
with `record_bytes = 12` and no vertex or index state:

- `args.address % 4 != 0` is `InvalidArgument("indirect draw address alignment")`,
  `stride < 12` or `stride % 4 != 0` the stride names, `count_address % 4 != 0`
  the count alignment name, all existing strings;
- `count_address` needs `drawIndirectCount` (`Unsupported("draw indirect
  count")`); `count > 1` without a count address needs `multiDrawIndirect`
  (`Unsupported("multi draw indirect")`); `count` above `maxDrawIndirectCount`
  is `Unsupported("indirect draw count")`;
- the argument buffer needs `INDIRECT` usage and the whole span in range; the
  count buffer likewise;
- the command is `vkCmdDrawMeshTasksIndirectEXT` or, with a count address,
  `vkCmdDrawMeshTasksIndirectCountEXT` (the latter exists "with Vulkan 1.2 or
  VK_KHR_draw_indirect_count", which `VkHost` already requires for the count
  form of the other draws).

**Group counts written by the GPU are the caller's to bound.** Vulkan's valid
usage for `VkDrawMeshTasksIndirectCommandEXT` requires each count at most
`maxMeshWorkGroupCount[i]` and the product at most `maxMeshWorkGroupTotalCount`,
and the host cannot read a record the GPU has not written. This is the same
position D3D12 has for `ExecuteIndirect`, and the same as the existing indirect
draws and dispatches; the doc comment says so. It is O5 if a clamping shader is
ever wanted.

### 7.6 Interaction with RFC 0010

RFC 0010 settles three things this RFC relies on and changes none of them.

**`ExecuteIndirect`.** RFC 0010 section 7 maps a command signature of one draw,
indexed-draw or dispatch record onto RFC 0009's indirect methods and leaves
mesh out ("Mesh shaders are not on the census path and come after V6f",
section 8.1). That sentence was written against the menu trace (17
`DispatchMesh`, 23 `ExecuteIndirect`, RFC 0002 section 2). The gameplay frame in
section 1.1 reverses it. This change updates RFC 0010 section 7's table and
section 8.1: a signature whose one argument is `DISPATCH_MESH` maps onto
`draw_mesh_tasks_indirect`, `MaxCommandCount` and the optional count buffer
onto `IndirectArgs::{count, count_address}`, and the signature's byte stride
onto `stride`. A signature with more arguments (root constants, vertex buffers,
a draw before the dispatch) stays the route's named refusal until RFC 0009
section 5's command-signature growth; **the evidence does not say how many of
the 3,523 mesh executions are single-argument signatures**, which is O6 and the
first thing the H3 slice's route work should count.

**Barriers.** RFC 0010 section 4.6 maps `VERTEX_SHADING` to
`VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT` plus `PRE_RASTERIZATION_SHADERS`.
`PRE_RASTERIZATION_SHADERS` is "equivalent to specifying all supported
pre-rasterization shader stages", and the drawing chapter names the mesh stage as
a pre-rasterization stage, so a barrier on `VERTEX_SHADING` already covers a
mesh draw. `INDIRECT` maps to `DRAW_INDIRECT`, which covers the argument and
count buffers. No stage bit is added. The H3 demo proves it with a compute pass
that writes the records and a global barrier before the draw.

**Memory commands and value waits** are unaffected: they are queue-level
operations with no mesh-specific state.

### 7.7 Host refusal names

Added by this RFC and stable: `"task shaders"`, `"mesh pipeline stages"`,
`"mesh shader module"`, `"mesh workgroup size"`, `"mesh output counts"`,
`"mesh output memory"`, `"mesh shared memory"`, `"mesh subgroup size"`, `"mesh draw on a vertex
pipeline"`, `"vertex draw on a mesh pipeline"`, `"zero mesh dispatch"`,
`"mesh group count"`. The capability name `"mesh shaders"` is unchanged and is
what the defaults answer. The indirect names are the existing ones.

## 8. Pairing with the fragment stage (D11)

The fragment stage is `emit_fragment_root`, unchanged. Its inputs are `Location
n` for attribute `n` (`v_interp_p1`, `p2`, `mov`), the same locations the
vertex stage's `exp param<n>` outputs have. The mesh stage's per-vertex
`param<k>` output is `Location k` as a `vec4` array of `Vmax`. A vertex-stage
and a mesh-stage module of the same program therefore present the same
interface to the same fragment module, and the interface the host builds a
pipeline over is the one RFC 0011 section 7.3's fragment-output scan already
reads. Vulkan's rule is that the mesh stage's `Output` variables (not
`PerPrimitiveEXT`) match the fragment stage's `Input`
variables by location and type; the per-primitive path (`PerPrimitiveEXT` on
both sides) is refused by name today (`mesh per-primitive attribute`).

Two things a pair does not carry, named so nobody expects them. D3D12 gives a
mesh shader no system-generated primitive id (section 3): a fragment shader
that reads `SV_PrimitiveID` needs the mesh shader to export it per primitive,
which is a per-primitive attribute and so refused. And a `FragCoord`, front-face
or interpolation-mode decoration comes from the fragment module as for any
pair. The interpolation qualifiers (`Flat`, `NoPerspective`, `Centroid`,
`Sample`) are fragment-side decorations in this backend, as they are for the
vertex stage.

## 9. Amplification shaders: deferred (D12)

Amplification (D3D12) or task (Vulkan) shaders are out. There is none in the
evidence, `ShaderStage::Task` exists as a stage name only, and
`MeshPipelineDesc.task: Some(..)` answers `Unsupported("task shaders")` from
every `VkHost` path. The device features `taskShader` and the
`requiredSubgroupSizeStages` task bit are reported by both devices, so the
refusal is a policy, not a limit. What a later RFC will have to decide, listed so
it starts from facts: the payload (16 KiB in D3D12 and 16,384 bytes in
Vulkan's `maxTaskPayloadSize`, with the payload counted against the mesh stage's
shared memory in both), `OpEmitMeshTasksEXT` once and in uniform flow (the
`DispatchMesh` intrinsic's rule), the task stage's own subgroup width, and a
`Features::task_shaders` flag. The mesh stage's `TaskPayloadWorkgroupEXT` input
is not declared by a no-task module.

## 10. Wave64 against the subgroup size

| Question | Answer |
|---|---|
| The console's wave | wave64 or wave32 per program (`program.wave64`); a 128-lane group is two or four waves |
| The device's wave for the mesh stage | the default on AMD RX 7900 XT/XTX (RDNA3) is 64 (min 32, max 64, mesh stage included in `requiredSubgroupSizeStages`); on lavapipe it is 8 and fixed |
| Does a lane-local mesh program care | no: virtual waves (section 5.2) make the thread index independent of the device's subgroup size |
| Does a wave-state mesh program care | yes: it needs `requiredSubgroupSize = W` and full subgroups, and is refused (`mesh subgroup size`) where the stage cannot give it; there is no split into smaller subgroups (RFC 0006 section 4.7) |
| Why the default 64 is never relied on | RFC 0006 section 4.6: an unpinned width can be 32 on another driver version |
| Why `LocalInvocationIndex` and not `SubgroupId` in lane-local mode | no tie between them is promised (section 3), and the module needs one definition of which lane is which |

## 11. CI and lavapipe (D13)

**Status.** Mesa's 23.2.1 release notes list "VK_EXT_mesh_shader on lavapipe"
under new features, and the notes for that release list the lavapipe mesh
commits (stage plumbing, the draw backends, "enable task/mesh shaders"). A Mesa
lavapipe environment (Mesa 26.2.4 with LLVM 22.1.2) probed on 2026-12-08 shows the extension,
`meshShader` and `taskShader` true, `maxMeshWorkGroupInvocations` 1024, a fixed
subgroup size of 8, `subgroupSizeControl` true and the mesh stage **absent** from
`requiredSubgroupSizeStages` (fragment and compute only). Section 7.2's table
has the numbers.

What follows:

| Slice's module | Lavapipe |
|---|---|
| Host slices H1-H3 (hand-assembled SPIR-V, no subgroup requirement) | run: the demos exercise `create_mesh_pipeline`, direct and indirect draws, counts and the refusals on lavapipe, and print the lavapipe branch by feature name as the existing `linux-validation.sh` branches do |
| Lane-local translator slices (S8a, S8b) | run: no subgroup requirement |
| Wave-state translator slice (S8c) | `SKIPPED: mesh wave-state: the device cannot give the mesh stage subgroup size 64` (or 32 for a wave32 program), printed by the demo where the host answers `Unsupported("mesh subgroup size")`; the demo then checks that refusal name instead of a pixel |

`scripts/linux-validation.sh` gets, for each extended demo, one branch line in
the style of its existing ones (the SX2/SX3 branches): it greps the probe for
`meshShader[[:space:]]*=[[:space:]]*true` and names the branch lavapipe takes. If
a future image lacks `VK_EXT_mesh_shader` the demos print `SKIPPED: mesh:
VK_EXT_mesh_shader is not offered` and check the `Unsupported("mesh shaders")`
answer, so no slice can pass by silently not running.

## 12. Slices

Sizes are estimates of added production lines (`.rs` under `crates/`, excluding
tests, `tests/` trees, `src/bin/` demos and non-Rust files) and each names the
split that applies if it crosses 1,000. No slice adds a demo binary; the
required list of demo binaries is part of the merge gate's tooling, and each
slice extends a binary that exists.

| Slice | Crate | Content | Est. lines | Demo | Split point |
|---|---|---|---:|---|---|
| **H1** API (landed, #311; section 12.2) | `gantry-host-api` | `MeshPipelineDescEx`, `create_mesh_pipeline_ex`, `draw_mesh_tasks_indirect`, `IndirectArgs::{MESH_RECORD_BYTES, mesh_draws}`, recorder forwards, a minimal mesh SPIR-V fixture, a `mesh_shaders_follow_their_flag` conformance case, `tests/growth.rs` and `forwarding_host.rs` updates, `docs/architecture.md` count | 250 | none (no device); `cargo test --workspace` | the conformance case |
| **H2** bring-up and checks (landed, #314; section 12.3) | `gantry-host` | optional `VK_EXT_mesh_shader`, `MeshLimits` and `VkHost::mesh_limits()`, stage-set values for `ROOT_STAGES` and the texture set, the mesh scan in `shaders.rs` and section 7.3's device-free module and limit checks, each unit-tested; `Features::mesh_shaders` **stays false** | 550 | `probe` prints the mesh line per device; `resources --vkhost` still asserts `!features.mesh_shaders` | scan and checks (about 300) against bring-up (about 250) |
| **H3** pipelines, direct and indirect draws (landed; section 12.4) | `gantry-host` | the mesh `VkPipeline`, `create_mesh_pipeline[_ex]`, `draw_mesh_tasks`, section 7.4's checks, `draw_mesh_tasks_indirect` and the count form (the shared plan in `check_draw_indirect`), and `Features::mesh_shaders = true` (the group is complete) | 650 | `resources --vkhost` mesh section, asserting the flag equals what `probe` reports | direct (about 400) against indirect (about 250), with the flag flip moving to the second |
| **S8a** one wave (landed; section 12.5) | `gfx10-spv` | `Stage::Mesh`, `MeshShape`, `MeshOptions`, `emit_mesh_root`, lane-local thread index, the single-wave allocation, position, parameter and primitive exports, the culled initialisation, the guards, the section 6 refusals | 900 | `gfxstage --mesh` | multi-wave is already S8b; if over, the `exp prim` and cull path moves to S8b and the S8a demo draws unindexed triangles from a fixed index pattern |
| **S8b** a whole group (landed; section 12.6) | `gfx10-spv` | the join form of section 5.4, virtual waves of more than one wave | 350 | `gfxstage --mesh` (128 lanes) | none needed |
| **S8c** wave-state (landed, #334; section 12.8) | `gfx10-spv` | wave-state mode: `SubgroupId`, the real lane, `MergedWaveInfo` from `SubgroupId`, the group-size rule and the exact-width requirement carried in `SpirvModule::required_subgroup_size`. The host half (`REQUIRE_FULL_SUBGROUPS` carried by `MeshPipelineDescEx`, the `mesh subgroup size` row) had landed in H1 and H3 | 93 | `gfxstage --mesh --wave-state` | none needed |
| **S8d** LDS and barrier (landed, #343; section 12.9) | `gfx10-spv`, `gantry-host` | LDS and `s_barrier` in the mesh stage, `MeshShape::lds_bytes`, `mesh barrier placement`; the host's `Workgroup` scan and section 7.3 row 7b | 130 | `gfxstage --mesh --lds` | none needed (opened by the census: the barrier is the first refusal of about 6,400 programs, LDS of 4) |
| **Late election** (landed, #362; sections 5.4, 12.10) | `gfx10-spv`, `gantry-host` | the late join form: a thread-index equality into EXEC and an empty-EXEC branch electing exactly one wave, the arm primitive snapshot and replay, `mesh arm export` | 250 | `gfxstage --mesh` (late section) | none needed (opened by a shape-only suite count of about 3,600 programs with this one shape) |
| **B form** (landed, #378; sections 5.4, 12.11) | `gfx10-spv`, `gantry-host` | the B form of the late form: the send block's wave-uniform branch to the join or to an arm block holding the mesh barrier (dropped, keyed to the accepted join), the `valid` snapshot flag guarded by `thread == c` | | `gfxstage --mesh` (B-form section) | none needed |

H1-H3 can merge in order without any translator slice; S8a needs H3 for its
demo (the readback runs through `VkHost`), and S8b needs S8a. The
indirect draw is in H3 rather than a later slice because it is 73% of the
gameplay frame's indirect executions, and because the flag may turn true only
when the whole mesh group is implemented. S8c depends on H3's row 8 and on RFC
0006's machinery, nothing else.

### 12.1 The slice proofs

Each proof is a readback on `--device <N> --validation` of a program encoded by
hand in the demo, compared with a CPU reference, and prints one `device: ... |
...` line like every other demo. Exact values are fixed when the slice's issue
opens; the shapes are:

| Slice | Program and readback |
|---|---|
| H1 | the trait's defaults answer `Unsupported("mesh shaders")` for the two new and two landed methods; `MockHost` keeps its flag false; the conformance case passes on both |
| H2 | `probe` on AMD RX 7900 XT/XTX (RDNA3) prints the line `mesh_extension=true maxMeshWorkGroupInvocations=256 maxMeshOutputVertices=256 maxMeshOutputPrimitives=256 maxPreferredMeshWorkGroupInvocations=256` (the values of section 7.2, read from `VkHost::mesh_limits()`); `resources --vkhost` still finds `features.mesh_shaders == false`; each section 7.3 module and limit check is a unit test of its stable name |
| H3 | `resources --vkhost` now finds `features.mesh_shaders == true`, equal to what `probe` reports; a hand-assembled `MeshEXT` module (a 64-invocation group; `SetMeshOutputsEXT(12, 4)` of declared 64/64; invocation *n* writes a vertex; four solid-colour triangles) drawn through `create_mesh_pipeline` with a one-colour fragment module: interior pixel of each triangle equals its colour, pixels outside every triangle equal the clear colour, a primitive slot beyond the count is not drawn; named refusals checked: a task stage, `OutputVertices` 257, a group count of `u32::MAX`, a vertex draw on the mesh pipeline; the same module then drawn from a buffer of records: two records and a count buffer holding 2 of a maximum of 4 draw only the first two; a record count above `maxDrawIndirectCount` and a stride of 8 are refused by their names; a compute pass writes the records and a global barrier orders it before the draw |
| S8a | a one-wave GFX10 program (a `v_mbcnt` lane index, `s_mov_b32 m0`, `s_sendmsg` of message 9, `v_cmpx` for the vertex and primitive counts, `exp pos0`, `exp param0`, `exp prim`) paired with `gfxstage`'s fragment program; the pixels at the triangle centres equal the CPU reference; a lane exporting bit 31 leaves its triangle's pixels clear; a request of zero vertices and four primitives draws nothing and validates (`P'` forced to 0); an index at or past the vertex count leaves its triangle clear; a primitive slot no lane exports stays clear; each refusal of section 6 is a unit test of the name |
| S8b | the same with 128 lanes in two waves, the send under a test on the wave index: triangles from lanes 64-127 appear, and `OpSetMeshOutputsEXT` appears once, after the barrier (the module is checked by `spirv-val` and by reading the word store). Both polarities run: the send under `wave_index == 0` and under `wave_index == 1`, the latter proving the publisher is the sending wave's lane 0 and not thread zero. A 64-invocation group allocating 128 primitives checks that slots 64-127 are culled (initialised by the strided loop) and not drawn (landed as a unit test with poisoned outputs, not a demo draw: section 12.6 says why); a range-guarded or unconditional multi-wave send is refused by its name |
| S8c | a program with an EXEC branch and a `v_readfirstlane` of a lane-varying value, drawn with `required_subgroup_size = 64`: the readback follows the wave semantics; on a device without the stage in `requiredSubgroupSizeStages` the demo prints the named `SKIPPED:` line and checks `mesh subgroup size` | (landed as the two-wave64 program of section 12.8: the EXEC branch is taken by one wave and not the other)
| S8d | lane *n* writes LDS, the group barriers, lane *n* reads lane *n+1*'s value into its vertex colour: the readback shows the rotated colours | (landed as the one-wave and two-wave64 programs of section 12.9; the 128-lane group makes lane 63 read lane 64's slot) |

Every slice also carries the `Coverage:` line `gfx10-spv` slices need and the
`Demo:` line every `crates/` change needs (the merge gate's rules, unchanged).

### 12.2 H1 as landed (#311)

H1 is the API slice of section 7.1 exactly: `MeshPipelineDescEx`,
`create_mesh_pipeline_ex`, `draw_mesh_tasks_indirect`,
`IndirectArgs::{MESH_RECORD_BYTES, mesh_draws}`, the recorder's forwards, the
`tests/growth.rs` and trace-probe counts (26 default methods) and the
`docs/architecture.md` count. Where the RFC was silent, H1 decided:

- **"Passes on both."** Section 12.1's "the conformance case passes on both"
  means both conformance profiles: `MockHost` in the exact profile and every
  host in the portable profile. `VkHost` keeps the flag false until H3 and
  answers the four mesh entry points with the trait's defaults, so the
  portable run of the case on `VkHost` is its refusal half.
- **The case has two halves.** With the flag false, all four entry points
  (with and without a task stage, with and without a pinned size, direct and
  indirect, counted and padded) answer `Unsupported("mesh shaders")` on a list
  with a render pass open, and the pass and the list still end and submit. With
  it true the case asserts only what the trait and sections 7.3 to 7.5 say for
  every host: a task stage is `Unsupported`, a stage in the wrong slot is
  `InvalidArgument("mesh pipeline stages")`, a valid pipeline is created
  through both entry points and drawn directly, a pinned size is created or
  refused by name, and a misaligned record address (or a host without
  `indirect_draws`) is refused. No device host sets the flag before H3, so
  `tests/forwarding_host.rs` carries a probe that opts in (the flag, a
  stand-in draw over the mock, the section 7.3 stage rows) and runs the second
  half in CI. H3 extends it with the rows that need a real module scan.
- **The fixture.** `conformance::fixture::SPIRV_MESH` is a SPIR-V 1.6 module
  of execution model `MeshEXT` that returns at once: `LocalSize 1 1 1`,
  `OutputVertices 3`, `OutputPrimitivesEXT 1` and `OutputTrianglesEXT` (the
  modes section 7.3 row 4 scans for), `MeshShadingEXT` and
  `SPV_EXT_mesh_shader`. `MinimalSpirv` answers it for the mesh stage and
  keeps answering `None` for the task stage. `spirv-val --target-env vulkan1.3`
  accepts it.
- **A pinned size the stage cannot carry.** Section 7.3 row 8 names it
  `Unsupported("mesh subgroup size")` for a size that is not a power of two in
  the device's range, while `ComputePipelineDesc` answers
  `InvalidArgument("subgroup size")` for zero and non-powers of two. The
  neutral description follows row 8 (an `Unsupported`, never a panic), and the
  case does not assert a category for it, so a host may reuse either.

### 12.3 H2 as landed (#314)

H2 is sections 7.2 and 7.3's rows 1 to 8 exactly. `Context` enables
`VK_EXT_mesh_shader` (feature `meshShader` only, from a fresh struct, like
maintenance5) where the device offers it and meets the floor, and records
`context::MeshLimits` (also `VkHost::mesh_limits()`, which `probe` prints).
`Features::mesh_shaders` stays false; the new `Features::mesh_shader` is the
enabled feature, which H3 will read when it flips the flag. Where the RFC was
silent, H2 decided:

- **The floor.** `MeshLimits::meets_floor()` holds when the extension is
  offered, `meshShader` is reported, and `maxMeshWorkGroupInvocations`,
  `maxMeshWorkGroupSize[0]`, `maxMeshOutputVertices` and
  `maxMeshOutputPrimitives` are each at least 128 (the translator's shape). A
  device below it is created without the extension and every mesh check
  answers `Unsupported("mesh shaders")`, row 1.
- **Stage sets.** `ROOT_STAGES` is gone. The push-constant range and the
  texture set's layout take `Features::pipeline_stages()`: `VERTEX | FRAGMENT |
  COMPUTE`, plus `MESH_EXT` only when the extension was enabled. `TASK_EXT` is
  never added (row 3 refuses a task stage).
- **One pure function.** `vkhost/mesh.rs::check_mesh_pipeline(desc, limits,
  subgroup)` runs rows 1 to 8 in order and returns the scanned `MeshShape`;
  `VkHost::check_mesh_pipeline` is the host method that feeds it the device's
  limits. Row 9 and the pipeline are H3's. A module that is not SPIR-V, does
  not scan as `MeshEXT` or whose entry point has another execution model is
  `Unsupported("mesh shader module")`; an entry point the module lacks is
  `InvalidArgument("shader entry point")`, as for the other stages.
- **Row 5.** A `LocalSize` the scan cannot resolve to constants, or with a zero
  component, is `"mesh workgroup size"`; each component is checked against
  `maxMeshWorkGroupSize` and the product against
  `maxMeshWorkGroupInvocations`.
- **Row 7.** The output-memory formula is Vulkan's *Mesh Shader Output*:
  `n_v * 4 * align(m_v, g_v) + n_p * 4 * align(m_p, g_p)`, where the per-vertex
  and per-primitive scalars are four for each effective `Location`, the
  built-ins the stage writes (`Position`, `PointSize`, clip and cull
  distances, `CullPrimitiveEXT`) by their array sizes, and the primitive-index
  arrays excluded. For the translator's shape (128 vertices, 128 primitives)
  14 parameters take 31,232 bytes and 15 take 33,280, against the 32,768 the
  limit of the evidence devices gives; the unit tests pin both figures.
- **Row 8.** "A multiple of `s`" is the X dimension of `LocalSize`
  (`VUID-VkPipelineShaderStageCreateInfo-pNext-02757`). The mesh stage must be
  in `requiredSubgroupSizeStages`, and a pin needs `subgroupSizeControl` and
  `computeFullSubgroups`; anything else is `"mesh subgroup size"`.
  `shaders::Module::check` maps the `MeshEXT` model to `MESH_EXT` for the
  subgroup-stage support test.

The proofs: the 17 tests in `vkhost/tests_mesh.rs` (one per row, with the
figures above, ordering, floor and stage-set cases; every dumped module also
passes `spirv-val --target-env vulkan1.3`), `probe` (the mesh line per device)
and `resources --vkhost`, which compares `VkHost::mesh_limits()` with a fresh
query, checks that the extension was enabled exactly when the floor is met and
runs the row refusals against the device's own limits.

### 12.4 H3 as landed

H3 is sections 7.3 (row 9 and the pipeline), 7.4 and 7.5, and the flag, in one
change of about 500 production lines (under the 1,000 that would have called
for the named split, so the direct and the indirect draws land together).
`VkHost` sets `Features::mesh_shaders` from `Context`'s enabled `meshShader`,
which is `MeshLimits::meets_floor()`, so the flag equals what `probe` prints;
on a device below the floor all four mesh entry points keep answering
`Unsupported("mesh shaders")`. Where the RFC was silent, H3 decided:

- **One pipeline builder.** The mesh pipeline is a `VkPipeline` built by the
  graphics path with a mesh first stage (`pipelines::FirstStage`): no
  vertex-input or input-assembly state, a `MESH_EXT` stage in place of
  `VERTEX`, `REQUIRE_FULL_SUBGROUPS` and the required-size chain when
  `subgroup_size` is `Some`, RFC 0011's A8 variants and dynamic rendering
  unchanged. `mesh::as_graphics` maps the description onto the graphics one
  so the fixed-function state, the attachment rows and the blend rules are the
  graphics pipeline's own, and `shaders::check_pass_shape` carries the three
  attachment rows both entry points share. The creation order is rows 1 to 8,
  an empty fragment stage, the attachment rows, the signature, row 9 (the
  mesh module against the root signature's push block) and the fragment
  checks. The pipeline carries a `mesh` flag, not a second kind of id.
- **The kind rows come last among the draw's own rows.** A mesh draw on a
  vertex pipeline and a vertex draw on a mesh pipeline are
  `InvalidArgument("mesh draw on a vertex pipeline")` and
  `InvalidArgument("vertex draw on a mesh pipeline")`, answered after the
  active-pass, bound-pipeline and attachment-match rows of
  `check_graphics_target` (a pipeline for other attachments is refused as such
  whatever its kind) and before the group counts; the same two rows apply to
  `draw_indirect` and `draw_indexed_indirect` on a mesh pipeline.
- **Counts.** A zero count in any dimension is `"zero mesh dispatch"`, ahead of
  the limits; a count above its `maxMeshWorkGroupCount[i]`, or a product above
  `maxMeshWorkGroupTotalCount` (computed in 128 bits), is
  `Unsupported("mesh group count")`. Vertex and index bindings on the list are
  legal and unused: the plan names none of them.
- **The indirect form is the shared plan.** `check_draw_indirect` takes a
  record kind (plain 16, indexed 20, mesh 12 bytes); `check_mesh_draw_indirect`
  is the mesh entry with the same rows in the same order: addresses, stride
  (`stride < 12` is `"indirect draw stride smaller than record"`, not a
  multiple of 4 `"indirect draw stride alignment"`), the count form's
  `drawIndirectCount` and `maxDrawIndirectCount`, `multiDrawIndirect` for a
  plain multi-draw, usage and range of both buffers. `draw_mesh_tasks_indirect`
  records `vkCmdDrawMeshTasksIndirectEXT` or, with a count address,
  `vkCmdDrawMeshTasksIndirectCountEXT`.
- **The demo's proof, made exact.** `resources --vkhost` finds
  `features.mesh_shaders == usable` (the floor `probe` reports) and draws, with
  validation, a hand-assembled `MeshEXT` module (`LocalSize 64 1 1`, 64 declared
  vertices and primitives, `SetMeshOutputsEXT(12, P)`) into a 32x16 target,
  comparing every pixel with a CPU edge-function reference: four solid
  triangles per workgroup, workgroup *g* in row *g*, invocation *n* below 12
  writing vertex *n* and invocation *n* below *P* writing primitive *n*.
  Deviations from section 12.1, each because the RFC's wording could not be
  observed or is undefined:
  - **A primitive slot beyond the count.** The GLSL and SPIR-V extension texts
    leave indexing the output arrays beyond the counts undefined, so the
    module never writes a slot at or past *P*; the proof is that the count
    bounds the draw: *P* = 4, 2 and 0 draw four, two and no triangles of a
    module that declares 64 primitives and runs 64 invocations.
  - **The fragment module** passes the interpolated colour through (each
    triangle's three vertices carry its colour), not one constant colour, so
    each triangle's interior is its own colour.
  - **Records.** Record *i* is `(i + 1, 1, 1)` and workgroup *g* draws row *g*,
    so "the first two records" is observable: rows 0 and 1 draw, rows 2 and 3
    stay clear. Records sit 16 bytes apart (stride 16) from byte 16 of the
    buffer with a poison word in each gap, and the count words sit at byte
    128 (2, 5, 0): a count buffer holding 2 of a maximum of 4 draws two
    records, 5 of 4 draws four, 0 draws none, and a plain multi-draw of three
    reads three.
  - **Compute then draw.** A `VkHost` graphics list cannot dispatch (a compute
    pipeline binds only to a compute list), so the compute list that writes
    the records and the graphics list that draws from them are one submission,
    ordered by a global barrier on the compute list
    (`COMPUTE_SHADING`/`SHADER_WRITE` to `INDIRECT`/`INDIRECT_READ`).
  - **A count above `maxDrawIndirectCount`** is refused by name only where the
    limit is below `u32::MAX`; the evidence cards report `u32::MAX`, where no
    count is above it, so the refusal is the unit tests' there. The stride of
    8, a misaligned address, a task stage, `OutputVertices` one above the
    device's limit, a group count of `u32::MAX`, a zero count and a vertex draw
    on the mesh pipeline are all refused by name on the device.
- **O6 is not counted by H3.** The count of single-argument `ExecuteIndirect`
  signatures is route work, not host work, and stays open.

The proofs: the eleven new tests in `vkhost/tests_draws.rs` and
`vkhost/tests_mesh.rs` (kind rows both ways for direct and indirect draws,
group counts at both sides of each limit and of the product, the 12-byte record
rows, the feature gates, `as_graphics` and `check_pass_shape`) and
`resources --vkhost` on AMD RX 7900 XT/XTX (RDNA3) with `--validation`; the demo's module passes
`spirv-val --target-env vulkan1.3`.

### 12.5 S8a as landed

S8a is sections 5.1 to 5.10 and 6 for a group of at most one wave, in 980 added
production lines (under the 1,000 that would have called for the named split, so
the `exp prim` and cull path stayed in S8a and the demo draws indexed
triangles). Where the RFC was silent or too loose, S8a decided:

- **The lane is the thread index.** In a group of at most one wave the module
  reads `LocalInvocationIndex` wherever the program reads the lane: the one
  variable `v_mbcnt` (with the all-ones mask) already read as
  `SubgroupLocalInvocationId` is decorated `LocalInvocationIndex` in a mesh
  module, so no subgroup capability or width is requested and the module is
  lane-local. `Input::MergedWaveInfo` is defined as 0, which is the wave index
  and is all `check_wave_info_use` lets a program read (bits 27:24).
- **Other wave operations are `mesh wave state`** (S8c retired the name; section 12.8). `program_has_wave_decision`
  takes a flag that exempts `v_mbcnt_*`; any other wave operation, a DPP or LDS
  shuffle is wave-state (`#449` adds lane-bool `s_wqm_*` and integer-to-mask `s_wqm_*` to mesh wave-state mode, while scalar-integer `s_wqm_*` lowers without wave-state).
- **Shape checks come first and are named.** The container's shape is checked
  before the program: topology (`mesh output topology`), `g` (`mesh group
  size`), `Vmax` and `Pmax` (`mesh output counts`, a name section 7.3 row 6 uses
  for the module), then a group of more than one wave (`mesh multi-wave group`,
  S8b) and a per-primitive attribute row (`mesh per-primitive attribute`).
  `mesh group size` does not yet include "not a multiple of `W`", which belongs
  to wave-state mode.
- **S8a writes no `CullPrimitiveEXT`; a culled primitive is `(0, 0, 0)`.**
  Sections 5.4 and 5.6 and D6 give each culled primitive a `true` in a
  `bool[Pmax]` output. A `bool` output stored from a lane-varying value aborts
  llvmpipe's code generator under lavapipe 25 with `LLVM ERROR: Cannot emit
  physreg copy instruction` (a constant `true` does not; the module is valid
  under `spirv-val` and runs on the RX 7900 XT), so the CI demo run could not
  pass. The index triple `(0, 0, 0)` that 5.6 already writes for a culled
  primitive names one vertex three times, a degenerate triangle that no
  rasterizer covers, so the pixels are the same and the output array and
  its 512 bytes at 128 primitives are not declared (this also lifts R3 for
  S8a). The deferred "omit the cull array" item is therefore done; a later
  slice that needs a real cull flag (a primitive id or a query that counts
  culled primitives) re-adds it behind a proof of the driver. The test
  interpreter's expectations and the demo's readback follow: culled and
  unexported slots read `(0, 0, 0)`.
- **Every write is in a helper.** The `OpSetMeshOutputsEXT` call stays in the
  entry function at the send; the culled initialisation loop, the primitive
  store and each vertex store (one per output array and channel enable) are
  functions called with the guard as an argument, so a guarded write never
  splits a block (the phi predecessor rule that already governs memory and LDS
  helpers). A vertex export enables only the channels the instruction does; a
  channel it does not enable is not written.
- **The send is checked structurally.** Exactly one `s_sendmsg 9`, in block 0
  with no planner preheader, before the first export of that block; M0 must be
  defined at the send. The counts live in the emitter (a `Cell`) so each export
  reads the clamped values the send computed.
- **`flip_y` negates `Position.y` of every `pos0` export** that enables channel
  1, as the vertex stage does; parameters are not flipped.
- **The compressed export is refused (`mesh compressed export`)**; section 5.5's
  reuse of RFC 0015 F1 is a later narrowing, not part of S8a.
- **The demo's deviations from section 12.1.** The program is the strip of
  `gfxstage/mesh.rs` (six vertices, triangle *t* of vertices `(t, t + 1, t + 2)`),
  with M0 and two lane numbers (the lane that exports bit 31 and the lane that
  exports no primitive) in root constants; the counts come from M0, so `v_cmpx`
  is used for the silent lane and the guards of section 5.5 and 5.6 do the
  counts. The pixel program reads `param0` with a flat `v_interp_mov_f32` and
  writes one render target, not `gfxstage`'s texture-sampling pair. The pixels
  compared are every pixel whose centre is more than 1e-3 from a triangle edge,
  against an edge-function reference over the strip (triangle *t* is its first
  vertex's colour `(0.2 t, 0, 0, 1)`), for seven draws of one pipeline: all
  four triangles; `V = 0, P = 4` (nothing); bit 31 on lane 2; `V = 5` (triangle
  3 names vertex 5); a silent lane 1 (its slot stays culled); `P = 2`; and
  `V = 100, P = 99` (clamped to the declared 6 and 4). On a device without
  `meshShader` the demo prints `SKIPPED`.

The proofs: twelve tests in `gfx10-spv`'s `spirv/tests/mesh.rs` that run the
emitted modules through the lane-lockstep interpreter and compare every output
array and the `OpSetMeshOutputsEXT` operands with a model written from sections
5.4 to 5.6 (counts and clamps, the guards at both sides of each count, an
unexported slot culled, bit 31, the nine-bit mask, `flip_y`, the group id from
`WorkgroupId` and `NumWorkgroups`, the wave index 0, a wave64 group through
both `v_mbcnt` halves, the demo program word for word) plus each refusal by name, every module passing `spirv-val
--target-env vulkan1.3`, and `gfxstage --mesh` on AMD RX 7900 XT/XTX (RDNA3) with `--validation`.

### 12.6 S8b as landed

S8b is the join form of section 5.4 for a group of more than one wave, in 268
added production lines (`spirv/emit_stage/mesh.rs`, `wave.rs`, `mod.rs`).
Where the RFC was silent or too loose, S8b decided:

- **The virtual waves are `LocalInvocationIndex`'s.** The thread index is
  `LocalInvocationIndex`; the lane a `v_mbcnt` with the all-ones mask reads is
  `LocalInvocationIndex & (W - 1)` (`subgroup_lane_id` masks it in a module of
  several waves, `W` a power of two), and `Input::MergedWaveInfo` is
  `(LocalInvocationIndex >> log2 W) << 24`, so a program that computes
  `wave_index * W + lane` from `s3[27:24]` and `v_mbcnt` gets its own thread
  index back. A group whose size is not a multiple of `W` is accepted (the last
  virtual wave is partial); the multiple-of-`W` rule stays with wave-state mode.
- **The accepted guard is recognised in the IR, not by offsets.** The entry
  block ends in `s_cbranch_scc0` or `s_cbranch_scc1` on the SCC an
  `s_cmp_eq_u32` or `s_cmp_lg_u32` of the entry block wrote, with the wave index
  and an inline constant `c` as its two sources in either order; the wave index
  is the result of an `s_bfe_u32` of the wave info with the field `24 | 4 << 16`,
  or of an `s_and_b32` with `0x0F00_0000` (then `c` is a wave number shifted by
  24). One successor holds the send and has only the entry block as a
  predecessor and the join as its only successor; the other successor is the
  join, whose predecessors are exactly those two. The send must be entered
  exactly when the wave index equals `c` (`s_cmp_eq_u32` taken-or-not with
  `scc1` or `scc0`, or the `s_cmp_lg_u32` pairing that selects the same wave),
  and `c` must be below the wave count `ceil(g / W)`. Every other shape,
  including a wave number the group does not have, a range (`s_cmp_lt_u32`), an
  unconditional send and a guard whose polarity selects every other wave, is
  `mesh alloc request placement`; a send behind a loop or an earlier branch is
  the same name because the entry block must be its guard. An `exp` in the guard
  or the sending block is `mesh export before alloc request`. Every other block
  is reached only through the join, so every remaining export is dominated by
  it with no further check.
- **The join is emitted at the block's start, after its phis.** `block()` calls
  `mesh_join`, which emits the one `OpControlBarrier` (both scopes
  `Workgroup`, semantics `AcquireRelease | WorkgroupMemory`, as RFC 0007's
  `s_barrier`), loads the `Workgroup` word, clamps and sets the outputs and
  initialises the primitive slots as the one-wave form does; the send itself
  becomes a call of a helper that stores `M0` when `lane == 0` (the lane of the
  sending wave, never thread zero, which a send under `wave_index == 1` never
  reaches). The word is the only `Workgroup` variable and is listed in the
  entry point's interface. A join that starts a planner ladder (a shape
  `cfg::plan` structures with a topological ladder rather than a selection),
  or is a ladder's step or a loop's merge, takes the same hook in
  `emit_ladder`, so the barrier and `OpSetMeshOutputsEXT` come first there too
  (a Codex finding on the first push; `a_join_block_that_starts_a_cfg_ladder_...`).
- **The test interpreter runs a workgroup as threads.** `eval_mesh_group`
  (`spirv/tests/mod.rs`) runs each invocation of a mesh module as its own
  thread through the entry function: a branch may diverge, an
  `OpControlBarrier` is a rendezvous (the run fails if only part of the group
  reaches one, or if the barrier is not Workgroup scope), `OpSetMeshOutputsEXT`
  must run once in every invocation with the same operands, and every `Output`
  word may start as a poison value, so a slot no invocation writes is
  distinguishable from one written with zero. The S8a tests run on it too. A
  module without the barrier would let the lanes of the other waves read the
  word before the sender stored it, and the tests would see the wrong counts.
- **The 64-invocation group with 128 primitives is a unit test, not a demo
  draw.** Slots 64 to 127 hold the poison until the strided loop writes them,
  and the tests (a wave64 of 64 lanes, a wave32 of 32, and three wave32s of 96
  lanes in the join form, each with `Pmax = 128`) read them as `(0, 0, 0)`.
  The demo cannot draw that shape: vertices 64 to 127 have no lane to export
  them (position undefined, O4), so a primitive that names one is not drawable
  and a primitive that does not cannot tell an initialised slot from a
  garbage one.
- **The demo's shape.** `gfxstage --mesh` runs S8a's seven draws and then two
  pipelines of one two-wave64 program (`c = 0` and `c = 1`): a 128-vertex,
  126-triangle strip on a 128x16 target (`x = 2 n / 127 - 1`, colour
  `2 n / 255`), seven draws each (all triangles, `V = 0`, bit 31 on lane 100,
  lane 70 silent, `V = 100`, `P = 60`, counts clamped), compared at every pixel
  clear of an edge with the edge-function reference, requiring covered pixels
  in the right half (lanes 64 to 127) in both polarities. On the RX 7900 XT with
  validation: 25,256 pixels equal the reference over the 14 draws (1,340
  covered, 670 of them in the half lanes 64 to 127 draw, in each polarity) and
  the five named refusals hold. `scripts/linux-validation.sh` already runs
  `gfxstage --mesh`.

The proofs: nine new tests in `gfx10-spv`'s `spirv/tests/mesh.rs` (two wave64s
and four wave32s with the send in each wave, a partial last wave, both
polarities and the mask form of the guard, the extra primitive slots, the demo
program word for word, and every refusal above), each module passing
`spirv-val --target-env vulkan1.3`, the barrier and `OpSetMeshOutputsEXT` each
appearing once with the barrier first (the one structural assertion: the
barrier is the invariant), and the demo. Risk R2 is covered on the RX 7900 XT
only; a driver that treats the barrier differently would show as a failed
readback there.

### 12.7 16-bit parameter rows as landed (#330)

`emit_mesh_root_with(.., shape, options, widths: &ParamWidths)` is
`emit_mesh_root` with the caller's RFC 0015 widths; `emit_mesh_root` calls it
with `ParamWidths::default()` and the two emit identical words (a test pins it,
also for a program that writes no half row under non-default widths). About 60
production lines in `emit_stage/{mesh,graphics}.rs`, so the slice is one PR.

- **What a half-row export does.** A compressed export (a VGPR pair per `EN`
  pair), or a plain export of packed halves (dword `c` of `EN` bit `c`), to a
  parameter row in `ParamWidths` writes each enabled half widened by the
  integer `half_to_f32` into component `2c + w` of the row's `Location k` output
  array, under the lane's EXEC bit and `n < V'`, exactly as F1's vertex export
  does (both stages share `widen_half_row` and `half_row_enable`). The helper
  that stores a row is keyed by the components written, so a dword the export
  does not enable is not written, as for a 32-bit mesh export. The literals of
  the widening (`MIX_U32S`, `MIX_SUBNORMAL_SCALE`) join the module's pre-pass
  only when a half row is exported.
- **Refusals.** A compressed export to a row that is not a half row, to
  `pos0` or as `prim` keeps `mesh compressed export` (F1's vertex stage renames
  that case `16-bit export on a 32-bit row`; the mesh stage keeps its own name,
  and its default-widths behaviour is unchanged, as RFC 0015 section 10.2
  says). On a half row a plain export of dword 2 or 3 is `16-bit row dword` and
  a compressed export that enables one half of a pair is `compressed export
  enable`. `check_param_link` is the width contract with the pixel stage
  (`param width mismatch`); `VkHost` still cannot see it.
- **The proof.** Eight new tests in `gfx10-spv`'s `spirv/tests/mesh.rs`, on the
  repository's SPIR-V interpreter and against `half_export::widen`, which is
  written from the format's sign, exponent and mantissa: both export forms for
  every lane over the named constants, a stride of f16 patterns and the
  format's boundaries; a 32-bit row beside the half rows; a disabled dword; an
  EXEC-masked lane; the default-widths identity; each refusal; the width
  contract; and `the_half_row_demo_pair_...`, which runs the demo's two
  programs word for word. The same change fixes the interpreter's
  `UnpackHalf2x16` for an f16 subnormal (the mantissa lacked its 13-bit shift),
  which no test had reached.
- **The demo** (`gfxstage --mesh`, `gfxstage/meshhalf.rs`): one wave32 exports
  six vertices of two disjoint triangles whose vertices all carry the same
  values (so the interpolant is a primitive constant and the claim is exact):
  `param0` a 32-bit row, `param1` a compressed export and `param2` one plain
  export of two packed dwords, the halves `0x0001`, `0x7BFF`, `0xFBFF`, `0x03FF` (triangle
  0) and `0x3C00`, `0xBC00`, `0x3555`, `0x4000` (triangle 1), the dwords
  selected without a branch (`A ^ ((A ^ B) & -t)`). The pixel program reads
  rows 1 and 2 with four `v_interp_p1ll_f16`/`v_interp_p2_f16` pairs each into
  two `R16G16B16A16Float` targets and row 0 with a flat `v_interp_mov_f32` into
  `R32G32B32A32Float`, with `ParamWidths` built from one row list for both
  stages. Three draws (`V6 P2`, `V3 P1`, `V0 P2`) are compared bit for bit with
  the halves at every pixel more than 1e-3 from an edge: 1,536 pixels on the
  RX 7900 XT under validation, 0 errors, and seven refusals and width checks by
  name.

### 12.8 S8c as landed (#334)

S8c is the wave-state mode of section 5.2 in 93 added production lines
(`spirv/emit_stage/mesh.rs` and `mod.rs`; 31 removed), a long way under the
budget because the compute and graphics stages already had every wave lowering
(ballots, EXEC and VCC branches, `v_readfirstlane`/`v_readlane`, DPP, the LDS
shuffles) and the host half was in H1 and H3: `MeshPipelineDescEx::subgroup_size`
and section 7.3's row 8 with `REQUIRE_FULL_SUBGROUPS` were already there, so
S8c changes no `gantry-host` or `gantry-host-api` code. Where the RFC
was silent or too loose, S8c decided:

- **The mode is one decision, made once.** A mesh program is wave-state when it
  has a whole-wave decision: `program_has_wave_decision` with the lane-index
  exemption of S8a (a ballot, `v_readfirstlane`/`v_readlane`, an EXEC or VCC
  branch, a mask-reading scan), a DPP or `ds_swizzle`/`ds_bpermute`, or a
  `v_mbcnt` of a mask that is not the all-ones constant. Every other program is
  lane-local, and S8a and S8b modules are unchanged (`a_lane_local_program_stays_lane_local`).
  In wave-state mode the module takes the compute lowering of those operations
  without the exemption (`program_has_wave_decision(program, false)`), so the
  ballot capabilities and `required_subgroup_size = Some(W)` come from the same
  code as a compute module's; `required_subgroup_size` is `Some(W)` whatever
  the operation.
- **Two refusal names are retired.** `mesh wave state` and `mesh lane index
  mask` are no longer raised: both described the programs this mode takes. (Originally S8c kept `s_wqm` refused as `wqm in non-fragment stage`; #449 lifted Mesh lane-bool `s_wqm` into wave-state mode under `mesh group size`.)
- **The thread index is `SubgroupId * W + SubgroupLocalInvocationId`
  everywhere.** `mesh_thread_index` (every export slot, the primitive
  initialisation) and `subgroup_lane_id` (the lane `v_mbcnt` and the join's
  publisher read) are the only two readers, and neither reads
  `LocalInvocationIndex` in this mode. `SubgroupId` is a new `Input` global (the
  `BuiltIn` 40) in the entry point's interface and `SubgroupLocalInvocationId` is
  the lane variable; `Input::MergedWaveInfo` is `SubgroupId << 24`. The join form
  (section 5.4) needs nothing else: its guard compares that wave index, its
  publisher is lane 0 of the sending subgroup and its barrier is the same
  `OpControlBarrier`.
- **`g` must be a whole number of waves.** `mesh group size` refuses a
  wave-state group that is not a multiple of `W` (a lane-local group may end in a
  partial virtual wave, section 12.6); with `REQUIRE_FULL_SUBGROUPS` Vulkan
  would refuse it anyway, and the thread index is a bijection onto `[0, g)`
  only then.
- **`ds_swizzle_b32` and `ds_bpermute_b32` are wave shuffles, not LDS.** They no
  longer trip `lds in mesh stage`; every other `ds_*` and `s_barrier` keep
  their names for S8d.
- **Wave-state inherits the wave lowering's refusals.** A mesh program is
  accepted exactly where the compute lowering of the same operation is: in a
  wave32 program `s_mov_b32 exec_lo, sN` is `write to exec` (the restore is the
  `s_mov_b64 exec` form, as `execwave` has it) and `s_bcnt1_i32_b32` of EXEC is
  `raw mask read` (the wave64 `b64` scan is accepted). S8c adds no refusal of
  its own to these.
- **The host needed nothing, and checks what it did before.** The pipeline is
  `create_mesh_pipeline_ex` with `subgroup_size` taken from the module's
  `required_subgroup_size`. A device that cannot give the mesh stage that width
  answers `Unsupported("mesh subgroup size")`; `VkHost` does not check the
  device's `supportedStages`/`supportedOperations` for subgroup operations in
  the mesh stage (it does not for compute either), so the demo reads them from
  `Features`, after the host has had its say on the subgroup size, and prints a
  named `SKIPPED:` line where the mesh stage or ballots are not covered. AMD RX 7900 XT/XTX (RDNA3) reports the mesh stage among both its
  `requiredSubgroupSizeStages` and its subgroup `supportedStages`, `BALLOT`
  among its operations, and takes `REQUIRE_FULL_SUBGROUPS`: the demo draws.

The proofs. In `gfx10-spv`, seven new tests in `spirv/tests/mesh.rs` on a test
interpreter that now models real subgroups: `eval_mesh_group_subgroups` places
each invocation in a subgroup (`SubgroupLayout`, optionally in reverse order, so
`SubgroupId * W + lane` differs from `LocalInvocationIndex` and a module that
mixed the two would fail), runs a ballot, broadcast or shuffle as a rendezvous of
the active invocations of one subgroup, and keeps the barrier a rendezvous of the
group. The tests check the wave semantics of `v_readfirstlane_b32` under a
narrowed EXEC (the first active lane, not lane 0 and not the invocation's own),
`v_readlane_b32` of a lane that is active, an `s_cbranch_execz` taken by no lane
and by some, an `s_cbranch_vccz` that decides for the whole wave, and the join
form of two wave32s and two wave64s with either wave sending and the subgroups
in either order, against a model written from the ISA's rules, each module
through `spirv-val --target-env vulkan1.3`; the demo's own program word for
word on the real-subgroup interpreter, in order and reversed, at six thresholds
(`the_wave_state_demo_program_matches_a_model_of_the_strip`); plus the acceptance and
`required_subgroup_size` of a real-mask `v_mbcnt`, a scan of EXEC, a DPP move
and `ds_swizzle_b32`, and the `mesh group size` refusal for 48 lanes of wave32
in wave-state mode (#449 adds `mesh_wave_state_s_wqm_quad_or_outputs_exact_quad_values`). The two S8a refusal tests that
named `mesh wave state` and `mesh lane index mask` lost those rows.

The demo, `gfxstage --mesh --wave-state` (`gfxstage/meshwave.rs`), is S8b's
128-lane group (two wave64s, the strip of 128 vertices and 126 triangles, the
send under `s_cmp_eq_u32 wave_index, c` for `c = 0` and `1`) with a region added
before the exports: `v_cmp_le_u32 vcc, T, v1` (the thread index against a root
constant), `s_and_saveexec_b64`, `s_cbranch_execz` over `v_readfirstlane_b32 s5,
v1`, EXEC restored, and the value carried to the green channel of `param0`. A
lane at or above `T` shows the thread index of its wave's first active lane,
`max(T, 64 w)`; the same program under a per-invocation lowering shows the
lane's own index, so the readback tells them apart (the demo was run against a
reference that used the lane's own index and failed at pixel (1, 2)). `T = 70`
makes wave 0 take the EXEC branch and wave 1 not, and `T = 128` makes both. The
pipelines are created with the module's required size 64 and full subgroups, and
the demo asserts that a width of 128 is refused as `mesh subgroup size`. On the
RX 7900 XT (AMD RX 7900 XT/XTX (RDNA3)) with `--validation`: 12 draws (six requests, two
pipelines), 21,648 pixels equal the edge-function reference, the covered
(1,340 or 1,042) and green-carrying pixels per draw as the demo prints them, two
refusals by name and 0 validation errors. On a device whose mesh stage cannot be
pinned (lavapipe), the demo prints `SKIPPED: mesh wave-state: the device cannot
give the mesh stage subgroup size 64 ...` after the host answers
`Unsupported("mesh subgroup size")`, as section 11 says (or a second named
`SKIPPED:` line where the subgroup operations do not cover the mesh stage) and
exits 0; `scripts/linux-validation.sh` runs it with `--validation`. That
lavapipe line has not been observed: this slice ran on Windows only, and CI's
`linux-lavapipe` job is its first run there. The readback equals what the
console's wave would produce only to the extent section 3.1's conventions hold
(O1, O2); it proves the module does what section 5.2 says.

Documents this slice updates: `CONTRIBUTING.md` (the status paragraph, the
`gfx10-spv` description, the mesh invariant and the demo table row),
`README.md` (the mesh status row), `docs/demos.md` (the `--wave-state` flag and
the demo row), `docs/architecture.md` (the RFC index row) and this RFC.

### 12.9 S8d as landed (#343)

S8d lowers LDS and `s_barrier` in the mesh stage (section 5.9). The census that
opened it, run on shapes only at the post-S8c head, found the barrier the first
refusal of about 6,400 mesh programs (the largest single refusal of the synthetic suite)
and LDS the first of 4, against section 5.9's earlier "five programs": the
barrier-only programs are the case that matters, and they declare no array at
all. The lowering is the compute stage's, reused: the gates that said
`stage == Compute` for the array, the add-tid address, the LDS atomics and the
barrier now say compute or mesh (`emit_stage/mod.rs`, `emit_stage/lds.rs`), and
`MeshPlan::build` no longer refuses `ds_*` or `s_barrier`. Where the RFC was
silent, S8d decided:

- **The allocation is the container's.** `MeshShape::lds_bytes` (0 for none),
  like `local_size` for compute and as `emit_compute_with_lds` takes it: the
  array has `ceil(lds_bytes / 4)` dwords, a `ds_*` with no allocation or one
  above 64 KiB is `lds size`, and `SpirvModule::lds_array_bytes` reports it. A
  barrier-only module declares no array (the join form's one `Workgroup` word is
  its own variable, section 5.4, and is counted with the rest by the host).
- **Placement is the only new refusal.** A barrier in a group of one wave is
  accepted anywhere (that group is one subgroup in wave-state mode, and
  lane-local branches are scalar). In a group of several waves it must be in a
  block on every path from the entry block to the end of the program
  (`on_every_path`, a reachability test with the block removed) **and** outside
  every loop body (`cfg::Plan::loops`): in the join form the send block, which
  one wave alone reaches, a barrier behind a test on the wave index that wave
  0 takes and wave 1 does not, and a barrier in a do-while loop whose
  condition is that test (on every path, yet run twice by one wave and once
  by another) are `mesh barrier placement`. A barrier before the guard, after
  the join, or at a branch's merge is accepted; inside one arm or a multi-wave
  loop body it is refused, so it executes exactly once per invocation
  (section 5.9).
- **An add-tid address needs no subgroup width in a lane-local mesh module.**
  `ds_write_addtid_b32`'s lane is `LocalInvocationIndex` masked to the wave
  (`subgroup_lane_id`, section 5.2), so `required_subgroup_size` stays `None`
  there; compute still pins the width, and a wave-state module pins it for the
  usual reason.
- **The host checks the device's bound, by name.** `MeshLimits` carries
  `maxMeshSharedMemorySize` and `maxMeshPayloadAndSharedMemorySize` (the latter
  bounds the shared memory alone: there is no task stage, so no payload);
  `Module::scan` sums the `Workgroup` variables of the entry point's interface
  (the join form's word included) into `MeshShape::shared_bytes`, and section
  7.3 row 7b refuses a pipeline past either limit as `mesh shared memory`,
  after the output-memory row and before the subgroup row; a `Workgroup`
  variable whose type the scan cannot size (a bool, a matrix, a runtime
  array) is recorded unsized and refused by the same row and name, never
  silently left out of the bound. The translator does
  not know the device, so a program within its 64 KiB cap and past the device's
  limit is translated and refused at pipeline creation; the console's LDS can
  exceed the device's (32,768 bytes on the RDNA3 cards, 28 KiB at the floor).
- **The test interpreter checks what the barrier rendezvous is.** `call_group`
  released a barrier once every live invocation waited, never checking that they
  waited at the same instruction; it now asserts that, so a barrier a lowering
  placed differently per invocation cannot pass.

The proofs. In `gfx10-spv`, new tests in `spirv/tests/mesh.rs`, all on the
group interpreter with every output word checked against a model written from
the rotation (vertex `n` reads slot `(n + 1) mod G`): a one-wave group; a
two-wave64 and a four-wave32 group in the join form with each wave sending, so
that lane `W - 1` reads the slot lane `W` wrote and lane `G - 1` reads lane 0's;
the same wave-state (through `v_readfirstlane_b32`) over real subgroups in
order and reversed; an add-tid write whose M0 is the wave index times the wave's
bytes; an LDS atomic (`ds_add_rtn_u32` on one cell by every lane, whose returned
old values are the set 1..=32 in some order, the ISA defining no order);
barrier-only modules (no array, one `Workgroup` word in the join form)
whose barrier is in the entry block, the join block or a one-wave group's
conditional; and the refusals `lds size` (no allocation, one dword past 64 KiB;
the cap itself is accepted) and `mesh barrier placement` (send block, behind a
wave-index test, and in a do-while loop on that test in a multi-wave group —
while the same loop in a one-wave group is accepted, one wave being one
subgroup). A program with no `ds_*` and no `s_barrier` emits identical
words with an unused allocation declared (`an_unused_lds_allocation_changes_no_word`:
the demo's one-wave, join and wave-state programs at `lds_bytes` 0 and 512),
so S8d changes no S8a/S8b/S8c module. Dropping the barrier from the lowering
fails the rotation tests (the mutation was run). The demo's two programs are run word
for word (`the_lds_demo_programs_match_a_model_of_the_rotated_strips`). Every
dumped module passes `spirv-val --target-env vulkan1.3`. In
`gantry-host`, `the_shared_memory_bound_is_the_devices_own` scans modules of
28 KiB, exactly the limit and one dword past it, against each limit alone.

The demo, `gfxstage --mesh --lds` (`gfxstage/meshlds.rs`): lane *n* writes its
thread index to LDS slot *n*, `s_waitcnt lgkmcnt(0)`, `s_barrier`, then reads
slot `(n + 1) mod G` into the red channel of its vertex colour, over S8a's
strip (one wave32, `G = 32`, 128 bytes) and S8b's (two wave64s in the join form
with the send under `wave_index == 0` and `== 1`, `G = 128`, 512 bytes, so
triangle 63 shows lane 64's colour, which only a barrier of the whole group
orders). The references are the same edge-function images with triangle *t* in
the colour of lane *t + 1*. It also creates a one-wave module whose allocation
is one dword past the device's binding mesh shared-memory limit (the smaller
of `maxMeshSharedMemorySize` and `maxMeshPayloadAndSharedMemorySize`) and
asserts `mesh shared memory`, and draws the module at exactly the limit. On
the RX 7900 XT (AMD RX 7900 XT/XTX (RDNA3)) with `--validation`: the one-wave program's seven
draws compare 3,584 pixels (308 covered in the full draw) and the join
form's fourteen compare 25,256 (1,340 covered per full draw, 670 of them in
lanes 64-127's half, in each polarity), every pixel equal to the rotated
reference; 32,772 bytes are refused as `mesh shared memory` and 32,768 drawn
(512 pixels equal); three refusals by name; 0 validation errors. The three
demo modules pass `spirv-val --target-env vulkan1.3`. On lavapipe the lane-local
programs draw (the demo needs no subgroup size); `scripts/linux-validation.sh`
runs it with `--validation`.

Documents this slice updates: `CONTRIBUTING.md` (the status paragraph, the mesh and
`s_barrier` invariants, the demo table, the counts), `README.md` (the mesh
status row), `docs/demos.md` (the `--lds` flag and the demo row),
`docs/architecture.md` (the RFC index row and the `lds_bytes` row), this RFC and
`scripts/linux-validation.sh`.

### 12.10 The late election as landed (#362)

A shape-only suite count of about 3,600 programs refused as
`mesh alloc request placement` shares one shape: a 128-thread wave64
wave-state group whose allocation request is elected late, by a guard
block comparing a thread index (the lane count within the wave plus the
wave field shifted left by 6) equal to zero into EXEC and branching on
empty EXEC to the join, with a channel-less `exp pos0` and one
single-dword `exp prim` between the send and the join and prefix guards
(scalar compares, EXEC-greater compares and lane-mask chains) before the
final guard. Section 5.4's late form accepts it, generalising the entry
join form by proof rather than by position:

- **The election is proven, not recognised by shape alone.** The guard's
  branch must be `s_cbranch_execz`/`execnz` with the non-empty path to the
  single-predecessor send block, the join's only predecessors the guard
  and the send, none in a loop, and the join on every path from the entry
  to the end (a wave-index prefix branch past it would run its barrier and
  counts set in only some waves); the EXEC it tests must be the old EXEC
  anded with `thread_index == c` (`v_cmpx_eq_u32`, or `v_cmp_eq_u32` into a
  mask and `s_and_saveexec` of it); the thread index must be the `v_mbcnt`
  lane (in wave64 the completed lo+hi count, never the low count alone)
  plus the wave base (`wave_in_subgroup << log2 W`, or the masked
  field shifted down by `24 - log2 W`, the same value) with every
  definition dominating its use, every vector step under a proven-full
  EXEC and carrying no value-changing modifier (a `v_mbcnt` addend zeroed
  by a vector move under a narrowed EXEC is not zero in every lane, and
  an SDWA byte select on the base proves a different index than the one
  computed); and the EXEC before the compare must be
  proven true for every lane (entry EXEC, a phi of such values, a
  saveexec's saved copy of one,
  a copy of one into EXEC, or a mask `and`/`or` of them), because a
  narrowed EXEC could leave the elected lane masked off and elect no wave
  at all. `c` must be a thread the group has. Everything else on the
  feeding predicate - a lane-only compare, a range or inequality, a
  constant no thread has, an unproven EXEC - is
  `mesh alloc request placement`.
- **Publication is the entry form's.** The elected wave's lane 0 stores
  `M0` into the join form's `Workgroup` word in the send block; the join
  barriers, loads it and sets the counts exactly once per group, before
  any export past the join.
- **The arm exports keep their lanes.** The channel-less position export
  stores nothing and is dropped. The one primitive export's word is
  snapshotted by the elected lane alone (under the EXEC in force in the
  send block) into a second `Workgroup` word and replayed at the join,
  after the counts set and the primitive initialisation, under
  `thread_index == c` with section 5.6's decode and cull rule, reusing the
  counts publisher's `(bool, u32)` function type. No other lane re-emits
  it. Any other arm export is `mesh arm export`; an export not dominated
  by the join (past the arm) is `mesh export before alloc request`.

The proofs are value-based on the group interpreter
(`spirv/tests/mesh.rs`): the accepted shape at `c = 0, 64, 70` (three
different waves and lanes, subgroups in order and reversed), with a
scalar prefix guard, an EXEC-greater prefix region and a three-region
lane-mask chain, in the `v_cmp` plus `s_and_saveexec` feeding form, with
the inverted `s_cbranch_execnz` branch, with the masked-field-shifted-down
wave base, and with a prefix diamond whose `s_cbranch_execz` on the thread
index against a runtime threshold is taken by a whole wave (both arms
reconverge upstream of the guard with EXEC restored full) -- the
threshold-70 case, where one wave takes the arm and the other does not, is
interpreter-only evidence; the device draws use thresholds 200 and 10,
covering the all-take and none-take arms --
each checked against a model from sections 5.4 to 5.6 (positions and
parameters past the join, the arm slot holding `(0, 1, 2)` culled at
`V' <= 2`, every other primitive slot the culled initialisation) over six
count requests; and the refusals by name (lane-only, not-equal, a
constant no thread has, an unrestored EXEC-greater prefix, the guard in a
loop, a send block with two predecessors, two sends, an export
dominating the send, a channelled arm position export, two arm primitive
exports, an arm parameter export, an EXEC restore in the arm before the
primitive export (whose snapshot would race across the elected wave),
wave-index prefix branches past the join (the other wave, wave 0, and the
sending wave itself skipping), a `v_mbcnt` addend zeroed by a vector move
under a narrowed EXEC, a wave64 low count alone standing in for the lane,
and an SDWA byte select on the wave base in the final add). Serial SPIR-V dumps at the base (`5d7c5d6`)
and the head, from `cargo test --workspace -- --test-threads=1` alone in
each dump directory, hold 981 modules at the base and 983 at the head:
none changed by name and SHA-256, the two new ones the late test modules,
so every entry-elected form is word-identical. With the demo dumps added
(`gfxstage --mesh` on both sides, and `--mesh --wave-state`/`--mesh --lds`
at the head) the totals are 987 and 996 with still none changed among the
common names (the nine new files are the two late test modules, the two
late demo modules and the head-only wave-state/lds demo dumps);
`spirv-val --target-env vulkan1.3` passes all 996 head modules. The gate
counts at the head are 669 (gfx10-spv, three new), 382 (gantry-host)
and 122 (gantry-host-api).

The demo, `gfxstage --mesh`'s late section (`gfxstage/mesh.rs`): the wide
strip with the late guard after a thread-index prefix diamond (against
the runtime threshold in `s1`, whole-wave empty at threshold 200) and no
primitive export after the join, at `elected = 0` and `70`, five draws
each (`V128 P128`, `V70 P128`, `V128 P70`, `V0 P128`, counts clamped):
only triangle `elected` can draw, through the arm primitive, and only
when it is in range. On the RX 7900 XT (AMD RX 7900 XT/XTX (RDNA3)) with `--validation`:
10 draws, 18,040 pixels equal to the edge-function reference (10 covered
pixels per full draw at `elected = 0`, 11 at `70`), two new refusals by
name (seven in all), 0 validation errors. The late pipelines pin
subgroup size 64 through `create_mesh_pipeline_ex`; on a device that
cannot give the mesh stage that size (lavapipe) the refusal by name
turns the late section into a named `SKIPPED:` line. `--mesh
--wave-state` and `--mesh --lds` pass unchanged.

Documents this slice updates: `CONTRIBUTING.md` (the status paragraph, the mesh
bullet and demo table), `README.md` (the mesh status row),
`docs/demos.md` (the `--mesh` row) and this RFC. The arm snapshot adds one
`Workgroup` word (4 bytes) to a late module with an arm primitive export,
counted with the rest by the
host's `mesh shared memory` scan (section 7.3 row 7b); modules without
one are unchanged.

### 12.11 The B form as landed (#378)

The programs #362 accepts are then refused as `mesh barrier placement`:
they hold an `s_barrier` in the block directly after the allocation send,
inside the guarded region, so it is not on every path, and a second
`s_barrier` in the join. The section 5.4 B form accepts that shape, and
only when the barrier sequences are provably one rendezvous: the send
block ends in a wave-uniform branch to the join or to the arm block `B`,
`B` jumps to the join, the join's predecessors are exactly guard, send
and arm, neither send nor arm writes EXEC, the region is outside loops,
the join lies on every path and holds the program's own `s_barrier`, and
no block reachable from the guard holds an LDS/GDS access or a
buffer/flat/image/scalar/scratch load, store or atomic. Then `B`'s
barrier emits nothing: per wave, the elected wave's `B` arrival and the
other wave's join arrival complete one phase, at the point the lowering
puts the join barrier, and the remaining difference (the elected wave's
join barrier waiting on the other wave's termination) is observable only
through cross-wave memory reachable from the guard, which the condition
excludes. Every other barrier keeps section 5.9's rule.

The conditional arm gets a `valid` flag: `S` stores `value = 0` and
`valid = 0` and `B` stores `value = word` then `valid = 1`, each guarded
literally by `thread == c` (never `lane == 0`), into the late form's
snapshot word (reused as `value`) and one new `Workgroup` word; the join
replays under `valid && thread == c && c < P'` after the barrier, counts
and slot initialisation, with the value load inside the guard. All of
this lives only in the B-form branch of the late-join check, so the
send-block form's modules are word-identical (serial dumps: no common
module changed). The thread-index proof also takes `v_lshl_add_u32`
(extracted wave index, scalar or VGPR copy or plus a proven-zero addend,
shifted by `log2 W`, plus the lane) and `v_add_lshl_u32` with shift 0.

The proofs are value-based on the group interpreter over hand-encoded
programs reproducing the shape class for class, including the guard's
full instruction sequence from the saved-pair phi, at several elected
threads in both gate polarities, with a culled arm word and each refusal
of section 5.4's B form by name; a graph test pins the `cfg::plan`
ladder (entry guard, steps send and arm, exit join) and that every
invocation reaches the join. The demo, `gfxstage --mesh`'s B-form
section, draws both gate polarities at two elected threads against the
edge-function reference. Documents this slice updates: `CONTRIBUTING.md`,
`docs/demos.md`, the demo in `crates/gantry-host/src/bin/gfxstage/mesh.rs`,
and this RFC.

## 13. Order and the census

The order that moves the census most for the least line count is H1, H2, H3,
S8a, S8b in that sequence. After S8b, the shape-only census run is repeated and reports,
by name, how many mesh programs clear the stage gate, how many take the join
form, how many are wave-state, which refusal of section 6 dominates, and how
many are left behind other gates (the heap-root gate first; the 16-bit gate is
lifted for the mesh stage by #330, section 12.7). Those
four counts decide whether S8c and S8d are worth their lines. This RFC
predicts none of them.

## 14. Not modelled yet

Each item is a new default method, a new `Features` field, a new refusal-name
row or a later RFC, and none changes a signature in section 7.

- **Amplification shaders** (section 9).
- **Per-primitive attributes**, `SV_RenderTargetIndex`, `SV_ViewportIndex`, a
  shading rate, a primitive id, `pos1`-`pos3` (clip and cull distance): none in
  the evidence, all refused by name (section 6).
- **Line and point output.** Triangles only (`mesh output topology`).
- **Geometry shaders and NGG without a mesh stage**: 195 records (0.7%), a
  different stage with its own emit model.
- **Edge flags.** The decoder documents an edge flag above each index; a fill
  draw ignores it. A polygon-mode line draw of a mesh pipeline would need it,
  and `RasterState` offers none today.
- **Omitting the cull array** for a program that never sets bit 31 (a
  constant-bit proof in the translator), to recover 512 bytes of output memory
  at 128 primitives (risk R3).
- **Mesh queries** (`meshShaderQueries`, false on AMD RX 7900 XT/XTX (RDNA3)) and multiview.
- **A clamping shader** for GPU-written group counts (O5).
- **Initialising unexported vertex slots** (O4).

## 15. Open items

| # | Item | What settles it |
|---:|---|---|
| O1 | The `exp prim` word's layout (9-bit indices at 0/10/20, edge flags, bit 31) is the decoder's convention, not AMD's guide. | An independent source of console-ISA mesh programs whose rasterised result is known from their D3D12 source: if AMD's public offline compiler, or the owner's own capture, supplies one, S8a's demo adds the program and compares; until then every readback proves the module does what section 5.6 says, not that the console does. |
| O2 | The flattening of a 2D or 3D group id (section 5.3). | The same independent source, with a `DispatchMesh` of more than one dimension. The dominant `(n, 1, 1)` case is exact regardless. |
| O3 | How many programs take the join form, and how many are wave-state. | The post-S8b census run (section 13). |
| O4 | Whether to initialise unexported vertex slots. | A program in the evidence that exports fewer positions than it allocates vertices for and then references the unexported one. None is known. |
| O5 | A clamp for GPU-written group counts. | A device that hangs on an out-of-range record, or a caller who needs it. |
| O6 | How many of the 3,523 mesh executions are `ExecuteIndirect` with a single `DISPATCH_MESH` argument. | The route's count at H3. If most carry root arguments too, RFC 0009 section 5's command-signature growth becomes the next mesh blocker. |
| O7 | What `ESVertCount` and `GSPrimCount` (SGPR 3) hold for a mesh dispatch. | The S8a census run reports how many programs read them (`mesh wave info field`); if many do, the owner's source decides the values. |

O1 and O2 are shared-convention errors: an emitter and a reference both written from the decoder's reading agree and are both wrong. [RFC 0016](0016-gfx10-reference-interpreter.md) section 7.6 names this as the case a differential harness cannot catch, so the interpreter's export model for mesh stays an open item there too.

## 16. Documents this change updates

- `README.md`: the RFC index line and the status tables (the S8 row now links
  this RFC; the mesh-shader row links it).
- `docs/architecture.md`: the design-record table row and the mesh row of the
  default-method table.
- [RFC 0003](0003-spirv-backend.md): the S8 entries point at this RFC.
- [RFC 0009](0009-hostgpu-api-growth.md): section 4.3 and section 5's "indirect
  mesh draws" bullet point at it.
- [RFC 0010](0010-hostgpu-execution.md): section 7's `CreateCommandSignature`
  row and section 8.1's "not on the census path" sentence, with the reason.

No code and no test changes: the `HostGpu` surface, `Features` and the demos are
as they are, and the slices change them one issue at a time.

## 17. Risks

| # | Risk | Mitigation |
|---:|---|---|
| R1 | The primitive word's layout is the decoder's (O1). A wrong layout would pass every readback and mis-draw real programs. | The label "decoder" in the module's own doc, the open item, and the independent-source check before S8b closes. |
| R2 | The join form depends on one `OpControlBarrier` in uniform control flow. A driver that treats the barrier before `OpSetMeshOutputsEXT` differently from the specification's text would hang or drop a group. | The validation layer and the device readback cover it; the shape is the one the SPIR-V extension's rules describe (uniform, before any output write). A device-specific failure becomes a named refusal rather than a workaround. |
| R3 | Vulkan charges the cull flag against output memory and D3D12 does not (section 5.8): a D3D12-valid program at the edge fails `mesh output memory`. | The refusal is by name and a count in the census; the deferred cull-array omission removes the cost for programs that never cull. |
| R4 | `LocalInvocationIndex` in lane-local mode is the right thread index only because the program's own index arithmetic is the identity on it. A program that scrambles the index (a swizzle between wave, lane and the export slot) would be wrong. | The census shape is lane *n* exports *n*; the hardware slot rule is the same function the program uses, so a swizzle in the program changes only the program's own use of its index, not the slot. A program that stores a swizzled index into an export slot has no slot rule of its own and is not in the evidence. |
| R5 | Wave-state mode on a device whose mesh stage lacks `requiredSubgroupSizeStages` is refused outright. Lavapipe is such a device, so CI proves the refusal and not the pixels (D13). | The slice's demos run on AMD RX 7900 XT/XTX (RDNA3); the lavapipe branch is named, not silent. |
| R6 | `maxPreferredMeshWorkGroupInvocations` on a device could be below 128 and cost performance. | Not a limit and not refused; recorded in the `probe` line so the number is visible. |
| R7 | Overlap with the heap-root and 16-bit gates (section 1.1): the mesh gate lifted does not mean the program translates. (The mesh stage takes 16-bit parameter rows since #330, section 12.7; the caller still derives both stages' `ParamWidths` from one signature.) | Section 13's census run reports the records left behind by name. |
