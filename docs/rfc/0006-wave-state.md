# RFC 0006 — Wave state for EXEC restores

Status: S6a (issue #59) and S6b (issue #69) landed. It supersedes the S4b/S4c
refusal guidance in [RFC 0003](0003-spirv-backend.md) section 4 and the EXEC
invariant in [CONTRIBUTING.md](../../CONTRIBUTING.md); the remaining refusals are listed in
section 7. Fragment WQM analysis (`WqmState`, `WqmOrigin`, `sub_of`) was
subsequently extracted from `spirv/exec.rs` into `spirv/wqm.rs` (#436).

## 1. The problem

The ISA's EXEC is a 64-bit mask. A scalar instruction is executed once for
the wave, and so is a branch: `s_cbranch_execz` is taken when no lane of the
wave is active, not when this invocation's bit is clear. The emitter models
EXEC as one boolean per invocation (`exec.rs`, `emit_compute/mod.rs`), and the
S4b slice necessarily emitted `s_cbranch_execz/execnz` as a branch on that
boolean. The two models disagree as soon as a wave has both active and
inactive lanes:

- the hardware runs the guarded region for the whole wave whenever any lane
  is active, with the inactive lanes predicated off by EXEC;
- the emitted module runs the region only for the invocations whose boolean
  is true, and sends the rest down the other arm.

A scalar save or restore inside that region then has different effects in
the two models. A restore `exec = saved` revives lanes in the hardware; in
the module it runs only on the arm those lanes took, or not at all. A store
that consumes the restored mask is therefore dropped for revived lanes, or
recorded for lanes the wave never runs it for. The adversarial suite now
refuses the shapes rather than emit them (`check_exec_branches`,
`check_exec_widen`, `check_guard_phis` in `spirv/exec.rs`):

- a widening restore inside a guarded arm whose store must see the revived
  lanes (`a_restored_mask_consumed_by_a_store_inside_the_guard_is_refused`);
- the same restore and store inside the terminal arm of `if (!exec) return`
  (`a_restored_mask_consumed_by_a_store_in_the_terminal_arm_is_refused`);
- a restore in the continuing arm of a terminal early-out, followed by a
  store (`a_restore_after_a_terminal_exec_guard_is_refused`);
- a nested save/restore whose restore widens to the body's incoming mask and
  a VGPR write consumes it
  (`a_nested_restore_inside_the_guarded_body_is_refused`);
- and the wider family where a guarded region writes a scalar or a VCC that
  the merge reads (`exec branch after scalar`).

The same disagreement is the documented reconvergence gap. An EXEC phi at
the merge of an `s_cbranch_execz` diamond is the per-invocation branch's
value, not the wave's mask, so S4c leaves the store under it unconditional
(`reconverged_masks`, `memory_guard_needed`). A narrowing diamond then
stores for lanes outside every arm's mask
(`a_reconverged_mask_keeps_a_store_unconditional`).

The root cause is the branch, not the restore. A restore is correct as a
per-invocation bit if all invocations execute it: each invocation's saved bit
is its own bit of the saved mask. What is wrong is that the module's
`OpBranchConditional` on a per-invocation boolean creates two dynamic paths,
while the hardware's branch is one path for the whole wave. The model must
make every EXEC branch wave-uniform; the restore then runs for the whole
wave and revives exactly the lanes the saved mask names.

## 2. Invariants that must survive

- **Correct lanes.** A load or store runs exactly for the lanes whose EXEC
  bit is set at that instruction. A restore sets EXEC to the saved mask,
  reviving the lanes it names. A VGPR write under EXEC keeps the old value
  for the other lanes.
- **Structured SPIR-V.** Control flow stays the plan from `cfg::plan`: one
  `OpSelectionMerge` per selection, one `OpLoopMerge` per loop, no
  unstructured branches. A wave decision changes a branch's condition, not
  the structure.
- **One module per program, no per-shader layout.** The subgroup size is a
  pipeline-creation request carried beside the module, not a module ABI and
  not a recompile per device.
- **Validation-clean.** Every accepted module passes
  `spirv-val --target-env vulkan1.3` and the Vulkan validation layer at
  pipeline creation on Windows and Linux (RADV, lavapipe).
- **Never silently wrong.** A shape the model cannot represent is
  `ShaderError::Unsupported { what }` by name, and a device that cannot run
  the module with the required wave width refuses the pipeline instead of
  guessing. There is no "probably right" path.
- **The lane bit and the wave mask agree.** At any point where a ballot is
  taken, bit `i` of the ballot is invocation `i`'s lane bit. The ballot is
  the wave's view of the same state, not a second source of truth.
- **Scalar values are wave-uniform.** An SGPR value comes from a push
  constant, a scalar load or scalar ALU on uniform inputs; a scalar derived
  from a lane bit is refused rather than treated as per-invocation. That is
  what lets `s_cbranch_scc0/1` stay a uniform branch without a ballot.

## 3. Options

### 3.1 Run the region for the whole wave with `ir::without_skips`

`ir::without_skips` turns an `s_cbranch_execz` whose target is the join of
the skipped region into a straight-line region, so every lane walks the
body with EXEC clear. For the shape

```text
saved = exec ; exec &= vcc ; if (!exec) skip ; exec = saved ; store
```

the branch disappears, the restore runs for every invocation, and a
predicated store sees the restored mask. That is the right *effect*, and it
needs no subgroup operation. But it is not a model for the whole family:

- `skipped()` returns `None` as soon as the region contains `Exit::End` or
  `Exit::Indirect` (`ir.rs`), so a terminal arm that does any work before
  returning is never removed. The shape from #59 that restores and stores
  inside `if (!exec) { ... return }` stays refused.
- The branch's target must be the join and the region must be entered only
  through the branch. An if/else diamond whose taken target is the other arm
  (`if (!exec) goto B; A: ...; B: ...; merge:`) does not match, so the
  reconverging EXEC phi is unchanged.
- It only recognizes `s_cbranch_execz` (plus the far-jump `execnz` form of
  an early-out). A wave decision that is not a pure skip is out.
- It clears every phi and renames the program. The mask's SSA structure is
  gone; the store's guard must be recovered from the new straight-line
  lane bit, and the transformation has to prove that no scalar the region
  writes is observed at the join.

`without_early_outs` would remove the empty terminal arm (the restore in the
continuing arm of `if (!exec) return`), but not the terminal arm with work
or the diamond. The pass is a useful optimisation for a program that has no
wave-wide consumer, but it cannot be the correctness mechanism: a branch it
declines to remove keeps the old per-invocation semantics. Reject it as the
model; do not use it as a fallback that "usually" applies.

### 3.2 Carry the wave state as a 64-bit ballot

EXEC becomes a `uvec4` ballot carried alongside the per-invocation boolean,
phi-merged wherever the IR has an EXEC phi. Every mask write updates both the
lane bit and the mask; a restore writes the saved mask and extracts the lane
bit; a branch tests the mask. This is a faithful model of the hardware
register and it fixes every shape in section 1. It is also the natural
substrate for S6b's whole-mask reads and reductions.

The cost is real. `v_cmpx_*` would need a ballot at every narrowing, even
when the only consumer is a VGPR write or an S4c store that reads the lane
bit. The mask would be live across blocks and need `uvec4` phis at every
EXEC merge. A `Ty::Wave` slot would sit beside every mask value's boolean
slot, or the lane bit would be re-extracted at every use. Most of that state
is dead in S6a: the only whole-mask consumers are the branch test and a
future mask read. It is the right model for a slice that needs the mask as a
value across edges; S6a does not.

### 3.3 A vote-only model

`s_cbranch_execz/execnz` and `s_cbranch_vccz/vccnz` are zero/nonzero tests.
`OpGroupNonUniformAny` over the lane bit answers exactly that, with a
boolean result and no `uvec4`. A vote-only model is the smallest correct
fix for #59: it makes the branch uniform and leaves every per-lane
representation alone.

It does not serve S6b's whole-mask work. A reduction such as `v_mbcnt`, a
raw mask read, or a `BallotBitCount` needs the mask itself, so S6b would add
`OpGroupNonUniformBallot` and a second group primitive next to the vote.
The ballot's integer zero test subsumes the vote for branches, so the
shared model uses the ballot as its one group primitive. The vote remains a
valid fallback for a branch on a device that supports `VOTE` but not
`BALLOT`; the host contract in section 4.6 requires `BALLOT` for S6b, so the
fallback is not the chosen path.

### 3.4 Chosen: the lane-bit model with an on-demand ballot

The lane bit stays canonical. The wave mask is materialised by
`OpGroupNonUniformBallot` only where the ISA reads the whole mask: an EXEC
branch test, a VCC branch test (S6b), a mask save whose result is used as a
mask (S6b), and a reduction (S6b). The ballot is an SSA temporary in the
block that reads it; it is not carried in a variable, not phi-merged in
S6a, and not stored in the EXEC value. The restore stays a per-invocation
bit copy, which is exact once the branch is uniform. The predicated store
keeps consuming the lane bit. This is the hybrid: per-invocation bits for
lane-local work, an explicit 64-bit ballot at every wave decision, and no
dead mask state in between.

This model fixes all of section 1 with one semantic change (the branch
condition) plus the removal of the conservative refusals. It costs one
ballot per EXEC branch and, in S6b, one ballot per whole-mask consumer. It
does not introduce a `uvec4` phi, a wave-slot map, or a second definition of
EXEC, and it is the same ballot that S6b's reductions and raw mask forms
will consume.

## 4. The chosen model

### 4.1 The argument in one paragraph

Every branch in the IR is scalar. `s_cbranch_scc0/1` reads SCC, which is a
wave-uniform scalar (the emitter already refuses a live SCC after scalar
arithmetic). `s_cbranch_execz/execnz` is replaced by a zero test on a ballot
of the lane bits. `s_cbranch_vccz/vccnz` (S6b) is the same test on a ballot
of the VCC lane bits. No emitted branch tests a per-invocation boolean
directly. By induction from the uniform entry, every invocation executes the
same block in the same order. A save therefore executes for all invocations
and each invocation's saved bit is its own EXEC bit; a restore executes for
all and copies each saved bit back; a store is predicated on the lane bit,
so it runs for exactly the restored lanes. The reconverged EXEC phi is the
value of the one arm the wave took. A terminal arm is entered only when the
wave's ballot is zero, and a restore in it runs for the whole wave.

### 4.2 Types, capabilities and constants

The module is SPIR-V 1.6 already. A module that has a wave decision adds:

```text
OpCapability GroupNonUniform          ; 61, the parent capability
OpCapability GroupNonUniformBallot    ; 64
%uint    = OpTypeInt 32 0
%uvec4   = OpTypeVector %uint 4
%subgroup = OpConstant %uint 3        ; Subgroup scope
```

`OpGroupNonUniformBallot`'s result is a `uvec4`, not a 64-bit integer: SPIR-V
defines the ballot as four 32-bit bitfields, with the first invocation in the
lowest bit of the first component. For a 64-lane subgroup, component 0 is
EXEC_LO and component 1 is EXEC_HI; components 2 and 3 are zero. For a
32-lane subgroup (a wave32 program), component 0 is the mask and component 1
is zero. The zero test ORs components 0 and 1 (or all four); it never treats
the `uvec4` as a scalar.

No extension is needed: `OpGroupNonUniformBallot` is core SPIR-V 1.3 and the
capability is `GroupNonUniformBallot` (which depends on `GroupNonUniform`).
The Vulkan feature is `VkPhysicalDeviceSubgroupProperties::supportedOperations`
including `BASIC` and `BALLOT`, and `supportedStages` including the stage;
S6b's mask-relative broadcast also needs
`VkPhysicalDeviceVulkan12Features::subgroupBroadcastDynamicId`. The host checks
all of them before it creates the pipeline (section 4.6).

A module with no wave decision does not declare either capability and does
not request a subgroup size; its behaviour is lane-local and unchanged.

### 4.3 The lane bit, the ballot and the zero test

Entry defines the lane bit `true` for every existing invocation, as today;
no ballot is taken at entry. A wave decision in a block emits:

```text
%mask = OpGroupNonUniformBallot %uvec4 %subgroup %lane
%lo   = OpCompositeExtract %uint %mask 0
%hi   = OpCompositeExtract %uint %mask 1
%any  = OpBitwiseOr %uint %lo %hi
%nz   = OpINotEqual %bool %any %uint_0
```

`%lane` is the per-invocation boolean in force (the IR's EXEC value, or the
VCC value for an S6b branch). `%nz` is uniform: every invocation computes the
same bitfield and the same comparison. `s_cbranch_execz/execnz` uses `%nz`
as the condition and lets the existing `invert` in `terminator` swap the
taken and not-taken labels for `execz`; the `OpSelectionMerge`/`OpLoopMerge`
stays where `cfg::plan` put it. For an S6b `s_cbranch_vccz/vccnz`, `%lane` is
the VCC boolean and the same ballot and zero test follow.

The group instruction must be in uniform control flow: every invocation in
the subgroup that reaches the branch executes it, and the program-ordered
instructions before it are the same for all. That is exactly the induction
in section 4.1; the emitter must never branch on a per-invocation boolean,
so no block is reached by a subset of the wave.

The existing refusals are what make that induction true for the supported
instruction set. `operand` returns `raw mask read` when an ordinary dword
wants a Bool value, so scalar arithmetic cannot turn a lane bit into a
scalar; a mask op that would write a live SCC is refused (`scc after
arithmetic`); and a scalar branch reads SCC, which is the same for every
invocation that executes the scalar path. The only new branch form is the
ballot zero test, and it is uniform by construction. A future form that
cannot be proven uniform must be refused rather than emitted into undefined
behaviour.

### 4.4 The save, the restore and the saved pair

S6a keeps the S4b representation of a saved mask pair: two IR dwords whose
lane bit is the invocation's EXEC bit. The pair is not a whole-mask value in
S6a: both dwords name the invocation's lane bit, so the high dword is not the
other 32-lane half the ISA would hold (the existing `mask_high_values`
refusal stays).

```text
; s_and_saveexec_b64 s[12:13], vcc
%old    = <incoming EXEC lane bit>
%src    = <vcc lane bit>
%saved  = OpCopyObject %bool %old        ; s12 and s13 name this bit
%lane'  = OpLogicalAnd %bool %old %src

; s_mov_b64 s[12:13], exec
%saved  = OpCopyObject %bool %old

; s_mov_b64 exec, s[12:13]   (the restore)
%lane'  = OpCopyObject %bool %saved
```

The save, the restore and the mask operations execute for the whole wave
because the branches around them are uniform. Each invocation's saved bit is
its own EXEC bit at the save; the restore copies it back. The wave mask at
any later decision is `OpGroupNonUniformBallot(%lane)`; because the save was
uniform, that ballot is the saved mask. No ballot is needed in the save or
the restore themselves, and no lane bit needs to be extracted.

If S6b makes a mask pair a materialised whole mask (a b64 read, a reduction,
a raw mask form), the pair's value becomes a `uvec4` and a restore uses the
extraction instead:

```text
%saved_mask = OpGroupNonUniformBallot %uvec4 %subgroup %old
%lane'      = OpGroupNonUniformBallotBitExtract %bool %subgroup %saved_mask %subgroup_id
```

`%subgroup_id` is `SubgroupLocalInvocationId` (BuiltIn 41) loaded from an
`Input` u32 declared in the entry point interface; it is the invocation's
lane id, 0..63. This is the only place a lane bit is extracted, and it exists
because a materialised mask is the source. S6a does not emit it.

### 4.5 The predicated store and the reconverged EXEC phi

The S4c store helper is unchanged. Its guard is the lane bit:

```text
%allowed = %lane
OpFunctionCall %void %guarded_store %address %value %allowed
; inside the helper: the guarded block stores; the other lane records nothing
```

A load helper returns 0 outside the guard and `OpSelect(%lane, loaded, old)`
keeps the destination, as today. A VGPR write remains
`OpSelect(%lane, new, old)`.

After a restore, `%lane` is the restored bit, so a store runs for exactly the
revived lanes. Under an EXEC phi at a selection merge, `%lane` is the phi's
boolean; all invocations took the same arm, so the phi is the wave's mask and
the store is predicated on it. The `reconverged_masks` exception and the
unconditional store path are removed. The narrowing diamond now stores only
the taken arm's lanes.

The `execguard` demo is the readback check that the change is invisible where
it should be: at the store after its restore, the saved entry mask is all
four lanes, so the guarded store runs for all four and still reads back
`[9, 7, 0, 0]`. The module now contains a guarded helper where it previously
had an unconditional store; the test's `OP_FUNCTION`/`OP_STORE` assertions
flip, the readback does not.

### 4.6 Subgroup size: request the program's wave width

The required size is the IR's wave width: `64` for `program.wave64`, `32`
otherwise. It is not a device default and not "whatever the driver picked".
The host request is `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`
chained into the pipeline's `VkPipelineShaderStageCreateInfo`:

```text
VkPipelineShaderStageRequiredSubgroupSizeCreateInfo {
    requiredSubgroupSize = 64 (wave64) or 32 (wave32)
}
```

The host checks, before creating the pipeline:

- `features.subgroup_size_control` is enabled;
- the size is a power of two and within `minSubgroupSize`/`maxSubgroupSize`;
- `requiredSubgroupSizeStages` includes the stage;
- `supportedStages` includes the stage;
- `supportedOperations` includes `BASIC` and `BALLOT` (and `VOTE` if a
  vote fallback is ever used);
- `subgroupBroadcastDynamicId` is enabled; S6b's first-active-lane select and
  computed `v_readlane` index are mask-relative broadcast ids, which Vulkan
  forbids without it.

`ComputePipeline::new` takes the requirement (`Option<u32>` or the module's
`required_subgroup_size`) so a caller cannot forget it; the host's WGSL test
shaders pass `None`, and a module without a wave decision passes `None`.
`REQUIRE_FULL_SUBGROUPS` is not set in S6a or S6b. The demos run four
threads; a partial subgroup's ballot contains exactly the existing
invocations, which is the console's valid-lane EXEC. Requiring full subgroups
would force the local size to a multiple of the subgroup size and is not
needed for lane bits, restores, `v_mbcnt` or the lane broadcasts: the ballot
and its find-LSB only name existing invocations. The shader does not read
`SubgroupSize` as the console's wave width: the IR's `wave64` flag and the
ballot's existing-lane bits are the source, so a four-thread workgroup in a
32- or 64-lane subgroup is modelled as four valid lanes.

The probe on the dev box: all three GPUs report a default subgroup size of
64, `subgroupSizeControl` min 32 / max 64, and `requiredSubgroupSizeStages`
covering fragment, compute, task and mesh on both 7900s (compute only on the
integrated GPU). The wave64 compute shapes request 64 on AMD RX 7900 XT/XTX (RDNA3); the
wave32 demos request 32. On devices with explicit stage size control the
default is never relied on: RADV can default compute to wave32. Only when
explicit stage control is unavailable does RFC 0024's exact default-width
fallback accept a request equal to the reported default `subgroupSize` (for
example 32 on MoltenVK).

For graphics and mesh pipelines, `GraphicsPipelineDescEx` (`HostGpu::create_graphics_pipeline_ex`)
carries optional `vertex_subgroup_size` and `fragment_subgroup_size`, and
`MeshPipelineDescEx` carries optional `fragment_subgroup_size` alongside its
mesh-stage `subgroup_size`. With explicit stage size control each pinned
graphics/fragment stage chains `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`
without `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT`
(`VUID-VkPipelineShaderStageCreateInfo-flags-08988` restricts that flag to
compute/mesh/task). Zero or non-power-of-two widths are refused with
`GpuError::InvalidArgument("subgroup size")`, and missing `subgroupSizeControl`,
missing stage bits in `requiredSubgroupSizeStages`, or out-of-range widths are
refused with `GpuError::Unsupported("subgroup size")`.

**Exact default-width fallback (RFC 0024).** When explicit stage size control
is unavailable (for example MoltenVK reports `subgroupSizeControl` with
`requiredSubgroupSizeStages = 0` and default `subgroupSize = 32`), the same
checks accept a request only when the power-of-two width equals the reported
default `subgroupSize`, the stage and module's subgroup operations are
supported, and (for mesh) `computeFullSubgroups` holds with X a multiple of
the default width (`VUID-...-flags-02759`). The pipeline then omits
`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`; `ALLOW_VARYING_SUBGROUP_SIZE_BIT`
is never set, compute/vertex/fragment never set `REQUIRE_FULL_SUBGROUPS`, and
mesh keeps `REQUIRE_FULL_SUBGROUPS` in fallback. A width other than the
reported default (16 or 64 on a 32-wide default device) is still refused by
name; there is no silent split or general subgroup-size pinning. Because
Gantry emits SPIR-V 1.6, the specification still permits varying subgroup sizes
in `[minSubgroupSize, maxSubgroupSize]` without the required-size structure;
the fallback is exact when the range is a singleton and otherwise relies on the
implementation honoring its advertised default width (validated on Apple
Silicon hardware). `Context::compute_subgroup_size_plan[_ops]` reports whether
the selected `SubgroupSizeMode` is `Explicit` or `DefaultWidthFallback`;
`Context::require_compute_subgroup_size[_ops]` remain `Result<()>` wrappers.
The two-wave32 split is still not a fallback for a different width.

### 4.7 When the device refuses the size

The two-wave32 split is **not** a correct fallback for a shader with a wave
decision. Take a 64-lane wave whose EXEC is zero in the low half and nonzero
in the high half. Hardware takes the not-taken path for the whole wave and
runs the guarded region with the low half predicated off. Split into two
32-lane subgroups, the low half sees a zero ballot, takes the other arm, and
runs a restore and a store the 64-lane wave never runs. The halves disagree
on a branch that is one branch for the console wave.

The fallback is therefore:

- **A wave-state module** (one that emits a ballot) requires the exact
  wave width. If the device cannot provide it, or lacks `subgroupSizeControl`,
  `BASIC`, or `BALLOT` for the stage, pipeline creation fails with an error
  naming the missing piece. No silent split, no wrong-lane execution.
- **A lane-local module** (no ballot; no whole-mask test) keeps the current
  behaviour and runs at the device default. The two-wave32 split is exact
  for it: every instruction is per lane, and the scalar path is uniform
  within each subgroup; different subgroups may take different paths, which
  is what two console waves do. No whole-mask decision exists to disagree
  across them.
- A wave64 wave-state module on a 32-only device, or a wave32 wave-state
  module on a 64-only device, is refused. A 64-wide subgroup can assign lane
  ids 32..63 to a second wave32 wave (or to lanes that the program's 32-bit
  mask does not model), so the request pins the width even when the current
  workgroup is small.

### 4.8 Why the reconvergence gap closes

The reconverging diamond is the same argument. Before the branch, the wave
has a mask; the ballot says whether any lane is active. If yes, every
invocation falls through to arm A and arm B is not run; if no, every
invocation takes arm B. The EXEC phi at the merge therefore names the mask of
the arm the wave took, not a mixture of two arms. A store under the phi is
predicated on the phi's lane bit, so only lanes in that arm's mask store.
The `a_reconverged_mask_keeps_a_store_unconditional` test becomes the
predicated version; the `execwave` narrowing-diamond case proves it by
readback (section 6).

## 5. Slices

### 5.1 S6a: wave decisions and EXEC restores (landed)

- Add `GroupNonUniform`/`GroupNonUniformBallot`, the `uvec4` type and the
  `Subgroup` constant when a module has a wave decision; emit the ballot and
  the zero test in `branch_condition` for `s_cbranch_execz/execnz`.
- Keep the lane-bit save/restore from S4b; remove `check_exec_branches`,
  `check_exec_widen`, `check_guard_phis`, `exec_live_values`, `tainted_vcc`
  and `reconverged_masks`. Remove the `reconverged` parameter from
  `memory_guard_needed`/`predicated_memory` so S4c predicates a reconverged
  mask like any other.
- Add the host subgroup request and the exact-width refusal; pass the
  module's requirement through `ComputePipeline::new`.
- Add the #59 emission tests, flip the refusal tests, update `execguard`'s
  module-shape assertions, and add the `execwave` demo (section 6).
- Update `CONTRIBUTING.md` (EXEC invariant, known-fidelity gaps, whole-mask list),
  the README status table, RFC 0003's S4b/S4c text, and this RFC's status
  when the code lands.

### 5.2 S6b: VCC branches and reductions (landed)

- `s_cbranch_vccz/vccnz`: the VCC lane bit is balloted and tested with the
  same zero boolean as an EXEC branch, so a non-empty VCC mask runs one arm for
  the whole wave.
- The mask stays per-invocation booleans and is materialised only at a
  consumer. `v_mbcnt_lo/hi_u32_b32` implements the ISA's
  `D = S1 + popcount(S0 & ThreadMask)`, with
  `ThreadMask = (1 << LaneId) - 1` in the selected 32-bit half and
  `SubgroupLocalInvocationId` as the lane; a raw VCC or EXEC half is one
  ballot's component, an ordinary dword or literal is used as is.
- `v_readfirstlane_b32` broadcasts the first active lane's value: the EXEC
  ballot's lowest set bit (`OpGroupNonUniformBallotFindLSB`) and
  `OpGroupNonUniformBroadcast`; with no modelled mask, or an empty ballot, it
  is lane 0 (the SPIR-V find-LSB result is undefined for zero, so the emitter
  selects zero explicitly). `v_readlane_b32` broadcasts an explicit lane,
  masked to the wave width.
- A saved pair's low dword can feed `v_mbcnt` (a ballot recovers the saved
  mask); its high dword, arbitrary pairs, raw mask dword moves and
  `vccz`/`execz` integer operands stay refused by name.
- `waveops` is the device proof: a VCC branch, `v_mbcnt`, `readfirstlane`
  with a full and a narrowed EXEC, and `readlane`. It runs on AMD RX 7900 XT/XTX (RDNA3) and on
  lavapipe when the wave-state properties are present.

### 5.3 Handoff to #59

#59 implements S6a only. It starts from this RFC after it merges, rebases on
`main` (the S5e1 worker is editing `spirv/` image code and tests in
parallel; there is no file conflict in the RFC, but the worktree must be
current), and touches:

The stage refactor (#246) subsequently moved `spirv/emit_compute/{mod,wave}.rs` to `spirv/emit_stage/{mod,wave}.rs` and `spirv/tests.rs` to `spirv/tests/`.

- `crates/gfx10-spv/src/spirv/emit_compute/mod.rs`: the capability/type/constant
  prelude, `memory_guard`, and the `Compute` state;
- `crates/gfx10-spv/src/spirv/emit_compute/wave.rs`: `branch_condition` and the
  EXEC/VCC mask work;
- `crates/gfx10-spv/src/spirv/exec.rs`: remove the guard analyses and the
  reconverged set; keep `program_uses_exec`, `live_values`,
  `mask_high_values`;
- `crates/gfx10-spv/src/spirv/tests.rs`: the #59 shapes and the flipped
  tests;
- `crates/gantry-host/src/context.rs` and `pipeline.rs`: record the
  subgroup properties, request the width, refuse the pipeline when it is
  unavailable;
- `crates/gantry-host/src/bin/execwave.rs` (new) and
  `scripts/linux-validation.sh`;
- `docs/rfc/0003-spirv-backend.md`, `docs/rfc/0006-wave-state.md`,
  `CONTRIBUTING.md` and `README.md` when the slice lands.

## 6. Oracle

### 6.1 Unit tests

Every accepted module passes `spirv-val --target-env vulkan1.3` (dump with
`GANTRY_SPV_DIR`); every refused shape asserts its `Unsupported { what }`.

- `the_execguard_demo_program_is_translated`: one
  `OpGroupNonUniformBallot`, the branch condition derived from
  `OpBitwiseOr`/`OpINotEqual`, the store now inside the S4c helper (a
  function call, one `OpStore` in the helper), six `OpSelect`s and three
  `OpLogicalAnd`s unchanged. Readback stays `[9, 7, 0, 0]`.
- The four #59 shapes emit instead of refusing: the guarded restore + store,
  the terminal-arm restore + store, the continuing-arm restore + store, and
  the nested restore. Assert the store is predicated on the restored lane bit
  and that the branch condition is the ballot zero test.
- `an_exec_restore_observed_after_the_guard_is_refused`,
  `a_scalar_write_observed_after_the_guard_is_refused`,
  `a_scalar_vcc_write_observed_after_the_guard_is_refused`,
  `a_zero_exec_arm_restore_is_refused` and the related refusals become
  emission tests with the same program words; the "exec branch after
  mask/scalar" strings no longer appear.
- `a_reconverged_mask_keeps_a_store_unconditional` becomes
  `a_reconverged_mask_predicates_the_store`: one guarded-store call, the
  guard is the merge's lane bit, and no unconditional `OpStore` in `main`.
- The narrowing diamond: the merge's guard is the taken arm's lane bit; the
  other arm's lanes are not stored. `execmem`'s three accesses keep their
  distinct guards; `execguard`'s store is guarded but its restored bit is
  true for all four lanes, so the readback is unchanged.
- `a_mask_narrowed_widened_and_narrowed_structures` keeps its one guarded
  store and its "first narrowing still consumed"; the widening restore
  between the two narrowings is now legal because the control flow is
  uniform.

### 6.2 Demos and device readbacks

`execguard`, `execmem`, `execwave` and the new `waveops` run on AMD RX 7900 XT/XTX (RDNA3) with
`--validation`; `execwave` and `waveops` are added to
`scripts/linux-validation.sh` so CI runs them on lavapipe. `execwave` uses four
threads, `v0 = lane * 4`, a 0xCCCCCCCC fill where a missing store must be
visible, and one dispatch per case:

| Case | Shape | Wave64 readback | Pre-S6 emission |
|---|---|---|---|
| W1 guarded restore | `saved = exec ; exec &= (v0<8) ; if (!exec) skip ; exec = saved ; v1 = 9 ; store` | `[9, 9, 9, 9]` | refused; forced `[9, 9, 0, 0]` |
| W2 terminal arm | `if (!exec) { exec = saved ; v1 = 9 ; store ; return } ; v1 = 7 ; store` with a partially active wave | `[7, 7, 0xCCCCCCCC, 0xCCCCCCCC]` | refused; forced `[7, 7, 9, 9]` |
| W3 continuing arm | `if (!exec) return ; exec = saved ; v1 = 9 ; store` | `[9, 9, 9, 9]` | refused; forced `[9, 9, 0xCCCCCCCC, 0xCCCCCCCC]` |
| W4 nested restore | outer save, inner save/restore to the body's mask, `v1 = 9`, outer restore, store | `[9, 9, 0, 0]` | refused (values would be correct) |
| W5 narrowing diamond | `s_cbranch_execz -> B`; A (fall-through) and B narrow EXEC; `v1 = 9`; store | `[9, 0xCCCCCCCC, 0xCCCCCCCC, 0xCCCCCCCC]` | emitted unconditional; `[9, 0, 0, 0]` |

`waveops` (S6b) uses the same four threads and fill:

| Case | Shape | Readback |
|---|---|---|
| V1 `vccnz` | mixed VCC (lanes 0, 1) branches to the 9 arm | `[9, 9, 9, 9]` |
| V2 `vccz` | the same mixed VCC does not take the 11 arm | `[7, 7, 7, 7]` |
| V3 `mbcnt` | `v_mbcnt_lo/hi(exec_lo, 0)` is the active-lane index | `[0, 1, 2, 3]` |
| V4 `readfirstlane` | lane 0's `v0 + 4` broadcast | `[4, 4, 4, 4]` |
| V5 `readlane` | lane 2's `v0` broadcast | `[8, 8, 8, 8]` |
| V6 narrowed | lanes 1-3 active; the first active lane's `v0 + 4` is 8 | `[8, 8, 8, 8]` |
| V7 empty EXEC | EXEC cleared; the ISA reads lane 0's `v0 + 4` | `[4, 4, 4, 4]` |

V1 and V2 distinguish the wave's zero test from the per-invocation boolean:
a lane-local branch would send lanes 2 and 3 down the other arm. V6
distinguishes the first active lane from literal lane 0 (which holds 4).

`execguard` reads `[9, 7, 0, 0]`; `execmem` reads
`[7, 7, 0xCCCCCCCC, 0xCCCCCCCC]` and
`[111, 0xDEAD, 0xCCCCCCCC, 0xCCCCCCCC]`, unchanged. The four-thread
readbacks are the same in both wave widths; the wave32 build requests a
32-wide subgroup and the wave64 build requests 64. The `execwave` W-cases
use the b64 save/restore pairs and four valid lanes, so they can be built in
either width.

CI note: `execguard` becomes a wave-state module because it has an EXEC
branch, so the host asks for a 32-wide subgroup on the software device too.
Lavapipe may not offer `subgroupSizeControl` or `BALLOT`; the S6a worker
must check the software device's properties before the lavapipe job runs the
wave-state demos, and keep the lane-local demos there. `execwave` is added
to `scripts/linux-validation.sh` with that check; the device-2 readbacks are
the wave-state proof, and `spirv-val` plus the unit tests are the module
proof.

### 6.3 Commands

```text
cargo test --workspace
cargo run --release --bin execguard -- --device <N> --validation
cargo run --release --bin execmem   -- --device <N> --validation
cargo run --release --bin execwave  -- --device <N> --validation
cargo run --release --bin waveops   -- --device <N> --validation
cargo fmt -p gantry-host -- --check
cargo check --workspace --all-targets --target x86_64-unknown-linux-gnu
spirv-val --target-env vulkan1.3 <each module dumped by GANTRY_SPV_DIR>
```

The five CI checks and the Codex review gate the PR; the readbacks are the
device proof, and `spirv-val` plus `--validation` are the module proof.

## 7. Refusal cases that remain

- **No exact wave width.** A wave-state module on a device without
  `subgroupSizeControl` and without the exact default-width fallback of
  [RFC 0024](0024-subgroup-default-width-fallback.md), or without `BASIC`,
  `BALLOT`, `subgroupBroadcastDynamicId`, or the exact 32/64 width for the
  stage: the host refuses the pipeline. The fallback accepts only a requested
  width equal to the device's reported default subgroup width (and, for mesh,
  `computeFullSubgroups` with X a multiple of it); a different width, including
  16 or 64 on a 32-wide default device, is refused by name. A lane-local module
  is unaffected.
- **Raw EXEC/VCC dword reads and writes (#486 update for `vcc_lo`/`vcc_hi`, #491 update for integer-pair/bitmask `EXEC` writes).**
  `v_mov_b32 v1, exec_hi`, wave64 `s_mov_b32 exec_lo, ...` / wave32
  `exec_hi` writes (`write to exec`), `s_mov_b32 vcc_lo, scc`,
  `s_mov_b64 vcc, scc`, `s_mov_b32 vcc_lo, vcc_hi`, and
  `s_mov_b32 vcc_hi, vcc_lo` remain refused (`raw mask write` /
  `raw mask read`). By contrast, ordinary scalar SSA writes to `vcc_lo` or
  `vcc_hi` (scalar ALU, SMEM loads, `v_readfirstlane`/`v_readlane`, 64-bit
  integer shifts/logic/selects) type `vcc` as `Ty::U32` (wave32 `vcc_hi` is
  always `Ty::U32` on ordinary scalar writes) and lower with zero ballots or
  subgroup pinning when read only by ordinary consumers; when a `Ty::U32`
  `vcc` SSA value is consumed as a wave mask (`v_cndmask_b32`,
  `s_cbranch_vcc*`, `v_*_co_ci_u32`, `saveexec`/`wrexec`,
  `s_mov_b64 exec, vcc`), it converts per lane via `int_dword_mask_bool` /
  `int_pair_mask_bool` (wave64 still refuses partial or mixed `(Bool, U32)`
  pairs as `raw mask write`). Furthermore, #491 lowers integer-pair and mixed
  logic (`s_{and,or,xor,andn2,orn2,nand,nor,xnor}_b64`), `s_not_b64`,
  `s_cselect_b64`, `s_{bfm,lshl,lshr}_b64`/`s_ashr_i64`, `s_bitset{0,1}_b{32,64}`,
  `s_andn{1,2}_wrexec_b{32,64}` with integer operands, and wave32 `exec_lo`
  `s_{nand,nor,xnor,bfm,lshl,lshr}_b32`/`s_ashr_i32` writes into `EXEC`
  by extracting lane bit `lane` per invocation, conservatively dropping
  `unlaunched_masks`, `WqmOrigin`, and `FragmentExecClasses` to unknown/unsafe
  unless provably zero or provably narrowing (while preserving existing
  `raw mask write` / `write to exec` refusals on unsupported targets).
- **Wave64 `s_and_saveexec_b32`.** It leaves EXEC_HI alone; the model can
  represent the low-half AND, but S6b leaves the refusal
  (`wave64 saveexec b32`).
- **A standalone high half of a saved pair, VCC (when typed `Ty::Bool`) or
  EXEC.** In S6a/S6b the saved pair is a lane bit in both dwords, not the
  other 32-lane half; in the ISA the high dword would be lanes 32-63, but the
  model does not carry it as a separate mask. A b32 use of the high mask half
  stays refused (including a wave32 `v_mbcnt` source).
- **Arbitrary 64-bit register pairs.** An address or an integer pair is not
  a mask pair; only a pair a save wrote may be restored. `#266` (`spirv/wide.rs`)
  subsequently added 64-bit carry/borrow (`v_*_co[_ci]_u32`), 64-bit compares
  (`v_cmp[x]_*_{i64,u64}`), and 64-bit scalar shifts/`s_bfm_b64`/bit-scans
  (handling both scalar pairs and valid wave32/wave64 mask pairs), while
  general 64-bit arithmetic pairs remain refused.
- **Vector compares into ordinary SGPR pairs; SMEM loads into EXEC.**
  VOP3 compares into ordinary SGPR pairs (wave64 or non-wave32) and SMEM
  loads into EXEC stay refused; scalar ALU and SMEM loads into `vcc` are
  lifted as `Ty::U32` by `#486`.
- **Graphics-stage integer masks (#439, #446, #503).** Vertex and Fragment pipelines
  now lift integer masks (`required_subgroup_size = Some(W)` pinned without
  `REQUIRE_FULL_SUBGROUPS_BIT`). Fragment extends `FragmentExecClasses` with
  `HelperOff`, masks every Fragment data ballot with `!OpLoad(Volatile, BuiltIn HelperInvocation)` (`BuiltIn 23`), and refuses non-`HelperOff` data ballots as `"helper lane mask ballot"`. Pure-bool dead-SCC graphics shaders keep zero ballots and `required_subgroup_size = None`; #503 extends this by promoting mask-only ordinary-SGPR `Ty::U32` phis (which mix `Ty::Bool` arms with `Ty::U32` arms, e.g. `0`/`-1` initializers in WQM break-mask loops, and have zero integer-data/unpaired-half consumers) to `Ty::Bool`, folding known `0`/`-1` constants with zero ballots/`SubgroupLocalInvocationId`/`HelperInvocation` and lowering non-constant arms via `int_dword_mask_bool`/`int_pair_bit` (`lane = true`, zero ballot); `ADD_TID_ENABLE` in graphics stays refused (`"buffer add_tid in graphics stage"`).
- **`scc after arithmetic`, indirect branches, irreducible CFGs, shared
  terminal arms, several latches.** Unchanged from RFC 0003, except a loop
  exit that its header does not dominate (the block after the loop also
  reached from before it) is lifted by #342 (a synthetic merge block in
  front of that successor), as RFC 0003 S4 describes, and a loop with
  several exits now dispatches from one synthetic merge (#349); a
  non-join exit successor also entered from outside the loop is
  tail-split pre-SSA (`ir::split_shared_loop_exits`, #157) when it roots
  a bounded acyclic tail exiting solely to the successors' join, while
  unclonable shared successors (or hand-built unsplit `Program`s) and
  arms leaving past that join stay refused (`loop exit successor is
  shared`, `loop exit dispatch does not nest`); a loop with no exit at all stays refused (`loop without
  one exit`), a loop whose every exit belongs to a nested loop is
  `loop exit owned by a nested loop`, a ladder through a synthetic-merge
  loop stays refused as `loop exit not dominated by its header`, a ladder
  exit to a multi-exit dispatch merge is `loop exit dispatch does not
  nest`, a ladder inside a synthetic-merge loop (#354) exits to a
  body block, the continue target or the synthetic merge, and a
  selection whose arm contains a synthetic loop (#368) either chains
  a one-successor loop exiting to the merge into its synthetic
  selection merge (the loop merge's `next` becomes the selection
  merge), keeps a loop wholly inside the arm on its own merge, or,
  when a multi-successor dispatch would reach the merge, stays
  refused as `loop exit dispatch does not nest`, and nested
  selections sharing one merge chain their synthetic selection
  merges (#375, in either allocation order) with phis through
  `from_merges` exactly as a B1 loop merge chains. The selector and
  carried phis are ordinary scalar/boolean values, so the wave model
  above is unchanged: a dispatch is a uniform scalar selection after the
  loop.
- **A selection in a loop header (lifted, #336).** A header whose EXEC, VCC or SCC
  branch chooses between two blocks of the body that rejoin inside the loop is
  split into a loop header and a selection header; the ballot and its zero test
  are emitted in the second block exactly as in any other block, so the wave
  model of section 4 is unchanged. A header selection whose arms reconverge only
  at the loop's merge, or whose arm can leave the loop or reach the back edge
  without passing the merge, is still refused as `selection in a loop header`.
  The containment test is not specific to headers: any selection inside a loop
  keeps its post-dominator as merge only when its arms reach it without reaching
  the loop's header or leaving the body and nothing else enters them; otherwise
  the block is left to the ladder pass (a merge that branches back into an arm,
  a latch arm entered from the merge, is not a construct).
- **A group operation that would be in non-uniform control flow.** Not
  emitted by construction: a branch condition that cannot be proven uniform
  is refused by name rather than compiled to undefined behaviour. The
  emitter's branch forms are SCC (uniform) and the ballot zero tests
  (uniform); a future form must prove the same.
- **Textures, samplers, LDS, DPP and the `ds_*` cross-lane ops (historical S6b note).**
  S5e (textures/samplers), S7a–S7e (LDS, atomics, DPP, `s_barrier`, scalar SCC),
  `#264` (`ds_swizzle_b32`, `ds_bpermute_b32`, wide/sub-dword LDS, bounded
  scratch), and `#248` (Vertex/Fragment root stages) have since landed. `ds_permute_b32`,
  `ds_inc_*`/`ds_dec_*`, GDS, float/64-bit LDS atomics, and `src2` `ds_*` forms
  remain refused.

## 8. Non-goals

- No code, ruleset or CI change in this design slice; the RFC is docs-only.
- No host change beyond the subgroup request/refusal contract.
- No per-shader layout, no recompile per subgroup size, no fallback that
  silently runs a wave64 shader as two wave32 halves when it has a wave
  decision.
- No general wave operations in S6a/S6b: LDS, DPP, `ds_*` and the quad family
  wait for a later slice; S6b added `v_mbcnt` and the lane broadcasts.
