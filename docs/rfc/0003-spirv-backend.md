# RFC 0003 — GFX10 to SPIR-V backend

Status: S1–S7e, Sweeps 1–4 (#258, #260, #262, #264, #266), and root-based Vertex/Fragment graphics stages (#246, #248) landed; S8 (mesh/NGG) in design ([RFC 0014](0014-mesh-shaders.md)). Supersedes nothing; complements RFC 0002 §5.1.

## 1. Why

RFC 0002 replaced the host GPU calls with Vulkan but kept the console shader
path: the runtime's shader layer decodes RDNA2 machine code into an SSA IR and lowers it
to DXIL. Vulkan needs SPIR-V. Running DXIL through a translator on every load
is both slow and lossy (DXIL's wave and resource semantics are not Vulkan's),
so the IR gets a second backend.

## 2. Boundary

The backend consumes [`crate::ir::Program`] — not machine code and not DXIL.
The IR is already in the shape SPIR-V wants:

| IR | SPIR-V |
|---|---|
| `Value` (one register dword at one point) | one SSA id |
| `Phi` (register + one argument per predecessor) | `OpPhi` in the block header |
| `Inst.reads` / `Inst.writes` | operand and result ids, no register variables for straight-line code |
| `Exit::Jump` / `Exit::End` | `OpBranch` / `OpReturn` |
| `Exit::Branch` | `OpBranchConditional` on the branch instruction's condition value |
| `Program.inputs` | `Input` variables at the entry block |
| hardware exports (`exp`) | `Output` variables, in export order |

Registers are an IR artifact: because every read names the value it sees,
translation never needs a variable per SGPR/VGPR. Values that span a loop are
already phis. Private variables appear only where the machine model leaks into
the ISA (M0-relative indexing, scratch, LDS), and those slices decide it.

## 3. Stage contracts

These are fixed here so shaders and the host cannot disagree:

- **Vertex:** the position export becomes `gl_Position`; parameter exports
  become `location N` outputs in export order.
- **Fragment:** colour exports become `location N` outputs in export order; a
  depth export becomes `FragDepth`.
- **Compute:** the worked workgroup size becomes `LocalSize`; no outputs.
- **Mesh (S8, designed in [RFC 0014](0014-mesh-shaders.md)):** the host's shader needs `SetMeshOutputsEXT`; the export
  ordering follows the same rule as vertex.
- Wave size is requested at pipeline creation
  (`requiredSubgroupSize = 64`, measured available on the target GPUs), not
  assumed from the driver default; the two-wave32-halves split is the
  fallback, as recorded in RFC 0002 §5.5.

### 3.1 Exports are container metadata, not IR

The IR has no export instruction. `Program` is registers, blocks and values;
the exports live in [`crate::io::Io`]:

```text
Export { site, target, values: [Option<Value>; 4], compressed, done }
```

`target` says whether the export is the position, a colour, a depth or a
parameter, `values` names the IR value in each channel, and `compressed`
marks two f16 values per dword. The DXIL path therefore lowers with
`Program + Io` together, and so must SPIR-V; an emitter that takes only
`Program` cannot know where a value leaves the shader.

Consequence for the interface: `spirv::emit(program, io, stage, options)`.
S1's `emit(program, stage)` is the inner function; the IO-aware wrapper lands
with S2. The four dwords of an export become either one `vec4` output with
`OpCompositeConstruct`/`OpStore`, or four scalars when the channels are
independently used.

### 3.2 Vertex inputs are system ids, not attributes

From `io`'s contract: a console vertex shader starts with the vertex id in
v0, the primitive id in v2 and the instance id in v3; the container's
**fetch shader** loads channel k of each attribute into its VGPRs. There is
no vertex-attribute input location to bind.

So the host cannot simply feed a Vulkan vertex input layout to the translated
VS. Either the fetch shader is translated and reads the attribute buffers
itself (the faithful path, and it needs S3's memory operations), or the host
generates a prologue that rebuilds the fetched VGPRs from the input assembler.
That decision belongs to the host runtime integration and is recorded here
because it changes what "a vertex shader" means on this host.

Pixel inputs follow the fixed `SPI_PS_INPUT_ADDR` order (barycentrics,
position, front face, ancillary, coverage), which the same metadata describes.

### 3.3 S2's first shader

Because of §3.2, S2 targets a **fragment shader that exports a constant
colour**: it needs no inputs, and its export values come from `v_mov`/`s_mov`
literals. That exercises the scalar ALU, the export lowering and the
`mrt<n>` → `location n` mapping without pretending the vertex ABI is settled.

## 4. Slices

- **S1 (landed):** module header (SPIR-V 1.6), capability and memory model,
  entry point, function, block structure, `OpBranch`/`OpReturn`. Blocks that
  carry instructions, phis or conditional exits are rejected as
  `ShaderError::Unsupported`, so a caller never gets a wrong module.
- **S2 (landed):** the IO-aware entry point `emit_io(program, io, stage)` (`emit_vertex_root`/`emit_fragment_root` later added full root-signature graphics support in #248), the
  scalar ALU a constant needs (`v_mov`/`s_mov` from literals), and export
  lowering. First shader: a fragment shader exporting a constant colour
  (§3.3). The first end-to-end check is pipeline creation through the Vulkan
  host — the validation layer validates the module — plus one draw; the
  harness's `--spirv` path dispatches compute kernels and therefore waits for
  S3's memory stores.
- **S3 (landed):** vector and scalar ALU, constants, global loads/stores, descriptor-fed addresses and thread ids. The typed table in `alu_spec` follows the opcode — float arithmetic and rounding, min/max/rcp/rsqrt/sqrt/exp/log/sin/cos, converts, integer VALU and scalar `s_*`; values carry U32/F32 through the body and a mismatch becomes `OpBitcast`. `global_*` and `s_load_dwordx2` build a 64-bit address, convert it with `OpConvertUToPtr`, and carry `Aligned 4`. Still open at S3: constant buffers (`s_load_dwordx4/x8`, `s_buffer_*`), MUBUF, LDS and images (all landed in S5a–S5e and S7 below).
- **S4 (landed):** divergence. `cfg::plan` structures the reducible CFG into `OpSelectionMerge`/`OpLoopMerge` with `OpPhi`, one synthetic continue block per loop, and refuses shapes it cannot nest (several latches, a loop with no exit). A loop header whose conditional chooses between two body blocks that rejoin inside the loop (#336) is split at emission into a loop header (phis, `OpLoopMerge`, a branch) and a selection header (the instructions, `OpSelectionMerge`, the conditional), since SPIR-V forbids one block from being both; the plan allocates the second label only for such a header, so no other module's words change. A selection anywhere inside a loop keeps its post-dominator as merge only if it nests in the loop (its arms reach the merge without reaching the loop header or leaving the body, and only the selection header enters them); a merge that branches back into an arm (a latch arm entered from the merge) leaves the block to the ladder pass. When a loop's one outside successor is also reached from outside the loop, so the header does not dominate it (#342), the loop's `OpLoopMerge` names a synthetic merge block in front of that successor: every exit edge branches there (an `OpPhi` there carries each value live into the successor, one operand per exiting edge, with a type conversion on the edge where a phi argument's type differs), it branches on to the successor (or to the next enclosing loop's synthetic merge when the exit leaves that loop too), and a phi in the successor names it for the loop's edges. A loop with several outside successors (#349, step 4 of the series) gets the same synthetic merge for every exit: a selector phi there (one constant per exiting edge, naming its successor) and a phi per value defined in the loop and live into a successor, then a dispatch selection on the selector — a conditional for two successors, an `OpSwitch` for more — to the successors, whose phis name the dispatch block. The dispatch selection's merge is the successors' common join, or a synthetic dispatch merge in front of it when that join is already another construct's merge (the arms then break to the dispatch merge, whose phis carry the join's phis over the arm exits, and a successor that is the join is reached through it), or a synthetic block ending the program when the successors have no common join, as in a loop whose every exit ends the program. A successor also reached from outside the loop is accepted when it is that join, or after pre-SSA tail-splitting (`ir::split_shared_loop_exits`, #157) when it roots a bounded acyclic tail region exiting solely to that join; unclonable shared successors (and hand-built unsplit `Program`s) stay refused as `loop exit successor is shared`. A selection whose post-dominator is also reached from outside it, and that no ladder structures because every ladder entry would step through that synthetic dispatch, gets an analogous synthetic selection merge in front of the post-dominator (#355): the selection's arm edges branch there, its phis carry the post-dominator's phis over those edges, and it branches on (the post-dominator may already be another construct's merge). It is allocated only for the branch the ladder pass refused, so shapes a ladder structures keep their words. A selection whose arms never reconverge at a real block, so their common post-dominator is the virtual exit, gets the analogous synthetic merge in front of the virtual exit (#369): the `to_return` form, with no phis. Region end blocks that may branch to it as a structured exit do so instead of returning; an end block inside an inner selection's arm, a loop body or a multi-exit dispatch arm keeps its own return, because an outer selection's merge is no structured exit from those constructs (spirv-val rejects that branch). Only a final `OpReturn` moves, so per-path stores, exports and discards keep their exact place and order; a header inside a loop and a loop header stay refused there. Since #368 an arm of such a selection may contain a synthetic loop: a one-successor loop exiting straight to the merge chains its loop merge into the selection merge (the loop merge's `next` becomes the selection merge, its phis are operands of the selection merge's `from_merges` phis, and the merge's phis name the selection merge for the loop edges), while a synthetic loop wholly inside the arm (header, body, successors and any join in the arm's region, no successor the merge) keeps its own merge and its after/join block takes the arm edge to the selection merge; a ladder wholly inside such a loop keeps its #354 exits through the loop merge. Since #375 nested selections sharing that merge chain their synthetic merges (the inner in front of the outer, whichever is allocated first: the inner's edges move to the inner merge, the outer merge gains it in `from_merges`, and phis carry through the chain), so two or three nested selections over one shared merge structure the same way. Still refused by name: an inner loop header branching directly to an enclosing outer loop's merge or continue target (`selection in a loop header`), a loop header whose body cannot form a valid single-entry ladder (`selection in a loop header`), several latches (`loop continue from nested loop` when continuing an outer loop from inside a nested loop), a loop with no exit at all (`loop without one exit`), a loop whose every exit belongs to a nested loop (`loop exit owned by a nested loop`), an unclonable or unsplit successor shared outside the join (`loop exit successor is shared`), an arm exit to anywhere but the join, an inner merge feeding the dispatch, or a dispatch whose header does not dominate the join (`loop exit dispatch does not nest`), one block branching to several successors of one loop (`loop exit from one block to several successors`), a synthetic selection merge that does not nest, is shared, is a loop exit/header/merge or is a ladder step (`selection merge does not nest`, `selection merge is shared`, `selection merge is a loop exit`, `selection merge is a loop header`, `selection merge is a loop merge`, `selection merge is a ladder step`), a multi-successor loop in a selection arm whose dispatch would reach the merge (`loop exit dispatch does not nest`), an outer-escaping synthetic loop inside a ladder step (`loop exit not dominated by its header`), an arm ladder or outer-selection chaining of a multi-exit ladder step or a ladder exit to a multi-exit loop's dispatch merge (`loop exit dispatch does not nest`), and an unladderable non-empty shared tail or 3+-exit ladder (`unstructured acyclic selection`, `ladder with many exits`). Tier 2 (#435) admits single-exit synthetic `LadderStep::Loop(c)` steps exiting to `lp.after` (rolling back to Tier 1 if a synthetic selection merge hits `selection merge is a ladder step`), Tier 3 (#501, landed) admits multi-exit synthetic `LadderStep::Loop(c)` steps ending at a private synthetic `dispatch_x` node `X_c` (`direct = false`) when Tiers 0–2 fail with `selection merge is shared` (keeping Tiers 0–2 modules byte-identical, handling `carried` body values via `M_c`/`swapped` and `to_return` via `X_c`, and leaving shared dispatch successors refused as `loop exit successor is shared`), and #502 (landed) defers split loop headers without a contained plain selection merge to `find_ladders_in_scope` (reusing split-header `header_body` lowering with tier escalation while keeping `allocate_selection_merge` and outer-target inner headers refused as `selection in a loop header`) and enforces single-entry predecessor closure in `build_region` alongside S1 `pdom` walks (`m = pdom[m]`), same-entry subsumption extension, and private `LadderStep::Return` `OpReturn` steps for shared bare empty `Exit::End` blocks (retiring unreferenced bare `Exit::End` blocks in `order_nodes`/`order_loop_nodes` while refusing a late-elected mesh join block as `mesh barrier placement`). A selection DAG ladder inside a synthetic-merge loop (#354) keeps its steps in the body and exits to a body block, the loop's continue target or the synthetic merge, whose phis carry the ladder-collapsed values from the ladder's last header. A program whose entry block is a loop header (only reachable through a hand-built `Program`; `ir::build` refuses a machine branch to offset 0) gets one synthetic entry block that branches to the original header, because SPIR-V forbids a branch to the function's first block; that edge is an extra phi predecessor whose value is the register's program input, or `OpUndef` when there is none. VCC and SCC are one boolean per invocation: `v_cmp_*`/`s_cmp_*` produce it, `v_cndmask_b32` is `OpSelect` (the ISA is `VCC ? S1 : S0`), and `s_cbranch_scc0/1` branches on SCC. Whole-mask operations were refused until the wave reduction and lane-bit extraction existed: VCC branches, raw VCC reads/writes, VOP3 compares into ordinary SGPRs, scalar ALU into VCC, and `vccz`/`execz` operands. S6a/S6b (RFC 0006) added the EXEC/VCC branches and the reductions; the raw writes and `vccz`/`execz` operands remain refused. `select` reads back a per-lane compare/select and `branches` runs a selection and a five-iteration loop, both with phis, through pipeline validation.
- **S4b (landed):** EXEC as a per-lane mask. Entry defines one boolean per invocation (`true`); `v_cmpx_*` writes `old EXEC & compare` (a vector result write is controlled by EXEC, so a compare cannot reactivate a cleared lane), `s_and_saveexec_b32/b64` saves the old mask and writes `old & source` (b32 is refused in wave64 because it leaves `exec_hi` alone), and `s_mov_b64` copies a mask pair (VCC, EXEC, or a pair a mask save wrote). A compare into VCC runs under EXEC too, so lanes outside it keep their old VCC bit. `s_and_b64`/`s_or_b64`/`s_xor_b64`/`s_not_b64` are logical operations on the low dword; SPIR-V has no logical xor, so `s_xor_b64` is `OpLogicalNotEqual`. `s_cbranch_execz/execnz` tests the mask; S6a replaced the per-invocation boolean with the wave ballot's zero test. Every VGPR write under EXEC is `OpSelect(exec, new, old)`, so lanes outside the mask keep the value the IR records as a read; a VGPR read before it is written becomes `OpUndef`. Arbitrary 64-bit register pairs are still refused until a pair type exists, and so is an ordinary dword read of a saved mask pair (a wave-wide bitmask is not one boolean) or a use of its high dword, or VCC's or EXEC's, as a standalone mask (zero in wave32, the other lane half in wave64). Raw EXEC/VCC dword moves are refused; S6a added the EXEC ballot and the exact subgroup request, and S6b the VCC branch and the `v_mbcnt`/lane-broadcast reductions (RFC 0006). `execguard` runs the save/guard/body/restore sequence, narrows EXEC twice (the second compare must not reactivate a cleared lane) and reads back `[9, 7, 0, 0]`. S4b refused a guarded region that widens EXEC (a restore) and consumes it, restores a saved mask, writes an SGPR, or writes VCC with a scalar mask move; S6a makes every EXEC branch uniform and removes those refusals, so each invocation's saved bit is its own EXEC bit and the restore is exact. Memory accesses are not predicated yet in S4b: a store in straight-line code under a non-trivial EXEC still runs for the lanes outside it; S4c closes that for vector memory.
- **S4c (landed):** EXEC predicates vector memory. `global_load_dword` and
  `buffer_load_dword/x2/x4` under a narrowed mask call a guarded helper that
  reads only inside the mask and returns 0 outside it; `OpSelect(exec, loaded,
  old)` keeps the destination's old value for the masked-off lanes, and for
  MUBUF the same boolean is `in_bounds & exec`, so one check still covers the
  whole access. `global_store_dword` and `buffer_store_dword/x2/x4` pass their
  guard (EXEC, or `in_bounds & exec`) to the shared guarded store helper, so a
  masked-off lane records no write and the selection never splits the caller's
  block. Entry state (EXEC is still its program input, all lanes active) and a
  program that never changes or tests EXEC keep the unconditional path. S6a
  makes the EXEC phi at a guard's merge the taken arm's mask, so an access
  under it is predicated like any other; SMEM is scalar and stays unmasked.
  `execmem` stores under a narrowed mask, loads under a narrower one,
  restores the saved mask and stores again, reading back
  `[7, 7, 0xCCCCCCCC, 0xCCCCCCCC]` and
  `[111, 0xDEAD, 0xCCCCCCCC, 0xCCCCCCCC]`, validation-clean.
- **S5a (landed):** scalar-memory reads: `s_load_dwordx2/x4/x8` lower to two,
  four or eight `u32` loads from `base pair + soffset + immediate`, with the
  signed immediate sign-extended to a 64-bit addend and its ignored low two
  bits cleared, and every destination dword a distinct SSA value. `smem`
  reads twelve words at offsets 8 and 32 with `--validation`. MUBUF and LDS
  stay S5c.
- **S5b (landed):** constant-buffer reads. `s_buffer_load_dword/x2/x4` take
  `sbase` as a four-dword V#: word 0 is the base low, word 1 packs the base
  high in bits 15:0 and the stride in bits 29:16, word 2 is the size
  (NUM_RECORDS) and word 3 carries the format/OOB fields this slice does not
  decode. The address is the base — only word 1's low 16 bits, so the stride
  never enters the pointer — plus the sign-extended 21-bit immediate with its
  low two bits cleared, plus 4 per destination dword. For a constant buffer
  the stride is zero and the size is the byte bound; the ISA's check is per
  dword: a dword whose own byte offset is at or past the size is not read and
  is 0 (a negative, sign-extended offset reads as a huge unsigned offset and
  is out of bounds). A nonzero stride is a structured buffer, which #240 later implemented; S5b initially
  gave it a limit of 0, so its loads returned 0 rather than treating the record count as
  a byte count. The check lives in a helper
  function called once per dword, so it does not split the caller's SPIR-V
  block; a nonzero `soffset` is refused because the ISA excludes it from the
  check, and a destination not aligned to the access width is refused
  ("smem alignment"). `x2`/`x4` fill consecutive SGPRs, each its own value.
  `cbuffer` loads a 16-byte descriptor with `s_load_dwordx4`, reads 100..106
  with `x1`/`x2`/`x4` and the dword at the 64-byte boundary as 0; a second
  descriptor with a nonzero stride returns 0, for a readback of
  `[100, 101, 102, 103, 104, 105, 106, 0, 0]`, validation-clean.
- **S5c (landed; `x3` in #250):** raw MUBUF. `buffer_load_dword/x2/x3/x4` and
  `buffer_store_dword/x2/x3/x4` take the same four-dword V# as S5b: base low,
  base high in word 1 bits 15:0, stride in bits 29:16 above it, and the size
  word. For a raw buffer the stride is zero and the size is the byte bound.
  The address is the masked base plus the zero-extended 32-bit
  `vaddr + immediate`, with the 12-bit immediate's low two bits cleared (the
  ISA ignores them for a dword access). One check covers the whole access:
  `u64(vaddr + immediate) + access_width <= u64(size)`, and the runtime stride
  must be zero. A failed check returns 0 for a load and drops a store, so a
  null descriptor is never dereferenced and a nonzero-stride (structured)
  descriptor neither reads nor writes; `idxen` is refused at translation time
  ("buffer idxen") rather than approximated. A real `soffset` is refused
  ("buffer soffset") because the ISA adds it outside the check, as are the LDS
  and `tfe` forms. Typed opcodes (`buffer_load_ubyte`, `buffer_load_format_*`)
  have their own names and reach the catch-all refusal. The check and the
  guarded load/store are helper functions, so their selections do not split
  the IR block the plan's phis name. `mubuf` loads single, pair, triple and quad
  dwords from a 16-dword buffer, reads the last dword at 60 (60 + 4 == 64)
  and triple at 52 (52 + 12 == 64), and treats accesses at 64, at a negative
  vaddr, a pair at 60 and triples at `limit - 8` / `limit - 11` as 0,
  stores 200..209 over dwords 0..8 and drops a pair at 60 and partial-OOB `x3`
  stores, validation-clean. #264 extends raw/structured MUBUF and `global_*`
  (`saddr != NULL` and 64-bit `saddr == NULL` VGPR addresses) with sub-dword
  loads (`{ubyte,sbyte,ushort,sshort}` with exact zero/sign extension), race-free
  `Device`-scope `OpAtomicCompareExchange` sub-dword stores (`{byte,short}`,
  including cross-dword `(byte_addr & 3) == 3`), and all eleven 32-bit integer
  atomics (`swap,cmpswap,add,sub,smin,umin,smax,umax,and,or,xor`) honoring `glc`,
  `vdata[0] = src`/`vdata[1] = cmp` `cmpswap` order, active `EXEC`/bounds guards,
  WQM side-effect refusal, and `slc`/`lds`/`tfe` refusals by name.
- **S5d (landed):** the ALU tail. `v_fma_mix_f32` lowers the VOP3P mixed
  operand form: each source is a whole dword, `opsel_hi` marks it as one f16
  half (`opsel` picks low or high) instead of an f32, and the low negate bit
  is a sign flip while the high one is an absolute value. The conversion is
  integer arithmetic — normal halves bias the exponent field, a subnormal
  mantissa becomes `m * 2^-24`, and infinity/NaN keep the sign — because
  SPIR-V's `Float16` capability needs the optional `shaderFloat16` feature
  the host does not enable. The result is one GLSL `Fma`, as the hardware
  rounds it. A half select on an inline constant or literal, and a half
  select on an f32 source, are refused by name (`mix f16 constant`, `mix f32
  half select`). `v_cvt_f32_ubyte0..3` shift the selected byte down, mask it
  and convert it with `OpConvertUToF`; `v_bfe_u32` is the ISA's
  `(src >> offset[4:0]) & ((1 << width[4:0]) - 1)`, emitted as a logical
  shift followed by a mask because `OpBitFieldUExtract` leaves
  offset + width > 32 undefined while the hardware defines it. Both fields
  are 5 bits, so a width of 32 wraps to an empty field, and a field that
  starts at bit 31 keeps the hardware's result; `v_mad_u32_u24` masks both
  products to 24 bits, multiplies and adds the full-dword addend with 32-bit
  wrap. `alu2` stores one dword per form and reads back
  `[239, 190, 173, 222]`, `[0x40000001, 0, 3, 1]`,
  `[0xfe000001, 0x1000004]` and `[4.0, -6.0, 2.0, 1.0]`, validation-clean.
  #258 sweeps the remaining VALU modifiers: VOP3 `omod` (`*2`, `*4`, `*0.5`, applied
  before `clamp`), `v_fma_mix_f32` `clamp` + `omod`, `v_mov_b32`/`v_cndmask_b32`
  float `abs`/`neg`/`omod`/`clamp`, SDWA (`src_sel`/`sext`/`abs`/`neg`,
  `dst_sel` with `PAD`/`SEXT`/`PRESERVE`, `omod`/`clamp` on VOP1/VOP2/VOPC),
  and DPP `abs`/`neg`/`omod`/`clamp` (`alu2` 32 dwords and `dpp` P0-P11,
  validation-clean). #260 sweeps the remaining standard GFX10.3 compare
  predicates (all 16 `f32` predicates, constant `i32`/`u32` compares,
  `v_cmp_class_f32`/`v_cmpx_class_f32`, `s_cmpk_*`, `s_bitcmp0/1_b32`) and
  32-bit VALU ops (3-op/literal float & int excluding `v_fma_legacy_f32`
  which is absent from the decoder table, 24-bit/high-multiply,
  bit-manipulation/byte-permute, and pure 32-bit half-float/exponent converts
  without `Float16`, verified by `alu2`'s 57-dword sweep pass). #266 adds the
  portable pure-32-bit scalar/packed 16-bit VALU sweep (`spirv/half.rs` /
  `emit_stage/half.rs`, no `Float16`/`Int16`): packed `f16` (`v_pk_*_f16`,
  `v_pk_fmac_f16`, `v_fma_mix{lo,hi}_f16` preserving the untouched half, using
  Knuth TwoSum + round-to-odd for single-rounding add/mul/fma/all-f16 mix),
  scalar `f16` (`v_{add,sub,subrev,mul,fma,min,max,med3}_f16` with `opsel[3]`
  half preservation, `abs`/`neg`, `omod`, `clamp`), packed/scalar 16-bit integer
  ops (`v_pk_*_{i16,u16,b16}`, `v_*_{i16,u16,b16}`, `v_mad_{u16,i16,u32_u16,i32_i16}`),
  and 16-bit pack/norm/scalar conversions (`v_cvt_pk*`, `v_cvt_pknorm*`,
  `v_cvt_{f16,i16,u16}`), verified by `alu2`'s 27-dword half sweep pass; #458
  adds `v_xnor_b32`, 24× `v_cmp[x]_{lt,eq,le,gt,ne,ge}_{i16,u16}` (with VOP3
  `opsel` and SDWA `sext`), and 10× unary VOP1 `f16` ops
  (`v_{sqrt,log,exp,floor,ceil,trunc,rndne,fract,sin,cos}_f16`) in pure 32-bit
  SPIR-V, verified by `alu2`'s 26-dword Sweep 4A pass. #484 deduplicates
  `exec.rs::program_keeps_old` (excluding true accumulators) and adds backward
  per-half liveness (`spirv/half_live.rs::HalfLive`) so non-accumulator
  partial-half writes under all-active `EXEC` (no DPP) substitute `0` for
  provably dead kept halves instead of reading `old_dst`, verified by `alu2`'s
  8-dword `half_live` pass and `spirv/tests/half.rs`.
  LDS, textures, samplers and descriptor reflection move to S5e.
- **S5e:** textures and samplers, with descriptor reflection (RFC 0005).
  S5e1 (landed) decodes the T# slot and extent and lowers `image_load` to
  `OpImageFetch` at LOD 0 through a `SAMPLED_IMAGE` runtime array at set 0
  binding 0, with `NonUniform` on the loaded image and a clamp/select
  out-of-bounds path. S5e2 (landed) adds the `SAMPLER` runtime array at
  binding 1, `OpSampledImage` and `OpImageSampleExplicitLod` at LOD 0 with
  `NonUniform` on the sampled image; the host maps the S# filter, address,
  border and LOD fields to a `VkSampler` and refuses compare, anisotropy and
  the other unsupported state by name. #212 adds `image_store` (2D and 3D,
  binding 2, `exec && (slot != 0)` guard), `unorm`/`a16` texel coordinates on
  `image_load`/`image_store`, and `Input::GroupId(0..2)` (`WorkgroupId`). #244
  adds 3D `image_sample`, and #254 extends `image_load`, `image_sample`/`_lz`/
  `_l` and `image_store` to 1D (`dim == 0`), 1DArray (`dim == 4`), 2DArray
  (`dim == 5`) and 3D `image_load` (`dim == 2`) through aliased set 0 bindings
  0 and 2 (`Sampled1D`/`Image1D`). #262 completes the MIMG and cube sweep:
  cube ALU ops (`v_cubeid_f32`/`v_cubesc_f32`/`v_cubetc_f32`/signed `v_cubema_f32`),
  `Cube` and `CubeArray` (`dim == 3`, unpacking `face_id = slice * 8 + face` per
  RDNA2 ISA stride 8, disambiguated by T# `TYPE` `11` vs `13` with
  `SampledCubeArray`), the full table-driven `image_sample*` family
  (`_c`, `_d`, `_b`, `_l`, `_lz`, `_cl`, static `ConstOffset` `_o` enforced within
  `-8..=7`),
  `image_gather4` (`_lz`, provably constant-zero `_l`/`_c_l`/`_l_o`/`_c_l_o` in all stages (#443), static `-8..=7` `ConstOffset` `_o`, `_c`, `_c_lz`,
  `_c_o`, `_c_lz_o`, plus non-`_lz` base/`_o`/`_c` outside Fragment;
  non-zero/dynamic `_l`, `_b`/`_cl` modifiers, dynamic offsets, non-`2D`/`2DArray`/`Cube` dims,
  and Fragment implicit-LOD gather refused by name),
  `image_load_mip`, `image_get_resinfo` (returning Cube/CubeArray face count
  `6` / `cubes * 6`), Fragment-only `image_get_lod` (`ImageQuery`), static `mip == 0` `image_store_mip`,
  `OpImageWrite` numeric-type dispatch across float (`Unknown`) and `R32Uint`
  (`R32ui` via T# `WORD1[28:20] = 0x14`), all 11 integer storage
  `image_atomic_*` ops via `OpImageTexelPointer` + `EXEC && slot != 0` guard,
  and #443 MIMG modifiers: pure-32-bit packed `d16` on `image_load`/`image_load_mip`/`image_sample*`/`image_gather4*`/`image_store`/`image_store_mip` (zero `Float16`/`Int16` capabilities; `image_get_lod`/`image_get_resinfo`/`image_atomic_*` `d16` refused), `a16` packed `f16` coordinates/gradients/LOD/clamp on `image_sample*`/`image_gather4*`/`image_get_lod` and `u16` on `image_atomic_*` (`image_get_resinfo` `a16` refused), and non-cube `unorm` texel-coordinate/gradient normalization via `OpImageQuerySizeLod` (`Cube` `unorm` refused; MSAA `dim == 6/7` refused by name), plus #459 partial-`dmask` (`1..=0xE`, `d16=0/1`) `image_store`/`image_store_mip` scattering enabled `VDATA` components and zero-filling disabled channels (`dmask == 0` refused as `"image dmask"`).
- **S6:** wave operations, with subgroup size control. S6a (landed) adds wave
  decisions and EXEC restores: an `s_cbranch_execz/execnz` ballots the lane bit
  with `OpGroupNonUniformBallot` and branches on the zero test, so the wave
  runs one arm, and the S4b/S4c refusals for widening restores and reconverged
  masks are gone. A wave-state module reports its exact wave width (64 for
  wave64, 32 otherwise) and the host refuses a device that cannot provide it.
  S6b (VCC branches and reductions) landed from
  [RFC 0006](0006-wave-state.md): `s_cbranch_vccz/vccnz`, `v_mbcnt_lo/hi`,
  `v_readfirstlane`/`v_readlane`, and the `waveops` demo, extended in #459 with
  EXEC-independent `v_writelane_b32` (`OpIEqual(SubgroupLocalInvocationId, s1 & (W - 1))`
  + `OpSelect` with `old(vdst)`, requesting `required_subgroup_size = Some(W)`
  with `GroupNonUniform` only and no ballot).
- **S7:** LDS and DPP, designed in [RFC 0007](0007-lds-dpp.md): S7a LDS
  load/store (landed: `emit_compute_with_lds`, the `Workgroup` array and the
  six dword load/store forms), S7b LDS atomics and `m0` (landed: the dword
  `OpAtomic*` helpers and the two add-tid forms), S7c DPP moves and masks
  (landed: one `OpGroupNonUniformShuffle` with the row/bank and
  `bound_ctrl`/`fi` selects) and S7d barriers and the workgroup demo (landed:
  one in-place `OpControlBarrier` with both scopes `Workgroup` and
  `AcquireRelease | WorkgroupMemory`, and the `lds` transpose and reduction
  readbacks). S7e scalar SCC (landed: the flag of `s_add_u32`/`s_add_i32`/
  `s_addk_i32` (#250), `s_sub_u32`/`s_sub_i32`, `s_addc_u32`/`s_subb_u32` and
  `s_and_b32`/`s_or_b32`/`s_xor_b32`/`s_not_b32`, extended in #260 with
  `s_andn2_b32`/`s_orn2_b32`/`s_nand_b32`/`s_nor_b32`/`s_xnor_b32`,
  `s_min_u32`/`s_max_u32`, `s_bfe_{u,i}32`, `s_bcnt1_i32_b32`,
  `s_lshl{1..4}_add_u32`, `s_cmpk_*`, and `s_bitcmp0/1_b32`, plus the
  non-SCC scalar bit/mul/bitset ops, by each opcode's unsigned
  carry or borrow, signed overflow, incoming carry/borrow, unsigned min/max,
  shift-add carry, or nonzero result;
  `s_cselect_b32` selects on it and `s_cbranch_scc0/1` branches on it, while
  every other SCC writer still refuses a live flag, "scc after arithmetic";
  #250 also adds `s_movk_i32`/`s_mulk_i32`, `v_subrev_nc_u32`, and
  `buffer_load/store_dwordx3`).
  The `scc` demo reads back 60 core dwords plus 50 #260 sweep dwords (sentinel flags,
  four 96-bit add/sub chains, `s_addk_i32`, `s_cmpk_*`, `s_bitcmp*`, and
  22 SALU ops), plus #266's 41 lane-local wide dwords and 101 wave32 mask dwords
  (`v_{add,sub,subrev}_co[_ci]_u32` carry/borrow chains with inactive-lane
  zeroing, `v_cmp[x]_*_{i64,u64}` `(hi, lo)` pair ordering, `s_{lshl,lshr,ashr}_*64`
  with `SCC = result != 0`, `s_bfm_b64`, and `s_{bcnt1,ff1,flbit}_i32_{b64,i64}`
  across scalar pairs and balloted wave masks), and `spirv/tests/scc.rs` and
  `spirv/tests/wide.rs` run the same words in an interpreter against an ISA
  reference. The design fixes the Workgroup
  array and index arithmetic, the 32-bit integer atomics, `OpControlBarrier`,
  the `OpGroupNonUniformShuffle` lowering of DPP and the exact-width refusal.
  #264 completes the S7/memory sweep: `ds_read/write_{b64,b96,b128}`,
  `ds_read2/write2_b64`, `ds_read2st64/write2st64_b64`, `ds_read_{u8,i8,u16,i16}`,
  race-free Workgroup CAS `ds_write_{b8,b16}` (including cross-dword `b16`),
  extended in #459 with the 8 LDS `d16` subword forms
  (`ds_read_{u8,i8,u16}_d16[_hi]` preserving the untouched 16-bit half of `vdst`,
  and `ds_write_{b8,b16}_d16_hi` shifting from the high half of `vdata` into
  the shared Workgroup CAS helpers),
  `ds_rsub[_rtn]_u32` (Workgroup CAS `src - old`), `ds_wrxchg_rtn_b32`,
  `ds_swizzle_b32` (quad permute `bit 15 == 1` and AND/OR/XOR bit-mode `bit 15 == 0`),
  `ds_bpermute_b32` (valid in both Compute and Vertex/Fragment stages with zero
  LDS bytes), and bounded private per-invocation `scratch_{load,store}_{dword*,byte,short,ubyte,sbyte,ushort,sshort}`
  lowered onto a `Function`-storage `[u32; N]` array (refusing unbounded dynamic
  offsets, negative offsets, `slc`/`lds`, or non-constant `saddr` by name).
  Mesh and NGG move to S8 ([RFC 0014](0014-mesh-shaders.md)).
- **Graphics stages on the shared core (#246, #248, landed):** #246 factored
  the compute emitter into a stage-neutral `emit_stage` core (`StageEmit`,
  `StageRoot`), and #248 added `emit_vertex_root` (`VertexOptions { flip_y }`,
  `VertexIndex`, `InstanceIndex`, `Location(row)` attributes, `exp pos0` and
  `exp param<n>`) and `emit_fragment_root` (`v_interp_p1_f32`/`p2_f32`/`mov_f32`
  with `NoPerspective`/`Flat`/`Centroid`/`Sample`, `FragCoord`, `FrontFacing`,
  `exp mrt<n>` 32-bit and `compr` f16x2, `exp mrtz`, `exp null done`,
  fragment `s_wqm_b64` (and since #449, Compute/Mesh whole-quad lane-bool `s_wqm_*` plus all-stage scalar nibble-OR) via `OpGroupNonUniformQuadSwap` / scalar bitwise OR, inactive-lane discard
  via `OpDemoteToHelperInvocation`, and stage-aware `image_sample` implicit LOD
  (`_b`/`_cl`/`_o`/`_c*`) plus `image_get_lod`, `image_sample_lz`, and
  `image_sample_l`). Vertex and fragment modules inherit
  the full S3-S6 ALU, CFG, EXEC, SMEM/MUBUF, wave and MIMG lowering.
  `gfxstage` proves VS+PS compilation, `flip_y`, attribute interpolation,
  discard-before-WQM `OpDemoteToHelperInvocation`, WQM `image_sample`,
  `image_sample_b`, `image_get_lod`, and divergent `v_cmpx_lt_f32`
  linear-to-sRGB shading with `--validation`. 16-bit parameter exports and
  `v_interp_p1ll_f16`/`v_interp_p2_f16` are refused by name today
  (`interp f16` outside a half row); a compressed parameter export is lowered to a caller-declared
  half row since F1 (#310, `emit_vertex_root_with`) and refused elsewhere
  (`16-bit export on a 32-bit row`, `compressed export`).
  [RFC 0015](0015-16-bit-shader-io.md) designs them over 32-bit interface
  variables (slices F1-F4); since F2 (#315) the `v_interp_p1ll_f16` /
  `v_interp_p2_f16` pair is lowered on a half row (`emit_fragment_root_with`),
  and since #448 `ParamWidths::with_raw_barycentrics(true)` selectively
  promotes `PerspectiveCenter` locations with genuinely unpaired
  `v_interp_p1_f32`/`v_interp_p1ll_f16` reads, intervening ALU/mixed phi/loop
  `p2` patterns, or `v_interp_p1lv_f16` (`attr_word` selecting the `S2` half)
  to `PerVertexKHR` (`[vec4; 3]` inputs under `FragmentBarycentricKHR`),
  keeping default-off callers unchanged and refused by name.
- **S8:** mesh/NGG, with the `SetMeshOutputsEXT` contract and export ordering
  in section 3. [RFC 0014](0014-mesh-shaders.md) decides the translation and
  splits S8 into S8a-S8d. The LDS/DPP slices are S7.
- **Fidelity (landed):** the legacy float ops are canonicalised per operation
  rather than through float-control execution modes, so the non-legacy ops
  keep their emitted form. `v_mul_legacy_f32` flushes a denormal operand or
  result to signed zero, and `v_mac_f32`/`v_mad_f32` flush all three operands,
  the rounded product and the sum; the multiply-add is `OpFMul` + `OpFAdd`
  with both results decorated `NoContraction`, so the product rounds before
  the add and a driver cannot fuse it back. `v_sin_f32`/`v_cos_f32` reduce
  `fract(revolutions) * 4` to a quadrant and evaluate GLSL `Sin`/`Cos` on the
  remaining fraction scaled to `[0, pi/2]`, inside Vulkan's `[-pi, pi]` bound;
  an exact quarter turn evaluates the function at zero, so huge finite values
  (`fract` is zero for every integer f32) and the quarter/half turns are
  exact. A tiny negative operand whose `fract` rounds into the last ulp of
  `[0, 1)` is masked modulo 4, so a rounded 1.0 becomes zero revolutions and
  a last-ulp value stays in the third quadrant; both are inside the 2^-11
  bound instead of the wrong quadrant's -1 or 0. `fidelity` reads back the
  bit patterns, validation-clean.
- **Dead phis (landed):** the structurizer carries a value across every merge and ladder header before it knows whether anything later reads it. `spirv/prune.rs` removes, from the finished module, every `OpPhi` that no other instruction reaches, directly or through other phis. Verified by `spirv/tests/prune.rs`, and `spirv/tests/cfg` runs each of its modules with and without the pass.

## 5. Conformance

The contract with `tools/shader-diff` (see its HANDOFF; in this repository, `spirv/tests/*` interpreter tests and the `gantry-host` `--validation` demos serve as the verification suite):

- `translate_gfx10(container, options) -> Vec<u32>` returns SPIR-V words.
- descriptor reflection lists bindings, sets, types and static samplers.
- the harness dispatches the shader on hardware and on this backend and
  compares outputs bit-exactly.

Every slice lands with at least one shader that the harness can replay, so the
backend is never "probably right".

[RFC 0016](0016-gfx10-reference-interpreter.md) designs that harness for this
repository: a CPU reference interpreter over the decoder and a differential
comparison with the emitted module on a device.

## 6. Risks

- **Wave semantics:** cross-lane ops (`ds_*`, DPP, `v_mbcnt`) assume 64 lanes.
  Requesting the program's wave width (64 or 32) is measured-supported here
  but is not universal; [RFC 0006](0006-wave-state.md) requires the exact
  width for a shader with a wave decision and refuses it on devices that
  cannot provide it, because the two-wave32 split is not exact for a
  whole-mask branch.
- **Floating point:** the legacy ops (`v_mul_legacy_f32`, `v_mac_f32`,
  `v_mad_f32`) flush denormals by canonicalising the operand and result bits,
  per operation, so a module never changes the denormal mode of the other
  float ops. Contraction is disabled only where the ISA needs two roundings,
  with `NoContraction` on the legacy mad's product and sum; the fused
  `v_fma_f32`/`v_fmac_f32` stay one GLSL `Fma`. `v_sin_f32`/`v_cos_f32`
  reduce revolutions to a quadrant before scaling. What remains is
  `SignedZeroInfNanPreserve` for NaN payloads (the saturating converts select
  NaN to 0 through `OpIsNan`, which assumes the driver keeps NaNs) and the
  `v_fma_mix_f32` f16 NaN payload.
- **Integer bit patterns:** `v_cvt_*` and bitfield ops must preserve exact
  widths; the harness compares bits, not values.
- **Memory model:** Private vs Function storage and aliasing have to match the
  ISA's expectations once scratch and indexing appear (#264 landed bounded
  `Function`-storage `scratch_*` arrays; unbounded/non-constant-`saddr` scratch remains refused).
- **Exports:** ordering is part of the ABI; a wrong order silently swaps
  colour channels, so the harness compares every channel.
- **Vertex & Mesh position-channel outputs (`exp pos1..pos3`, #455, #456, landed):**
  Because `exp pos1..pos3` targets depend on hardware context register
  `PA_CL_VS_OUT_CNTL`, callers opt in via `ParamWidths::with_position_outputs(PositionOutputs)`
  (`emit_stage/pos_outputs.rs`). Default `None` preserves `"vertex export target"` /
  `"mesh export target"` and byte-for-byte identical SPIR-V for all existing modules. When supplied,
  `PositionOutputs::from_pa_cl_vs_out_cntl` compacts active slots (`MISC`, `CCDIST0`,
  `CCDIST1`), densely remaps `ClipDistance[0..M]` and `CullDistance[0..N]` (`M + N <= 8`),
  supports `PointSize`, Vertex `Layer` (`BuiltIn 9`, `Capability ShaderLayer 69`),
  Vertex `ViewportIndex` (`BuiltIn 10`, `Capability ShaderViewportIndex 70`), and RDNA 2
  side-bus `.z` packing (`layer = z & 0x7ff`, `viewport = (z >> 16) & 0xf`),
  deduplicates `OpTypeArray %f32 %len` when `clip_len == cull_len`, isolates
  `flip_y` to `pos0`, and refuses unsupported/inconsistent/gapped/over-limit
  configurations upfront as `"vertex output semantic"` (or `"mesh output semantic"` in Mesh,
  which also refuses per-vertex `Layer`/`ViewportIndex`/`PackedLayerViewport` per
  `VUID-Layer-Layer-07039`/`07060` and keeps late-form arm `pos1..3` as `"mesh arm export"`).
  Mesh `emit_mesh_root_with` dynamically appends `PointSize`/`ClipDistance[M]`/`CullDistance[N]`
  to `position_block` (zero extra members/IDs when unused) and guards partial-`EN` writes via
  single-export zero-fill or `init_fn` vertex zero-init. Verified by `spirv/tests/pos_outputs.rs`
  and `gfxstage --pos-outputs --validation`.
- **PC-relative `.rodata`, far jumps & bounded jump tables (`s_getpc_b64`, `s_setpc_b64`, `#485`, `#492`, `#493`, `#513`, landed):**
  Because SPIR-V shaders do not reside at the guest's machine-code virtual address, PC-relative
  pointers cannot safely read code bytes or escape as physical-storage data. `gfx10::far_jump`
  resolves constant `s_getpc_b64` + offset arithmetic (commuted `s_add_u32`, inline constants,
  distinct `s[m:m+1]` pairs, 8-instruction lookback with clobber checks, and `s_addc_u32`/`s_subb_u32`
  sign extensions) + `s_setpc_b64` jumps directly in the CFG; `gfx10::Flow::Switch` (#493) also
  recognizes bounded (`K <= 256`) PC-relative `.rodata` 32-bit displacement tables and fixed-stride
  inline jump sleds dominated by unsigned range checks (`s_cmp_*_u32`/`s_cmpk_*_u32`), `s_min_u32`,
  power-of-two `s_and_b32`, or low-bit `s_bfe_u32`, validates every case target in `code` (refusing
  OOB/misaligned targets as `ShaderError::Isa`), and lowers them in `ir::build` into balanced
  `Exit::Branch` binary decision trees (`s_cmp_lt_u32` + `s_cbranch_scc1`, depth `<= ceil(log2(K))`)
  when `SCC` is not live across `s_setpc_b64` and the guard/bound dominates with no bypass; any
  unresolved, non-dominated, live-`SCC`, or divergent `s_setpc_b64` refuses as `"indirect branch"`
  (or `"raw mask read"`), and `s_swappc_b64` refuses by opcode name. Remaining `s_getpc_b64` uses
  run through an abstract `PcRel` dataflow lattice (`spirv/pc_rel.rs`) and non-code island map from
  `Program::code` (`Program::code_intervals`): static SMEM `.rodata` loads fold straight to
  `OpConstant` `u32`s with zero `Private` variables, while dynamic `s_load_*` (including `#513`
  `s_lshl{1..4}_add_u32` + `s_addc_u32` carry chains, SOPK `s_addk_i32`, constant `s_sub_i32`,
  affine dynamic-before-constant `PcLo` displacement tracking, `s_cselect_b{32,64}`,
  `v_readfirstlane_b32` scalarization under dominating `EXEC`, and ordinary `Ty::U32`
  `vcc_lo`/`vcc_hi` scratch), PC-relative V# (`s_or_b32`/`s_and_b32`/`s_andn2_b32`/`s_bitset{0,1}_b32`
  plus local constant folding and `low16_zero` provenance for dynamic-stride `s_or_b32`)
  `s_buffer_load_*` and `buffer_load_*[_d16[_hi]]` (intersecting V# `OOB_SELECT`/`NUM_RECORDS`/`STRIDE`
  with `.rodata`), and per-lane `global_load_{dword*,ubyte,sbyte,ushort,sshort}` (including
  `v_{add,sub,subrev}_co[_ci]_u32`, constant non-wrapping `v_{add,sub,subrev}_nc_u32`/`v_lshl_add_u32`,
  `v_cndmask_b32` homogeneous pointer select, reuse-safe narrowed-EXEC VGPR pointers under
  dominating `EXEC`, and cross-dword 16-bit splits) lower to one trimmed `StorageClass::Private`
  `[u32; N]` constant array (`<= 16384` dwords) with 64-bit bounds clamping (returning `0` OOB). Immutable `.rodata` loads
  whose operands are helper-faithful stay faithful in `spirv/helper_lane.rs` (`FULL` or exact `_d16`
  half shape) even when the shader contains unrelated mutable stores, while pointer isolation
  refuses invalid uses (`"pc pointer write"`, `"pc pointer read as data"`,
  `"pc pointer arithmetic"`, `"rodata out of bounds"`, `"rodata aliases code"`,
  `"rodata base not constant"`, `"rodata table too large"`). A merged VGPR may also lose its pointer
  through a sentinel: the guarded code marks an enclosing saved mask with a constant, and a
  `v_cmpx_eq` on that constant leaves a mask covering every lane that ran it. A write under that
  mask, and the `s_cbranch_execz` edge that skips it, then hold no pointer lane
  (`spirv/pc_rel/sentinel.rs`). Verified by `spirv/tests/pc_rel.rs`,
  `smem --rodata --validation`, `mubuf --validation`, and `branches --validation`.

## 7. Non-goals

- No GLSL/HLSL intermediate: the IR goes straight to SPIR-V.
- No second machine-code decoder: the IR is the only input.
- No change to the DXIL path while both live; a shader translates to one or
  the other, chosen by the host.
