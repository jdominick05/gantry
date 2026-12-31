# RFC 0007 — LDS and DPP for translated shaders

Status: S7a (LDS load/store), S7b (LDS atomics and `m0` indexing), S7c (DPP
cross-lane moves, extended with float modifiers in #258), S7d (barriers and the
workgroup demo), and the #264 LDS/shuffle sweep (`ds_{read,write}_{b64,b96,b128}`,
`ds_{read2,write2}[st64]_b64`, sub-dword `ds_read_{u8,i8,u16,i16}`, Workgroup CAS
`ds_write_{b8,b16}`, `ds_rsub[_rtn]_u32`, `ds_wrxchg_rtn_b32`, `ds_swizzle_b32`,
and `ds_bpermute_b32` in Compute and Graphics without LDS) landed. The S7a
slice added `emit_compute_with_lds`, the `Workgroup` array and the six dword
`ds_*` load/store forms; S7b added the dword atomics and the two add-tid forms;
S7c added the DPP row/lane forms, masks and base table; S7d added the in-place
`OpControlBarrier` and the `lds` transpose and reduction readbacks. Fragment
WQM state and origin/subset tracking (`WqmState`, `WqmOrigin`, `sub_of`) moved
from `spirv/exec.rs` into `spirv/wqm.rs` in #436; Fragment EXEC class and
helper-lane analyses (`ExecClass`, `FragmentExecClasses`,
`helper_exact_values_with`, `helper_uniform`, `permlane_quad_local`) moved from
`spirv/exec.rs` into `spirv/helper_lane.rs` in #467, alongside partial-wave
CS/VS, Fragment quad-local (`OpGroupNonUniformQuadBroadcast`), and `helper_uniform`
cross-quad `v_permlane[x]16_b32` lowering (`gfxstage --permlane`). In #469
(closing #345 and #386), Fragment quad-local `fi = 0` DPP also lowers via
`OpGroupNonUniformQuadBroadcast` on both `src0` and `exec_lane` (valid inside
WQM with zero Ballot/Shuffle/`required_subgroup_size`), cross-quad `fi = 0` DPP
under non-`HelperOff` EXEC refuses as `"dpp helper lane"`, and `#386` entry-EXEC
and `wqm_exact` implicit-LOD semantics are closed under EFEM. In #470, scoped
pure `set.inactive` uniform fills (`s_or_saveexec_b{32,64} s_saved, -1` or
`s_not_b{32,64} exec, exec` over `HelperOff` with unlaunched bits zero, body
containing only wave-uniform `v_mov_b32 v, K`, restoring `EXEC` to `s_saved`)
track `unlaunched_uniform` in `spirv/exec.rs` and feed `helper_uniform` /
`HelperFaithful` in `spirv/helper_lane.rs`, lowering subsequent `fi = 1`
`v_permlane[x]16_b32` and `dpp` via `OpSelect(exists, shuffled, K)` (`dpp`
`fetch` kept independent of `exists` so `bound_ctrl:0` supplies `K` such as
`+Inf` straight into `v_min_f32_dpp` while preserving out-of-row/out-of-bank
`bound_ctrl:0`), while continuing to refuse full WWM, non-uniform fills,
branches/memory in fills, `s_not` over `WqmWide`, conflicting phis, and
non-uniform WQM overwrites. In #544, Fragment whole-wave idempotent
reductions (`spirv/wave_reduce.rs`, single-block `s_or_saveexec_b{32,64} -1` ...
`s_mov exec` regions over `v_{min,max}_{u,i}32` / `v_{or,and}_b32` with valid
RDNA2 DPP16/DPP8/permlane/readlane trees and neutral identity seeding) lower to
`OpGroupNonUniform*` arithmetic (`Capability GroupNonUniformArithmetic`) with
covered-to-helper quad propagation (and quad pre-reduction in Case A2 with
`is_helper` masking before subgroup reduce), reporting
`SpirvModule::uses_subgroup_arithmetic` (`SubgroupOps::arithmetic`).

This RFC designs the console's two remaining cross-lane surfaces: the Local
Data Share (LDS) and Data Parallel Primitives (DPP). It reuses the wave-state
model fixed by [RFC 0006](0006-wave-state.md), the address model fixed by
[RFC 0004](0004-shader-memory-addressing.md), and the slice list in
[RFC 0003](0003-spirv-backend.md).

## 1. The problem

After S6b the backend lowers per-lane arithmetic, scalar and vector memory,
images and samplers, and the wave decisions and reductions of RFC 0006. The
opcode census still leaves the `ds_*` family and DPP as the largest
unsupported group. They are different surfaces:

- **LDS** is a workgroup address space. A `ds_*` instruction names a per-lane
  byte address into it, an `s_barrier` makes one wave's writes visible to the
  others, and the atomics combine lanes without a lock. Vulkan has a matching
  storage class (`Workgroup`) and a matching barrier (`OpControlBarrier`), but
  the console address is a byte offset, the storage is untyped, and the
  allocation is a shader property. The translation must fix the array type,
  the index arithmetic, the atomics and the barrier placement before any code
  is written.
- **DPP** is a cross-lane read: one VALU instruction reads another lane's
  source register through a static permutation, with row and bank write masks
  and the `bound_ctrl`/`fi` modifiers. Vulkan has `OpGroupNonUniformShuffle`,
  but the console's rows are 16 lanes, the write masks disable whole banks, and
  a wave64 DPP must not be split into two wave32 halves. The translation must
  fix the primitive, the mask mapping and the wave64 story.

Both surfaces are easy to approximate and hard to approximate *correctly*: an
LDS access at the wrong address reads another workgroup's data, and a DPP read
at the wrong lane silently permutes the result. This RFC chooses an exact
lowering for the supported subset and names every shape it refuses.

## 2. Invariants

These are the rules every later slice must keep:

- **One wave model.** DPP and LDS use RFC 0006's model, not a second one:
  `program.wave64` is the wave width, `SubgroupLocalInvocationId` is the lane,
  EXEC is one boolean per invocation, the wave mask is materialised only at a
  consumer with `OpGroupNonUniformBallot`, and a module that needs a group
  operation, or whose add-tid address names the lane, requests the exact 32/64
  width. This RFC adds one group instruction (`OpGroupNonUniformShuffle`) and
  no new state.
- **No per-shader layouts.** The LDS storage is always one flat `Workgroup`
  array of `u32`. Its length is the program's LDS allocation, which is a
  resource size like `LocalSize`, not a descriptor layout or a binding ABI.
  DPP has no layout at all. There is one module per program and no recompile
  per device.
- **Deterministic cross-lane semantics.** A DPP result is a pure function of
  the static control word, the static row/bank masks and the source lanes'
  values at that instruction. An LDS load after a barrier returns the bytes
  the program wrote, and an atomic returns the old value the hardware defines.
  The only non-determinism is the *order* of concurrent LDS atomics, which the
  ISA does not define; tests check sums, histograms or returned-value sets,
  never an order.
- **Validation-clean.** Every accepted module passes
  `spirv-val --target-env vulkan1.3` and the Vulkan validation layer at
  pipeline creation. The Workgroup variable is in the entry-point interface,
  every LDS load/store carries `Aligned 4`, every access chain is in bounds,
  and every group instruction declares its capability.
- **Wave32 and wave64.** A wave64 DPP has four 16-lane rows; a wave32 DPP has
  two. The row/bank masks apply to the rows that exist, and lanes 32-63 of a
  wave64 are rows 2-3 of the same subgroup, not a second wave. The module
  requests the exact width; a device that cannot provide it refuses the
  pipeline rather than splitting.
- **Never silently wrong.** A shape this design cannot represent is
  `ShaderError::Unsupported { what }` by name, and a device that lacks a
  required feature refuses the pipeline by name. There is no "probably right"
  path.

## 3. The console model

### 3.1 LDS

The console LDS is 64 KiB per workgroup (a single workgroup may allocate up
to 64 KiB; the WGP has 128 KiB shared by its workgroups). It is byte-addressed
and untyped. The ISA's dword operations address it as:

- **Single-address:** `ds_read_b32` / `ds_write_b32` take a per-lane VGPR
  `vaddr` plus a 16-bit immediate byte offset. The effective byte address is
  `vaddr + ((offset1 << 8) | offset0)`; the low two bits are ignored for a
  dword access. The immediate is a byte offset, not an element index.
- **Pair:** `ds_read2_b32` / `ds_write2_b32` take one `vaddr` and two 8-bit
  offsets. Each offset is in **element-sized units**, so for `b32` the two
  dword indices are `(vaddr >> 2) + offset0` and `(vaddr >> 2) + offset1`.
  The two addresses are independent; `offset0` is not a base for `offset1`.
  `ds_read2st64_b32` / `ds_write2st64_b32` scale the element size by 64, so the
  indices are `(vaddr >> 2) + offset0 * 64` and `(vaddr >> 2) + offset1 * 64`.
  (LLVM's AMDGPU backend documents this in `SIInstrInfo`'s DS offset handling;
  the encoding test `ds_read2_b32 v[8:9], v2 offset0:4 offset1:8` uses the two
  fields independently.)
- **Add-TID:** `ds_read_addtid_b32` / `ds_write_addtid_b32` have no `vaddr`;
  the byte address is `M0 + 4 * lane + immediate`, where `lane` is the
  invocation's lane in the wave and `M0` is a scalar byte address. The
  instruction is the compiler's per-lane LDS spill/stack form. The immediate
  is the same 16-bit byte offset.
- **GDS:** the `gds` bit (and the `ds_gws_*`, `ds_ordered_count`, `ds_append`
  and `ds_consume` opcodes) target the Global Data Store, a different memory
  space shared across workgroups, not LDS. GDS has no Vulkan storage class
  here and is out of scope.
- **Buffer-to-LDS:** a `buffer_*` with the `lds` bit writes/reads LDS through
  the MUBUF descriptor path, with `M0` acting as a size clamp. It is a
  different instruction family and stays refused ("buffer lds"); S7 does not
  conflate the two address models.

LDS instructions are vector instructions: EXEC masks them, and a lane outside
EXEC must not read, write or perform an atomic. A read's destination keeps its
old value outside EXEC; a write records nothing.

The supported dword atomics are the 32-bit integer family: add, sub, min/max
signed and unsigned, and/or/xor, and the compare-and-store pair. Each has a
no-return form (`ds_add_u32`) and a return-old form (`ds_add_rtn_u32`). The
compare-and-store operand order on GFX10 is `(vaddr, cmp, swap)`: if
`LDS[vaddr] == cmp`, store `swap`; the return-old form returns the old memory
value. This is the opposite of the GFX11+ order and the opposite of
`buffer_atomic_cmpswap`.

The increment/decrement opcodes are **not** the plain `+1`/`-1` form. Their
DATA operand is a wrap limit: the RDNA 2 ISA defines increment as storing 0
when the old value is at least DATA, and decrement as storing DATA when the old
value is 0 or greater than DATA. For example, incrementing 7 with DATA=7 stores
0, not 8. `OpAtomicIAdd`/`OpAtomicISub` cannot express that operand-dependent
limit, and a compare-exchange loop is a different (non-lock-free) instruction,
so S7b refuses `ds_inc_*`/`ds_dec_*` rather than emitting the wrong memory
value. Float atomics, 64-bit atomics, reverse-subtract, masked-OR,
wavefront-exchange, conditional exchange and the `src2` operand forms are
separate opcodes and are refused too (§7).

`s_barrier` is a scalar instruction. Every wave in the workgroup must execute
the same dynamic instance of it; the ISA guarantees that LDS operations issued
before it by any wave are complete before any wave proceeds. A shader that
places `s_barrier` under control flow not reached by all waves is invalid on
the console too.

### 3.2 DPP

On GFX10 DPP is a VOP3/VOP3P extension on a base VALU opcode, not a separate
opcode name: the decoder already carries `Fields::Valu.dpp = Some(Dpp::Row {
ctrl, row_mask, bank_mask, bound_ctrl, fi })` or `Dpp::Lanes { sel, fi }`.
The issue's `v_mov_b32_dpp`/`v_mac_dpp` names are the assembler's
pseudo-instruction spellings of the same family; the encoding and the IR key
are the base opcode plus the modifier.

The wave is divided into rows of 16 lanes. A wave64 has four rows (0-15,
16-31, 32-47, 48-63); a wave32 has two (0-15, 16-31). Each row has four
4-lane banks: bank 0 is lanes 0-3, bank 1 lanes 4-7, bank 2 lanes 8-11, bank 3
lanes 12-15 of the row.

The DPP16 control word gives each destination lane a source lane in its row:

| Control | Name | Source lane `s(l)` |
|---|---|---|
| `0x000..0x0FF` | `quad_perm:[a,b,c,d]` | `(l & ~3) \| ((ctrl >> 2*(l&3)) & 3)` |
| `0x101..0x10F` | `row_shl:n` | `row(l) \| (((l&15) + n) & 15)` |
| `0x111..0x11F` | `row_shr:n` | `row(l) \| (((l&15) - n) & 15)` |
| `0x121..0x12F` | `row_ror:n` | `row(l) \| (((l&15) - n) & 15)` |
| `0x140` | `row_mirror` | `row(l) \| ((l&15) ^ 15)` |
| `0x141` | `row_half_mirror` | `row(l) \| ((l&15) ^ 7)` |
| `0x150..0x15F` | `row_share:n` | `row(l) \| n` |
| `0x160..0x16F` | `row_xmask:n` | `row(l) \| ((l&15) ^ n)` |

where `row(l) = l & ~15`. DPP8 (`Dpp::Lanes`) has no row/bank masks: the
wave is divided into groups of 8, and `s(l) = (l & ~7) | ((sel >> 3*(l&7)) & 7)`.
An unrecognised control is refused.

`row_mask` and `bank_mask` are 4-bit destination masks. A lane is written
only when `row_mask` has bit `l / 16` and `bank_mask` has bit `(l & 15) / 4`.
Disabled lanes keep the destination's old value, whatever `bound_ctrl` says.
In a wave32, rows 2-3 do not exist; the encoder's usual `row_mask = 0xF` sets
bits that are ignored, so the emitter masks `row_mask` to the rows that exist.

`bound_ctrl` controls an out-of-bounds *source* on an enabled destination:

- `bound_ctrl = 0`: the destination lane is **not updated** (it keeps the old
  value). The base operation is not executed for that lane; the old value is
  not fed to the operation as a source.
- `bound_ctrl = 1`: the source is read as 0 and the base operation executes.
  For `v_add` that is `0 + src1`; for `v_mac` that is `dst + 0 * src1`.

`fi` ("fetch inactive") controls a source lane whose EXEC bit is clear:

- `fi = 0` (the default): an inactive source is out of bounds, so
  `bound_ctrl` decides between keeping the old value and reading 0.
- `fi = 1`: the inactive source's register value is read.

Because EXEC masks the instruction, a destination lane outside EXEC keeps its
old value independently of all of the above.

The two wave64 halves are rows 2 and 3 of one 64-lane subgroup. They are not a
second wave: `row_ror:1` at lane 32 reads lane 47, and `row_shr:1` at lane 32
is out of bounds (its row starts at 32). A two-wave32 split would map lane 32
to row 0 of a second wave, which is the wrong row; that is why DPP requires
the exact width.

## 4. Options

### 4.1 LDS

**A. A fixed 64 KiB Workgroup array for every module that touches LDS.** The
simplest shape: `[16384 x u32]`. It needs no size metadata and covers every
console address. It also allocates 64 KiB for a shader that uses one dword,
fails on devices whose `maxComputeSharedMemorySize` is smaller (the Vulkan
minimum is 16 KiB; lavapipe is not required to offer 64 KiB), and cuts
occupancy. It also hides the program's real allocation, so a program that
indexes past it cannot be refused at translation time. Rejected.

**B. A Workgroup array sized to the program's LDS allocation (chosen).** The
container's allocation (the console's `COMPUTE_PGM_RSRC2.LDS_SIZE` field is in
512-byte units; a kernel descriptor may instead carry
`GROUP_SEGMENT_FIXED_SIZE` in bytes) is passed to `emit_compute` as
`lds_bytes`. The array is `[ceil(lds_bytes / 4) x u32]`, one flat array, no
struct, no named regions. The host checks the size against the device's
`maxComputeSharedMemorySize`. This is the faithful size, keeps occupancy, and
gives the emitter a bound for the access guard. Its cost is one more program
property, exactly like `local_size` or `push_dwords`.

**C. A byte-addressed `[N x i8]` array.** The index would be the raw byte
address, which is natural for `ds_read_u8`/`ds_write_b16` and for unaligned
addresses. But a dword access through an `i8` pointer needs a pointer cast;
logical `Workgroup` pointers do not support `OpBitcast`-style aliasing in
Vulkan, and four byte loads would not preserve the dword atomicity. Rejected
for the b32 slice; a later byte/half slice can load the containing dword and
extract/shift.

**D. An explicit shared buffer allocated by the host and passed by address.**
The shader would use `PhysicalStorageBuffer64` like every other translated
access. This is not shared memory: it is global memory with different
visibility, it needs a per-dispatch allocation and a per-workgroup offset, and
`OpControlBarrier(Workgroup)` would not order it. It also breaks the console
model, where LDS is not a bound resource. Rejected.

**E. A Function or Private array per invocation.** Not shared; wrong
semantics. Rejected.

### 4.2 DPP

**A. `OpGroupNonUniformShuffle` plus integer selects (chosen).** One shuffle
per DPP instruction, with a per-lane source id computed from the control word
and `SubgroupLocalInvocationId`; the row/bank/`bound_ctrl`/`fi` rules are
`OpSelect`s around it. SPIR-V defines `OpGroupNonUniformShuffle` with a
per-invocation `Invocation Id` (it must be in the scope-restricted tangle and
below the subgroup size, not dynamically uniform), which is exactly DPP's
shape. It is one group instruction, reuses RFC 0006's subgroup scope and
ballot, and expresses every control in §3.2 with the same formula.

**B. Ballot/lane extraction.** A ballot is one bit per lane; it cannot move a
32-bit value. Reading a lane's 32-bit value needs `OpGroupNonUniformBroadcast`,
whose id must be dynamically uniform, or a loop that ballots each bit. DPP's
source id varies per invocation (`quad_perm`, shifts, `row_share`), so a
broadcast is not legal, and a 64-iteration ballot loop is both expensive and
unable to read an inactive lane's value. Ballot remains the right primitive
for the *mask* check (`OpGroupNonUniformBallotBitExtract`), which the chosen
design uses; it is not the value primitive. Rejected as the general lowering.

**C. A Workgroup-memory round trip: every lane writes its value, a barrier,
every lane reads the source.** This needs a barrier per DPP instruction, but a
DPP is a single instruction, not a workgroup synchronization; a barrier in
arbitrary control flow is invalid, and the extra round trip changes inactive
lane and partial-wave behaviour. Rejected.

**D. Split a wave64 DPP into two wave32 subgroups.** RFC 0006 already rejects
this for wave decisions; for DPP it also moves lanes 32-63 into row 0 of a
second wave, so `row_ror`/`row_share`/`row_shr` read the wrong lane. Rejected.

**E. Lower DPP through `ds_bpermute_b32`.** `ds_bpermute` is a separate LDS
cross-lane instruction with a runtime per-lane address; it is not designed
here and would add a second permutation mechanism with its own conflict and
inactive-lane rules. Rejected for S7.

## 5. The chosen LDS design

### 5.1 Storage and type

A module that uses LDS declares one module-scope Workgroup variable:

```text
%uint     = OpTypeInt 32 0
%lds_n    = OpConstant %uint <ceil(lds_bytes / 4)>
%lds_ty   = OpTypeArray %uint %lds_n
%lds_ptr  = OpTypePointer Workgroup %lds_ty
%uint_wg  = OpTypePointer Workgroup %uint
%lds      = OpVariable %lds_ptr Workgroup
```

`%lds` is listed in `OpEntryPoint` (SPIR-V 1.6 lists every interface global).
It has no initializer: LDS is undefined at dispatch start, as on the console.
A read before a write is undefined on both sides. There is one array, one
storage class, and no descriptor set or binding.

`ds_*` is untyped; the array is `u32`. An `f32` value stored to LDS is
`OpBitcast` to `u32` (not a conversion), and a loaded `u32` is bitcast back if
the IR's type table says the destination is `f32`.

### 5.2 Size

`lds_bytes` is the program's LDS allocation. It is not inferred from the
instructions: a dynamic `vaddr` has no static maximum. The container supplies
it (the console's `LDS_SIZE` in 512-byte units, or the kernel descriptor's
`GROUP_SEGMENT_FIXED_SIZE` in bytes); the emitter rounds it up to a whole
dword. A program that has a `ds_*` but no allocation, or an allocation of 0,
is refused ("lds size"). A barrier-only program needs no array and is accepted
with `lds_bytes == 0`. A module with no `ds_*` declares no array and reports
`lds_array_bytes == 0` even when the console allocated LDS: an unused
allocation must not reserve Vulkan Workgroup storage.

The module reports the array's byte size (`lds_array_bytes = 4 * N`, the
allocation rounded up to a dword), so the host's limit check is exact.

The emitter refuses ("lds size") an allocation above the console's 64 KiB
workgroup cap. The host refuses a pipeline whose module's `lds_array_bytes`
exceeds the device's `maxComputeSharedMemorySize`; the check is in the pipeline
constructor, not left to the demo.

The array's length is a resource size, not a per-shader layout: the storage
class, the element type, the index formula and the ABI are identical for every
LDS module, and the host never sees a binding or an offset. A module with a
different allocation is a different program, the same way a different
`LocalSize` is.

### 5.3 Index arithmetic

Let `N = lds_bytes.div_ceil(4)` and `bound = OpConstant %uint N`.

| Instruction | Byte address | Dword index |
|---|---|---|
| `ds_read_b32`/`ds_write_b32` | `vaddr + ((offset1 << 8) \| offset0)` | `(vaddr + imm) >> 2` |
| `ds_read2_b32`/`ds_write2_b32` | `vaddr + 4*offset0`, `vaddr + 4*offset1` | `(vaddr >> 2) + offset0`, `(vaddr >> 2) + offset1` |
| `ds_read2st64_b32`/`ds_write2st64_b32` | `vaddr + 4*64*offset0`, `vaddr + 4*64*offset1` | `(vaddr >> 2) + offset0*64`, `(vaddr >> 2) + offset1*64` |
| `ds_read_addtid_b32`/`ds_write_addtid_b32` | `M0 + 4*lane + imm` | `(M0 + 4*lane + imm) >> 2` |

The shifts are logical `OpShiftRightLogical` by 2; the ISA ignores the low two
address bits for a dword access. For the single-address forms the immediate is
added as a byte offset before the shift, so an immediate whose low bits are set
still resolves to the hardware's dword. For the pair forms the two offsets are
added after the shift because they are already dword units (and multiplied by
64 for `st64`).

`lane` is `SubgroupLocalInvocationId`, the same input S6b uses for
`v_mbcnt`. `M0` is the IR's scalar `Reg::S(M0)` value; it must be defined
before the instruction (a shader that reads an undefined M0 is refused,
"m0 is not defined").

Because `lane` is `SubgroupLocalInvocationId`, the add-tid forms make the
module request the exact wave width (64 for wave64, 32 otherwise) even though
they emit no group instruction. A wave64 program run as two wave32 subgroups
would restart the lane index at 32 and alias lanes 32-63 onto the first half's
slots; a wave32 program run in a 64-lane subgroup has no lanes above 31 to
name, but the request still pins the program's own width. Plain `ds_*` with a
VGPR `vaddr` and `s_barrier` do not request a width.

Every access is bounds-guarded against `bound`:

```text
%in  = OpULessThan %bool %index %bound
%ok  = OpLogicalAnd %bool %exec %in         ; %exec omitted when EXEC is not modelled
%at  = OpSelect %uint %ok %index %zero      ; keep the access chain in bounds
%p   = OpAccessChain %uint_wg %lds %at
```

The access itself sits inside a guarded helper (the S4c/S5c pattern) so a
masked-off or out-of-range lane reads nothing and writes nothing, and the
selection never splits the IR block whose successor phis name. An in-range
access is unchanged; an out-of-range read returns 0 and an out-of-range store
or atomic is dropped, which is the ISA's LDS clamp for reads and its
no-write rule for stores. The `%at` select also keeps every `OpAccessChain`
inside the array, so an address that is out of range cannot alias another
workgroup's storage or create an out-of-bounds pointer.

A fully static access whose immediate range is already outside the allocation
is refused ("lds offset") rather than emitted as a guard that can never pass.
A dynamic address is guarded at run time.

### 5.4 Loads and stores

`ds_read_b32` and `ds_write_b32` are one guarded load/store each.
`ds_read2_b32`/`ds_write2_b32` are two independent accesses from the same
`vaddr`; each gets its own index, bound and (for a write) value. The pair's
two dwords are separate IR values, so a later read of the second destination
names the right value. `ds_read2st64_b32` is the same with `offset * 64`.

A load's destination is written through the existing `finish_vector` path:
the helper returns 0 outside the guard and `OpSelect(exec, loaded, old)` keeps
the destination's old value. A store's write is inside the helper's guarded
block, so a lane outside EXEC records nothing.

The module's literal pre-pass must collect the constants the indexes use
(`N`, 1, 2, 4, 15, 16, 63, 64, `0xFFFFFFF0`, ...), as it does for the
existing immediate-address paths. The emitter's `Writer` order is unchanged.

### 5.5 Atomics

Every supported atomic uses the Workgroup pointer `%p` and:

```text
%wg  = OpConstant %uint 2        ; Workgroup scope
%rel = OpConstant %uint 0        ; Relaxed, no storage-class bit
```

| Console | SPIR-V |
|---|---|
| `ds_add_u32` / `ds_add_rtn_u32` | `OpAtomicIAdd` |
| `ds_sub_u32` / `ds_sub_rtn_u32` | `OpAtomicISub` |
| `ds_min_i32` / `ds_max_i32` (and `_rtn`) | `OpAtomicSMin` / `OpAtomicSMax` |
| `ds_min_u32` / `ds_max_u32` (and `_rtn`) | `OpAtomicUMin` / `OpAtomicUMax` |
| `ds_and_b32` / `ds_or_b32` / `ds_xor_b32` (and `_rtn`) | `OpAtomicAnd` / `Or` / `Xor` |
| `ds_cmpst_b32` / `ds_cmpst_rtn_b32` | `OpAtomicCompareExchange` with Value = `data1`, Comparator = `data0` |

Increment/decrement are deliberately absent: their DATA operand is a wrap
limit, not a step, so a plain add/subtract is wrong (§3.1); §7.1 refuses them.

`Relaxed` is the atomic's ordering: the atomic itself is indivisible, but the
ISA does not order one lane's atomic against another's ordinary access. A
program that needs that order puts an `s_barrier` between them; the barrier
supplies the `AcquireRelease` edge. Vulkan forbids `Relaxed | WorkgroupMemory`
on an atomic (`VUID-StandaloneSpirv-MemorySemantics-10871`), so the semantics
constant carries no storage-class bit: the pointer's storage class is
Workgroup, and §5.6's barrier names the memory class. Using relaxed semantics
here matches the console and keeps the barrier the one ordering point.

The no-return forms use a fresh result id that is not read. The return-old
forms write the atomic's result through `finish_vector`, so a masked-off or
out-of-range lane keeps its old destination. The atomic is inside the guarded
helper: a lane outside EXEC or an out-of-range index does not perform the
atomic at all, which is what the ISA does.

`OpAtomicCompareExchange` needs two memory-semantics operands (success and
failure); this design passes `%rel` for both. On GFX10 the `ds_cmpst` operand
order is `(cmp, swap)`: the `Comparator` is DATA0 and the new `Value` is DATA1.
This is checked by a unit test so the GFX11+ order cannot creep in.

### 5.6 The barrier

`s_barrier` becomes, in place in the IR block:

```text
%wg   = OpConstant %uint 2        ; Workgroup scope, execution and memory
%sem  = OpConstant %uint 0x108    ; AcquireRelease | WorkgroupMemory
OpControlBarrier %wg %wg %sem
```

Both scopes are Workgroup (2). `AcquireRelease` (0x8) plus `WorkgroupMemory`
(0x100) makes every LDS write before the barrier visible to every invocation
after it, and is the Vulkan form of the console's barrier. `WorkgroupMemory`
is the 0x100 bit (`0x200` is `CrossWorkgroupMemory`), and a non-relaxed order
must name one of Vulkan's storage classes, so the barrier's constant is
`0x108`. The instruction is
not moved, duplicated or hoisted: it stays in the block and instruction order
the IR gives, and `cfg::plan`'s structure is unchanged. The barrier introduces
no selection, no phi and no helper call.

The execution scope's uniformity rule is the ISA's own: all invocations in the
workgroup must execute the same dynamic instance. The emitter's branches are
wave-uniform by RFC 0006's induction, but they are not proven workgroup-uniform
(the console's `s_barrier` has the same requirement). A shader that reaches
`s_barrier` on only some waves is invalid on both sides; the backend does not
add a second check it cannot make. A barrier inside a loop is emitted inside
the loop and re-executed each iteration.

LDS loads/stores with a VGPR `vaddr` and `s_barrier` add no group operation
and do not request a width: no ballot is taken, and `required_subgroup_size`
stays `None`, so the host runs the module at the device default. The add-tid
forms are the exception: their address uses `SubgroupLocalInvocationId`, so a
module with `ds_read_addtid_b32`/`ds_write_addtid_b32` requests the exact
32/64 width even though it emits no group instruction. DPP (and the S6a/S6b
wave operations) also request the width.

A bare `s_barrier` orders LDS only. Where the program also waits for its
vector stores with `s_waitcnt_vscnt`, that wait is translated as a fence over
buffer and image writes (`AcquireRelease | UniformMemory | ImageMemory`, with
Device memory scope), whatever its count:

- directly before `s_barrier`, the barrier carries it: Workgroup execution
  scope, Device memory scope, semantics `0x948`;
- directly before `s_endpgm`, nothing is emitted;
- elsewhere it is `OpMemoryBarrier` with semantics `0x848`, in the block where
  the wait stands. A mesh program also keeps it before a barrier.

The other `s_waitcnt` forms (`vmcnt`, `expcnt`, `depctr`) still emit nothing,
and cache invalidations are not modelled. For `s_waitcnt` with `lgkmcnt < 63`
(bits `[13:8]`) and `s_waitcnt_lgkmcnt` (other than `null, 63`) in Compute and
Mesh programs with an LDS allocation (`lds_dwords > 0`), forward CFG
reachability tracks whether an LDS write or atomic (`ds_write*`, `ds_add*`,
`ds_sub*`, `ds_rsub*`, `ds_wrxchg*`, `ds_min*`, `ds_max*`, `ds_and*`, `ds_or*`,
`ds_xor*`, `ds_cmpst*`, `ds_write_addtid_b32`) can reach the wait without an
intervening effective `s_barrier` (not a mesh B-form late-arm barrier) or
earlier emitted wait barrier:

- directly before `s_endpgm` or an effective `s_barrier` (skipping consecutive
  `lgkmcnt` waits), nothing is emitted, and `s_waitcnt_vscnt` adjacency looks
  past intervening `lgkmcnt` waits so a `vscnt` + `lgkmcnt` + `s_barrier` pair
  still merges into one `0x948` barrier;
- otherwise it emits `OpControlBarrier` with `Subgroup` execution scope (3),
  `Workgroup` memory scope (2), and `AcquireRelease | WorkgroupMemory` (`0x108`),
  and requests `required_subgroup_size` matching the wave width (32 or 64) so
  the subgroup barrier covers the whole wavefront.

An `OpMemoryBarrier` alone would not order execution between lanes of the
same wave, and a `Workgroup` execution scope would deadlock multi-wave
dispatches where only some waves reach the wait. Because all branches in
`gfx10-spv` are wave-uniform (lane divergence is `EXEC`-predicated, conditional
branches on `EXEC`/`VCC` test a subgroup ballot, and guarded helpers are
outlined), every invocation in the subgroup reaches the emitted barrier
uniformly. Pure SMEM `s_load` waits, `lgkmcnt == 63` (`vmcnt`-only) waits, and
read-only LDS waits after a barrier emit nothing. A `glc` or `dlc` buffer, global
or scalar load inside a loop is
emitted as a Device-scope acquire `OpAtomicLoad` (`Acquire | UniformMemory`,
`0x42`) per dword — preserving the same bounds checks, sub-dword extraction and
out-of-range zero results as the plain load, and splitting an unaligned
`global_load_dword*` across its two aligned neighbour dwords while keeping a
single aligned fast path — when

- the loaded value reaches an exit of that loop through registers, including
  through partial writes that keep old lanes or bits (vector writes under
  `EXEC`, SDWA with `UNUSED_PRESERVE`, 16-bit loads including `d16` images with
  `dmask == 0` and 16-bit results that keep the other half, `v_writelane_b32`,
  `s_bitset*`, accumulators including `v_interp_p2_f32`, partial DPP/permlane,
  and relative VGPR writes); or
- it reaches a store, an atomic or an LDS write in the loop, or decides any
  branch of a loop that has one, as memory is not followed.

A VGPR write counts as a full overwrite only when `EXEC` is provably constant
all-ones (`-1`), or equals entry `EXEC` (or a saved copy/restore of it) in a
program where no instruction ever widens `EXEC` beyond entry `EXEC` (tracked
separately for the low and high 32-bit halves in wave64). Any other write is
conservatively treated as keeping old lanes. For buffer, global and scalar
loads a conservative hit only emits an extra `OpAtomicLoad`; for coherent
`image_load`/`image_sample`/`image_gather` inside a loop it causes a refusal,
which can hit programs that widen `EXEC` anywhere (such as fragment WQM
`s_wqm_*` or `s_mov exec, -1`) or copy across wave64 `EXEC` halves and reuse
the image-load destination register under entry `EXEC` (or another non-constant
mask) on the way to a loop exit.

Coherent loads outside such loops and all stores (including `glc`/`dlc` stores)
stay unchanged (word-identical output for programs without a wait loop).
Coherent image loads in a wait loop and coherent loads into LDS inside any loop
remain refused (`"coherent load in a wait loop"`).

Because modules use `OpMemoryModel PhysicalStorageBuffer64 GLSL450` (not
`VulkanMemoryModel`) and `value_pointer` carries no `Coherent` decoration, the
Vulkan specification does not strictly guarantee that `Acquire | UniformMemory`
makes plain non-atomic stores visible or guarantees cross-workgroup forward
progress; this lowering relies on drivers not hoisting or reusing `OpAtomicLoad`
across iterations, flushing/invalidating device caches on Device-scope
`UniformMemory` atomics and `s_waitcnt_vscnt` barriers, and scheduling
concurrent producer work.

### 5.7 Reflection and host checks

`SpirvModule` gains:

```text
pub lds_array_bytes: u32   // the declared Workgroup array size; 0 for no LDS
```

`emit_compute` keeps its current four-argument form for lane-local programs
and delegates to a new LDS-aware form:

```text
pub fn emit_compute(program, io, push_dwords, local_size) -> Result<SpirvModule>
pub fn emit_compute_with_lds(program, io, push_dwords, local_size, lds_bytes)
    -> Result<SpirvModule>
```

This keeps the existing test call sites and every non-LDS demo unchanged;
a program that needs LDS calls the second form, and a `ds_*` on the first form
is refused ("lds size"). The worker may instead thread an `Option<u32>`
through every call site, but the contract is the same: no module silently
allocates a guessed size.

The host records `maxComputeSharedMemorySize` in `Features` and adds:

```text
Context::require_compute_shared_memory(bytes)
```

`ComputePipeline::new` takes the module's `lds_array_bytes` (like
`required_subgroup_size`) and calls the check, so a caller cannot forget it.
The error names the device, the module's size and the device's limit. An
add-tid module also reports `required_subgroup_size`; the host applies the
exact-width check to it, but not the BALLOT/SHUFFLE checks for operations it
does not emit.

### 5.8 A worked example

```text
; ds_read_b32 v1, v0 offset:8   (lds_bytes = 64, 16 dwords)
%byte  = OpIAdd %uint %v0 %uint_8
%idx   = OpShiftRightLogical %uint %byte %uint_2
%in    = OpULessThan %bool %idx %uint_16
%ok    = OpLogicalAnd %bool %exec %in
%at    = OpSelect %uint %ok %idx %uint_0
%p     = OpAccessChain %uint_wg %lds %at
%v1    = <guarded load helper>(%at, %ok)   ; 0 outside the guard
```

The helper contains the `OpLoad %uint %p Aligned 4` inside a selection whose
condition is `%ok`; the caller's `finish_vector` keeps `v1`'s old value for
lanes outside EXEC.

## 6. The chosen DPP design

### 6.1 The primitive

`OpGroupNonUniformShuffle` is the value primitive:

```text
%shuffled = OpGroupNonUniformShuffle %T %subgroup %src0 %src_lane
```

- `Execution` is Subgroup scope (`%subgroup = OpConstant %uint 3`), the same
  constant RFC 0006 uses.
- `Invocation Id` is a per-lane `u32`; the spec requires it to be in the
  scope-restricted tangle and below the subgroup size, and does **not** require
  it to be dynamically uniform (that is `OpGroupNonUniformBroadcast`'s rule).
  The formula in §6.3 always produces a lane in the same 16-lane row, hence in
  `[0, wave_width)`, even for an out-of-bounds shift: the wrap `& 15` keeps the
  id valid and the `in_bounds` select discards the value.
- `Value` is the IR's `src0` id. For an f32 base op it is the f32 value; for an
  integer op it is the u32/bit pattern. The shuffle moves the value; the base
  op then applies its ordinary type rules.

The module declares the capability and the shuffle's scope:

```text
OpCapability GroupNonUniform
OpCapability GroupNonUniformBallot       ; only when a ballot is needed
OpCapability GroupNonUniformShuffle
%uvec4    = OpTypeVector %uint 4
%subgroup = OpConstant %uint 3
```

`SubgroupLocalInvocationId` (BuiltIn 41) is declared in the entry-point
interface, as S6b already does for `v_mbcnt`. A DPP module reports
`required_subgroup_size = Some(64)` for wave64 and `Some(32)` otherwise, so the
host requests the exact width; it also reports that it needs the SHUFFLE
subgroup operation, and BALLOT when a `fi = 0` DPP emits the mask ballot.

### 6.2 The source lane

Let `l = SubgroupLocalInvocationId`, `row = l & ~15`, `in_row = l & 15`. The
emitter computes the source lane and an `in_bounds` boolean from the static
control:

| Control | `src_lane` | `in_bounds` |
|---|---|---|
| `quad_perm` | `(l & ~3) \| ((ctrl >> 2*(l&3)) & 3)` | true |
| `row_shl:n` | `row \| ((in_row + n) & 15)` | `in_row + n < 16` |
| `row_shr:n` | `row \| ((in_row - n) & 15)` | `in_row >= n` |
| `row_ror:n` | `row \| ((in_row - n) & 15)` | true |
| `row_mirror` | `row \| (in_row ^ 15)` | true |
| `row_half_mirror` | `row \| (in_row ^ 7)` | true |
| `row_share:n` | `row \| n` | true |
| `row_xmask:n` | `row \| (in_row ^ n)` | true |
| DPP8 | `(l & ~7) \| ((sel >> 3*(l&7)) & 7)` | true |

The arithmetic is ordinary `OpBitwiseAnd`/`OpBitwiseOr`/`OpShiftRightLogical`/
`OpISub` on `%l`; the shift amounts are per-lane u32 values and are legal. The
two `row_shl`/`row_shr` forms use the wrapped in-row index for the shuffle (so
the id is always valid) and the separate `in_bounds` boolean to discard the
value. `row_ror` wraps and is always in bounds.

For wave32, `row` can only be 0 or 16 because `l < 32`; for wave64 it can be
0, 16, 32 or 48. No separate half logic exists: the same formula is the
wave64/wave32 answer.

### 6.3 Masks and the fetch decision

For a DPP16 instruction:

```text
%row_en  = (row_mask  >> (l >> 4)) & 1
%bank_en = (bank_mask >> ((l & 15) >> 2)) & 1
%dest_en = %row_en != 0 && %bank_en != 0
```

In wave32 the emitter uses `row_mask & 0x3`; bits 2-3 name rows that do not
exist and are ignored. `bank_mask` always has four bits, one per bank of the
current row; its bits apply in every row. DPP8 has no masks; `%dest_en` is
true.

`fi` and `bound_ctrl` then give the fetch decision:

```text
; fi = 0:
%mask   = OpGroupNonUniformBallot %uvec4 %subgroup %exec_lane
%active = OpGroupNonUniformBallotBitExtract %bool %subgroup %mask %src_lane
; fi = 1: %active is true
%fetch  = %dest_en && %in_bounds && %active
```

`%exec_lane` is the EXEC boolean in force at the DPP instruction (the IR's
implicit EXEC read); when the program never changes EXEC, it is the entry
`true`. A ballot of `true` is also the existing-invocation mask of a partial
subgroup: non-existent lanes have bit 0, so a `fi = 0` read from a lane the
workgroup does not contain is out of bounds automatically. The ballot is taken
once per DPP instruction, in uniform control flow (RFC 0006's induction); it
is not carried in a variable or phi.

### 6.4 The operation

The DPP result is not "the base op applied to a fallback source". The ISA's
rules are:

- a row/bank-disabled destination keeps its old value;
- an enabled destination with an out-of-bounds or inactive source keeps its
  old value when `bound_ctrl = 0`, and reads 0 as the source (then executes the
  base op) when `bound_ctrl = 1`.

So the emitter computes the base operation with `src0` replaced by 0 on a
failed fetch, and selects the old destination for the lanes the hardware does
not write:

```text
%zero    = <0 of the base op's type>
%src0    = OpSelect %T %fetch %shuffled %zero
%base    = <the plain arm for the base opcode, with %src0 as src0>
%take    = if bound_ctrl { true } else { %fetch }
%new     = OpSelect %T %take %base %old_dst
%dst_new = OpSelect %T %dest_en %new %old_dst     ; omitted when the masks are 0xF
%final   = OpSelect %T %exec %dst_new %old_dst    ; existing finish_vector
```

This distinction matters for the two-source forms. For
`v_add_f32_dpp ... bound_ctrl:0` at an out-of-bounds lane the hardware does not
write the destination, so the result is `old_dst`, not `old_dst + src1`.
For `bound_ctrl:1` the hardware reads 0 as src0, so the result **is**
`0 + src1`. A `v_mov_b32_dpp` happens to make both readings look the same;
the S7c unit test uses an add to pin the difference.

For a `v_mac`-style base op the old destination is also the accumulator; the
`%base` arm already reads it, and the `%new` select keeps it on a failed fetch
with `bound_ctrl = 0`. The `v_mac` and `v_fmac` arms are reused unchanged.

The base op's arithmetic is shared with the plain arm. The emitter does not
duplicate it: it splits the arm into a value helper (which computes the raw
result from the already-resolved sources and the old destination accumulator)
and a write step. The DPP wrapper in `body` computes `%shuffled`, `%fetch` and
`%src0`, calls the value helper with `%src0` in place of `src0`, applies the
`%take`/`%dest_en`/EXEC selects once, and writes the destination slot. The
split is required for `v_mac`/`v_fmac`: the accumulator must read the real old
destination, not a temporary, and the DPP selects must sit between the
arithmetic and the EXEC write. `valu_has_modifiers` stops refusing `dpp` for
the whitelisted base ops and still refuses unsupported modifier combinations
(`opsel`, SDWA, 64-bit/mix forms; `#258` subsequently lifted the `abs`/`neg`/
`omod`/`clamp` refusal for DPP on float-result base ops).

### 6.5 `fi = 1` and partial waves

A wave is partial when the workgroup is not a whole number of waves
(`local_size.x * local_size.y * local_size.z % wave_width != 0`) and always in
the Vertex and Fragment stages, whose waves hold only the lanes the
rasteriser or the input assembler launched. A `fi = 1` DPP in a whole wave is
exact: every lane exists and an inactive lane's value is the register value the
IR models. In a partial wave a source lane can be one of three things, and the
ISA gives them different answers:

1. a lane the subgroup holds and EXEC has switched off (a killed pixel, a lane
   under a narrowed mask): `fi = 1` reads its register, which the program wrote
   before EXEC changed;
2. a helper lane of a pixel quad (a lane no pixel covers, whose EXEC bit is
   clear from entry and set only by `s_wqm`): `fi = 1` reads its register too,
   which holds what the program wrote while EXEC enabled it. The register of a
   helper lane the program never wrote while widened is not defined (the
   exception is a pixel-shader input VGPR the hardware loads for helper lanes:
   a barycentric coordinate, the position or the front-face flag, which a read
   from another lane gets as written);
3. a lane that was never launched (past the last quad or thread): its register
   is undefined unless the program enabled the lane in EXEC and wrote it, and
   SPIR-V has no lane there to read.

The lowering (issue #338) is:

- **Cases 1 and 2 are read.** `fi = 1` no longer asks for the EXEC ballot. In a
  partial wave it ballots the constant `true` (so the ballot is the set of
  lanes the subgroup holds), takes the bit at the source lane, and a lane the
  subgroup does not hold is out of bounds: `bound_ctrl = 0` keeps the old
  destination and `bound_ctrl = 1` runs the base op with a zero source, as for
  `fi = 0`. In a whole wave nothing changes: no ballot, one shuffle.
- **A `quad_perm` in the pixel stage reads with
  `OpGroupNonUniformQuadBroadcast`.** Its source lane is always in the
  destination's own quad, a quad is whole, and quad operations include the
  helper lanes of a quad where `OpGroupNonUniformShuffle` and `Ballot` may not
  (the RDNA3 device in the evidence excludes a never-covered helper lane from
  both), so it is exact in case 1 and needs no existence ballot. It is exact in
  case 2 only where the translator's value for a helper lane is the console's,
  and the translator does not model which lane is a helper: it runs every write
  on every invocation, where the console's helper lane writes only while an
  EXEC that enables it was in force. The check is syntactic (owner decision
  after adversarial review found value-difference tracking unsound), in
  `spirv/exec.rs`: each EXEC SSA value is classified `HelperOff` (the entry
  EXEC; copies; `s_and`/`s_or`/`s_xor` of `HelperOff` values, an `s_and`
  with either operand `HelperOff`; an `s_and_saveexec` with a `HelperOff`
  input; a `v_cmpx` of a `HelperOff` value; phis of `HelperOff` values),
  `WqmWide` (an `s_wqm` result whose source `wave_wqm` replaces with
  `OpConstantTrue`, plus copies and phis of those; a `v_cmpx` narrowing one
  is `Unsafe`), or `Unsafe` (everything else, inverted masks included). A
  `fi = 1` quad-local read (`quad_perm`, `row_xmask:0..=3`, quad-local DPP8)
  is accepted when the coupled `helper_faithful_mask` + `HalfFaithful` dataflow
  rule (#468) proves its source value `FULL` faithful in `spirv/helper_lane.rs`:
  defined under a `WqmWide` EXEC, preserved on helpers by EFEM's `HelperOff`
  write select, preserved under a narrowed `helper_faithful_mask`, or promoted
  across complementary `if/else` diamonds (`s_and_saveexec(W, P)` + `s_andn2` /
  `s_xor`), from constants, faithful scalars (`s_load*`, scalar ALU; never
  `v_readfirstlane`/`v_readlane`), per-lane predicate/carry ops (`v_cndmask_b32`,
  `v_add/sub/subrev_co_ci_u32`) with faithful masks, per-half f16/SDWA
  producers (`v_interp_p2_f16`, scalar f16, `v_cvt_f16_f32`) when required
  halves are faithful, shader-wide read-only `image_*`/`global/buffer/tbuffer_load*`
  and faithful `scratch_load*`, quad-local `fi = 1` DPP / quad-local
  `v_permlane16_b32` / quad-mode `ds_swizzle_b32` (`QuadBroadcast`), `v_interp_p2_f32`
  / `v_interp_mov_f32`, and declared `Input::Position` / `Input::FrontFace` /
  opt-in `BaryCoordKHR`. Wave reductions (`v_mbcnt_*`, `s_bcnt1*`, `s_ff1*`,
  `s_flbit*`), `s_not` masks, write-present loads, cross-quad controls
  (`row_xmask >= 4`, non-quad DPP8), unfaithful halves into 32-bit consumers,
  and undeclared input VGPRs are refused as **"dpp helper lane"**.
- **Case 3 is the existence rule and scoped pure `set.inactive` uniform fills (#470).**
  The unlaunched-lane analysis of `spirv/exec.rs` (`exec_may_enable_unlaunched_outside_fills`)
  proves that outside recognized pure `set.inactive` fill blocks, every EXEC
  input, EXEC phi, and EXEC write has its unlaunched bits zero (`s_wqm` over a
  mask whose unlaunched bits are zero keeps them zero). Fragment helper-lane
  analyses (`ExecClass`, `exec_classes`, `HalfFaithful`, `HelperFaithful`,
  `helper_uniform`, `permlane_quad_local`, `ds_swizzle_quad_perm`) live in
  `spirv/helper_lane.rs` (#467, #468). A pure `set.inactive` block is strictly
  scoped:
  - Its entry `EXEC` write is ONLY `s_or_saveexec_b{32,64} s_saved, -1` OR
    `s_not_b{32,64} exec, exec` over a prior `HelperOff` (in Fragment) and
    unlaunched-off `EXEC` (never `s_not` over `WqmWide` or an
    unlaunched-enabling mask);
  - Its body contains **only** wave-uniform `v_mov_b32 v, K` (`K` inline/literal
    constant or dominating wave-uniform SGPR; no branches, no memory/LDS/export
    or cross-lane ops, no non-uniform `v_mov` or ALU arithmetic);
  - It immediately restores `EXEC` via `s_mov_b{32,64}` back to the exact
    saved prior `EXEC` before leaving the block.
  `spirv/exec.rs` (`SetInactiveAnalysis`, `UnlaunchedUniformState`) tracks
  `unlaunched_uniform` across `HelperOff`/unlaunched-off preserves and phis,
  and seeds `helper_uniform` and `HelperFaithful` in `spirv/helper_lane.rs`:
  - For subsequent `fi = 1` `v_permlane[x]16_b32` outside the fill: partial-wave
    CS/VS lowers via `OpSelect(exists, shuffled, K)` when
    `unlaunched_uniform(src0) == Some(K)` (`0` when untouched by any fill);
    Fragment cross-quad lowers via `OpSelect(exists, shuffled, K)` when
    `helper_uniform(src0) == Some(K)` (and matching `unlaunched_uniform` if
    touched).
  - For subsequent `fi = 1` `dpp` outside the fill: when
    `unlaunched_uniform(src0) == Some(K)` (plus matching `helper_uniform(src0)`
    for Fragment cross-quad, dominating the site), `dpp` emits
    `OpSelect(exists, shuffled, K)` with `fetch` kept **independent** of
    `exists` so `bound_ctrl:0` does not spuriously preserve `old_dst` on
    non-existent/helper reads and instead supplies `K` directly into the base
    ALU (e.g., `v_min_f32_dpp ... row_shr:1 bound_ctrl:0 fi:1` with `K = +Inf`),
    while preserving out-of-row/out-of-bank `bound_ctrl` semantics.
  When no fill wrote `src0` and `!exec_may_enable_unlaunched`, non-existent
  lanes remain out of bounds under `bound_ctrl`. Full WWM (`s_or_saveexec -1`
  wrapping arithmetic/cross-lane/branches/mem), non-uniform `v_mov`, `s_not`
  over `WqmWide`, conflicting fill phis, non-uniform WQM overwrites, and
  non-dominating SGPR `K` stay strictly refused as **"dpp unlaunched lane"** /
  **"dpp helper lane"** (or **"permlane unlaunched lane"** / **"permlane
  helper lane"**).
- **A cross-quad `fi = 1` control in the pixel stage** (every control outside
  `is_quad_local_dpp`: row shifts, rotates, mirrors, shares, `row_xmask:4..15`,
  cross-quad DPP8) is refused as **"dpp helper lane"** unless
  `helper_uniform(src0) == Some(K)` and `unlaunched_uniform(src0) == Some(K)`
  prove that both helper and unlaunched lanes hold the identical wave-uniform
  `K`. Otherwise a partial/helper read through a shuffle could differ from
  hardware. (Compute and Vertex cross-quad reads use `unlaunched_uniform` or
  `bound_ctrl` fallback.) Quad-local DPP8, `row_xmask:0..=3`, and quad-mode
  `ds_swizzle_b32` in Fragment lower via `OpGroupNonUniformQuadBroadcast` (#468).
- **Open item: the `v_interp_p2_f32` leaf.** Helper-exactness accepts a
  `v_interp_p2_f32` result (and, beside it, a `v_interp_mov_f32` result: a
  flat attribute is per-primitive and identical for the quad's lanes) on the
  premise that the device computes the interpolated value for a helper
  invocation as for a covered one. Vulkan guarantees helper-invocation
  derivatives, not the input value itself; the evidence for the premise is
  `gfxstage --dpp-pixel` draw 2 on the RX 7900 XT, whose helper lane reads
  its interpolant-derived `val` exactly (and Draw 3 at `(12, 8)`, where only
  helper lane 1 satisfies a branch predicate inside WQM and enters via
  `quad_any` (#466)). If a device computes helper
  interpolants differently, the leaf must be cut and draw 2 restructured.

For Fragment `fi = 0` DPP (#345, #469):
- **Quad-local `fi = 0` DPP** (`quad_perm`, `row_xmask:0..=3`, quad-local DPP8)
  lowers via `OpGroupNonUniformQuadBroadcast` on both `src0` and `exec_lane`
  (requiring `GroupNonUniformQuad` only, with zero Ballot/Shuffle and no
  `required_subgroup_size`). It is accepted when `EXEC` is
  `ExecClass::HelperOff` (any `src0`, since EFEM keeps `exec_lane[helper] ==
  false`) or (`EXEC` is in `helper_faithful_mask` and `src0` is
  `HalfFaithful::FULL`), and refused otherwise as **"dpp helper lane"**.
  `helper_faithful` propagates when `EXEC`, `src0` (or `HelperOff` with
  `uses_exec`), and fallback (`old_dst` when `bound_ctrl = 0`, or `0` when
  `bound_ctrl = 1`) are faithful.
- **Cross-quad `fi = 0` DPP** is accepted only under `ExecClass::HelperOff`
  (sound under EFEM, where `!HelperInvocation` keeps helper bits clear in
  `Ballot(EXEC)`), and refused under non-`HelperOff` (`WqmWide` or `Unsafe`) as
  **"dpp helper lane"** (#345 closure).
- In Compute and Vertex stages, `fi = 0` needs no such refusal: a non-existent
  source lane's ballot bit is 0, so it is out of bounds and the `bound_ctrl`
  rule applies.

### 6.6 An implicit-LOD sample under a narrowed EXEC: a recorded device assumption

An implicit-LOD `image_sample` (the forms without `_l`, `_lz` or `_d`) and
`image_get_lod` compute their LOD from derivatives over the fragment quad.
Under a narrowed, non-exact EXEC — not the entry mask and not an exact
whole-quad WQM mask — some lanes of a quad are EXEC-inactive, and the
question is which lanes' coordinates feed those derivatives.

The RDNA2 ISA does not say. Section 1.1 defines a quad as a 2x2 group of
screen-aligned pixels "relevant for sampling texture maps"; section 8.2.4
(table 44) says only that `_L` uses a LOD "instead of computed LOD", `_B`
adds bias "to the LOD computed" and `_D` sends slopes "to be used in LOD
computation"; section 3.3 says EXEC governs which threads execute a
vector-memory instruction, and that the hardware may skip one whose EXEC is
zero for the whole wave. No section defines the computed LOD, names the
lanes whose coordinates it differentiates, or says whether a quad with no
active lane is sampled. (The DPP `FI` field in section 13.3.9 — "read VGPRs
even for invalid lanes" — is DPP's own rule and is not transferred to MIMG
by any text.)

Gantry therefore records a device assumption, decided by the owner for
issue #380:

- **Inactive lanes in an active quad contribute their current VGPR
  coordinates** to the quad derivatives. The translator already keeps every
  invocation's current value, including the old value of a lane EXEC has
  switched off, so the sample can execute for every invocation of the quad
  with those coordinates and `OpSelect(exec, result, old)` keeps the result
  only where EXEC is set.
- **The result is written only to EXEC-active lanes** (section 3.3).
- **A quad with no active lane is not sampled**: every lane of such a quad
  keeps its old destination value, which the EXEC select gives anyway.

The rationale is the compiler's own behaviour: a console compiler enables
whole-quad mode around an implicit-LOD sample precisely because the texture
unit reads all four lanes' coordinates — widening EXEC makes the helper
lanes *compute* the coordinates the derivatives will be taken over, which
would be pointless if an inactive lane's register were ignored.

Consequences and limits, in the style of section 6.5's open item:

- A device whose texture unit differentiates only over active lanes (or
  substitutes screen-space derivatives) gives a different LOD for a
  partially active quad than this lowering. `gfxstage --masked-sample`
  validates the lowering under the recorded assumption; the assumption
  itself is unverified (it rests on the compiler-WQM rationale). The
  masked lanes in the generated SPIR-V are ordinary active Vulkan
  invocations, the driver derivatives all four lanes, and the draw's
  triangle launches no helper invocations, so the draw cannot be evidence
  about the console's texture unit. (The lowering validation ran on
  device 0, a 7900 XTX.)
- A helper lane's coordinate is the console's only where section 6.5's
  helper-exactness rule proves it (defined under a `WqmWide` EXEC by the
  rule's producers, `v_interp_p2_f32` results included). The lowering
  therefore requires every coordinate value of a masked implicit sample to
  be helper-exact, and refuses other shapes by name: `masked image sample
  helper lane` (coordinate not proved), `masked image sample` (descriptors
  not wave-uniform, as for explicit forms), and the existing `image tfe` /
  `image lwe` for the forms that write a status VGPR. Bias, clamp,
  compare-reference and texel-offset operands are per-lane values used only
  for the lane's own result, so they need no helper proof. This inherits
  section 6.5's open item for the `v_interp_p2_f32` leaf: Vulkan guarantees
  helper-invocation derivatives, not the helper invocation's input value
  itself, so a device that computes helper interpolants differently breaks
  the leaf here too.
- Entry-`EXEC` (`!uses_exec` or `exec == entry_exec`) and exact-WQM
  (`wqm_exact == true`) implicit-LOD samples are intentionally excluded from the
  narrowed/masked check under EFEM (#386 closure, #466, #469): under EFEM
  (`entry_exec = !HelperInvocation`), pre-WQM `v_interp` keeps `OpUndef` on
  helper lanes matching hardware, and straight-line `!uses_exec` `v_interp`
  uses Vulkan's implicit quad derivatives; narrowed/masked implicit-LOD samples
  (`!wqm_exact && uses_exec && memory_guard_needed`) enforce `HalfFaithful`
  coordinates (`masked image sample helper lane`), satisfied globally or on an
  enclosing faithful quad-uniform mask `Q` (`wqm::WqmState::enclosing_quad_uniform`
  and `HelperFaithful::is_faithful_on`, #506) covering `EXEC == Q`
  (`non_exact_wqm`), `EXEC < Q` (`v_cmpx` / `s_and_saveexec`), and bracketed
  `HelperOff` (`s_mov exec, E1` after `Q = s_wqm(E1)`), with `coord_half_need`
  requiring `HalfFaithful::FULL` when `a16` packs `lod`/`clamp` in the `HI`
  half (`2 * i + 1 == mimg_coords`), and `image_sample_b` chaining `bias` on
  `exec_lo` with `Q`-faithful coordinates while keeping unbracketed `HelperOff`
  and aliasing write shaders strictly refused.
- A fully inactive quad is executed by the translation and discarded by the
  EXEC select; that is indistinguishable from not sampling it, because a
  sample has no other effect once `tfe`/`lwe` are refused.

### 6.7 The supported base ops

S7c accepts DPP on the dword base ops the plain emitter already lowers and the
reduction/scan idioms use:

```text
v_mov_b32
v_add_f32, v_sub_f32, v_mul_f32, v_fmac_f32, v_mac_f32
v_add_nc_u32, v_sub_nc_u32
v_and_b32, v_or_b32, v_xor_b32
v_min_f32, v_max_f32, v_min_i32, v_max_i32, v_min_u32, v_max_u32
v_cndmask_b32
```

The list is a table, not a special case per opcode; adding an opcode means
adding it to the table and reusing its plain arm. Any other DPP form (including
64-bit arithmetic, f16-packed forms, `v_fma_mix`, and ops whose plain form is
still refused) is refused by name ("valu dpp"), never approximated.

### 6.8 A worked example

```text
; v_add_f32_dpp v1, v0, v2 row_shr:1 bound_ctrl:1
%lane   = OpLoad %uint %subgroup_lane
%row    = OpBitwiseAnd %uint %lane %uint_0xfffffff0
%inrow  = OpBitwiseAnd %uint %lane %uint_15
%t      = OpISub %uint %inrow %uint_1
%wrap   = OpBitwiseAnd %uint %t %uint_15
%src    = OpBitwiseOr %uint %row %wrap
%ok     = OpUGreaterThanEqual %bool %inrow %uint_1
%mask   = OpGroupNonUniformBallot %uvec4 %subgroup %exec
%active = OpGroupNonUniformBallotBitExtract %bool %subgroup %mask %src
%fetch  = OpLogicalAnd %bool %ok %active
%shuf   = OpGroupNonUniformShuffle %float %subgroup %v0 %src
%src0   = OpSelect %float %fetch %shuf %f32_0
%sum    = OpFAdd %float %src0 %v2
%new    = %sum                       ; bound_ctrl = 1: %take is true
%final  = OpSelect %float %exec %new %old_v1
```

At lane 0, `%ok` is false, `%src0` is 0, and `%sum` is `0 + v2`; at lane 1,
`%src` is lane 0 and the sum uses lane 0's `v0`. At lane 16 the row base is 16
and `%inrow` is 0, so the same row-start rule applies: a flat 64-lane shift
would have read lane 15 and produced a different sum.

## 7. Refusal cases

The refusals are part of the design. Each names the shape in
`ShaderError::Unsupported { what }`; a device-level refusal names the missing
feature in the pipeline error.

### 7.1 Unsupported atomics

Refused by name:

- **Float atomics** (`ds_add_f32`, `ds_min_f32`, `ds_max_f32`,
  `ds_add_rtn_f32`, `ds_min_rtn_f32`, `ds_max_rtn_f32`, `ds_cmpst_f32`): SPIR-V
  has no core float atomic. `OpAtomicFAddEXT` and the min/max extension need
  optional device features (`shaderSharedFloat32Atomics`, and the
  `SPV_EXT_shader_atomic_float_add`/`_min_max` extensions) that the host does
  not query or enable. `ds_cmpst_f32` is not the integer compare-store; the
  supported bit pattern form is `ds_cmpst_b32`.
- **64-bit atomics** (`ds_add_u64`, `ds_sub_u64`, `ds_min_u64`, ...): they need
  `Int64Atomics` and `shaderSharedInt64Atomics`, which are optional and not
  enabled. A 64-bit LDS atomic is also not two 32-bit atomics; approximating it
  would break the atomicity.
- **Reverse subtract (`ds_rsub_u32`, `ds_rsub_rtn_u32` — landed in `#264`):**
  initially deferred in S7b because SPIR-V has `OpAtomicISub` rather than
  reverse-subtract; `#264` lowers them via a bounded Workgroup CAS loop
  computing `src - old`.
- **Increment/decrement** (`ds_inc_u32`, `ds_dec_u32`, `ds_inc_rtn_u32`,
  `ds_dec_rtn_u32`): the DATA operand is a wrap limit, not a step. The ISA
  stores 0 on an increment whose old value is at least DATA, and stores DATA on
  a decrement whose old value is 0 or greater than DATA; `OpAtomicIAdd`/
  `OpAtomicISub` with 1 would store `old + 1`/`old - 1` instead. A
  compare-exchange loop could compute the limit but is not the same lock-free
  instruction; refused rather than miscompiled.
- **Masked OR** (`ds_mskor_b32`, `ds_mskor_rtn_b32`): no core masked-OR
  atomic; a load/OR/store sequence is not atomic.
- **Wavefront exchange (`ds_wrxchg_rtn_b32` — landed in `#264`; `ds_wrxchg2*`
  remains refused):** `#264` lowers `ds_wrxchg_rtn_b32` via `OpAtomicExchange`
  (renamed `ds_wrxchg_rtn_b32` returning the previous dword).
- **Conditional exchange / wrap** (`ds_condxchg32_rtn_b64`,
  `ds_wrap_rtn_b32`): 64-bit and wrap forms with no core op.
- **GDS and the `gds` bit** (`ds_gws_*`, `ds_ordered_count`, `ds_append`,
  `ds_consume`): a different memory space with workgroup-ordering semantics
  that Vulkan's Workgroup storage does not have. The `gds` bit is refused even
  on an otherwise supported opcode.
- **`src2` forms** (`ds_add_src2_u32`, ...): the value is encoded in the
  instruction word, and the current decoder does not expose it as an operand;
  a later slice can decode the immediate.
- **Packed/16-bit atomics** (`ds_pk_add_f16`, `ds_pk_add_bf16`): packed
  half-precision arithmetic with no core atomic.

Refusing rather than guessing is deliberate: a CAS loop is not the same
instruction, float atomics change numeric semantics (NaN, signed zero), and
GDS is a different address space. A caller that needs one of these gets a
named error and can fall back; it never gets a module that quietly behaves
differently.

### 7.2 Dynamic masks and permutations

The DPP16 row/bank masks and the DPP8 selectors are immediate fields in the
instruction; the lowering relies on that. The issue's "dynamic bank masks" are
the family's runtime per-lane permutations, not a DPP field: the ISA has no
runtime row/bank mask for DPP. The runtime forms are `ds_permute_b32` /
`ds_bpermute_b32` and `ds_swizzle_b32` (initially refused in S7 as `"ds permute"`
/ `"ds swizzle"`). `#264` subsequently lowered `ds_swizzle_b32` (quad permute
`bit 15 == 1` and AND/OR/XOR bit-mode `bit 15 == 0`) and `ds_bpermute_b32`
(both in Compute and Vertex/Fragment stages with zero LDS bytes) via
`OpGroupNonUniformShuffle`; `ds_permute_b32` remains refused. A DPP instruction
always has a static control word, so it never reaches this refusal.

### 7.3 LDS size

Refused:

- a `ds_*` with no LDS allocation, or `lds_bytes == 0`;
- an allocation above the console's 64 KiB workgroup cap;
- an allocation above the device's `maxComputeSharedMemorySize` (host refusal
  at pipeline creation);
- a fully static access whose immediate range is outside the allocation
  ("lds offset").

Why: the Workgroup array is statically sized. Guessing a size either
under-allocates (an in-range console address becomes an out-of-bounds Vulkan
access) or over-allocates (the pipeline fails or occupancy collapses). The
console's allocation is the only correct size. A dynamic address is guarded at
run time, so it cannot alias another workgroup's storage; a static address
that is already invalid is a program bug and is refused instead of being
compiled to a guard that always fails.

### 7.4 Missing subgroup support

The host refuses a DPP (or other wave-state) pipeline when:

- `subgroupSizeControl` is absent, or the device cannot provide the exact
  32/64 width for the compute stage;
- `supportedOperations` lacks `BASIC` or `SHUFFLE`, or lacks `BALLOT` when the
  module emits a ballot (any `fi = 0` DPP, or an S6a/S6b wave operation);
- `supportedStages` lacks compute.

The same width check applies to an add-tid LDS module even when it emits no
group operation: its address uses `SubgroupLocalInvocationId`, so a wave32
restart would alias lanes 32-63 onto the first half's slots. An add-tid-only
module needs the width but no subgroup operation. A DPP-only module does not
need `subgroupBroadcastDynamicId`; the host checks the operations the module
actually emits, not a superset. The error names the missing feature. Why: the
row mapping and the `fi` mask are defined on the full wave; a two-wave32 split
moves lanes 32-63 into row 0 of a second wave and changes the result, and
emulating the shuffle with memory would be a different program. There is no
fallback that is silently correct, so the pipeline is refused.

### 7.5 The remaining shapes

- **An implicit-LOD sample under a narrowed, non-exact EXEC** (§6.6, issue
  #380, #386, #468, #469, #506): translated under the recorded device assumption
  when the descriptors are wave-uniform and every coordinate register satisfies
  its required `HalfFaithful` bits (`coord_half_need`: `LO` for `a16` 1D / odd
  last dword without `lod`/`clamp`, `FULL` when `lod`/`clamp` shares `HI` or
  for full 32-bit / packed pairs) globally or on an enclosing faithful
  quad-uniform mask `Q` (`EXEC == Q`, `EXEC < Q`, or bracketed `HelperOff`);
  otherwise refused as `masked image sample helper lane` (coordinate not proved)
  or `masked image sample` (descriptor not wave-uniform). Entry-`EXEC` and
  `wqm_exact` samples match hardware under EFEM (#386 closure).
- **A partial wave with `fi = 1`, Fragment `fi = 0` DPP, and scoped `set.inactive`
  uniform fills** (§6.5, issue #338, #345, #468, #469, #470): translated. For
  `fi = 1` outside scoped pure `set.inactive` fills (`unlaunched_uniform == Some(K)`
  lowering via `OpSelect(exists, shuffled, K)` with `dpp` `fetch` independent of
  `exists` so `K` like `+Inf` reaches `v_min_f32` directly), a source lane the
  subgroup does not hold is out of bounds; the shapes that stay refused are
  full WWM / non-uniform / branch / mem fills, `s_not` over `WqmWide`,
  conflicting fill phis, or arbitrary EXEC enabling an unlaunched lane ("dpp
  unlaunched lane"; Fragment quad-local reads excepted, a launched fragment
  quad being whole) and a pixel `fi = 1` read that neither `helper_faithful_mask`
  + `HalfFaithful` nor matching `helper_uniform` + `unlaunched_uniform` accepts
  ("dpp helper lane"). For Fragment `fi = 0`, quad-local DPP lowers via
  `OpGroupNonUniformQuadBroadcast` on `src0` + `exec_lane` (valid inside WQM,
  requiring `GroupNonUniformQuad` only) and cross-quad `fi = 0` refuses under
  non-`HelperOff` (`WqmWide` / `Unsafe`) as `"dpp helper lane"`. The old name
  "dpp inactive lane" is retired.
- **Partial-wave, quad-local, and `set.inactive` `v_permlane16_b32` /
  `v_permlanex16_b32` (#467, #468, #470):**
  (P1) partial-wave Compute/Vertex `fi = 1` lowers via `OpSelect(exists,
  shuffled, K)` when `unlaunched_uniform(src0) == Some(K)` (or `0` when
  untouched by any fill and `!exec_may_enable_unlaunched_outside_fills`); (P2)
  Fragment quad-local `v_permlane16_b32` (`fi = 0` under `HelperOff` or faithful
  `EXEC` with `HalfFaithful::FULL(src0)`, and `fi = 1` with
  `HalfFaithful::FULL(src0)` including `set.inactive` fills) lowers via
  `OpGroupNonUniformQuadBroadcast` (requiring `GroupNonUniformQuad` only, and no
  ballot/shuffle or subgroup size when quad-uniform); (P3) Fragment cross-quad
  `fi = 1` with `!exec_may_enable_unlaunched_outside_fills`,
  `helper_uniform(src0) == Some(K)` (from WQM uniform fill or pure
  `set.inactive` fill), and matching `unlaunched_uniform` when touched lowers
  via `OpSelect(exists, shuffled, K)`. Remaining partial/helper shapes (full
  WWM, non-uniform fill, conflicting phis, non-uniform WQM overwrite) refuse as
  **"permlane unlaunched lane"** or **"permlane helper lane"**
  (`gfxstage --permlane`).
- **A DPP control outside §6.2** ("dpp control"), a DPP on a 64-bit/f16/mix
  base op or a base op not in §6.7 ("valu dpp"), and unsupported DPP modifier
  combinations (`opsel`, SDWA) ("valu modifier"; `#258` added DPP float
  `abs`/`neg`/`omod`/`clamp` modifiers).
- **LDS forms outside S7a/S7b (`#264` closed wide/pair/subword LDS):**
  `#264` landed `ds_read/write_{b64,b96,b128}`, `ds_{read2,write2}[st64]_b64`,
  sub-dword `ds_read_{u8,i8,u16,i16}`, and Workgroup CAS `ds_write_{b8,b16}`
  (including cross-dword `b16`). `ds_nop` is ignored as a no-op; `_d16` and
  `ds_read2_{b32,b64}`/`ds_write2` outside the landed forms remain refused.
- **A `buffer_*` with the `lds` bit** ("buffer lds"): the MUBUF descriptor
  path plus an LDS write, with `M0` as a size clamp. It is a different
  instruction family and stays refused.
- **`s_barrier` outside `emit_compute`**: Workgroup storage is a compute
  concept; the vertex/fragment emitters do not lower it.
- **A barrier reached by only some waves**: not a translation-time check (the
  emitter cannot prove workgroup uniformity), but a shader that does it is
  invalid on the console too. The RFC records the contract rather than
  inventing a second barrier.

## 8. Slice plan

The four slices are implementation slices; this RFC is their design. Each
slice lands with unit tests, a `spirv-val` dump and a device readback, never a
"probably right" module.

### 8.1 S7a — LDS load/store (landed)

- Add the Workgroup array/type/pointer/variable, the `lds_array_bytes`
  reflection and `emit_compute_with_lds`; keep the four-argument `emit_compute`
  delegating with 0.
- Lower `ds_read_b32`, `ds_write_b32`, `ds_read2_b32`, `ds_write2_b32`,
  `ds_read2st64_b32`, `ds_write2st64_b32` with the §5.3 index arithmetic and
  the bounded guarded load/store helpers.
- Tests: each form's index (a unit test asserts pair offsets are not
  multiplied by 4, `st64` by 64, and the single-address immediate is added
  before the shift); a masked-off lane performs no access; a static
  out-of-range immediate is refused; the b64/byte/half forms and "no LDS size"
  are refused. `spirv-val` on every dump.
- Demo: a new `lds` binary with case A1, a per-lane write/readback at
  `tid*16` (no barrier; each lane reads its own value). This proves the
  storage, the dynamic index and the EXEC guard without needing S7d. The
  landed demo runs 64 lanes: `ds_write_b32` and `ds_read_b32` at `tid*16`, a
  `ds_write2_b32`/`ds_read2_b32` pair at offsets 0/1 of the same region, and
  three global stores, so the readback is `[tid, tid, tid + 64]` per lane.
  (The S7b `ldsatomics` demo uses its own slots; the pair distinguishes the
  two offset fields at run time.)
- Host: `Features::max_compute_shared_memory_size` and
  `Context::require_compute_shared_memory`, called by `ComputePipeline::new`
  with the module's `lds_array_bytes` (§5.7), so an oversized pipeline is a
  named error before any Vulkan object exists.

### 8.2 S7b — LDS atomics and `m0` (landed)

- Lower the §5.5 integer atomics with relaxed semantics, the
  return/no-return split and the guarded helper; add `ds_read_addtid_b32` /
  `ds_write_addtid_b32` with `M0 + 4*lane + imm`, and set the module's
  `required_subgroup_size` to the exact width (no group operation is emitted).
  `ds_inc_*`/`ds_dec_*` stay refused by name with the §3.1/§7.1 reason in the
  code: DATA is a wrap limit, not a step.
- Tests: every atomic mapping (including SMin vs UMin and the GFX10
  `ds_cmpst` comparator/value order); the no-return forms write no
  destination; a masked-off lane keeps its old destination and performs no
  atomic; `M0` must be defined; the add-tid index is `(M0 + 4*lane + imm) >> 2`
  with `M0` one scalar value; the float, 64-bit, `inc`/`dec`, `rsub`, `mskor`,
  `wrxchg`, GDS, ordered, `src2` and packed forms are refused by name.
  `spirv-val` on every dump.
- Demo: the `ldsatomics` binary, not `lds` case B1/B2. Sixty-four lanes
  contend on one LDS cell with `ds_add_rtn_u32`; LDS is undefined at dispatch
  start (§5.1) and S7b has no barrier, so the exact proof is the returned-value
  set: the 64 returned old values are 64 consecutive integers in some order
  (the range may wrap through zero, because the initial cell is any `u32`;
  the host normalises with wrapping subtraction from the range's base), their
  successors are the same range plus one, and the cell's value relative to the
  base is 64. The same dispatch then proves M0 in both
  directions: `ds_write_addtid_b32` at `M0 + 4*lane` (M0 is the wave's base
  byte from `v_readfirstlane`, plus a constant base) read back by a plain
  `ds_read_b32`, and a plain `ds_write_b32` at a constant base read back by
  `ds_read_addtid_b32`. A lowering that ignored M0 would put the write in
  `4*lane` (0 in every wave after the first) or read the wrong wave's slots.
  The readback is `[returned old, old + 1, plain read, add-tid read]` per lane;
  the last two columns are `0..=63` and the returned set normalises to
  `0..=63` with relative cell 64. The demo requests the exact 32-lane width
  (its add-tid address uses `SubgroupLocalInvocationId`) and is gated behind
  the script's wave-state guard because `v_readfirstlane` is an S6b wave op.

### 8.3 S7c - DPP moves and masks (landed)

- Add the `GroupNonUniformShuffle` capability, the `uvec4`/subgroup constants,
  the `SubgroupLocalInvocationId` input and the exact-width request; add
  `uses_subgroup_shuffle` to the module reflection.
- Add the `Dpp` wrapper in `body`: the §6.2 source formula, §6.3 masks and
  ballot, §6.4 the bound/`fi`/old-destination selects, and the §6.7 base-op
  table; stop refusing `dpp` for those base ops only.
- Tests: the ctrl table (each form's source lane for every lane 0-63); the
  wave64 row edges (lanes 0/15/16/31/32/47/48/63) and the wave32 row edges;
  `row_mask`/`bank_mask` disable the right lanes and keep the old value;
  `bound_ctrl = 0` keeps the old destination while `bound_ctrl = 1` executes
  with a 0 source (an add test, not a move); `fi = 0` treats an inactive
  source as out of bounds and `fi = 1` reads it, and in a partial wave a lane
  the subgroup does not hold is out of bounds (§6.5); unknown ctrl, non-whitelisted base ops and other modifiers are
  refused. `spirv-val`.
- Demo: a new `dpp` binary, 32 threads in wave32 and 64 in wave64, one dispatch
  per case, with the row-edge, mask, `bound_ctrl` and `fi` readbacks in §9.2.
  The host checks the SHUFFLE subgroup operation; the demo is added to
  `scripts/linux-validation.sh` behind the wave-state guard extended with
  SHUFFLE.

### 8.4 S7d — barriers and the workgroup demo (landed)

- Lower `s_barrier` to `OpControlBarrier` with the §5.6 scopes and semantics;
  place it in the IR block, in order, with no structural change.
- The host's `maxComputeSharedMemorySize` field, `require_compute_shared_memory`
  and the `lds_array_bytes` argument to `ComputePipeline::new` landed with S7a
  (see §5.7); S7d only extends the `lds` demo.
- Extend `lds` with the workgroup cases: the 4×4 transpose and the 16-lane
  reduction in §9.2; add `lds` to `scripts/linux-validation.sh` behind the
  wave-state guard (B2's `v_readfirstlane` is an S6b wave op; the A1/B1/D1/D2
  cases are lane-local, but the binary's B2 case is not).
- Update `CONTRIBUTING.md`, `README.md`, RFC 0003's slice list and this RFC's status
  when the slices land.

### 8.5 Files

The decoder needs no change: `gfx10/fields.rs` already decodes `Fields::Ds`
(`offset0`, `offset1`, `gds`) and `Dpp` (`Row` and `Lanes`), and `ir.rs`
already reads `M0` for `addtid` and EXEC for every vector instruction. The
work is:

The stage refactor (`#246`) subsequently moved `spirv/emit_compute/{mod,lds,wave}.rs`
to `spirv/emit_stage/{mod,lds,wave}.rs` and `spirv/tests.rs` to `spirv/tests/`.

- `crates/gfx10-spv/src/spirv/emit_compute/mod.rs`: the capability/type/constant
  prelude, the compute state, both entry points, the literal pre-pass and the
  per-family `body` dispatch;
- `crates/gfx10-spv/src/spirv/emit_compute/lds.rs`: the LDS/barrier arms and
  the guarded LDS access;
- `crates/gfx10-spv/src/spirv/emit_compute/wave.rs`: the `Dpp` wrapper and the
  base-op table;
- `crates/gfx10-spv/src/spirv/memory_helpers.rs`: the LDS guarded load/store/atomic
  helpers and the index/bound helpers;
- `crates/gfx10-spv/src/spirv/exec.rs`: `program_uses_lds`,
  `program_uses_dpp`, and the wave-decision/requirement predicates;
- `crates/gfx10-spv/src/spirv/mod.rs`: the `SpirvModule` reflection fields
  and the `emit_compute_with_lds` re-export;
- `crates/gfx10-spv/src/spirv/tests.rs`: the accepted and refused shapes;
- `crates/gantry-host/src/context.rs` and `pipeline.rs`: the LDS limit and
  the subgroup SHUFFLE requirement;
- `crates/gantry-host/src/bin/lds.rs`, `ldsatomics.rs` and `dpp.rs`
  (new), `scripts/linux-validation.sh`;
- `docs/rfc/0003-spirv-backend.md`, `CONTRIBUTING.md`, `README.md` when the slices
  land.

## 9. Oracle

### 9.1 Unit tests

Every accepted module is dumped under `GANTRY_SPV_DIR` and passes
`spirv-val --target-env vulkan1.3`; every refused shape asserts its
`Unsupported { what }` string.

- LDS: the six load/store forms, the bound guard (`index < N`, the 0/safe
  index select), the EXEC guard, the range refusal, and the `s_barrier`
  opcode/scopes/semantics.
- Atomics: the mapping table, the return/no-return split, the compare-exchange
  operand order, the relaxed semantics, and the refused families (including
  the DATA-dependent inc/dec).
- Add-tid: `ds_read_addtid_b32`/`ds_write_addtid_b32` use `M0 + 4*lane + imm`
  and make the module report the exact width even with no group operation; a
  wave64 module on a 32-only device is refused by the host.
- DPP: the ctrl table, the wave64/wave32 row edges, the masks, `bound_ctrl`
  (old destination vs 0 source), `fi` (inactive source), and the refused
  shapes.
- Host: `require_compute_shared_memory` and the SHUFFLE check each produce a
  named error.

### 9.2 Demos and device readbacks

`lds` and `ldsatomics` run on AMD RX 7900 XT/XTX (RDNA3) with `--validation`; `dpp` runs on
AMD RX 7900 XT/XTX (RDNA3) with `--validation`, and `dpp --wave64` for the 64-lane cases. All are
headless and are added to `scripts/linux-validation.sh`: `dpp` behind a SHUFFLE
guard, `ldsatomics` and `lds` behind the wave-state guard because their
`v_readfirstlane` is an S6b wave op (and the add-tid form requests the exact
width). Lavapipe may not offer either; the device-2 readback is the proof.

`lds` cases:

| Case | Shape | Readback |
|---|---|---|
| A1 write/readback | 64 lanes write `tid*16`, read it back and read a pair at offsets 0/1 | `[tid, tid, tid + 64]` per lane (landed, `lds`) |
| D1 transpose | four lanes write their row, `s_barrier`, read their column and sum | `[60, 64, 68, 72]` (landed, `lds`) |
| D2 reduction | lane 0 writes 0 to LDS[0], `s_barrier`, sixteen lanes `ds_add_u32` their lane id, `s_barrier`, lane 0 reads and stores | `120` at lane 0 (landed, `lds`) |

`ldsatomics` (S7b, landed): 64 lanes on one cell, an add-tid write read back by
a plain read, and a plain write read back by an add-tid read. Readback per lane
is `[old, old + 1, plain, addtid]`; the returned old values are 64 consecutive
integers (normalised `0..=63`, relative cell 64), and both M0 columns are
`0..=63`.

`dpp` cases (64 threads unless noted):

| Case | Shape | Readback |
|---|---|---|
| P1 row shift | `v_mov_b32_dpp v1, v0 row_shr:1 bound_ctrl:1`, `v0 = lane` | lane 0/16/32/48 = 0; 15 = 14; 31 = 30; 47 = 46; 63 = 62 |
| P2 row rotate | `row_ror:1` | lane 0 = 15, 16 = 31, 32 = 47, 48 = 63 |
| P3 row share | `row_share:3` | lanes 0-15 = 3, 16-31 = 19, 32-47 = 35, 48-63 = 51 |
| P4 row mask | `row_mask:0xD`, `row_shr:1` | row 1 keeps the fill; rows 0/2/3 shift |
| P5 bank mask | `bank_mask:0xD`, `row_shr:1` | lanes 4-7, 20-23, 36-39, 52-55 keep the fill |
| P6 bound_ctrl | `row_shr:1 bound_ctrl:0` and `:1`, lane 0 | old value vs 0 |
| P7 fi | EXEC = lanes 0,2; `quad_perm:[1,1,1,1]`, `fi:0` and `fi:1` | lane 0 keeps old/0 vs lane 1's `v0` |
| P8 wave32 | 32 threads, P1/P2 | the same edges for lanes 0, 15, 16, 31 |

P1/P2/P3 are the wave64-half proof: a flat 64-lane shift/rotate/share reads
the wrong lane at 16, 32 or 48, and the readback names it. P7 proves `fi`;
P4/P5 prove the row/bank masks; P6 proves `bound_ctrl`.

### 9.3 Commands

```text
cargo test --workspace
cargo run --release --bin lds -- --device <N> --validation
cargo run --release --bin ldsatomics -- --device <N> --validation
cargo run --release --bin dpp -- --device <N> --validation
cargo run --release --bin dpp -- --device <N> --validation --wave64
cargo fmt -p gantry-host -- --check
cargo check --workspace --all-targets --target x86_64-unknown-linux-gnu
spirv-val --target-env vulkan1.3 <each module dumped by GANTRY_SPV_DIR>
```

The S7a-S7d PRs run the five checks (`linux-lavapipe`, `linux-check`,
`windows-check`, `privacy`, `pr-metadata`), the device-2 readbacks and the
Codex review. This design PR runs only the metadata and privacy checks; it has
no code, no demo and no `Demo:` line.

## 10. Risks

- **The LDS allocation can be missing or stale.** The container supplies
  `lds_bytes`; a container that does not is refused rather than guessed. A
  size that is too small is a program bug, and the runtime guard makes it
  deterministic (0/no write) instead of aliasing another workgroup.
- **An add-tid module needs the exact width.** Its address is
  `M0 + 4*SubgroupLocalInvocationId`; a wave64 program run as two wave32
  subgroups would restart the lane index at 32 and alias lanes 32-63 onto the
  first half's slots. The width request is not optional for add-tid, even
  though no group instruction is emitted.
- **`fi = 1` is the least-tested DPP mode.** A partial wave is translated by
  §6.5's rule. What it does not model: a program that enables an unlaunched lane
  in EXEC (refused), and the helper lanes of a pixel quad through a cross-quad
  control (refused when the program uses `s_wqm`) or through a `quad_perm` of a
  register written both under and outside a widened EXEC (refused). Non-`HelperOff`/non-`WqmWide`
  Fragment branch zero-tests OR quad predicates via `quad_any` (#466) so a predicate
  true only on a helper lane still enters the branch. Fragment `fi = 0`
  quad-local DPP uses `OpGroupNonUniformQuadBroadcast` on `src0` + `exec_lane`
  inside WQM, and cross-quad `fi = 0` under non-`HelperOff` EXEC is refused as
  `"dpp helper lane"` (#345, #469). The device proof is `gfxstage --dpp-pixel`
  (Draws 1–6).
- **The DPP control set is the GFX10 set.** `row_share`/`row_xmask` are
  GFX10 additions; a control the decoder/printer does not recognise is
  refused. An unknown control must never fall through to a default permutation.
- **The shuffle is one instruction plus several integer ops.** DPP-heavy
  shaders may be slower than the console. Correctness first; bank conflicts and
  shuffle scheduling are performance work, not this RFC.
- **LDS atomics are relaxed.** A program that expects sequential consistency
  between an atomic and an ordinary access without an `s_barrier` is racy on
  the console too; the barrier is the ordering point.
- **`s_barrier` does not order global memory.** The ISA's barrier is an LDS
  barrier; a shader that needs cross-invocation global visibility uses
  `s_waitcnt`/cache operations, which this backend does not model. That use is
  out of scope and is not silently strengthened.
- **The Workgroup array's length is per program.** This is a resource size,
  not a layout: the ABI (one flat u32 array, Workgroup storage, no binding) is
  fixed. A future slice must not turn it into a per-shader descriptor layout.

## 11. Non-goals

- No implementation in this slice; S7a-S7d are separate issues.
- No bank-conflict tuning, no LDS occupancy model, no shuffle performance
  model.
- No `ds_bpermute`/`ds_permute`/`ds_swizzle`, GDS, ordered counters,
  append/consume, BVH or wavefront-exchange.
- No byte/half/b64/b96/b128 LDS, no `_src2`, no MUBUF-to-LDS.
- No float or 64-bit atomics.
- No host runtime work beyond the LDS limit and the subgroup SHUFFLE check.
- No change to RFC 0006's wave model, and no second way to request a wave
  width.
