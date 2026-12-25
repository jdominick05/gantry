# RFC 0004 — Shader memory addressing

Status: implemented (S3b–S3d, S5a–S5c, structured buffers #240, sub-dword
buffer/global loads & stores and 32-bit integer atomics #264, and RFC 0008
root signatures/heaps).

## 1. The console model

A console shader never receives a bound resource. It receives addresses:

- user-data SGPRs point at descriptor tables in title memory,
- each table entry is a T# (image) or V# (buffer): 32 bytes, 16 for samplers,
- a load/store takes a 32-bit element address in a VGPR and a descriptor
  pair (base, limit, stride, format) in SGPRs,
- the descriptor itself was written by the title, possibly copied between
  heaps as raw bytes.

The archive survey confirms every sampled compute shader is bindless: no
root CBVs/SRVs/UAVs, no indexed views, eight user-data dwords. The title's
resources reach the shader through memory, not through a root signature.

## 2. Two host models

**A. Mirror the console model (descriptor buffers + BDA).** The host copies
the title's descriptor tables into a GPU-visible buffer at the same layout,
and the translated shader:

1. reads the descriptor pointer from user data (already a value),
2. loads the 32 descriptor bytes,
3. extracts base/stride/count,
4. converts the 64-bit base into a `PhysicalStorageBuffer` pointer and
   performs the load/store.

This preserves the console ABI exactly: descriptor bytes mean the same
thing, copies still work, and no shader needs reflection. It needs
`bufferDeviceAddress` (core 1.2, enabled) and the SPIR-V
`PhysicalStorageBuffer64` addressing model plus
`OpConvertUToPtr`/`OpPtrToU`.

**B. Bind resources as descriptor sets.** The host introspects each shader
and binds what it uses. Simple per shader, but it requires reflection,
breaks byte-copied descriptors, and reintroduces the shader-ABI rewrite the
descriptor-buffer work (V3a) exists to avoid.

## 3. Decision

Use **A** for compute and for anything bindless. Model B is allowed only for
a future non-bindless root constant block, where a push constant or a
uniform buffer is strictly simpler.

Consequences:

- `DescriptorBuffer`/`Heap` (V3a) become the host side of the console
  descriptor model: tables are written verbatim, and the shader-side address
  arithmetic is what changes. (Superseded for `HostGpu` heaps by
  [RFC 0008](0008-root-signature-addressing.md) section 4: tables are still
  written verbatim, but into plain device-addressable memory; V3a's
  descriptor buffers hold only RFC 0005's image and sampler arrays.)
- Constant buffers are just buffers with a V# base; no separate path.
- Null descriptors are handled by the shader's own bounds check, as on the
  console, not by a host binding.

## 4. SPIR-V shape

- `OpCapability PhysicalStorageBufferAddresses`,
  `OpMemoryModel PhysicalStorageBuffer64 GLSL450`,
  `OpExtension "SPV_KHR_physical_storage_buffer"`.
- Addresses arrive as `u64` values (two SGPRs); `OpConvertUToPtr` turns one
  into a pointer to the loaded type.
- Loads/stores carry `Aligned` (or `Aligned, 4`) as the ISA guarantees.
- Descriptor bytes are loaded as `u32`/`u64` from a plain pointer, so the
  same path serves user data, tables and title memory.

This means the emitter's address space is not `StorageBuffer` with a binding
but raw physical addresses; the host validates with
`VK_EXT_robustness2`'s `robustBufferAccess` so a bad address faults instead
of corrupting the process.

## 5. Slices

- **S3b1 (landed):** a compute shader that receives a buffer address in a
  64-bit push constant, does `OpConvertUToPtr`, loads a `u32`, adds one and
  stores it back. Verified by dispatch + readback on the OCuLink XT
  (`address`: 41 -> 42). The module also fixed the Vulkan rules that make
  physical addressing legal: `Int64` and `PhysicalStorageBufferAddresses`
  capabilities, the `SPV_KHR_physical_storage_buffer` extension,
  `Aligned` on every physical load/store, and the push-constant variable in
  the entry point interface (SPIR-V 1.4+).
- **S3b2a (landed):** `global_load_dword` / `global_store_dword` lower from
  the IR: the 64-bit address is built from the SGPR pair plus the per-lane
  VGPR and the instruction offset, converted with `OpConvertUToPtr`, and the
  load or store carries `Aligned 4`. Initial SGPRs are a push-constant block
  (16 bytes = s0..s3 in `global`). `global` copies `0xDEADBEEF` from one
  buffer to another through the emitted module, validation-clean.
  Limitations until S3b2b: offsets other than zero need a global u64
  constant table, VGPR inputs (thread ids) have no convention yet, and the
  base still comes from the host, not from a decoded T#/V#.
- **S3c (thread ids, landed):** `Input::ThreadIdInGroup(n)` maps a VGPR to
  `gl_LocalInvocationID` component n, `LocalSize` comes from the caller, and
  `v_lshlrev_b32` lowers to `OpShiftLeftLogical`. `threads` dispatches four
  invocations of `v_lshlrev_b32 v1, 2, v0 ; global_store_dword v1, v0, s[0:1]`
  and reads back `[0, 1, 2, 3]`, validation-clean — per-lane addressing over
  a computed offset.
- **S3b2b (descriptor from memory, landed):** `s_load_dwordx2` lowers to two
  `u32` loads from the base SGPR pair, and the loaded words feed a `global`
  access as its saddr. `descriptor` writes a 32-byte V# (base low, base high,
  size, format) into memory, points `s[0:1]` at it, and four threads read
  `[10, 20, 30, 40]` through the descriptor's base — validation-clean. Stride,
  format and bounds decoding are still to come; the base halves are enough to
  prove the bindless shape.
- **S3d (typed ALU, landed):** `emit_compute` gained a typed lowering table
  (`alu_spec`): float arithmetic (`v_fmac/fma`, min/max, rcp/rsqrt/sqrt,
  exp/log/sin/cos, converts), integer VALU and scalar `s_*` ALU. Types follow
  the opcode; literals become `f32`/`u32` constants and mismatches are
  `OpBitcast`. Against the title histogram this takes instruction coverage
  from 17.3% to 63.4% (48 of 386 names). `alu` proves `v_fmac_f32` end to end
  (2*4+2 = 10, readback).
  Known gap at S3d (closed by the Fidelity slice): `v_mul_legacy_f32`/`v_mac_f32`
  lowered to plain multiply/FMA before legacy denormal flushing landed.
  (2*4+2 = 10, readback).
  Known gap: _mul_legacy_f32/_mac_f32 lower to plain multiply/FMA and do
  not flush denormals yet.
- **S5a (landed):** scalar-memory reads. `s_load_dwordx2/x4/x8` load two,
  four or eight consecutive dwords from the 64-bit SGPR address pair, the
  `soffset` register and a signed immediate byte offset that is
  sign-extended to a 64-bit addend with its low two bits cleared (the ISA
  ignores them). Every address component's low two bits are ignored, so an
  unaligned base pair or `soffset` reads the same dword as the hardware.
  Each destination dword is its own SSA
  value, so a later store reads the dword it names. `smem` fills a
  sixteen-dword table with 100..115, loads dwords 2-5 with
  `s_load_dwordx4` at offset 8 and dwords 8-15 with `s_load_dwordx8` at
  offset 32, and reads back
  `[102, 103, 104, 105, 108, 109, 110, 111, 112, 113, 114, 115]`,
  validation-clean. The adversarial suite extends the demo to a 24-dword
  table with offset 0, the last x4/x8, one past each range, a negative
  immediate, an unaligned base and a real `soffset`. `s_buffer_load_dword*`
  with a V# resource follows in S5b; MUBUF and LDS stay S5c.
- **S5b (landed):** constant-buffer reads through a V# in four SGPRs. Word 0
  is the base low; word 1 packs the base high in bits 15:0 and the stride in
  bits 29:16; word 2 is the size (NUM_RECORDS) and word 3 carries the
  format/OOB fields this slice does not decode. For a constant buffer the
  stride is zero and the size is the byte bound. The address is the base —
  only word 1's low 16 bits, so the stride and the upper fields never enter
  the pointer — plus the sign-extended 21-bit immediate with its low two bits
  cleared, plus four per destination dword. The V# base's low two bits are
  cleared too, and the bound check uses each dword's raw byte offset even
  though the address is aligned, so a size that is not a multiple of 4 can
  make an unaligned offset out of bounds. The ISA checks each dword's own
  start against the size, so a dword at or past the size is not read and
  returns 0; a negative offset sign-extends to a huge unsigned offset and is
  out of bounds, and a `base + offset` wrap or a carry out of the V#'s 48
  address bits returns 0 rather than dereferencing an unrelated address. The
  check is at run time, not at translation time, and the
  load is guarded rather than selected after an unconditional access, so a
  null descriptor's base is never dereferenced. A nonzero stride is a
  structured buffer, which a later slice decodes; this slice gives it a
  limit of 0, so its loads return 0 rather than treating the record count as
  a byte count. A real `soffset` (#359) enters the per-dword check:
  section 7.2.1 defines "offset = OFFSET + SOFFSET", so dword `i` is
  checked at raw imm + (soffset & !3) + 4i (a negative immediate stays
  out of bounds), and so is a destination not aligned to the access width. `cbuffer` writes
  100..115, loads a 16-byte V# (base, zero stride, 64-byte size) with
  `s_load_dwordx4`, reads 100..106 with `s_buffer_load_dword`, `x2` and
  `x4`, reads the dword at the 64-byte boundary as 0, and loads through a
  second descriptor whose stride is 1, which reads 0 because S5b does not
  decode that form; the readback is
  `[100, 101, 102, 103, 104, 105, 106, 0, 0]`, validation-clean. The
  adversarial suite extends the demo with a size-0 descriptor, a size-3
  descriptor whose raw offset 3 is out of bounds and an unaligned base; its
  readback is `[100, 101, 102, 103, 104, 105, 106, 0, 0, 0, 0, 100]`. The
  descriptor whose +8 carries out of the V#'s 48 bits is unit-tested only:
  lavapipe 25.2.8 dereferences the non-canonical address behind the guarded
  load on its SSE2/AVX codegen, so the GPU demo keeps out-of-space addresses
  out of the module (see the `mubuf` note below).
- **S5c (landed):** raw MUBUF through the same V#. `buffer_load_dword/x2/x4`
  and `buffer_store_dword/x2/x4` are untyped dword accesses, so the stride is
  zero and word 2 is a byte size. The address is the base (word 1's low 16
  bits, with the base's and the final address's low two bits cleared) plus the
  zero-extended 32-bit `vaddr + immediate`, where the 12-bit
  immediate is a byte offset whose low two bits the ISA ignores for a dword
  access. The check is once per instruction, as the hardware treats the
  access as a unit: the raw `u64(vaddr + immediate) + access_width <=
  u64(size)` (the raw vaddr takes part even when the address is aligned), the
  runtime stride must be zero, and the address must not wrap past the base or
  leave the V#'s 48 address bits. Word 3's format and
  OOB_SELECT fields are not decoded; the check is the default OOB_SELECT
  form. A failed check returns 0 for every dword of a load and drops every
  store, so a null descriptor is never dereferenced. The structured form is not decoded: `idxen` is refused
  at translation time ("buffer idxen") and a nonzero descriptor stride fails
  the same runtime check, so it neither reads nor writes. A real `soffset`
  (#359) follows Table 35 (section 8.1.5): raw modes 0/1/3 compare
  `byte_off + soffset + access <= num_records` with the full sgpr_offset
  (mode 3's note: "Raw: In this mode, num_records is reduced by
  sgpr_offset"), raw mode 2 keeps `num_records != 0` (row 2 is
  `(NumRecords == 0)`, "do not check bounds" — no offset term), and every
  structured mode keeps the soffset outside the check (mode 0: "(index >=
  NumRecords) | (offset >= stride)"; the mode-3 note is raw-scoped); the
  LDS and `tfe` forms stay refused. `mubuf` loads single, pair and quad
  dwords from a 16-dword buffer, reads the last dword at 60 as 15 and the
  access at 64, a negative vaddr and a pair at 60 as 0, overwrites dwords
  0..5 with 200..206 and drops a pair at 60; the readback is
  `[0, 1, 2, 3, 5, 6, 7, 8, 15, 0, 0, 0, 0]` and
  `[200, 201, 203, 204, 205, 206, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]`,
  validation-clean. The adversarial suite extends the demo with a junk
  vaddr, the last full and straddling quads, the structured, size-0 and
  unaligned-base descriptors and a page-edge pair; its readback adds `0`,
  `12..15`, four zeros, two zeros, `1023, 1024` and `0`. Hardware runs the
  48-bit carry descriptor (`base = 0x0000_FFFF_FFFF_FFFC`, `vaddr = 8`) and
  proves the guarded load returns 0. lavapipe 25.2.8 (LLVM 20.1.2) faults on
  the non-canonical address behind that load on its SSE2/AVX codegen
  (`GALLIUM_OVERRIDE_CPU_CAPS` `avx`/`sse2`, as mesa/mesa#16515 reports for
  the same class of masked llvmpipe load), so on a device named
  `llvmpipe`/`lavapipe` the demo substitutes a size-0, in-space descriptor
  with the same dropped load and prints a line naming the issue; the guard
  itself stays asserted by `a_wrapped_mubuf_address_is_out_of_bounds`.
  Structured buffers (stride/format decoding) and LDS remained open at S5c;
  subsequently, `#240` landed structured V# decoding (`s_buffer_load` and
  `MUBUF` `idxen`/`offen`/`OOB_SELECT`), `#264` landed sub-dword `buffer_*`/
  `global_*` loads/stores and 32-bit integer atomics, and S7 (`RFC 0007`)
  landed LDS (`typed` buffer views `BufferView.format.is_some()` remain refused).
  [RFC 0012](0012-typed-buffer-views-extended-samplers.md) designs them: the
  conversion stays translated-shader code driven by the V#'s `FORMAT` field.
- **S3b2 (landed in S5b, S5c, #240):** decode stride/count from the descriptor
  and enforce bounds in the shader.
- **S3b3 (landed in S5c, #264):** stores, atomics and bounds (the ISA's own OOB
  semantics).
- **S3b4:** the differential harness's compute kernels once loads/stores exist.

> [RFC 0013](0013-bindless-descriptor-heap-roots.md) designs a root-parameter heap base for SM 6.6 `ResourceDescriptorHeap` indexing: a base value of this kind, read only as an SMEM base, bounded by a guarded per-dword read (its section 7). Since RFC 0013 G1 (#292, hardened in #191) that read is in `gfx10-spv`: a wave-uniform outer branch skips the load when `base == 0 || size < 4`, and inside the non-empty branch each dword of a raw `s_load_*` through a heap-root base uses a branchless safe-address select against the field's size and address wrap, so no access dereferences unmapped memory.
>
> **PC-relative `.rodata` reads & bounded jump tables (#485, #492, #493, #513, landed):** `s_getpc_b64`-derived scalar (including `#513` `s_lshl{1..4}_add_u32` + `s_addc_u32`, `s_addk_i32`/`s_sub_i32`, affine dynamic-before-constant displacements, `s_cselect_b{32,64}`, `v_readfirstlane_b32` scalarization under dominating `EXEC`, and `Ty::U32` `vcc_lo`/`vcc_hi` scratch), V# (`s_or_b32`/`s_and_b32`/`s_andn2_b32`/`s_bitset{0,1}_b32` plus local constant folding and `low16_zero` dynamic-stride provenance preserving `[15:0]`), and VGPR (`v_mov_b32`, `v_{add,sub,subrev}_co[_ci]_u32`, constant non-wrapping `v_{add,sub,subrev}_nc_u32`/`v_lshl_add_u32`, `v_cndmask_b32`, and reuse-safe narrowed-`EXEC` VGPR writes under dominating `EXEC`) pointers targeting non-code constant islands of `Program::code` (`Program::code_intervals`) are never dereferenced via `PhysicalStorageBuffer64`: static-offset SMEM loads fold directly to `OpConstant` `u32` words (zero `Private` variables), while dynamic `s_load_*`, V#-bounded `s_buffer_load_*`/`buffer_load_*[_d16[_hi]]` (V# `OOB_SELECT`/`NUM_RECORDS`/`STRIDE` intersected with `.rodata`), and per-lane `global_load_*` (including unaligned cross-dword subwords and EXEC-masked writes) read a single trimmed `StorageClass::Private` `[u32; N]` constant array (`<= 16384` dwords) with 64-bit island bounds clamping to `0` (`rodata_load_helper`), and bounded (`<= 256` case) PC-relative `.rodata` displacement tables and fixed-stride jump sleds (`gfx10::Flow::Switch`) decode all reachable case targets into `code_intervals` and lower in `ir::build` to balanced `Exit::Branch` trees; code-overlapping, out-of-bounds, non-constant-base, and pointer-escape/store/atomic attempts fail explicitly at translation time (`spirv/pc_rel.rs`, `spirv/emit_stage/pc_rel.rs`, `spirv/helper_lane.rs`).

## 6. Risks

- **Descriptor format:** T#/V# bit layouts differ by resource kind (buffer,
  image, sampler); a wrong stride or count reads the wrong memory rather
  than failing. The decoder tables in `gfx10` and the runtime's own
  descriptor code are the reference.
- **Address validation:** without robustness, one bad descriptor is an
  access violation in the host process. Enable robust buffer access before
  the first real title shader runs.
- **Alignment:** `Aligned` must match what the ISA expects; an
  under-declared alignment is undefined behavior.
- **Wave width:** memory ops are per-lane; wide loads (dwordx2/x4) must
  stay within one lane's address, as on hardware.
