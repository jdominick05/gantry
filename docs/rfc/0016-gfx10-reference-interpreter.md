# RFC 0016 - A GFX10 reference interpreter and a differential harness

Status: proposed. Lands with issue #302 as a design record only: no code, no
test, no demo and no `Features` field changes in this change. Each slice in
section 12 is a separate issue that opens after this RFC merges. This RFC is
the design that #131 ("Test infra: crate-wide ISA reference interpreter")
asks for before any implementation.

Every value test the repository has asks the same question of the emitted
module: does it compute what its author expected? The expected values come
from the author's reading of AMD's ISA guide, written into a Rust function or
a table beside the test. That is a sound method and it has found real bugs, and
it has a ceiling. The author who writes the lowering writes the expectation,
so a misreading is made twice; the decoder, the opcode table and the register
effects every test builds on are shared by the emitter and by anything written
on top of them; and the only second implementation in the repository is
another translator. Two translators that share a decoder lineage can agree on
the same mistake. RFC 0014 already names one such case (its open item O1: the
layout of the `exp prim` word is "the decoder's convention, not AMD's guide",
so a wrong layout "would pass every readback").

This RFC designs the check that does not have that ceiling in the same place: a
CPU interpreter of GFX10.3 machine code whose semantics are written from the
ISA guide, not from the emitter, and a harness that runs one program with one
set of inputs through the interpreter and through the emitted SPIR-V on a
device and compares what they write. It settles:

- **The interpreter's model.** One wave, wave32 and wave64, the scalar and
  vector register files, EXEC/VCC/SCC, a byte-addressed memory in which V#, T#
  and S# records are bytes, LDS, DPP and swizzle, a CPU sampler, exports; and
  which of that each slice builds, compute first.
- **Independence.** What the interpreter shares with the translator, what it
  does not, and the check on the part it does.
- **The case.** One neutral description of a program's inputs and of the
  outputs to compare, which both executors consume, and which can also hold a
  local capture of a draw or dispatch without a byte of it entering the
  repository.
- **The comparison.** Bit for bit where the ISA fixes the bits, and a stated
  tolerance, derived from AMD's and Vulkan's published precision, where it does
  not; the differences the translator is allowed on purpose; and what each
  outcome means.
- **A second oracle.** Real RDNA2 hardware, what a feasibility scout found,
  and why it is future work.
- **Migration and slices.** How the existing tests move onto it and the order
  that serves the census blockers.

The decisions, in one place:

| # | Decision | Section |
|---:|---|---|
| D1 | The interpreter lives in a new workspace crate, `gfx10-ref` (std only, plus `gfx10-spv` for the cross-checks and for the emitter side of the harness). Its `interp` module may not import `gfx10_spv::{spirv, ir, cfg}`; a source-scan test holds that one structural invariant. A crate, not a module of `gfx10-spv`, because the host demos need it outside `cfg(test)` and a `gfx10-spv` dev-dependency cycle gives two copies of every type. | 4.3, 10 |
| D2 | The interpreter fetches and decodes machine words itself, from the guide's microcode formats (chapter 13) and keyed by `(encoding, opcode number)`. `gfx10::decode`, the opcode-name table and `ir::build` are not its inputs: they are the subjects of agreement tests. Interpreting the SSA IR (`Program`) was considered and rejected: it would share the exact layer a differential most needs to be independent of. | 4 |
| D3 | Every implemented opcode is one record: guide name, section and printed page, and an `Authority` (`Guide`, `GuideSilent`, `Contested`, `ConsoleObserved`). A `GuideSilent` or `Contested` record names the decision this RFC or a later one made. A case selects the reading of a contested slot with a `variant`. | 5.2, 5.14 |
| D4 | Undefined state is tracked, not zeroed: a defined bit per register dword per lane and per byte of memory. A value that depends on an undefined input and reaches an output, an address or a branch makes the case `Invalid`, never a pass. | 5.3 |
| D5 | Memory is a sparse byte-addressed space of declared regions. V#, T# and S# are bytes in it, in the console layout. An access outside a region is a `Fault` (the guide's memory violation is fatal), except where the guide defines the out-of-range result (buffer range checks, SMEM, VGPR index, LDS). | 5.8 |
| D6 | One wave first, modelled as one 32- or 64-lane operation; then a workgroup of waves, scheduled round-robin and rendezvousing at `s_barrier` (RI4). Thread `t` is lane `t % W` of wave `t / W`. A wave-state case runs only where the device wave width is the case's. | 5.4, 6.4 |
| D7 | A `Case` carries resources in a neutral form plus console-form records for the interpreter; the device executor builds the host form from the same description, including the T#/S# translation of RFC 0005 section 4.2. Addresses are relocations, never absolute. Outputs are compared by region content, so no output may depend on an address. | 6 |
| D8 | Comparison classes: `E` exact bits, `N` exact except NaN payload, `D` exact except denormal flush, `U(n)` within `n` ULP of the interpreter's `exact` value, `A(e)` absolute error, `T` sampler tolerance, `X` excluded with a named reason. A transcendental's tolerance is Vulkan's bound against `exact`; the ISA's bound is checked only against a hardware oracle. | 7.2, 7.3 |
| D9 | The translator's deliberate departures from the ISA are an enumerated table (ED-1 to ED-9), written as per-case `allow` entries. They are never encoded into the interpreter. A refusal by either side is an outcome of its own, never a pass. | 7.4, 7.5 |
| D10 | Two legs: a device-free leg (interpreter against a shared SPIR-V CPU executor, in `cargo test`, on Linux without a GPU) and a device leg (a `--oracle` flag on existing demo bins, `--device <N> --validation`, and lavapipe). No new demo binary. | 7.1, 10 |
| D11 | The capture format is `case v1`: a distinct, line-oriented schema, not the `HostGpu` trace. A case says `origin hand` or `origin local`; the repository holds only `hand` cases, small, enforced by a test in the crate. A local runner reports shape only. Whether `tools/privacy_scan.py` also learns the rule is an owner decision (OD-2). | 8 |
| D12 | Real hardware is a second oracle for compute only, outside the repository for anything captured, authoritative only where the console's encodings agree with the PC part's. It is future work behind a go/no-go step; the harness has the `Executor` seam for it. | 9 |
| D13 | Existing tests migrate family by family; each migration slice replaces a hand-computed expectation and a duplicated word array with a case. A migrated family must carry mutation tests: an interpreter with one inverted semantic must make its cases diverge. | 10 |
| D14 | Interpreter slices RI0-RI5, harness slices RD1-RD2, migration slices, then image, graphics, mesh and capture slices, each under 1,000 production lines. RI0 is #131's shared SPIR-V executor. Order follows the census blockers, and none of the interpreter slices blocks an RFC 0013, 0014 or 0015 slice. | 11, 12 |
| D15 | The interpreter is never an authority over the guide. When it and the emitter disagree, the guide decides, with a citation; where the guide is silent the case is `pending` and the question enters the ambiguity register. | 7.6 |

## 1. The problem

### 1.1 What the tests do today

The rule is in CONTRIBUTING.md: a shader test "asserts values, not shapes", by
running the emitted module "with a small interpreter (the pattern in
`spirv/tests/scc.rs`) or [running] a second implementation of the slice". The
SCC bakeoff is the evidence the rule rests on: a correct lowering's white-box
tests failed on two other correct implementations while the interpreter-style
tests transferred. What the rule does not say is where the expected values come
from, and today the answer is the test's author.

| Piece | Where | What it is |
|---|---|---|
| SPIR-V interpreters | `spirv/tests/mod.rs`, `root.rs`, `image.rs`, `cfg.rs`, `scc.rs` (and the users in `wide.rs`, `tbuffer.rs`, `heap.rs`) | At least five separate interpreters of emitted modules, each covering the subset its file needs. They execute the *emitted* module; none executes the machine code. |
| Expected values | a Rust `reference()` beside each test, `Want::{Bits, Ulp, Near}` tables in the demo bins | Hand-computed from the guide by the same author as the lowering. |
| Hand-encoded programs | word arrays in `bin/*.rs` and in `spirv/tests/*.rs` | The same programs twice, which the project's "Hand-encoded shaders are duplicated" invariant already says must be edited in both. |
| Device proof | the demo bins, `--device <N> --validation` | Reads the emitted module's result back from a GPU and compares it with the table above. |

Four properties of that arrangement decide this RFC.

1. **The expectation and the lowering share an author.** A misreading of the
   guide is made in both. #131 lists the mistakes that survived
   to review for this reason (polarity of `s_cselect`, borrow versus
   no-borrow, `v_cmpx` against EXEC, `v_readfirstlane`, `quad_perm`, `v_bfe`,
   SMEM low bits, the GFX10 format code).
2. **The base layer is shared.** Every test above starts from `gfx10::decode`,
   the opcode-name table (generated from a third party's compiler tables, with
   its notice in `opcodes.rs`) and `ir::build`'s register effects. CONTRIBUTING.md
   says it plainly: "Opcode names are the semantic key across every layer", and
   renaming one "changes behaviour without a compile error". A wrong table row
   is invisible to any test that decodes through it.
3. **The SPIR-V interpreters are not oracles.** They show that the module
   does what the module says. They are valuable (they run on Linux with no GPU,
   which is why #131 wants them shared), but the program they check is the
   emitted one.
4. **There is no value oracle for graphics, wave state or memory records.**
   RFC 0015 section 12.3 says so for fragment inputs ("the interpreter is
   compute-only: a fragment input has no value"). Each of RFC 0013, 0014 and
   0015 writes its own small CPU oracle for its own arithmetic, from the guide,
   and each says it is independent of `gfx10-spv`. That is the right instinct
   three times over; this RFC is the place it is done once.

RFC 0003 section 5 names the contract the other side of the repository
expects: a harness that "dispatches the shader on hardware and on this backend
and compares outputs bit-exactly". That harness is outside this repository, and
this RFC does not replace it. It designs the in-repository leg that needs
neither title data nor the other repository.

### 1.2 What the census says an oracle is for

The census (a shape-only count, no content): 26,503 shader containers
translated through an adapter layer and `gfx10-spv` at `7645b5d`, every output
checked with `spirv-val --target-env vulkan1.3`. 11.71% translate today. The
ranked blockers, by records whose first refusal is the item, and what a
reference interpreter contributes to each:

| # | Blocker | Share | What the oracle supplies |
|---:|---|---:|---|
| 1 | SM 6.6 heap root parameters | 44.0% (5,218 first, an estimated 6,446 more behind other gates) | A memory model in which the V#, T# and S# a heap root points at are bytes the program loads with `s_load_*`: the program runs unmodified, and RFC 0013's guarded read is checked against a program, not against a hand model of the guard. |
| 2 | Mesh-stage programs | 35.0% (9,282 records; all `ms_6_6`, 128 lanes, at most 128 vertices and 128 primitives, triangle output, lane `n` exports vertex `n` and primitive `n`, no per-primitive output attributes, LDS in 5 programs, no amplification shaders; a captured frame had 3,523 mesh executions among 4,809 indirect executions) | A group of waves that exports per lane. The mesh outputs of a device cannot be read back directly, so the interpreter's export log is the only value to compare a rasterised result with (section 5.11). |
| 3 | 16-bit pixel inputs and vertex outputs | 19.9% (4,797 pixel, 482 vertex); behind that gate the next refusal is mostly `v_interp_p1ll_f16` | The f16 arithmetic and the interpolation formula written from the guide: RFC 0015 section 12.1's oracle, generalised and shared. |
| 4 | Inline constant samplers in compute | 7.1% | A CPU sampler model with the S# in memory. |
| 5 | Loop CFG shapes | 6.6% | The interpreter executes any control flow, so a refused shape that `cfg::plan` learns to structure has an oracle that never structured it. |
| 6 | Barycentric forms | 5.0% | The interpolation formula and the `P0`/`P10`/`P20` parameter reads. |
| 7 | Primitive id in vertex shaders | 3.5% | A stage input defined by the case, not by the emitter. |
| 8 | DPP with inactive lanes | 2.8% | The DPP16/DPP8 rules for inactive lanes (`FI`, `BC`) as the guide states them, section 5.9. |
| 9 | SMEM register `soffset` | 2.3% | The SMEM address and range rules of the guide, in one place. |
| 10 | `s_setreg_imm32_b32` | 1.1% | The MODE register as state: rounding and denormal modes change the interpreter's float results, so the question "what does the program intend" has an answer. |

The oracle does not lift any of these blockers; each is a translator slice. It
makes each slice's proof independent of the slice's author.

### 1.3 What an oracle is not

- **It does not replace `spirv-val` or the validation layer.** They remain the
  module-validity oracle, as #131 says.
- **It cannot catch a convention that both consumers share.** If the layout of
  a word is the decoder's convention (RFC 0014 O1) the interpreter that reports
  the raw export record and the translator that decodes it agree on the raw
  record and may still disagree with the console. Section 7.6 states the limit.
- **It is not title-specific.** Nothing in the repository's slices reads a
  title's shader, data or capture. The repository holds hand-encoded programs.

## 2. Rules

- **The semantics are the guide's.** Where the guide states a result the
  interpreter implements it and cites section and printed page. Where the guide
  is silent (section 3.1) the interpreter takes the decision this RFC names,
  labels the opcode record `GuideSilent` and the question enters section 13.
  It never takes a behaviour because the emitter has it.
- **Never from memory.** Every ISA fact carries a section and a page of AMD's
  public guide, every Vulkan fact a section name, every D3D12 fact a document
  and heading. Where only a shape observation of console code supports a claim,
  it is labelled as one.
- **Independent of the emitter.** The interpreter does not import the SPIR-V
  emitter, the IR or the CFG planner (D1, D2). The harness imports the emitter
  because it must run it.
- **Exact or classified.** A comparison is bit for bit, or it names its class
  and tolerance (D8). There is no "close enough" without a stated bound and its
  source.
- **Nothing is a pass by default.** Undefined input, an unimplemented opcode, a
  refusal and a skipped device are each an outcome that is not `PASS`
  (section 7.5).
- **Titles stay out.** No title data, name, shader dump or capture enters the
  repository. The repository holds hand-encoded programs; a local capture is
  processed on the owner's machine and reported by shape (section 8).
- **RFC 0009 holds.** No required `HostGpu` method changes. The harness needs
  none; the device executor is a library module that uses the existing trait.
- **Slices stay under the size rule.** Each slice sizes itself under 1,000 new
  production lines and names its split point (section 12). Tests and cases are
  not production lines; the interpreter and the executors are.
- **No new demo binary.** Extending an existing demo binary with a flag avoids growing the binary list, and
  changing that list needs the owner. Slices extend existing bins with a flag.

## 3. Sources

ISA text is AMD's public *"RDNA 2" Instruction Set Architecture* reference
guide (30 November 2020, 283 pages). "p. N" is the guide's printed page.
Vulkan text is the Vulkan specification, cited by section name (its table
numbers move between builds, so the name is the citation). D3D12 text is
Microsoft's public documentation. Device facts are measured on the dev machine
(AMD RX 7900 XT/XTX (RDNA3), an RX 7900 XT, the vendor's driver) or said to be unmeasured.

| Fact | Where |
|---|---|
| "Both wave sizes are supported for all operations, but shader programs must be compiled for a particular wave size"; wave64 vector ALU and memory operations are "executed by issuing the instruction twice: once for the low 32 workitems, and then again for the high 32"; either half "may be skipped if there is no work to do" | section 2.1 (p. 7) |
| A single workgroup "may allocate up to 64kB" of LDS | section 2.3.1 (p. 9) |
| EXEC: "1 = execute, 0 = do not execute"; it affects "vector-ALU, vector-memory, LDS, GDS, and export instructions" and not scalar execution or branches; in wave32 "the upper 32-bit of EXEC are ignored" | section 3.3 (pp. 13-14) |
| MODE: `FP_ROUND` bits 3:0 ("0=nearest even, 1= +infinity, 2= -infinity, 3= toward zero", one field for single, one for double and half), `FP_DENORM` bits 7:4 (0 flush input and output, 1 allow input and flush output, 2 flush input and allow output, 3 allow both); `S_ROUND_MODE`, `S_DENORM_MODE` and `S_SETREG` set them | sections 3.5 (pp. 15-16) and 6.4, Table 24 (p. 47) |
| Out-of-range VGPR: a source "uses as input the value from VGPR0"; a destination "executes but does not write"; SGPRs "cannot be out of range" but indexing across ranges is illegal | sections 3.6.1 (pp. 16-17) and 6.2.6 (p. 45) |
| SCC "can be used as the carry-in for extended-precision integer arithmetic"; VCC, VCCZ: vector compares write VCC ("1=pass") or any SGPR pair, `VCCZ` "is updated every time VCC is updated", VCC is also "set for selected integer ALU operations (carry-out)" | sections 3.8 and 3.9 (p. 19) |
| Memory violations (LDS or memory alignment error, an invalid flat address, a write to a read-only surface) are reported through `TRAPSTS.mem_viol`, are "fatal" and "not precise" | section 3.11 (p. 22) |
| Initial wave state: user SGPRs loaded first, packed in order, up to 32 for pixel and vertex stages and 16 for compute; for compute then `threadgroup_id0/1/2` (each when enabled), the group-size word and the scratch offset; "Compute shaders have up to 3 VGPRs initialized as well: VGPR0 = thread ID in group, X dimension", VGPR1 Y, VGPR2 Z | section 3.12.2 (pp. 23-25) |
| The four counters (`VM_CNT`, `VS_CNT`, `LGKM_CNT`, `EXP_CNT`); "Instructions of a given type return in order, but instructions of different types can complete out-of-order"; scalar-memory reads "can return out-of-order (in which case only S_WAITCNT 0 is the only legitimate value)"; "the shader program must insert S_WAITCNT" | section 4.4 (pp. 29-30) |
| DPP "is compatible only with: VOP1 and VOP2"; the scan form "requires the EXEC mask to be set to all 1's"; "Readlane, readfirstlane and writelane cannot be used with DPP"; the instructions that cannot use DPP or SDWA are listed | sections 6.9 (pp. 49-50) and 12.19.1, 12.19.2 (pp. 234-235) |
| DPP16 fields: `FI` "Fetch invalid data: 0 = read zero for any inactive lanes; 1 = read VGPRs even for invalid lanes", `BC` "Bounds Control: 0 = do not write when source is out of range, 1 = write", `BANK_MASK` and `ROW_MASK` apply "to the VGPR destination write only"; the `DPP_CTRL` table gives each permutation as a formula over `n` | section 13.3.9, Tables 90-91 (pp. 267-268); DPP8 is section 13.3.10 (p. 268) |
| SMEM: reads 1 to 16 dwords into SGPRs, "intended primarily for loading ALU constants and for indirect T#/S# lookup"; "if the memory address is out-of-range (clamped), the operation is not performed for any Dwords that are out-of-range"; if `SBASE` is out of range "the value from SGPR0 is used"; "the two LSBs are ignored" of the address | sections 7.2.1 (p. 52) and 7.5 (p. 54) |
| Buffer range checking: "When an address is out of range, writes are ignored (dropped) and reads return zero" (except components selected as constants by `dst_sel`) | section 8.1.5 (pp. 61-62) |
| V#: Table 37; T#: "four or eight consecutive SGPRs", Table 45; S#: "four consecutive SGPRs", Table 46, including the 4.8 fixed-point `min lod` and the filter, `perf_mip`, and LOD-fraction snap fields | sections 8.1.8 (pp. 64-65), 8.2.6 (p. 75) and 8.2.7 (pp. 76-78) |
| Interpolation: `Final value = P0 + P10 * I + P20 * J`, `P0`, `P10`, `P20` read from LDS, `M0` carries the parameter offset and the primitive mask | section 10.4.2, Table 53 (pp. 93-94) |
| Exports: `EXP` target, `COMPR`, `VM`, `DONE` and the enable mask; position, parameter, primitive and MRT targets; "Exports are kept in order only within each export type" | sections 11.1-11.4 (pp. 98-100), 13.9.1 (pp. 282-283) and 4.4 (p. 30) |
| Precision of the single-precision opcodes: `V_ADD_F32`, `V_MUL_F32` "0.5ULP precision, denormals are supported" (p. 131); `V_FMA_F32` "0.5ULP accuracy" (p. 169); `V_EXP_F32`, `V_LOG_F32`, `V_RCP_F32`, `V_RSQ_F32`, `V_SQRT_F32` "1ULP accuracy, denormals are flushed" (pp. 141-142); `V_CVT_F16_F32` 0.5 ULP, `V_CVT_F32_F16` 0 ULP (p. 138); the f16 reciprocal, square root, reciprocal square root, log and exp 0.51 ULP (pp. 147-148); the f64 reciprocal and square root "(2**29) ULP" (p. 142). `V_SIN_F32` and `V_COS_F32` are described as "Trigonometric sine. Denormals are supported" and "D.f = sin(S0.f * 2 * PI)" with **no accuracy bound** | section 12.7, 12.8, 12.12 (pp. 131-169) |
| Instruction changes in RDNA2: "Removed: V_MAC_LEGACY_F32 (replaced by V_FMAC_LEGACY_F32), V_MAD_LEGACY_F32 (replaced by V_FMA_LEGACY_F32), V_MAC_F32, V_MADMK_F32, V_MADAK_F32 (replaced by FMA equivalents)"; the VOP2 opcode list has `V_FMAC_LEGACY_F32` at 6 and no opcode 31 or 33, and `V_FMA_LEGACY_F32` is VOP3 opcode 320 | Preface, "Instruction Changes" (p. 3); section 13.3.1 (pp. 247-248); section 12.12 |
| The guide prints "Functional examples" for the transcendental opcodes, for example `V_EXP_F32(0x80000000) => 0x3f800000`, `V_LOG_F32(0xbf800000) => 0xffc00000`, `V_RCP_F32(0xc0000000) => 0xbf000000`, `V_RSQ_F32(0x40800000) => 0x3f000000`, `V_SIN_F32(0x3e800000) => 0x3f800000`, `V_SIN_F32(0xff7fffff) => 0x00000000` | section 12.8 (pp. 141-142) |
| Single-precision rules in SPIR-V: infinities and zeros as IEEE 754 "subject to the precisions allowed by each operation", signalling NaNs may become quiet, "any denormalized floating-point value ... may be flushed to zero" unless `DenormPreserve`, and without `SignedZeroInfNanPreserve` the operation may assume operands are not NaN | Vulkan, *Precision and Operation of SPIR-V Instructions* |
| The error bounds: `OpFAdd`, `OpFSub`, `OpFMul` and `Fma` correctly rounded (the `Fma` of GLSL.std.450 "inherited from `OpFMul` followed by `OpFAdd`"); `OpFDiv` 2.5 ULP for `|y|` in `[2^-126, 2^126]`; `exp`, `exp2` `3 + 2*|x|` ULP; `log`, `log2` 3 ULP outside `[0.5, 2.0]` and absolute error below `2^-21` inside; `inversesqrt` 2 ULP; `sqrt` inherited from `1.0 / inversesqrt()`; `sin`, `cos` absolute error at most `2^-11` inside `[-pi, pi]` | Vulkan, *Precision of Individual Operations*, the tables for core SPIR-V and for GLSL.std.450 |
| `subTexelPrecisionBits`: "the number of bits of precision in the division along an axis of an image used for minification and magnification filters"; `mipmapPrecisionBits` for the LOD snap | Vulkan, *Limits* |
| Shader memory accesses are not bounds checked unless a feature says so | Vulkan, *Shader Out-of-Bounds Memory Access* |
| A wave-state module reports its exact wave width and the host refuses a device that cannot run it at that width; a ballot's bit `i` is invocation `i` | RFC 0006 sections 4.3 and 4.6; CONTRIBUTING.md, "EXEC is one boolean per invocation" |

### 3.1 What the public ISA guide does not say

This is the section a reviewer should read first. The guide does **not** say:

1. **How accurate `V_SIN_F32` and `V_COS_F32` are.** Every other
   transcendental carries a figure (1 ULP for exp, log, rcp, rsq, sqrt); these
   two carry none. A tolerance for them comes from Vulkan's bound for the
   emitted side only, and the console side's accuracy is open (A-1). The
   hardware oracle (section 9) is the way to measure it.
2. **What an out-of-range scalar load leaves in the destination.** "The
   operation is not performed for any Dwords that are out-of-range" says the
   destination SGPR is not written: it keeps its old contents. The emitter
   (RFC 0004 S5b, RFC 0013 D4) reads zero. The interpreter implements the
   guide; the difference is ED-3.
3. **Whether `V_MAC_LEGACY_F32`/`V_MAD_LEGACY_F32` and `V_MAC_F32`,
   `V_MADMK_F32`, `V_MADAK_F32` exist on the console target.** The guide says
   they were removed in RDNA2 and replaced by the fused opcodes in slots 6 and
   320. The repository's opcode table, the decoder's names, the emitter's
   unfused lowering (CONTRIBUTING.md, "Known fidelity gaps") and the census all treat
   VOP2 `0x06`, VOP2 `0x1f`, VOP2 `0x21`, VOP3 `0x140` and VOP3 `0x141` as the
   unfused GFX10.1 opcodes. A shape-only check of the synthetic suite found those
   encodings used by console code (section 9.3). The slots at `0x1f`, `0x21`
   and `0x141` are *absent* from the guide, so the interpreter has no citable
   semantics for them; the slots at `0x06` and `0x140` are *present with a
   different meaning* (fused). Both are `Contested` records (D3), selected per
   case by a `variant`, and the question is A-2.
4. **How the sampler's filter arithmetic rounds.** The S# lists the filter
   type, `perf_mip` ("enables bilinear blend fraction truncation to 1 bit") and
   the LOD-fraction snap fields, and the guide never states how many bits the
   weights carry. A CPU sampler can be exact for texel fetches and point
   sampling and can only be bounded for filtering (section 5.10).
5. **The value of an inactive lane read through DPP when `FI = 1`, and what
   "inactive" means for a lane that does not exist in a partial wave.** The
   guide says "read zero for any inactive lanes" when `FI = 0` and "read VGPRs"
   when `FI = 1`. A lane outside EXEC and a lane beyond the workgroup's last
   thread are both inactive in that sentence only by inference (A-5).
6. **The layout of the primitive-export word and the flattening of a group
   id**, which RFC 0014 O1 and O2 already name as the decoder's convention.
7. **Any user-data ABI.** The guide says user-data SGPRs are loaded from
   registers the driver programs (section 3.12.2); what a user SGPR means is the
   console runtime's convention (RFC 0013 section 3).
8. **Whether `s_waitcnt` is ever observably wrong for a given program on the
   hardware**, only that "the program must insert" it. The interpreter's strict
   mode (section 5.12) models the counters; it detects a missing wait, which
   the translator, whose IR drops `s_waitcnt`, cannot.

A note on the extract. The guide's text extract prints each opcode's formula
one row below its number in places (for example the `V_SIN_F32` block, whose
first printed line is `D.d = sqrt(S0.d)`, the `V_SQRT_F64` formula). The
attributions in this RFC were made by position inside each opcode's block and
cross-checked against the neighbouring rows. The interpreter's self-test
vectors (section 12.1) are transcribed by hand and carry the page.

## 4. Independence: what is shared and what checks it

The motivating sentence is "two translators can share a decoder lineage and
agree on the same mistake". The design question is therefore not how to
execute a `Program` (that is easy) but which layers the interpreter may share
with the translator.

### 4.1 The layers

| Layer | Translator | Interpreter | Common-mode risk | Check |
|---|---|---|---|---|
| Machine words | the case's `code` | the same words | A wrong hand encoding. | The case's `text` line is asserted against `Instruction::text` and against the interpreter's own disassembly; the encodings are checked against section 13's tables. |
| Instruction boundaries (literal dword, VOP3, DPP and SDWA dwords) | `gfx10::decode` (it follows control flow from offset 0) | the interpreter's own length rule from the first words | A wrong length rule gives every later instruction a wrong offset. | Agreement test: instruction offsets, lengths and encodings equal over every case. |
| Opcode numbering and names | `opcodes.rs` (generated from a third party's compiler tables) | the interpreter's own transcription, `(encoding, number)` to guide name, per implemented opcode | A wrong row. The table is generated from a third party's compiler tables (the notice in `opcodes.rs`), and the guard CONTRIBUTING.md names for it is that it stays sorted. | Agreement test per implemented opcode: the interpreter's name equals `opcodes.rs`'s. A disagreement is a finding settled by the guide's tables (section 13.3, pp. 237-282), which is the first thing the interpreter has that the repository did not. |
| Operand fields | `fields.rs` | the interpreter's own bit extraction | A wrong bit position. | Agreement test: every field over every case. |
| Register effects, SSA, `unspill`, `split_irreducible` | `ir::build` | not used | An IR bug is *not* common-mode: it reaches the emitted module and shows as a divergence. | None needed; this is the point of D2. |
| Semantics of the opcode | the emitter's lowering | the interpreter's record, from the guide | The same author reading the same guide. | Guide's functional examples, a hardware oracle, a second reviewer of the record table (section 12.1, R-1). |
| Conventions the guide does not state | the decoder's | the same | A shared guess (RFC 0014 O1). | Not catchable by a differential (section 7.6); named in the register. |

### 4.2 Why not interpret the SSA IR

`ir::build` is the obvious thing to execute: it decodes, builds blocks and phis
and resolves the `s_getpc/s_setpc` far-jump idiom. It was rejected because it
shares the decoder, the name table, `fields.rs` and the effects table with the
emitter. A test over `Program` could not see any of them, and the first
non-trivial mismatch between the interpreter and a console would be impossible
to attribute. The costs of independence are about 900 lines of format
decoding and a table of opcode numbers transcribed from the guide, both of
which grow only with the opcodes the interpreter implements. If the owner would
rather share the decoder (OD-1), slices RI1-RI5 shrink and the agreement tests
disappear with the independence they check.

### 4.3 The crate

`gfx10-ref` is a workspace member. It depends on `gfx10-spv` (for the
agreement tests and for the harness's emitter leg) and on nothing else. Its
`interp` module must not import `gfx10_spv::spirv`, `gfx10_spv::ir` or
`gfx10_spv::cfg`; `gfx10_spv::gfx10` is allowed only in the agreement tests. A
test scans `src/interp/` for those paths. This is a structural assertion in
the project's sense: the structure is the invariant.

A new crate changes the dependency graph, so the first slice (RI0) updates the
crate list and the diagram in `README.md` and `docs/architecture.md`. The host
demos use the crate through a normal dependency (a bin target cannot use a
dev-dependency), so the graph gains the edge `gantry-host -> gfx10-ref`;
`gfx10-spv` gains none.

## 5. The interpreter

### 5.1 State

One wave, `W` lanes with `W` 32 or 64 (D6).

| State | Model | Source |
|---|---|---|
| `SGPR[0..106)`, `VCC` (106, 107), `TTMP` (108-123), `M0`, `EXEC` (126, 127), `SCC`, `PC`, `MODE`, `STATUS`-derived bits (`VCCZ`, `EXECZ`) | scalar dwords, each with a defined bit | sections 3.1-3.9 (pp. 12-19) |
| `VGPR[0..n)` | `n` per lane, each dword with a defined bit; `n` from the case | section 3.6 (pp. 16-18) |
| `LDS` | a byte array of the case's size, at most 64 KiB, each dword with a defined bit | sections 2.3.1 (p. 9), 3.6.6 (p. 18) |
| Counters | `VM_CNT`, `VS_CNT`, `LGKM_CNT`, `EXP_CNT` (strict mode only) | section 4.4 (pp. 29-30) |
| Scratch | a per-lane byte array of the case's size | section 9.8 (pp. 88-89) |
| Memory | the regions of section 5.8 | |
| Export log | a list of `(target, enable, compr, vm, done, lane, dwords)` | sections 11.1-11.2, 13.9.1 |

A wave64 operation is one 64-lane operation. The guide says the hardware issues
it twice, low then high (section 2.1); the only observable consequence would be
a second half that reads state the first half wrote, which no instruction does,
and the model is recorded as an assumption (A-6).

Wave32 ignores `EXEC_HI` (section 3.3) and a wave32 VCC compare writes `VCC_LO`
only; the interpreter checks `W` at every EXEC and VCC access.

### 5.2 Fetch and decode, and the opcode record

The interpreter fetches from `PC`, classifies the format from the first dword's
top bits (section 13, the formats' `ENCODING` fields), determines the length
(a literal when an operand is code 255; the second dword of VOP3, SMEM,
MUBUF, MIMG, FLAT and the DPP and SDWA dwords) and extracts fields itself.

Each implemented opcode is one record:

```text
Opcode { encoding, number, name, guide: { section, page }, authority, exec }
authority: Guide | GuideSilent(decision) | Contested { guide_reading, console_reading } | ConsoleObserved
```

The `exec` function is the semantics, one per record, with no reference to the
emitter's tables. A reviewer's job on a slice is to read the record table
against the cited page. Unimplemented opcodes return `Unimplemented { encoding,
number }` with the name from `opcodes.rs` for diagnostics only.

### 5.3 Undefined state

A defined bit travels with every SGPR dword, every VGPR dword of every lane,
every LDS dword and every byte of memory. The case defines what a launch defines
(section 6.2); everything else starts undefined. An instruction's result is
defined when every input it uses for that result is defined. A read of an
undefined value is allowed (programs copy garbage); the following are not, and
end the case with `Invalid(kind)`:

- an undefined value that reaches an output region (the byte compared);
- an undefined value used as a memory address, a branch condition (`SCC`,
  `VCCZ`, `EXECZ` derived from undefined state) or a lane select;
- an undefined `EXEC` at a vector instruction.

This is the interpreter's counterpart to the emitter's `OpUndef` for DPP and
barycentric reads, and it is what keeps the differential honest: where the ISA
leaves a value unspecified the device's value and the interpreter's cannot be
compared, so the case is rejected rather than compared by luck. The state is
tracked per lane, not per wave; `v_readfirstlane_b32` of an undefined lane is an
undefined SGPR.

### 5.4 Wave, EXEC, VCC and the scalar unit

The scalar unit executes in order with one result per instruction: SOP1, SOP2,
SOPK, SOPC, SOPP and the branches. SCC is a bit written exactly where the guide
says it is (the emitter's table of SCC writers, #260, is a reading of the same
section and is not consulted). `s_cbranch_*` branches on the wave's state;
`s_cbranch_execz/execnz`, `vccz/vccnz` test the whole mask (sections 3.3, 3.9).

A vector instruction runs for lane `i` iff `EXEC[i]`; a lane outside EXEC keeps
every destination (VGPR, and an SGPR pair only when the guide says the
instruction writes it for inactive lanes). A vector compare writes `VCC` or an
SGPR pair for the lanes in EXEC and zero elsewhere; `v_cmpx_*` also writes
EXEC (section 3.9). `v_readfirstlane_b32` reads the lowest lane of EXEC.

`MODE` is state: `FP_ROUND` and `FP_DENORM` (Table 24, p. 47) govern the
single, double and half arithmetic of the interpreter's float library, and
`s_setreg`, `s_round_mode` and `s_denorm_mode` change them. That is the
interpreter's answer to blocker 10: the program's intent is defined. Whether
the translator should honour a mode change is a translator question (ED-6).

### 5.5 Float arithmetic

The float library is exact, not host-fast: single precision is computed with
integer significands and one rounding to the mode's direction; double and half
likewise; fused operations round once. This keeps `exact` available to the
harness (section 7.3) and lets a vector be tested against a rational. The
transcendentals compute `exact` in a wider format and round to nearest even;
the library's documented error against the true value is below 0.5 ULP, well
inside the guide's 1 ULP, so a hardware oracle that returns a different bit
inside the guide's bound is not a failure of the interpreter. `V_EXP_F32`,
`V_LOG_F32`, `V_RCP_F32`, `V_RSQ_F32` and `V_SQRT_F32` flush denormal inputs and
outputs as the guide says (pp. 141-142). NaN results use the guide's examples
where it gives one (`0xffc00000`) and a canonical quiet NaN elsewhere; a
comparison treats a NaN by class `N`.

The legacy float opcodes flush as the guide says: `V_MUL_LEGACY_F32` and
`V_FMAC_LEGACY_F32` "follow DX9 rules where 0.0 times anything produces 0.0"
(p. 131). Their two readings (fused, as the guide's opcode names say; unfused,
as the emitter lowers the GFX10.1 slots) are the contested records of
section 3.1, item 3.

### 5.6 Vector ALU

VOP1, VOP2, VOPC, VOP3 and VOP3P, with source modifiers
(`neg`, `abs`), result modifiers (`omod`, `clamp`), inline constants (the
guide's operand codes), the literal, SDWA and DPP.
`clamp` and `omod` follow section 6.5 (p. 48). The slices of section 12 grow it
in the order integer, 32-bit float, compare, 64-bit and carry, 16-bit and
packed.

### 5.7 Scalar memory

`s_load_dword{,x2,x4,x8,x16}` and `s_buffer_load_*`: `ADDR = SGPR[base] +
inst_offset + { M0 | SGPR[soffset] | 0 }`, low two bits ignored, per dword
range check against the region or, for `s_buffer_load`, the V#'s range; a dword
out of range is not read and the destination keeps its contents (sections 7.2.1
and 7.5; ED-3). An out-of-range `SBASE` reads SGPR0 as the guide says; an
out-of-range `SDST` does not execute.

### 5.8 Memory

Memory is a sparse byte-addressed 64-bit space made of the regions a case
declares: `base`, `size`, an alignment, defined bytes. The base addresses are
arbitrary and distinct, chosen by the interpreter's executor and not visible in
the case (section 6.3). V#, T# and S# are bytes inside regions, in the console
layout of Tables 37, 45 and 46, and the instructions that use them decode them
from those bytes:

- **Buffer instructions** (`buffer_*`, `tbuffer_*`, `s_buffer_load`): the V#
  decode (48-bit base, 14-bit stride, `num_records`, `dst_sel`, format,
  `OOB_SELECT`, `index_stride`, `add_tid`), the range check of section 8.1.5
  (reads zero, writes dropped; a component selected as a constant by `dst_sel`
  is the constant), and the addressing modes of section 8.1.5 (pp. 59-63).
- **Global, flat and scratch**: a 64-bit address plus offset; a miss is a
  `Fault` (section 3.11 calls a violation fatal, and an access that falls in no
  declared region is by construction an invalid program for the harness).
- **Atomics**: the guide's list of integer atomics, on a byte-addressed region,
  returning the old value when the instruction asks for it.

An access wholly inside a region but to an undefined byte is a read of
undefined memory (section 5.3). A write defines the bytes it writes.

### 5.9 LDS, DPP, barrier, workgroup

LDS is a dword-addressed array with the guide's range rule ("writes
out-of-range are discarded"; reads of the address `MIN(lds_size, m0)`, section
3.6.1) and the `DS` instruction set the guide lists; atomics are on dwords.
`ds_swizzle_b32` and `ds_bpermute_b32` (section 10.4.4, p. 96) are lane
permutes with the `offset` mode forms.

DPP16 and DPP8 implement section 13.3.9's table: the permutation formula for
`DPP_CTRL`, `BANK_MASK` and `ROW_MASK` on the destination write only, `FI`
(zero for an inactive lane when 0), `BC` (write or keep when the source is out
of range). The guide's list of instructions that cannot use DPP is a check: the
interpreter refuses them (`Illegal(dpp-on-forbidden-opcode)`). Whether an
"inactive" lane includes a lane beyond the thread count is A-5.

`s_barrier` makes a workgroup of `n` waves meet. RI4 schedules the waves
round-robin, running each until it reaches an `s_barrier`, an `s_endpgm` or a
wait it cannot satisfy; a barrier completes when every live wave of the group is
there. A program whose waves wait on each other forever is `Invalid(deadlock)`.
The schedule is deterministic and says nothing about the hardware's. A program
whose result depends on the interleaving between barriers is a data race, and
two schedules cannot establish that it is not one: a non-atomic read, add and
write of one shared LDS dword gives the same final count in forward and in
reverse order, although an instruction-level interleaving can lose an
increment. So the interpreter detects the conflict itself, by keeping the whole
unordered history of a dword, not its last access. For every LDS and global
dword it holds, for the interval since the last ordering point, the set of
waves that read it, the set that wrote it, and whether every access so far was
atomic. A new access by wave `w` conflicts when some other wave is in the
writer set (for a read) or in either set (for a write) and the accesses are not
both atomic: it is `Invalid(race)`, whatever the values turn out to be, and
nothing is overwritten by later accesses, so two waves that each read,
increment, write and read again are caught at the second wave's first read. For
LDS the ordering point is `s_barrier`: when a barrier completes for a workgroup,
that workgroup's LDS history is cleared, so ordered sharing passes. For global
memory `s_barrier` orders nothing (CONTRIBUTING.md: the console's `s_barrier` does
not order global memory, and the emitted barrier is `AcquireRelease |
WorkgroupMemory` only), so a global dword's history is never cleared by a
barrier: two waves touching it, at least one a write and not both atomic, is
`Invalid(race)` unless a modelled operation orders them, and none is modelled at
RI4. The same history serves waves of different workgroups, which nothing
orders. A case that orders waves some other way, such as a global-memory flag
or a fence, is therefore `Invalid(race)` until an owner decision adds that
ordering to the model and to the emitter's lowering together.

Lanes of one wave are checked as well. Within one vector memory instruction, two
active lanes that write the same dword with different values is
`Invalid(race)` (the lanes are separate invocations in the emitted module and
the guide gives no winner); the same value from both lanes is defined and
accepted. Atomics from several lanes or waves on one dword execute in an
undefined relative order in the emitted module (Vulkan's rule for atomics from
different invocations), so the interpreter does not pick a winner. It
serialises them in lane order only to produce a value, and classifies the
dword's atomic history: when every atomic on it in the interval is the same
commutative and associative operation (add and subtract together, `and`, `or`,
`xor`, one of the min or max operations), the final memory is order-independent
and compared with `E`, while any value an atomic on a contended dword returns
is order-dependent and compared with `X(order)`; when the history mixes
operations or holds a noncommutative one (an exchange, a compare-swap, a
reverse subtract, an inc or dec with wrap) on a dword touched by more than one
lane or wave, the final memory is order-dependent too and the case is
`Invalid(atomic-order)`. A single lane's own sequence of atomics is in program
order and is not affected. Instructions of one wave are ordered by program order
and the wait counters, so a read and a write by the same wave never conflict.

Classifying by opcode is not enough, because a later operation can depend on an
earlier atomic's return: from a dword holding 1, two lanes that each run
`old = atomic_add(p, 1)` and then `atomic_add(p, old)` end at 6 when both first
adds run before both second adds and at 7 when each lane's pair runs together,
and both histories contain only adds. So the interpreter tracks order-dependence
as a taint, over the same schedule, for every lane:

- **Contended dwords** are found first. A dword is contended in an interval when
  atomics from more than one lane or wave touch it with no ordering point
  between them (for LDS, a completed `s_barrier` ends the interval). A first run
  of the schedule records them, because the first of two atomics is as
  order-dependent as the second: it may see the other's effect. The case's
  verdict is taken from a second run that uses that set.
- **Sources.** The value an atomic returns from a contended dword taints the
  lanes it is written to. A returned value from an uncontended dword is in
  program order and is not tainted.
- **Propagation.** A register lane written by an instruction with a tainted
  source operand, or under a tainted `EXEC`, `VCC` or `SCC` selection, is
  tainted; `v_readlane`, `v_readfirstlane`, ballots and `ds_bpermute` carry the
  taint of the lane or lanes they read into their result, a conservative
  over-approximation. A store of tainted data taints the dword it writes, and a
  load of a tainted dword taints its destination.
- **Sinks that reject.** A tainted value used as a memory address (a base,
  index or offset of any access, atomic or not), as the data operand or compare
  value of another atomic, in a control decision (a scalar or vector condition,
  `EXEC`, `VCC` or `SCC` feeding a branch, or the lane mask of a memory
  access), makes the case `Invalid(atomic-order)`: the final memory it can reach
  is order-dependent whatever operation names appear in the history.
- **Sinks that exclude.** A tainted value stored as plain data, and every dword
  that a load of one reaches, is not rejected; the dword is order-dependent and
  is compared with `X(order)` in the report, as is a returned register.

The final memory of a contended dword is compared with `E` only when every
atomic on it is the same commutative and associative operation; the sink rule
already guarantees that none of those atomics has a tainted operand, which is
what the history check alone missed. Where the analysis cannot prove a taint
absent it keeps it, so an imprecise analysis costs coverage and never a false
translator divergence.

The reverse-order schedule is kept as a second run only to confirm that a
race-free case is schedule-independent, as a check on the detector, not as the
detector. RI4 delivers both.

### 5.10 Images and the sampler model

`image_load`, `image_load_mip`, `image_store`, `image_get_resinfo` and the
`image_sample*` and `image_gather4*` families read a T# (and an S#) from
registers pointing at records in memory, and read texels from a linear byte
image the T#'s base address names. The CPU sampler model is exact where the
guide fixes the arithmetic and bounded where it does not:

| Operation | Model | Class |
|---|---|---|
| texel fetch (`image_load`, mip, array, 3D, cube face selection), the format-to-float conversion of the T# `FORMAT` for the unorm, snorm, uint, sint and float formats RFC 0011 lists | exact in the interpreter | `E` against a device; `E` with the CPU-device exception below on a CPU-type device |
| point sample (`xy mag/min filter` point, nearest mip) with clamp, repeat, mirror, border | exact in the interpreter | the same |
| address modes and the border colour of the S# | exact | `E` |
| bilinear and trilinear weights, LOD calculation, anisotropy | `f64` reference, no fixed-point snap | `T`: the bound is `2^-subTexelPrecisionBits` of a texel step plus the format's own quantisation, and the harness prints the measured maximum (A-4) |
| implicit derivatives (`image_sample`, `_b`, `_cl`) | needs a quad: a fragment case defines the four lanes' coordinates | `T` |

Only a linear `SW_MODE` is modelled; a tiled T# is `Unimplemented("tiled T#")`
(a console tiling mode is not public, and the scout found the same for PC
hardware, section 9). Compression metadata words must be zero. The first
sampler slice (RT1) covers fetches and explicit-LOD forms (`_l`, `_lz`), which
need no derivatives; implicit-LOD forms follow with the fragment stage.

### 5.11 Exports, interpolation and stages

An `exp` appends to the export log: the target (MRT 0-7, `mrtz`, `null`,
position 0-3, parameters, primitive), the enable mask, `COMPR`, `VM`, `DONE`,
the lane, and the four dwords as written (a compressed export holds two halves
per dword). The interpreter does not reinterpret them: a position is four
floats, a parameter is four dwords, and the primitive word's layout is the
caller's convention (RFC 0014 O1) applied by whoever compares.

`v_interp_p1_f32`, `v_interp_p2_f32`, `v_interp_mov_f32` and the f16 forms
evaluate section 10.4.2's formula over `P0`, `P10`, `P20` the case provides per
attribute and channel, and the `I`, `J` VGPRs the case provides per lane. A
fragment case therefore defines both; the *emitted* module reads the
rasterizer's interpolant, so a graphics differential is restricted to what the
rasterizer makes exact: constant attributes, `Flat`, and dyadic vectors on a
power-of-two grid (RFC 0015 section 12.2 is the model). The interpreter is the
oracle for the arithmetic after the interpolant, not for the interpolant.

Mesh stages (`ms_6_6`, RFC 0014): a group of 128 lanes (four wave32 or two
wave64), `s_barrier` and LDS as above, a lane exports vertex `n` and primitive
`n` through `exp pos`, `exp param` and `exp prim`; the interpreter's output is
the export log per lane. A device cannot read a mesh output back, so the
differential compares a rasterised result: the harness draws the group's
triangles with flat per-primitive colours on a small grid whose vertices are
dyadic and away from edges, and compares each pixel with a CPU point-in-triangle
of the interpreter's triangles at pixel centres (Vulkan's rasterization rules
are exact for centres away from an edge; RFC 0014 section 12.1's slice proofs
are the model). This is RM1 and its details are open (OD-5).

### 5.12 `s_waitcnt` and strict mode

By default an instruction completes when it issues, which is what the
translator assumes (it drops `s_waitcnt`). Strict mode models the four counters
of section 4.4: a load increments its counter and its destination is *in
flight*; `s_waitcnt` decrements the model's pending set up to the stated bound;
a read or an overwrite of an in-flight destination is `Invalid(missing-wait)`,
and a scalar-memory read destination is in flight until `lgkmcnt(0)` (the guide:
"only S_WAITCNT 0 is the only legitimate value"). Strict mode is the one check
that can see a missing wait. It is on for hand cases in CI; on a local capture
it is a consistency check of the interpreter (compiler output is correct, so a
`missing-wait` there is an interpreter bug), reported and not gating.

### 5.13 Outcomes inside the interpreter

| Outcome | Meaning |
|---|---|
| `Done(state)` | `s_endpgm` reached with every compared byte defined |
| `Unimplemented { encoding, number }` | an opcode or form no record covers; never a pass |
| `Invalid(kind)` | the program or case is outside the defined behaviour: undefined output, address or branch; missing wait (strict); DPP on a forbidden opcode; a race, an order-dependent atomic history, or an atomic return that reaches an address, an atomic operand or a control decision; a deadlock; an instruction the guide marks illegal |
| `Fault(kind)` | an access outside every region; a memory violation |
| `Limit` | a step limit (default 10^7 instructions per wave) |

### 5.14 Scope per slice

Compute first (D14). Each row says what the slice's interpreter adds and what
runs through it; the sizes are in section 12.

| Slice | Interpreter adds | Runs |
|---|---|---|
| RI1 | fetch, decode, state, MODE, SOP1/2/K/C/P, branches, `s_endpgm`, strict-mode counters | the scalar programs of `scc` (the words already in the repository) |
| RI2 | VOP1/2/C/3, inline constants, literals, modifiers, wave32 and wave64 EXEC/VCC, `v_cmpx`, float library, transcendental records with the guide's examples | `alu`, `alu2`, `fidelity`, `select`, `branches`, `execguard` programs |
| RI3 | memory regions, SMEM, MUBUF/MTBUF, global/flat/scratch, V# decode, range checks, integer atomics | `global`, `descriptor`, `smem`, `cbuffer`, `mubuf`, `execmem` programs |
| RI4 | LDS, `DS`, barrier, workgroup of waves, DPP16/DPP8, `v_readlane`, `v_mbcnt`, `ds_swizzle`, `ds_bpermute` | `lds`, `ldsatomics`, `dpp`, `waveops`, `execwave` programs |
| RI5 | f16, packed math, SDWA, 64-bit, sub-dword memory, `v_fma_mix` | `alu2`, `scc` (wide), `mubuf --tbuffer` programs |
| RT1 | T#/S# decode, texel fetch, explicit-LOD sampling, the sampler model | `texload`, `texstore`, `texsample` programs |
| RG1 | exports, interpolation, WQM, fragment lanes with `I`/`J` | `gfxstage` programs; RFC 0015's oracle moves here |
| RM1 | the mesh group and its rasterised comparison | RFC 0014 S8 programs |

## 6. The case

### 6.1 What a case is

A case is a program, the state a launch gives it, the resources it touches, and
what to compare afterwards. It is one description both executors consume: the
interpreter builds its initial state from it, the emitter leg derives the `Io`
and the root bindings the emitted module needs, and the device executor
creates the host resources.

```text
Case {
  name, origin,                        // hand | local
  wave: 32 | 64, local_size: [x, y, z], groups: [x, y, z],
  vgprs, lds_bytes, scratch_bytes, mode: u32, variant: [(slot, reading)],
  code: bytes,
  sgprs: [(index, Value)], vgpr_init: [(index, LaneInit)],   // the launch state
  regions: [Region], textures: [Texture], samplers: [Sampler],
  records: [(region, offset, Record)],                        // V#, T#, S#, raw bytes
  relocs: [(region, offset, width, target_region, addend)],
  compare: [(region, offset, length, Class, element)],
  pins: [(region, offset, bytes)],                            // known answers
  allow: [(ED id, what)], expect_refusal: Option<what>,
}
```

### 6.2 Initial state

A case states everything a launch defines and nothing else (section 5.3):

- **Wave size, VGPR count, LDS bytes and scratch bytes**, the properties of a
  console's launch state that change execution. `emit_compute` takes `vgprs`
  (through `ir::build`), the local size and the LDS bytes; the case carries all
  three so the emitter leg is called with what the interpreter was.
- **`MODE`.** The register's initial value, one dword (Table 24). The emitter
  does not take it (it assumes round to nearest even and denormals allowed for
  half and double; single-precision handling is the legacy-op flush and the
  driver's default). A case whose `MODE` differs from that assumption is
  comparable only for the opcodes it does not change (ED-6); the harness lists
  which.
- **User SGPRs** from index 0, in order (section 3.12.2), each a constant, a
  relocation (a pointer to a region) or a record's address.
- **System SGPRs and VGPRs** a compute launch defines: the `threadgroup_id`
  registers the case enables, and `v0`, `v1`, `v2` as the thread id in the group
  per lane (the guide's compute initial state, section 3.12.2, p. 25).
- **`EXEC`.** `(1 << W) - 1` for a full wave; a partial last wave starts with
  the lanes the workgroup has.

### 6.3 Resources, relocation and the byte-identity table

A region's base address is an executor's choice. The interpreter assigns
arbitrary non-overlapping bases (it sets the high bits so a 32-bit truncation
is caught); the device executor allocates buffers and learns their device
addresses. A pointer in the case is therefore never a number: it is a
relocation `(region, offset, width, target, addend)`, resolved by each executor
when it builds memory. Two consequences.

- **An output may not depend on an address.** If a program stores a pointer, a
  pointer difference, a pointer's low dword, a pointer plus an offset or
  anything else derived from a base, the two executors write different bytes by
  construction, and a search of the output for a whole base value would miss
  most of these. So the interpreter tracks address dependence as a taint, with
  the propagation rules of section 5.9 (one analysis, three labels: *order*,
  *address* and, in section 7.2, *denormal*). Sources are every relocated value: a relocation in a user SGPR, the
  base-address field of a V#, T# or heap record (each such dword in memory starts
  tainted), and any value loaded from a tainted dword. The taint propagates
  through ALU, cross-lane operations, `EXEC`/`VCC`/`SCC` selection, stores and
  loads exactly as in section 5.9, and a partial-width access taints the dword
  it touches. Using a tainted value *as* an address is the normal case and
  neither taints the loaded data nor rejects the case. The sinks are: a tainted
  value (or a byte of a tainted dword) written to a compared region makes those
  bytes `X("address")` automatically, listed in the report; and a tainted value
  that decides control flow, `EXEC` or a lane mask (a pointer compared with a
  constant, an alignment test, a branch on a base bit) makes the case
  `Invalid(address)`, because the executed path differs by executor. A case may
  also name `X("address")` itself for bytes the analysis cannot see. The
  validator's scan of compared regions for the interpreter's own bases stays as a
  cross-check: a base found verbatim in a byte the taint left clean is a defect
  in the analysis and fails the interpreter's own test, not the case.
- **Regions are compared by content.** A compared region is a byte range, an
  element width and a class.

The record bytes in memory are *not* identical across executors, and the table
says exactly where:

| Record | Interpreter's bytes | Device's bytes | Why |
|---|---|---|---|
| V# | console layout (Table 37), base address relocated into an interpreter region | the same layout, base address relocated to the buffer's device address (RFC 0004, RFC 0008 section 4) | the shader decodes a V# and dereferences its address in both |
| T# | console layout (Table 45), base address relocated to the texture's byte image | the *translated* T# (RFC 0005 section 4.2): word 0 becomes the image-array slot and the base address's high byte becomes zero; every other word is the console's | a Vulkan shader cannot use a console address; the translation is the host's, and it is part of what the device leg tests |
| S# | console layout (Table 46) | the translated S#: word 0 becomes the sampler-array slot, words 1-3 as written | the sampler state is host state |
| heap records | the console layout in a region | RFC 0008 section 4's records (32 and 16 bytes) | as above |

The interpreter's records come from an encoder written from Tables 37, 45 and
46 (not from `texture::image_words_shaped`, which builds the translated form).
The device's come from the host's writer (`write_descriptors`), driven by the
case's *neutral* resources: a `Texture` (dimension, format, extent, texels), a
`Sampler` (`SamplerDesc`), a buffer region. For a local capture, which holds
console records as raw bytes, a decoder derives the neutral resource, and a
check `encode(decode(raw)) == raw` rejects a capture the decoder does not
understand. The decision (D7) is that the *neutral* description is the case's
primary form for hand cases and the *raw* records are primary for captures.

### 6.4 Lane order and the wave

Per-lane comparison needs lane `i` of the interpreter to be invocation `i` of
the device. The harness does not assume Vulkan gives that. The compute programs
the repository has address their outputs by thread id (`v0`, the local
invocation id), so a lane-local case compares the same bytes whatever lane
runs which thread. A **wave-state case** (ballot, `v_readlane`, DPP,
`v_mbcnt`, a partial wave) depends on the mapping, and runs only when:

1. the device's wave width equals the case's `wave` (the host already refuses a
   module whose exact width the device cannot run, RFC 0006), and
2. the case's `local_size` is exactly one wave, or a *lane probe* has passed on
   this device: a fixed program that stores `SubgroupLocalInvocationId` (through
   `v_mbcnt_lo_u32_b32`) and the local id and checks that `lane == tid % W`
   and the subgroup is `tid / W`. A device that fails the probe runs
   single-wave wave-state cases only.

RFC 0006 section 3 fixes that bit `i` of a ballot is invocation `i`; the probe
is the readback that holds the rest.

## 7. The differential harness

### 7.1 Executors and legs

```text
trait Executor { fn name(&self) -> &str; fn run(&mut self, case: &Case) -> Outcome; }
```

| Executor | Where | What it runs |
|---|---|---|
| `Interp` | `gfx10-ref::interp` | the machine code, from the case |
| `SpirvExec` | `gfx10-ref::spirv_exec` | the emitted module in a CPU SPIR-V interpreter (the shared form of the five test interpreters) |
| `Device` | `gantry-host::oracle` | the emitted module on a Vulkan device, through the host's real pipeline, descriptor and heap paths |
| `Hardware` | outside the repository (section 9) | the machine code on a real GFX10.3 part |

The harness compares any two. The pairs that matter:

- **Device-free leg: `Interp` against `SpirvExec`.** `cargo test`, Linux, no
  GPU. It tells whether the emitted module computes what the ISA says (modulo
  what a CPU executor of SPIR-V can model, which excludes a driver's
  precision).
- **Device leg: `Interp` against `Device`.** The demos' `--oracle` flag, on
  AMD RX 7900 XT/XTX (RDNA3) with `--validation` and on lavapipe from
  `scripts/linux-validation.sh`. It adds the driver's real arithmetic, the
  host's descriptor translation and the validation layer.
- **`SpirvExec` against `Device`** shows where a driver departs from the
  module's own semantics (a denormal, a NaN, a transcendental).
- **`Interp` against `Hardware`** is the interpreter's own check (section 9).

The device leg is a flag on existing bins (`alu --oracle`, `scc --oracle`,
`smem --oracle`, and so on, one bin per migrated family, section 10), never a
new bin. A bin's `--oracle` mode loads the family's cases from `gfx10-ref`
(section 10), runs them through `Device` and `Interp`, prints one
`device: ... |` line with the counts per outcome, and exits non-zero on a
`FAIL`.

### 7.2 Comparison classes

A compared range names its element width and its class. The classes, from
strictest:

| Class | Accept when | Used for |
|---|---|---|
| `E` | the bytes are equal | integer, logic, moves, compares, address arithmetic, and every float operation the guide and Vulkan both make correctly rounded (`v_add_f32`, `v_sub_f32`, `v_mul_f32`, `v_fma_f32`, f16 converts), under default MODE |
| `N` | equal, or both elements are NaN (any payload, any sign) | an operation that can produce a NaN; the guide's own examples print one payload (`0xffc00000`) and Vulkan promises none |
| `D` | equal, or one element is the signed zero of the other's sign and the other is a denormal of that sign (a flush to zero on one side only); two different denormals are not accepted | an operation whose *result* is flushed on one side: the denormal handling of the ISA's MODE against a driver's default (ED-5). It does not cover a flushed *operand*, which section 7.2's operand rule handles |
| `U(n)` | `|d - exact|` is at most `n` ULP of `exact`, `exact` being the interpreter's wide result, with `D`'s flush rule (equal, or a denormal against the zero of its sign) | a transcendental or reciprocal, `n` from the table in section 7.3 |
| `A(e)` | `|d - exact| <= e` | `sin`, `cos`, and `log2` near 1 |
| `T` | the sampler tolerance of section 5.10, per channel | filtered sampling |
| `X(reason)` | not compared; listed in the report | an output the case cannot compare (an address, an undefined byte) |

The CPU-device exception is the one the repository already carries (CONTRIBUTING.md,
the lavapipe unorm8 entry; `Physical::software` in `bin/formats.rs`): lavapipe
converts a unorm8 byte `k` to float as `k * (1/255)`, which can be one ULP away
from the correctly rounded `k / 255`. On a device whose type is CPU, a
normalized-format fetch or point sample is accepted at one ULP, and only when
the value still converts back to the same byte. The interpreter's own result
stays exact, and the three discrete devices stay bit-exact. The exception is
named per range in the case (`E(cpu-unorm8)`), not a global relaxation of `E`.
The same table of exceptions is where any later device quirk is recorded,
each with the issue that shows it.

A tolerance holds only for the value it was granted for. Every class that
accepts a difference (`D`, `U(n)`, `A(e)`, `T`, `E(cpu-unorm8)`, and the others
the exception table adds) makes the elements it covers a source of the section
5.9 taint, with a fourth label, *approximate*; the denormal label below is the same
rule, its *flushable* strength being *direct*. A value from such a source is *direct* while it only
moves (a move, a store, a load, a lane permute, a select between values) and
reaches a compared region unchanged, where its own class applies. Any other
consumer, an integer or bit operation, a compare, a conversion, or a float
operation that is not itself the class's operation, makes the result *derived*:
a derived element written to a compared region is
`X("approximate")` automatically, and a derived value used as an address, an
atomic operand or a control decision makes the case `Invalid(approximate)`. So
a shader that fetches a UNORM8 byte on lavapipe and stores whether its bits equal
`0x3c40c0c1` (the correctly rounded value of byte 3) is not compared: the
documented device result is `0x3c40c0c2`, and the integer 0 or 1 it would
produce is not covered by a one-ULP range tolerance. On a device whose type
does not carry a source's exception (the discrete devices for
`E(cpu-unorm8)`) the element is bit-exact and not a source on that device. The
analysis over-approximates: it can exclude an element the device would have
matched, which costs coverage and never a false translator divergence. A case
that wants the element compared keeps the tolerant value out of integer and
control use.

`D` compares final results only, and a flush of an *operand* changes a result
by more than a flush of the result: with `FP_DENORM` preserving denormals,
`v_mul_f32(0x00400000, 0x7f000000)` is `1.0` in the interpreter and `0.0` on a
device that flushes the first operand, and neither value is a denormal, so no
result comparison accepts the pair. The translator has no denormal-preservation
execution mode for ordinary f32 operations (CONTRIBUTING.md, "Known fidelity gaps";
ED-5), so such a case has no defined device result to compare, and the harness
does not model the permitted alternatives. It leaves them unverified instead,
with the taint of section 5.9 carrying a third label, *denormal*. The source is
any float operation (f32, and f16 or f64 where the device does not preserve
them) that consumes a subnormal source element after its modifiers, under a
MODE that preserves denormals for it: its result lane is tainted, and the
taint propagates as in section 5.9. A float operation whose *result* is
subnormal under such a MODE is also a source, because the device may have
flushed that result and a consumer can turn the difference into unequal normal
values: `v_mul_f32(0x00800000, 0x3f000000)` is `0x00400000` in the interpreter
and may be zero on the device, and `v_add_nc_u32` of `0x3f800000` to those bits
gives `0x3fc00000` against `0x3f800000`, neither of them subnormal. The label
has two strengths. A subnormal result is *flushable*, and a flushable value
stays flushable through the operations that only move it (a move, a store, a
load, a lane permute, a select between values), where `D` is exactly the right
comparison. Any other consumer, whether an integer or bit operation, a
conversion, a compare, or a float operation taking it as an operand, makes the
result *derived*, whatever its value looks like. A tainted element written to a
compared region is compared with `D` when it is flushable and is
`X("denormal-operand")` automatically, listed in the report, when it is
derived; a tainted value used as an address, an atomic operand or a control
decision (a compare feeding a branch included) makes the case
`Invalid(denormal-operand)`. An element whose operands are all normal, zero,
infinite or NaN and whose result is not subnormal is not tainted. A subnormal
produced by the device's flush and consumed by a later operation is caught at
that operation, because the interpreter's unflushed value is the one it tracks. The author who wants the flushed-operand
behaviour compared writes the case under a MODE that flushes (`FP_DENORM = 0`),
where the interpreter and the device agree.

`E`, `N` and `D` combine (`E|N`, `E|D`) because an operation can produce both
a NaN and a denormal. A case states the class per range; a range with no class
is `E`.

### 7.3 The tolerance of a transcendental

There are two bounds and they bound different things. The ISA bound (AMD's
guide) bounds the *console hardware's* result against the infinitely precise
one. The Vulkan bound bounds the *device's* result of the emitted module
against the same value. The interpreter returns `exact` (and its own result,
within 0.5 ULP of it). A device value `d` is accepted when it is inside
Vulkan's bound of `exact`; a hardware value `h` is accepted when it is inside
the ISA's bound of `exact`; and the divergence between the two oracles is
`|d - h|`, which the report prints and the gate does not use. The relation is
never "the sum of the two bounds" for the gate: the gate asks whether the
emitted module is as good as Vulkan promises, which is what a conformant device
delivers.

| Opcode | Emitted as | ISA bound (guide) | Vulkan bound (class) |
|---|---|---|---|
| `v_add_f32`, `v_sub_f32`, `v_mul_f32` | `OpFAdd`, `OpFSub`, `OpFMul` | 0.5 ULP, denormals supported (p. 131) | correctly rounded: `E` (with `D` where MODE is not the driver's) |
| `v_fma_f32`, `v_fmac_f32` | `Fma` | 0.5 ULP (p. 169) | GLSL.std.450's `fma` is "inherited from `OpFMul` followed by `OpFAdd`" (the core `OpFmaKHR` is correctly rounded), so a device may round the product first: class `E` when the product is exact (the repository's `alu` case, 2*4+2, is), otherwise `A(e)` with `e = 0.5 ulp(a*b) + 0.5 ulp(result)` computed per element; a ULP bound on the result alone would be wrong under cancellation |
| `v_exp_f32` | `Exp2` | 1 ULP, denormals flushed (p. 141) | `3 + 2*|x|` ULP: `U(3 + 2|x|)` |
| `v_log_f32` | `Log2` | 1 ULP, denormals flushed (p. 141) | 3 ULP outside `[0.5, 2.0]`, absolute `2^-21` inside: `U(3)` or `A(2^-21)` |
| `v_rcp_f32` | `1.0 / x` | 1 ULP, flushed (p. 141) | `OpFDiv`: 2.5 ULP for `|y|` in `[2^-126, 2^126]`: `U(2.5)` |
| `v_rsq_f32` | `InverseSqrt` | 1 ULP, flushed (p. 142) | 2 ULP: `U(2)` |
| `v_sqrt_f32` | `Sqrt` | 1 ULP, flushed (p. 142) | "inherited from `1.0 / inversesqrt()`": the composition of the two rows above (about 2 + 2.5 ULP); the case states the number it uses and the report prints the observation |
| `v_sin_f32`, `v_cos_f32` | revolution reduction then `Sin`/`Cos` | **none stated** (A-1) | absolute `2^-11` inside `[-pi, pi]`: `A(2^-11)`; the emitter's reduction keeps the argument in `[0, pi/2]` |
| `v_cvt_f16_f32`, `v_cvt_f32_f16` | integer conversion | 0.5 ULP, 0 ULP (p. 138) | `E` (the emitter does it in integers) |

The `|x|` in `exp` is the argument, so a case's `U(n)` is computed per element.
Where the table says `U(n)` the harness computes `exact` from the case's inputs
with the interpreter's wide library, so no tolerance is a guess about the value.

### 7.4 What the translator may do differently on purpose

The interpreter follows the guide. The translator has choices it made for
portable SPIR-V and the host, recorded across CONTRIBUTING.md and RFCs 0004-0015. A
case that exercises one carries an `allow` entry naming it and the byte it
covers; the harness fails a difference the entry does not cover and fails an
entry that covered nothing (so the table cannot rot).

| # | Difference | Interpreter (the guide) | Translator | Source |
|---:|---|---|---|---|
| ED-1 | NaN payload and sign | the guide's examples (`0xffc00000`), else canonical quiet NaN | any NaN; f16 NaN canonicalised to `0x7E00`; without `SignedZeroInfNanPreserve` a NaN operand may be assumed absent | section 3.1, CONTRIBUTING.md "NaN results", Vulkan precision rules; class `N` |
| ED-2 | `v_sin_f32`/`v_cos_f32` | no stated accuracy | `Sin`/`Cos` after reduction, absolute error `2^-11` | CONTRIBUTING.md "Known fidelity gaps"; class `A` |
| ED-3 | an out-of-range scalar load | the destination keeps its contents (p. 54) | reads zero per dword | RFC 0004 S5b, RFC 0013 D4, D8; the case pre-loads the destination with zero, or allows |
| ED-4 | DPP with `FI = 1` in a partial wave, and other shapes the emitter refuses | defined | refused by name | CONTRIBUTING.md DPP; an `expect_refusal` entry, outcome `REFUSED`, section 7.5 |
| ED-5 | denormals | MODE decides; `exp`, `log`, `rcp`, `rsq`, `sqrt` always flush | the driver's default, and no `DenormPreserve` execution mode | CONTRIBUTING.md; class `D` for a flushed result, the operand rule of section 7.2 (`X("denormal-operand")`) for a flushed operand |
| ED-6 | `MODE` writes and non-default MODE | state | assumed constant; `s_setreg` of MODE is refused (`s_setreg_imm32_b32`) | census blocker 10; `expect_refusal` |
| ED-7 | whole-mask EXEC and VCC as integers | state | per-lane booleans and ballots; raw dword access refused | RFC 0006, CONTRIBUTING.md invariants; `expect_refusal` |
| ED-8 | out-of-range heap index | reads the bytes the program names | the zero record | RFC 0013 D8; the case sets the heap so the index is in range, or allows |
| ED-9 | T# and S# words the translation rewrites | console layout | translated layout (section 6.3) | RFC 0005 section 4.2; a case compares texel values, not record words |

A new departure is a row in this table in the slice that introduces it; the
interpreter never changes.

### 7.5 Outcomes

| Interpreter | Emitter and device | Outcome |
|---|---|---|
| `Done` | emitted, validated, every compared range within its class | `PASS` |
| `Done` | emitted, a range outside its class (or an `allow` that covered nothing) | `FAIL: divergence`, with region, offset, lane, both values, class, `exact` |
| `Done` | `ShaderError::Unsupported { what }`, case has `expect_refusal what` | `REFUSED` (not a pass, not a fail; counted) |
| `Done` | `Unsupported` with no or a different `expect_refusal` | `FAIL: refusal` |
| `Done` | emitted but `spirv-val` or the validation layer reports an error | `FAIL: invalid module` |
| `Unimplemented` | any | `UNVERIFIED` (never a pass; listed with the opcode) |
| `Invalid(kind)` | any | `INVALID` (the case is wrong or outside defined behaviour) |
| `Fault` | any | `INVALID` |
| any | a device feature the case needs is missing | `SKIPPED:` line naming the feature, as the other demos print |

A `REFUSED` case whose `what` the emitter later stops raising becomes a
`FAIL: refusal` until its entry is removed and the case is promoted: the
refusal manifest is the migration of the project's "every refused shape must
assert its `Unsupported { what }`" into the same harness.

A divergence is not a verdict about who is wrong (section 7.6).

### 7.6 Adjudication, and what a differential cannot catch

When the interpreter and the device disagree, neither wins by default (D15).
The procedure is the guide's: find the sentence, cite the page. If the guide
decides, the loser is fixed in the same PR with a test that fails before the fix
(the project's rule for review findings). If the guide is silent, the case is
tagged `pending`, excluded from the gate and listed in the report, and the
question is a row in section 13; the hardware oracle (section 9) is the tool
that settles it for the PC part.

Two classes of error remain invisible, and the RFC says so rather than hide
them:

- **A shared convention.** Anything both sides take from the decoder or a
  caller's convention rather than from the guide (the primitive-export word,
  the group-id flattening, the interpretation of a user SGPR) agrees by
  construction. RFC 0014's open items O1 and O2 are the examples, and the
  independent source they call for is not something this RFC supplies.
- **An author's misreading made twice.** A person who reads a page wrongly
  writes the wrong interpreter record and the wrong lowering. The checks
  against that are the guide's own examples, a second reviewer of the record
  table, and, in the future, the hardware oracle. They reduce it; they do not
  remove it (R-1).

### 7.7 Reports

A run prints a line per case in a text log and a summary line per family:
`oracle: <family> | pass N | fail N | refused N | unverified N | invalid N |
skipped N | max ULP <op> <value>`. For a transcendental the report prints the
largest observed ULP error against `exact` per op and device, next to the
bound. That number is evidence for the register (A-1) and for a future tighter
class, and it is not a gate.

## 8. The capture format

### 8.1 What it is for, and what it is not

A *capture* is a draw's or dispatch's inputs as a console submitted them: the
program, the user SGPRs, the descriptors and the buffers they name. Running a
capture through both executors answers a question hand-encoded programs cannot:
does the translator agree with the ISA on the programs that exist? The census
answered "does it translate"; this answers "is it right".

The repository never holds one. The format is defined here so a local runner
and the in-repository validator agree on it, and so a hand-encoded case is
written in the same form as the captures it stands for.

It is **not** the `HostGpu` trace. The trace (`gantry_host_api::trace`) is
"a synthetic script with logical ids ... never recorded from a title"
(CONTRIBUTING.md). A case is a different object with a different schema, is never
read by `TracePlayer`, never written by `RecordingHost`, and has no conversion
to or from a trace. Keeping them apart is what lets the trace keep its
invariant.

### 8.2 The format, `case v1`

Line-oriented text in the trace's style: hand-written reader and writer, no
serde, a line is a keyword and its fields, `#` begins a comment, an unknown
keyword is an error. A schema change is a new version.

```text
case v1
origin hand
name scalar-add-carry-store
wave 32
local 32 1 1
groups 1 1 1
vgprs 8
lds 0
mode 0x000000f0
region out size 128 zero
sgpr 0 ptr out 0                  # s[0:1] = the address of region out
sgpr 2 u32 7
sgpr 3 u32 0xffffffff
vgpr 0 tid                        # v0 = the local thread id per lane
code 80040302 7e000204 7e020280 dc708000 00000001 bf810000
text s_add_u32 s4, s2, s3 ; v_mov_b32 v0, s4 ; v_mov_b32 v1, 0 ;
text global_store_dword v1, v0, s[0:1] ; s_endpgm
compare out 0 4 u32 E             # region, offset, length, element, class
pin out 0 u32 6                   # the answer, from the guide: 7 + 0xffffffff = 6, carry out
```

The record and resource lines, in the same style:

```text
region <id> size <bytes> [align <n>] ( zero | hex <bytes> | pattern xorshift32 <seed> | sha256 <hex> )
bytes <region> <offset> hex <bytes>
reloc <region> <offset> width <4|8> -> <region> <addend>
put vsharp <region> <offset> base <region> <addend> stride <n> records <n> oob <0..3> dst_sel <xyzw> format <n>
put tsharp <region> <offset> texture <id>
put ssharp <region> <offset> sampler <id>
texture <id> <1d|2d|3d|cube|...> <format> <w> <h> <d> <mips> ( hex <bytes> | pattern ... )
sampler <id> filter <point|linear> address <clamp|repeat|mirror|border> [lod ...] [compare ...]
variant <slot> <reading>
allow ED-<n> <region> <offset> <length>
expect_refusal "<what>"
```

`code` holds the machine words (hex dwords); `text` is the disassembly the
validator checks against `Instruction::text` and against the interpreter's own
(section 4.1). `pin` is an a-priori answer, from the guide, which the
*interpreter* must produce: it is the interpreter's own known-answer test and
the harness's check that `compare` ranges are what the author meant. The
interpreter, not the case, supplies the expected value for the differential.

The worked example is real: the words decode, with the repository's decoder, to
`s_add_u32 s4, s2, s3`, `v_mov_b32 v0, s4`, `v_mov_b32 v1, 0`,
`global_store_dword v1, v0, s[0:1]` and `s_endpgm`, and the value stored
(`7 + 0xffffffff` modulo 2^32, with SCC set by the carry) is 6.

### 8.3 Relocation

A pointer in a capture is an absolute console address. The capture tool (outside
this repository) maps each captured memory range to a region and writes each
address field as a `reloc`. The validator checks that no compared or
record-bearing region holds an address-like dword pair (a 48-bit value inside
any region's former address window, which the capture's header records as a
`window` line) that is not covered by a `reloc`. That check is best-effort, so
a capture that fails it is not run.

### 8.4 Keeping captures out

"Captures stay local" is a rule with three mechanisms.

1. **The `origin` line.** A case says `hand` or `local`. A `local` case is
   parsed only from the directory `GANTRY_CASES_LOCAL` names, which is never
   inside the repository's tree.
2. **A test in `gfx10-ref`.** It walks the crate's `cases/` directory, fails any
   file whose `origin` is not `hand`, fails a case larger than a bound (64 KiB
   of region data: a hand-encoded program is a few dozen words), and fails a
   directory with any other file extension. CI runs it.
3. **The privacy scan.** `tools/privacy_scan.py` is the repository's scan for
   data that must not go public; teaching it the `case v1` header (a tracked
   file outside `cases/` that begins `case v1`, or any `origin local`) is a
   change to `tools/`, which needs the owner's approval. It is OD-2, and the
   design does not depend on it: mechanism 2 already fails the build.

A local run is the example `gfx10-ref/examples/run_cases.rs` (an example, not a
demo binary: `crates/gantry-host/src/bin/` gains nothing). It prints shape
only: the outcome counts, the histogram of the first divergent opcode name
(`UNVERIFIED` opcodes, which is also the interpreter's coverage backlog ranked
by frequency), the histogram of refusal names, and the largest ULP error per op.
It prints no path, no hash, no byte, no name, and refers to a capture by its
ordinal in the run. That is the census's own reporting rule.

## 9. Real hardware as a second oracle

### 9.1 What it would be

The interpreter is written from the guide, by people, and so shares their
misreadings (R-1). A part that executes the console's instruction set is the
only check that does not. A feasibility scout (a local investigation, its
findings summarised here and not re-verified in this change) asked whether raw
GFX10.3 machine code can be run on an RDNA2-family integrated GPU on the dev
machine. The verdict, in its own words: **viable with caveats, compute only**.

### 9.2 The routes

| Route | What it is | Scout's view |
|---|---|---|
| A. A vendor compute runtime loading a hand-built code object | assemble the case's words into an HSA code object with a generated kernel descriptor and prologue; launch; read back | recommended. The toolchain half was exercised (a code object assembled, linked and inspected); the device half was not run |
| B. OpenCL on the same driver stack | the same code object through `clCreateProgramWithBinary` | the fallback, with the better version match between runtime and kernel driver |
| C. Vulkan with the driver's developer settings for pipeline replacement | replace a pipeline's ISA by hash | speculative: undocumented, retail support unverified; it would reach graphics stages |
| D. `VK_AMD_shader_info` | read the driver's own ISA for a module | read-only; no input path |
| E. Wrappers over A | no new capability | no gain |
| F. WSL2 | the GPU is paravirtualised there | not viable for this part |
| G. Bare-metal Linux, raw PM4 | write the user-data registers and dispatch directly | the most faithful route (console-style user SGPRs with no shim, exact `rsrc` bits, graphics state); out-of-band: a separate boot |

### 9.3 What it can cover, what it cannot, and the encoding caveat

**Compute only** on route A: SALU and VALU semantics including the float mode,
NaN and denormal behaviour; SCC, VCC, EXEC; SMEM, MUBUF and global memory; V#
bounds and `OOB_SELECT`; LDS and DS atomics; DPP, swizzle and permute; wave32
and wave64 masks; `s_barrier`; atomics; MIMG load, store, sample and gather
with hand-built T# and S# (explicit-LOD forms are the safe ones) and the
hardware sampler's own filtering. It cannot cover vertex, pixel, geometry or
primitive-shader inputs, interpolation (`v_interp_*` needs the parameter
cache that only graphics sets up), `exp` exports and MRT formats,
rasterisation, helper lanes, depth, stencil and blend, vertex fetch, GDS, GWS
and ordered counters, or console tiling and compression. Those need routes C or
G.

The route needs a shim: HSA exposes a fixed user-SGPR set, so a generated
prologue (a handful of instructions) must copy the kernarg pointer, move the
workgroup ids to the positions the console code expects and load the user data
from the kernarg buffer into `s[0:N-1]` before falling into the case's words.
The kernel descriptor must copy the console launch's wave size, `MODE`
(IEEE mode, DX10 clamp, denormal and round modes), LDS size and register
counts, or every NaN, min/max and denormal comparison is meaningless. Linear
`SW_MODE` T# only.

**Caveats the scout recorded**, as reported:

- The part's target is not on the vendor's list of supported compute targets, and the
  driver for the part and the compute runtime it would load are of different
  vintages. Whether the device enumerates at all is the first go/no-go step,
  which needs the GPU free.
- A faulting raw shader can reset the adapter, and possibly the displays on it.
- The runtime opens every adapter unless told otherwise, so it collides with
  the one-GPU-process rule: the process is a GPU process and takes the machine's
  heavy lock.
- Scratch, GDS/GWS and trap handlers are hard or impossible to shim.
- **The encodings.** The part decodes the unfused legacy multiply-add family as
  the guide says RDNA2 does (the fused `v_fmac_legacy_f32`, `v_fma_legacy_f32`),
  and rejects `v_mac_f32`, `v_madmk_f32`, `v_madak_f32` and `v_mad_f32`. A
  shape-only check of the synthetic suite found console code using exactly those
  rejected slots, in 8,628 of the 26,503 records (tens of thousands of
  instructions of the 44.4 million counted): so the console's instruction set is
  a hybrid, with GFX10.1-style encodings for that family beside GFX10.3-era
  instructions. The repository's opcode table and unfused lowering follow the
  console's use, not the guide (section 3.1, item 3).

The last point decides how the hardware oracle is used, because it shows the
failure the design guards against from the other side. A PC part is
authoritative only where its encodings agree with the console's. For a
contested slot it would execute a different instruction (or reject the word),
and a divergence there is not a translator bug. So every opcode record carries
its `Authority` (D3), and the `Hardware` executor consults it: for a
`Contested` or `ConsoleObserved` record the case is excluded from the hardware
comparison, or the harness rewrites the word to the PC reading when the case
declares a `variant`. A first case the future hardware oracle runs is one of
those slots, which settles the guide's side of A-2 for the PC part and nothing
about the console's.

### 9.4 Why it is future work here

Nothing in the repository's slices depends on hardware: the interpreter and the
device leg are the gate. Route A is out-of-repo work for any captured word (a
harness that loads a title's words must not live in a repository whose
provenance rule forbids them), so what the repository carries is the `Executor`
seam (section 7.1), the `Authority` field, and the rewrite rule. The hardware leg
for *hand-encoded* cases could live in the repository later; it needs the owner's
go on the machine's GPU use, the go/no-go step above, and the shim generator,
which the scout sized at two to four days for a compute MVP. It is slice RH1.

## 10. Migration of the existing tests

A *family* is a group of demos and tests that share an opcode area:

| Family | Demos | Tests |
|---|---|---|
| scalar and SCC | `scc` | `spirv/tests/scc.rs`, `wide.rs` |
| float and integer ALU | `alu`, `alu2`, `fidelity` | `tests/alu.rs`, `half.rs` |
| compare, select, branches, EXEC | `select`, `branches`, `execguard`, `execmem`, `execwave` | `tests/cfg.rs`, `wave.rs` |
| memory | `global`, `descriptor`, `smem`, `cbuffer`, `mubuf` | `tests/memory.rs`, `tbuffer.rs`, `heap.rs`, `root.rs` |
| LDS and cross-lane | `lds`, `ldsatomics`, `dpp`, `waveops` | `tests/lds.rs` |
| images | `texload`, `texstore`, `texsample` | `tests/image.rs` |
| graphics stages | `gfxstage` | `tests/graphics.rs`, `stage.rs` |

What migrates and how:

1. **The SPIR-V interpreters** (RI0, and #131's first deliverable). The scc
   interpreter is promoted to `gfx10_ref::spirv_exec`, one implementation that
   takes the module words and a memory image. The other copies are replaced one
   file per migration slice, each removing lines. Their tests that stay SPIR-V
   specific (an emitted shape that is the invariant) stay.
2. **The hand-computed expectation.** A test's `reference()` and a demo's
   `Want` table are replaced by the interpreter's result for the same words. The
   words move out of the Rust arrays into a `cases/<family>/*.case` file that
   both the unit test and the demo read, so the CONTRIBUTING.md invariant "hand-encoded
   shaders are duplicated" is removed for the family: one source, two readers.
   The crate exposes the family's cases as `gfx10_ref::cases::FAMILY` (an
   `include_str!` table), which is how a bin in `gantry-host` reads them.
3. **The tolerance.** A demo's `Want::{Bits, Ulp, Near}` becomes the class `E`,
   `U(n)`, `A(e)` of section 7.2 on the range it compares, with the same bound
   and the same citation (the demos already derive them from Vulkan's table, as
   `alu.rs` does for `Exp2`, `Log2` and `Sin`/`Cos`).
4. **The device proof.** The bin keeps its human-readable checks until its
   migration slice removes them; its `--oracle` mode runs the family's cases
   through `Device` and `Interp`. The `--validation` run and the `device: ... |`
   line stay.
5. **Mutation tests** (D13, #131's acceptance). `gfx10-ref` has a `mutants`
   feature: a `Mutation` enum in the interpreter (invert a carry, swap a
   `cselect` arm, flip a compare, reverse a DPP shift, drop a barrier) selected
   by the test. For each migrated family a test asserts that, with each
   relevant mutation on, at least one of the family's cases diverges. That is
   the proof the family's cases *discriminate* and are not merely passing.
6. **The refusal tests.** A test that asserts `Unsupported { what }` for a
   hand-encoded shape becomes a case with `expect_refusal`, so the refusal and
   the accepted shapes share one harness and one list.

What does not migrate: a test whose invariant is an emitted structure (a barrier
is one `OpControlBarrier`), the host's unit tests, the conformance suite and the
trace. They test things the ISA does not define.

Exact test counts are not pinned in CONTRIBUTING.md; record your test counts in the PR
body (PRs document a `Demo:` line for any `crates/` change and a `Coverage:`
line for `gfx10-spv` changes; it does not parse counts), and
`cargo test --workspace` must pass with every test passing.

**#131.** This RFC is the design #131 requires before implementation. Its
scope maps onto the slices as: the shared SPIR-V interpreter is RI0; "the
reference semantics for a new opcode ... first" is the slice convention of
section 11; "grow the reference suite across the existing emitters" is the
migration slices; "document the workflow" is each slice's CONTRIBUTING.md edit; "a
harness that can run the reference semantics against a different implementation
or branch" is the `Executor` trait, since a different implementation is another
`Executor`. The orchestrator decides whether #131 stays open as the umbrella or
closes in favour of the slice issues (OD-3).

## 11. How a slice adds an opcode

Once the interpreter exists, the convention the project's value-test rule asks for
is concrete and short:

1. Add the opcode's record to `interp` (name, `(encoding, number)`, guide section
   and page, authority) and its semantics. A self-test vector from the guide's
   own text, if it has one, goes in the interpreter's tests.
2. Write the cases: boundary operands (zero, negative zero, the extremes, a NaN,
   a denormal for a float op), an EXEC-narrowed variant, and a wave64 variant
   where the opcode is wave-sensitive.
3. Run the device-free leg. A divergence is adjudicated by section 7.6, not
   fixed on reflex.
4. Implement or fix the lowering until the cases pass, and run the demo's
   `--oracle` on AMD RX 7900 XT/XTX (RDNA3) with `--validation`.
5. Add the mutation the family lacks, if the opcode introduces a polarity the
   existing ones do not cover.

An opcode with no interpreter record has no value oracle, and its slice says
which hand-checked table it used instead (that is the present state, and the
default until a family migrates).

## 12. Slices

All slices are under 1,000 production lines and say where they split. "Production" follows
diff-size budgets: `src/` of `gfx10-ref` counts, `tests/`, `cases/` and
`examples/` do not. Sizes are estimates from the size of the artefact each
replaces or the guide section each implements.

| Slice | Content | Size (est.) | Split point |
|---|---|---:|---|
| RI0 | New crate `gfx10-ref`; `spirv_exec` promoted from `scc.rs`; `scc.rs` migrated onto it; README and architecture diagrams, `THIRD_PARTY.md` unchanged (no import) | 650 | `scc.rs`'s migration |
| RI1 | `interp`: fetch, decode, state, MODE, SOP1/2/K/C/P, branches, strict counters, defined bits; agreement tests | 950 | strict counters to RI1b |
| RI2 | VOP1/2/C/3, inline constants, literals, modifiers, wave32/64 EXEC and VCC, float library, transcendental records with the guide's vectors | 950 | `v_cmpx` and compares to RI2b |
| RD1 | `Case`, `case v1` reader and writer, validator, comparison classes, `Executor`, the device-free leg for the `scc` family; the `cases/` guard test | 900 | classes to RD1b |
| RD2 | `gantry-host::oracle` (`Device`), `--oracle` on `scc`, `scripts/linux-validation.sh` entry | 600 | |
| RI3 | memory regions, SMEM, MUBUF/MTBUF, global/flat/scratch, V# decode, range checks, atomics | 950 | MTBUF and atomics to RI3b |
| M-alu | migrate `alu`, `alu2`, `fidelity` and `tests/alu.rs` onto cases; the transcendental table of section 7.3 | 300 and negative | |
| M-mem | migrate the memory family; ED-3 | 300 and negative | |
| RI4 | LDS, DS, barrier, workgroup, DPP, `v_readlane`, `v_mbcnt`, `ds_swizzle`, `ds_bpermute`, the race check and the atomic-order taint | 950 | DPP8, the race check and the taint to RI4b |
| M-wave | migrate `lds`, `ldsatomics`, `dpp`, `waveops`, `execwave`; the lane probe | 300 and negative | |
| RI5 | f16, packed math, SDWA, 64-bit, sub-dword | 900 | SDWA to RI5b |
| RT1 | T#/S# decode and encode, texel fetch, explicit-LOD sampling, the sampler tolerance; `texload`, `texsample`, `texstore --oracle` | 900 | |
| RG1 | exports, interpolation, fragment lanes; `gfxstage --oracle`; RFC 0015's oracle moves here | 900 | |
| RM1 | the mesh group and its rasterised comparison; RFC 0014 S8 proofs | 800 | |
| RC1 | the local runner example and the shape-only report | 400 | |
| RH1 | hardware executor, when the owner allows the GPU use (section 9.4) | not sized | |

Each production slice's PR carries a `Demo:` line naming an existing bin
(`scc`, `alu`, ...) with `--device <N> --validation` and the observed readback, a
`Coverage:` line for any `gfx10-spv` file it touches (the RI slices touch none),
and `Reuses:`/`Removes:`.

**Order.** RI0, RI1, RI2, RD1 and RD2 first: they yield a working device-free
and device differential for the scalar and ALU families, which is the most
shared base. RI3 follows, because memory is what the heap roots (blocker 1) and
every compute program use. RI4 and RT1 precede RG1 and RM1 because the fragment
and mesh oracles need the group, LDS, barrier and sampler. RC1 comes once
RI2-RI4 cover enough of the synthetic suite for a run to say something (its
`UNVERIFIED` histogram is the backlog). None of these blocks an RFC 0013, 0014
or 0015 slice: those carry their own value tests, and move onto the shared
oracle when the matching slice lands (RFC 0015's CPU oracle of section 12.1 of
that RFC is RG1's first content; RFC 0013's G2 and G3 gain a heap-root program
for the interpreter at RI3).

### 12.1 How the interpreter itself is tested

An oracle that is not tested is a second opinion nobody checked.

- **The guide's functional examples.** Section 12.8's printed vectors
  (`V_EXP_F32`, `V_LOG_F32`, `V_RCP_F32`, `V_RSQ_F32`, `V_SQRT_F32`,
  `V_SIN_F32`, `V_COS_F32` and their neighbours) are transcribed by hand, with
  the page, and asserted bit for bit against the interpreter. They are the only
  vectors in the repository whose source is not the author.
- **The agreement tests** of section 4.1: lengths, encodings, fields and names
  over every case. A mismatch fails the test and is adjudicated by the guide.
- **The first differentials.** The interpreter against `SpirvExec` over the
  existing programs (the `scc` words, then `alu`) are the interpreter's first
  independent check: a divergence is a finding about one side.
- **Equivalence properties.** A lane-local program gives the same bytes in
  wave32 and wave64; a program with EXEC all ones and one with every lane in EXEC
  through a `v_cmpx` give the same bytes.
- **Mutation tests**, as in section 10, which also prove the cases discriminate.
- **A reviewer's pass over each record table** against the cited pages. The
  record carries the page precisely so this is a diff, not a re-derivation.

## 13. Ambiguity register and owner decisions

| # | What is open | Where | What this RFC does | What settles it |
|---:|---|---|---|---|
| A-1 | The accuracy of `V_SIN_F32` and `V_COS_F32` on the console: the guide states none | 3.1, 7.3 | The gate uses Vulkan's `2^-11` bound for the emitted side; the report prints the observed error | The hardware oracle's measurement, or an AMD statement |
| A-2 | Whether the console target executes the unfused legacy MAC/MAD family, in which slots, and with which semantics (the guide lists fused opcodes at `0x06` and `0x140` and nothing at `0x1f`, `0x21`, `0x141`) | 3.1, 9.3 | `Contested`/`ConsoleObserved` records and a per-case `variant`; the hardware oracle excludes those slots | A source the owner trusts for the console's table; the PC part's behaviour settles only the PC reading |
| A-3 | The adjudicating source where the guide is silent (a `GuideSilent` record) | 5.2, 7.6 | The case is `pending`; the decision is recorded in the record | A hardware measurement, or a second public source |
| A-4 | The sampler's filtering arithmetic and the tolerance of class `T` | 5.10 | Exact fetch and point sampling; bounded filtering by `2^-subTexelPrecisionBits` | The measured maximum the report prints per device, then the hardware oracle |
| A-5 | What "inactive lane" means for DPP `FI`: EXEC-off, or also a lane beyond the thread count | 3.1, 5.9 | The interpreter reads zero for an EXEC-off lane when `FI = 0` and reads the register when `FI = 1`; a partial wave's missing lanes are EXEC-off | The hardware oracle on a partial wave |
| A-6 | Whether modelling wave64 as one 64-lane operation (the guide says issued twice) can be observed | 5.1 | One operation | A program whose second half reads state the first wrote: none is known. The hardware oracle |
| A-7 | The ULP definition the guide uses (it prints "1ULP accuracy" without defining it) | 7.3 | Vulkan's definition (the minimum distance between the floating-point numbers that bracket `x`) | An AMD statement |
| A-8 | A shared-convention error neither side can see (RFC 0014 O1, O2) | 7.6 | Named | An independent source of console programs with a known rasterised result |
| A-9 | Whether a PC compute stack runs the iGPU at all | 9.3 | Future work (RH1) | The go/no-go step |
| A-10 | The lane mapping on a device (section 6.4) | 6.4 | The lane probe | The probe's readback on each device |

Owner decisions.

- **OD-1: shared or independent decode.** This RFC recommends independent
  (D2, section 4.2). The cheaper alternative shares `gfx10::decode` and `fields.rs`
  and loses the agreement tests.
- **OD-2: the privacy scan and captures.** Whether `tools/privacy_scan.py` learns
  the `case v1` rule (section 8.4, mechanism 3). The design holds without it.
- **OD-3: #131.** Whether it stays open as the umbrella of the slices here or
  closes in favour of them.
- **OD-4: the crate.** `gfx10-ref` as a new workspace crate (this RFC) or a
  module inside `gfx10-spv`. A module avoids the diagram and the edge and loses
  the dev-dependency separation, because `gfx10-spv`'s own tests would then be
  the only users and the demos could not reach it.
- **OD-5: the mesh comparison.** Whether RM1 compares through a rasterised
  grid (section 5.11) or the owner prefers a test-only debug output mode in the
  emitter, which would change the emitted module the demo then checks.
- **OD-6: the hardware oracle.** Whether and when the machine's GPU use
  and a go/no-go run are allowed (section 9.4).

## 14. Documents this change updates

Docs only: no `.rs` file changes. The README's RFC range and status table (a
row for the reference interpreter and harness); the architecture document's
RFC table; a one-line pointer in RFC 0003 (section 5, the harness it names), RFC
0014 (the open items O1 and O2, the oracle they lack) and RFC 0015 (section
12.3, the interpreter that is compute-only). CONTRIBUTING.md is not edited here: the
value-test rule and the "hand-encoded shaders are duplicated" invariant change
in the slice that makes them untrue (RI0 and the migration slices).

## 15. Deferred

- **Hazard modelling.** The wait-state rules of section 4.5 (p. 30) and the
  VALU/VMEM data hazards are not modelled. The interpreter completes a result
  when it issues, or when its counter says so in strict mode.
- **Tiled and compressed images.** Only linear `SW_MODE` (section 5.10).
- **Geometry shaders and amplification shaders.** The census has 195 geometry
  records (0.74%) and no amplification shader.
- **Ray tracing** (`image_bvh_*`, section 8.2.10). [RFC 0017](0017-ray-node-test-lowering.md) BV0–BV4 software lowering (`BvhMode::Software(BvhSpec::rdna2_public_spec())`, `BvhAddressMode`, `BvhFloatMode`, and `texload --bvh` with 2-level stack walk) has landed (`model_only=true`), while the RFC 0016 reference interpreter record (RFC 0017 section 7) lands with RI3 and RT1 (`Guide` for operand/descriptor encoding, `PublicSpec` for node layouts, `Model` / `GuideSilent` for unpinned node semantics).
- **Trap handlers, GDS, GWS, ordered counters.**
- **A self-check against a second interpreter written by someone else.** The
  hardware oracle is the practical form of it.
- **Probe insertion.** A bisecting aid that inserts a store of a chosen
  register after instruction `k` into the program, before both executors, to
  find the first divergent instruction. Cheap once the harness exists; not in the
  first slices.

## 16. Risks

| # | Risk | Mitigation |
|---:|---|---|
| R-1 | The interpreter and the emitter are written from the same page by the same kind of author, and share a misreading. | The guide's own vectors, a reviewer of the record table against the cited page, the agreement tests, and the hardware oracle as the one check that does not share a reader. This RFC claims independence of code and of layer, not of author. |
| R-2 | A case that passes proves agreement on the vectors tried, not correctness. | Cases carry boundary operands (section 11), mutation tests prove they discriminate, and the report states counts, never "verified". |
| R-3 | A tolerance wide enough to hide a bug. | Classes are per range and named, the bound's source is cited, the report prints the observed maximum so a bound that is much looser than the observation is visible. |
| R-4 | Cost: an interpreter of the instruction subset the synthetic suite uses is several thousand lines. | The slices are bounded; the `UNVERIFIED` histogram ranks the backlog by frequency; an opcode with no record keeps its present hand-checked test. |
| R-5 | Capture leakage. | Section 8.4's three mechanisms, the shape-only report, no path or hash in output. |
| R-6 | The device's lane mapping differs from the interpreter's. | Section 6.4's probe; wave-state cases run single-wave until it passes. |
| R-7 | The oracle drifts as the emitter learns shapes and the interpreter does not. | The convention of section 11: the opcode's record and cases come first; an emitter slice that adds an opcode with no record says so in its PR. |
| R-8 | The decoder agreement tests find the table wrong in many places and the work swamps the slices. | A disagreement is a finding with a page citation, fixed in the slice that finds it; the first agreement run is a count, and it is allowed to be non-zero. |
| R-9 | The device leg adds a second run of every case to the GPU time of a demo. | The cases are tiny, one dispatch each; a family's cases batch into one submission per wave size. |
| R-10 | A contested slot is settled by the PC part against the console. | The `Authority` field and the exclusion rule (section 9.3); no slot changes meaning in the interpreter without the owner. |
| R-11 | Pre-existing: `RUSTDOCFLAGS="-D warnings" cargo doc` fails on `main` with `rustdoc::redundant_explicit_links` in `crates/gantry-host-api/src/descriptor.rs`. | Not this change's to fix: a docs-only RFC does not touch it. |
