# RFC 0015 - 16-bit shader inputs, outputs and interpolation

Status: proposed. Landed with issue #300 as a design record only. Each slice in
section 13 is a separate issue that opens after this RFC merges. **F1 has
landed** (#310; section 13.2), **F2 has landed** (#315; section 13.3), **F4 has landed** (#320; section 13.4), and **F3 has landed** (#512; section 13.8). The mesh stage takes `ParamWidths` too (#330; section 13.5), a plain 4-dword export to a 16-bit row splits across two `Location`s (#363; section 13.6), and per-dword mixed-width rows & decoupled `Location` mapping have landed (#437, #471; section 13.7).

A GFX10.3 pixel program can read an interpolated attribute as two 16-bit
halves of one dword (`v_interp_p1ll_f16` followed by `v_interp_p2_f16`), and a
vertex program can write such a dword with a compressed export (two f16 values
per VGPR). `gfx10-spv` refuses both by name today (`interp f16`,
`compressed export`), and the adapter layer that feeds it refuses the
containers that flag 16-bit pixel inputs or vertex outputs before the
translator runs. This RFC settles what the translator must do instead:

- **The Vulkan form.** Whether a 16-bit interface is carried by `Float16` +
  `StorageInputOutput16` variables or by 32-bit variables with exact
  conversion, which form follows the ISA's stated semantics, and what each
  needs from the device.
- **The arithmetic.** Exactly what the three f16 interpolation opcodes compute
  (which operand is f16, the precision of the math, the rounding), from AMD's
  public guide, with the points where that text is silent named.
- **The layout and the contract.** How a row of packed halves sits in a Vulkan
  `Location`, how the vertex and pixel stages agree on it, and how it reaches
  the mesh stage of [RFC 0014](0014-mesh-shaders.md).
- **The proof.** A readback on `--device <N> --validation`, through an exact
  channel, that tells single rounding from per-step rounding, and the slice
  plan that carries it.

The decisions, in one place:

| # | Decision | Section |
|---:|---|---|
| D1 | A 16-bit interface is carried by **32-bit** interface variables with exact conversion. No module this RFC describes declares `Float16`, `StorageInputOutput16` or `Int16`, so no device feature is required and `Features` does not change. The `Float16` + `StorageInputOutput16` form (path A) is not built; its device support is measured by a demo-only mode (F4) and recorded, not relied on. | 6 |
| D2 | The semantic target is the ISA's stated arithmetic: the f16 operands widen exactly, the multiply-add accumulates in f32, the `v_interp_p1*_f16` result stays an **f32**, and `v_interp_p2_f16` rounds **once** to f16. Path B does that rounding in the shader (nearest even, one rounding, the canonical quiet NaN `0x7E00`). The interpolant itself is the rasterizer's, as for the landed 32-bit path; exactness is claimed for the rounding, the half selection, the half written, a primitive-constant attribute and the dyadic vectors of section 12, and, for vertex values whose differences are exact in f16, a bound of one f16 ulp elsewhere. Where a delta is inexact the bound is not claimed (O3). This RFC never claims a bit-exact interpolant. | 5, 6.3 |
| D3 | A **half row** is one `Location` of four 32-bit components. Component `2c + w` is half `w` (0 low, 1 high) of the row's dword `c`, for `c` in {0, 1}: four halves, the same one location and four components a 32-bit row costs. A half row never uses dwords 2 and 3. | 7.1 |
| D4 | Which rows are half rows is a caller fact, not something the module can infer, carried by a new `ParamWidths` value and two new entry points (`emit_vertex_root_with`, `emit_fragment_root_with`). `Io` and every existing entry point keep their shape (131 struct-literal sites, and the adapter's). | 7.2 |
| D5 | Vertex side: a compressed export, or a packed plain export, to a half row writes each enabled half widened by the integer `half_to_f32`, not by `UnpackHalf2x16`. A compressed export to a 32-bit row, a dword 2 or 3 of a half row and a compressed position export are refused by name. | 8 |
| D6 | Pixel side: a `v_interp_p1ll_f16` and the `v_interp_p2_f16` that completes it are one site. The p1 writes a placeholder, the p2 loads component `2c + w` of the row's `Location`, rounds once to f16 and writes the half `opsel[3]` selects, keeping the other. The pairing, the barycentric kind and the EXEC rules are the 32-bit path's. | 9 |
| D7 | `v_interp_p1lv_f16` (the VGPR-P0 form, opcode `0x343`) is refused by name (`interp p1lv`). There is no `p1lh` opcode. The census names `p1ll` only. | 9.4 |
| D8 | A modifier on an interpolation opcode (`neg`, `abs`, `omod`, `clamp`, `opsel[0..2]`) is refused, and so is a program that carries an f16 interpolation next to an `s_round_mode` or `s_denorm_mode` that is not the round-to-nearest-even, denormals-allowed setting the translator assumes. | 9.5 |
| D9 | A flat read of a half row (`v_interp_mov_f32`) was refused by name in F1 and F2 (`"interp mov on a 16-bit row"`), and landed in F3 (#512) by repacking the widened `f32` component pair into packed `(lo, hi)` `f16` bits under IEEE RNE. | 9.6, 13.8 |
| D10 | The vertex/pixel width contract is the container signature's. The caller derives both stages' `ParamWidths` from one signature, and `check_param_link` is the device-free check that rows read by the pixel stage have the width the vertex (or mesh) stage wrote. `VkHost` cannot see it (both sides are `vec4` of `f32`). | 7.3 |
| D11 | The mesh stage's `param<k>` rows are the same `Location k` rows. S8a of RFC 0014 reuses F1's export lowering; no mesh rule changes. | 10.2 |
| D12 | Lifting the adapter's own 16-bit gates is outside this repository and follows F2. The census says what that moves (section 14). | 14 |
| D13 | The proof is a CPU oracle written from the ISA text (exact rational arithmetic, one rounding), a fixed vector set in which single rounding and per-step f16 rounding give different bits, and a `R16G16B16A16Float` readback. Two tiers: exact where the vector fixes the answer away from any rounding midpoint, one f16 ulp elsewhere (for vectors whose deltas are exact in f16). | 12 |
| D14 | Four slices (F1-F4), each under 1,000 production lines, each extending `gfxstage` (flag `--f16io`) or `probe`. No new demo binary. Lavapipe runs F1-F3 from `scripts/linux-validation.sh`. | 13 |

## 1. The problem

### 1.1 The evidence

Shape-only figures from a synthetic suite of 26,503 console shader containers,
translated through an adapter layer and `gfx10-spv` at a pinned revision
(`7645b5d`), with every output `spirv-val` checked against Vulkan 1.3. 11.71%
(3,104 records) translate today. The first refusal of each record, ranked:

| Gap | Records | Share |
|---|---:|---:|
| SM 6.6 heap root parameters ([RFC 0013](0013-bindless-descriptor-heap-roots.md)) | 11,664 | 44.0% |
| Mesh-stage programs ([RFC 0014](0014-mesh-shaders.md)) | 9,282 | 35.0% |
| **16-bit pixel inputs and vertex outputs (4,797 pixel, 482 vertex)** | **5,279** | **19.9%** |
| Inline constant samplers in compute | 1,891 | 7.1% |
| Loop CFG shapes | 1,744 | 6.6% |
| Barycentric forms | 1,311 | 5.0% |
| Primitive id in vertex shaders | 915 | 3.5% |
| DPP with inactive lanes | 748 | 2.8% |
| SMEM register `soffset` | 601 | 2.3% |
| `s_setreg_imm32_b32` | 278 | 1.1% |

The 16-bit gate is an adapter-layer refusal: 39.6% of pixel programs
(`16-bit pixel inputs`, 4,797) and 21.6% of vertex programs
(`16-bit vertex outputs`, 482) carry the container's 16-bit flag, and the
adapter stops them before `gfx10-spv` is called. A second census run lifted
the four adapter-layer gates together (heap-base parameters in graphics and in
compute, 16-bit pixel inputs, 16-bit vertex outputs) and recorded the next
refusal of the 10,497 records they stop:

| Next refusal with the adapter gates lifted | Records | Share of the 10,497 |
|---|---:|---:|
| `an interpolation operand` at `v_interp_p1ll_f16` | 4,570 | 43.5% |
| `primitive id in vertex shader` | 899 | 8.6% |
| `dpp inactive lane` (lifted by #338, RFC 0007 section 6.5) | 735 | 7.0% |
| translates | 685 | 6.5% |
| `smem soffset` | 467 | 4.4% |

So the interpolation is the larger half of this gate, not an afterthought: it
is the refusal behind 4,570 records once the flag is lifted, and the vertex
export (482 records) is the smaller half. Two things the figures do not say,
and this RFC does not promise. The 10,497 mix the heap-root and the 16-bit
gates, so the census cannot split how many of the 4,570 also carry a heap root;
a record that clears this RFC's gate meets the heap-root work of RFC 0013 first
in most cases, and the post-F2 census (section 14) reports the split by name.
And no count exists of programs that read a half row flat (`v_interp_mov_f32`),
that export plain packed dwords instead of a compressed export, or that read
the half `v_interp_p2_f16` leaves untouched; sections 9.6, 8 and 9.3 refuse or
bound each by name until a run counts it.

### 1.2 Where the repository stops today

| Layer | Where | State |
|---|---|---|
| Decoder | `crates/gfx10-spv/src/gfx10/opcodes.rs`, `fields.rs` | `v_interp_p1ll_f16` (`0x342`), `v_interp_p1lv_f16` (`0x343`) and `v_interp_p2_f16` (`0x35a`) decode as VOP3. Source 0 is `Operand::Attr { index, chan, high }` (`high` is `attr_word`), source 1 the I or J VGPR, source 2 of `p2` the p1 result. `v_interp_p1ll_f16` is on the two-source list. |
| IR | `crates/gfx10-spv/src/ir.rs` | Every `v_interp_*` reads `M0`. A scalar f16 write that keeps the other half reads the old destination (the half family's `old_dst`). |
| I/O model | `crates/gfx10-spv/src/io.rs` | `Attribute { usage, row, channel, high }` already names "the upper f16 half of the channel (packed fp16 inputs)"; `Export.compressed` is "two f16 values per dword". The emitters read neither: the pairing is derived from the instructions. |
| Fragment emitter | `spirv/emit_stage/graphics.rs` | `v_interp_p1_f32`/`p2_f32`/`mov_f32` load the `Location n` `vec4<f32>`, with `NoPerspective`/`Centroid`/`Sample`/`Flat` by barycentric kind. Any `_f16` name is refused (`interp f16`), as is `high` on an attribute. A compressed fragment export (`compr` MRT) is lowered with `UnpackHalf2x16`. |
| Vertex emitter | `spirv/emit_stage/graphics.rs` | `exp param<n>` writes the `Location n` `vec4<f32>`. A compressed export outside the fragment stage is refused (`compressed export`). |
| f16 machinery | `spirv/half.rs`, `spirv/emit_stage/half.rs`, `alu.rs` | The whole scalar and packed 16-bit family with no `Float16`/`Int16`: `half_to_f32` (exact for finite values, subnormals and infinities) and `f32_to_f16_bits` (nearest even or toward zero), and `f16_out` (the canonical NaN `0x7E00`). |
| Mode | `ir.rs`, `emit_stage/mod.rs` | `s_round_mode` and `s_denorm_mode` are accepted and ignored by the IR; **the SPIR-V emitters refuse both by their own names** (F2 amendment, section 13.3). `s_setreg_b32`, `s_setreg_imm32_b32` and `s_getreg_b32` are not in the effects table and are refused. |
| Host | `crates/gantry-host/src/vkhost/` | Pipelines link a vertex and a fragment module by `Location`; the interface is `vec4<f32>` on both sides. No 16-bit interface feature is enabled. |

### 1.3 What a 16-bit interface is, on both sides

On the console side a 16-bit varying is half a dword of the parameter cache.
The vertex program writes it with an export whose COMPR bit says the VGPR holds
two 16-bit values (R in the low bits, G in the high bits), the pixel program
reads it with the VOP3 form of the interpolation instructions, where
`attr_word` picks the low or high half of the LDS dword. The pixel program
never sees a packed dword: `v_interp_p2_f16` hands it one f16 in one half of a
VGPR.

On the Vulkan side an interface variable is a typed value at a `Location`. The
stage-to-stage contract is the variable's type and width; the interpolation is
done by fixed function between the stages. The shapes agree on one point that
matters for the design: in both, the interpolation happens between the
stages, so the translator controls the two ends (what is written, what is done
with the value read) and not the middle.

## 2. Rules

- **The semantics are the ISA's, then D3D12's.** Where the AMD guide states
  the arithmetic (it does, for the operand types and the one rounding) the RFC
  follows it. Where the guide is silent the RFC says so (section 3.1), picks a
  behaviour, labels it a decision and names the check that settles it
  (section 16). D3D12 is a looser envelope: `min16float` is a *minimum*
  precision a driver may run at 32 bits, and only `float16_t` (SM 6.2) is
  always 16-bit. Path B is inside that envelope; the console's own behaviour is
  what the ISA text gives.
- **Never from memory.** Every ISA fact carries a section and a printed page of
  AMD's public guide (section 3). Every Vulkan fact is cited by chapter; device
  values are taken from `vulkaninfo` on the dev device and said to be measured; a behaviour no run has shown yet is said to be expected.
- **Exact or refused.** A shape the translator cannot carry exactly is refused
  by a stable name before a module exists. No lossy substitute. Where a
  difference is inherent (the fixed-function interpolant) it is stated once,
  bounded, and read back, not hidden.
- **No claim of a bit-exact interpolant.** Vulkan defines the interpolation
  formula and does not make the result of the fixed-function evaluation
  bit-defined for either variable type, and the landed 32-bit path already
  substitutes it for the console's. This RFC claims exactness for what the
  shader controls and measures the rest.
- **RFC 0009 holds.** No required `HostGpu` method changes, and `Features` does
  not grow here.
- **`Io` and the existing entry points keep their shape.** Public structs are
  built by struct literal in 131 places and by the adapter layer; the new input
  is a new value and new entry points (the RFC 0012 `_ex` precedent).
- **Portable shader tests.** Tests assert values (an oracle, a readback) and
  refusals by `what`, not instruction sequences.
- **Slices stay under the size rule.** Each slice sizes itself under 1,000 new
  production lines and names its split point (section 13).

## 3. Sources

ISA text is AMD's public *"RDNA 2" Instruction Set Architecture* reference
guide (30 November 2020, 283 pages). "p. N" is the guide's printed page.
Vulkan text is the Vulkan specification and its SPIR-V environment, cited by
chapter. D3D12 text is Microsoft's public HLSL documentation. Device values
are `vulkaninfo` output of this repository's dev machine, AMD RX 7900 XT/XTX (RDNA3) (an RX 7900
XT, the AMD proprietary driver), and are said to be measured wherever they are
used.

| Fact | Where |
|---|---|
| The pixel interpolation formula: "Final value = P0 + P10 * I + P20 * J". `P0`, `P10` and `P20` "are parameter values read from LDS". `v_interp_p1_f32`: `VDST = P10 * VSRC + P0`; `v_interp_p2_f32`: `VDST = P20 * VSRC + VDST`; `v_interp_mov_f32`: one of P0, P10, P20 | RDNA2 guide section 10.4.2 "LDS Parameter Reads", Table 53 (p. 93) |
| `M0` "must contain { 1'b0, new_prim_mask[15:1], lds_param_offset[15:0] }" for every parameter interpolation and move, the 16-bit forms included | section 10.4.2 (p. 93) |
| "for interpolation on 16-bit data, the VOP3 format is used": `V_INTERP_P1LL_F16`: `d.f32 = lds.f16 * vgpr.f32 + lds.f16`, "attr_word selects LDS high or low 16bits"; `V_INTERP_P2_F16`: `d.f16 = lds.f16 * vgpr.f32 + vgpr.f32`, "Result is written to the 16 LSB's of the dest-vgpr". In the VOP3 encoding SRC1 holds the VINTERP VSRC (I or J) and SRC0 is `{attr_word[1], attr_chan[2], attr[6]}`; `attr_word` 1 is the high half | section 10.4.2 "Parameter Interpolation on 16-bit data" (p. 94) |
| `V_INTERP_P1LL_F16` (opcode 834): `D.f32 = P10.f16 * S0.f32 + P0.f16`, "available for 32-bank LDS only"; `V_INTERP_P1LV_F16` (835): `D.f32 = P10.f16 * S0.f32 + (S2.u32 >> (attr_word * 16)).f16`, "meant for use with 16-bank LDS", S2 "holds two parameters" | section 12.12 "VOP3A & VOP3B Instructions" (p. 180) |
| `V_INTERP_P2_F16` (858): `D.f16 = P20.f16 * S0.f32 + S2.f32`; with `op_sel[3]` 0 the result is written to the 16 LSBs and the high 16 bits are preserved, with `op_sel[3]` 1 to the 16 MSBs and the low 16 bits preserved; "Used for both 16- and 32-bank LDS" | section 12.12 (p. 182) |
| Compressed exports: "COMPR: Compressed data. When set, indicates that the data being exported is 16-bits per component rather than the usual 32-bit"; `EN` with COMPR is a half-dword enable, valid values 0x0, 3, C, F, "[0] enables VSRC0: R,G from one VGPR", "[2] enables VSRC1: B,A from one VGPR"; "Pos & Param: vsrc0=X, 1=Y, 2=Z, 3=W" | section 11.1, Table 56 (pp. 98-99) |
| EXP encoding: target 12-15 position, 20 primitive, 32-63 parameter; "COMPR [10]: [0] enables VSRC0: R,G from one VGPR (R in low bits, G high)", "Indicates that data is float-16/short/byte (compressed). Data is written to consecutive components (rgba or xyzw)" | section 13.9.1, Table 106 (p. 283) |
| `V_CVT_PKRTZ_F16_F32`: "Convert two single-precision floats into a packed FP16 result and round to zero (ignore the current rounding mode). This opcode is intended for use with 16-bit compressed exports." | section 12.7 VOP2, opcode 47 (p. 134) |
| `V_CVT_F16_F32`: "0.5ULP accuracy, supports input modifiers and creates FP16 denormals when appropriate"; `V_CVT_F32_F16`: "0ULP accuracy, FP16 denormal inputs are accepted" | section 12.8 VOP1 (p. 138) |
| MODE register: `FP_ROUND` bits 3:0, "[1:0] Single precision round mode. [3:2] Double/Half-precision round mode", "0=nearest even, 1= +infinity, 2= -infinity, 3= toward zero"; `FP_DENORM` bits 7:4, "[3:2] Double/Half-precision denormal mode", "3 = allow input and output denorms"; `FP16_OVFL` (bit 23): "an overflowed FP16 result is clamped to +/- MAX_FP16, regardless of round mode, while still preserving true INF values" | section 3.5, Table 4 (pp. 15-16) and section 6.4, Table 24 (p. 47) |
| `S_ROUND_MODE` and `S_DENORM_MODE` set the mode "from an immediate: simm16[3:0]", and avoid the wait state `S_SETREG` costs | section 5.8 "Access Instructions", Table 15 (p. 37), and section 12.5 SOPP (p. 129) |
| `storageInputOutput16`: "whether objects in the Input and Output storage classes can have 16-bit integer and 16-bit floating-point members", and whether a shader module may declare the `StorageInputOutput16` capability; part of `VkPhysicalDevice16BitStorageFeatures` (Vulkan 1.1 core) | Vulkan, *Features*, `VkPhysicalDevice16BitStorageFeatures` |
| `shaderFloat16`: whether 16-bit floats are supported in shader code (the `Float16` capability); part of `VkPhysicalDeviceVulkan12Features` | Vulkan, *Features*, `VkPhysicalDeviceShaderFloat16Int8Features` |
| `StorageInputOutput16` needs only the 16-bit storage feature, `Float16` is a separate arithmetic capability | Khronos Vulkan samples, "Using 16-bit storage InputOutput feature to reduce bandwidth on tile-based architectures" |
| An output and the input it feeds match by location and component, type and bit width | Vulkan, *Shader Interfaces*, "Interfaces Between Shader Stages" |
| The interpolation formula of a fragment input (perspective-correct unless `NoPerspective`; `Centroid` and `Sample` change the sampling point; `Flat` takes the provoking vertex). The text gives the formula and does not make the evaluated value bit-defined | Vulkan, *Rasterization*, "Basic Polygon Rasterization", and *Interpolation decorations* in the SPIR-V environment |
| `GLSL.std.450` `UnpackHalf2x16` takes a `u32` and returns `vec2` of `f32`; it needs no capability | SPIR-V, GLSL.std.450 extended instruction set |
| `min16float` is a minimum precision: "graphics drivers can implement minimum precision scalar data types by using any precision greater than or equal to their specified bit precision"; `float16_t` (SM 6.2, `-enable-16bit-types`) is always 16-bit | Microsoft, HLSL "Scalar data types" and "Using HLSL minimum precision" |
| Device values measured on AMD RX 7900 XT/XTX (RDNA3): `storageInputOutput16`, `storageBuffer16BitAccess`, `shaderFloat16`, `shaderInt16`, `fragmentShaderBarycentric` are all `true`; `shaderDenormPreserveFloat16`, `shaderRoundingModeRTEFloat16` and `shaderRoundingModeRTZFloat16` are `true` | `vulkaninfo` on the dev machine (AMD proprietary driver 26.11.2, Vulkan 1.4.359) |
| Lavapipe's values for the same fields | **not measured** (no lavapipe on the dev machine). F1-F3 need none of them (D1). The CI image prints them (section 12.4). |

### 3.1 What the public ISA guide does not say

This is the section a reviewer should read first. The guide states the operand
types and the one rounding of the three opcodes. It does **not** state:

1. **How `P10` and `P20` are formed and at what precision.** The guide types
   the operands `P10.f16`, `P20.f16`, `P0.f16`, which says they are 16-bit
   values in LDS, and gives the final formula `P0 + P10 * I + P20 * J`. It
   never says `P10 = P1 - P0` or how that difference is rounded to f16. The
   repository's decoder documentation (`io.rs`, `Interp::Weighted`) states
   `P10 = P1 - P0`, `P20 = P2 - P0`; this RFC adopts that as the **decoder's
   convention** and labels every use "decoder". The difference of two f16 vertex
   values is exact in f16 only in some cases: for two values of the same sign
   within a factor of two of each other (Sterbenz's lemma), and for same-sign
   values on a common grid whose difference fits 11 significant bits. It is
   not exact in general: `P0 = -1` and `P1 = 1 + 2^-10` have equal exponents
   but their difference `2 + 2^-10` needs 12 bits and rounds to `2` in f16, so
   a sign change across the primitive, or vertex values of very different
   magnitude, can move the interpolant by more than an f16 ulp depending on
   how the delta is formed (open item O3). Every bound below is therefore
   stated *for vertex values whose differences are exact in f16* and says so.
2. **Whether the multiply-add is fused.** `P10.f16 * S0.f32 + P0.f16` is an
   f16 times an f32 plus an f16, all in f32 per the destination type. The
   guide does not say whether the product is rounded before the add.
3. **The rounding mode and denormal behaviour of the f16 result.** For the
   f16 arithmetic opcodes the guide says "Supports denormals, round mode"
   (for example `V_ADD_F16`, p. 135); for `V_INTERP_P2_F16` it says neither.
   The half-precision round and denormal modes are `MODE.FP_ROUND[3:2]` and
   `MODE.FP_DENORM[3:2]` (Table 4). The translator models the default (nearest
   even, denormals allowed), as it does for the rest of the f16 family, and
   section 9.5 refuses the programs that would change it.
4. **Which export component lands in which `attr_chan` and `attr_word`.**
   The guide says a compressed export's VSRC0 holds "R in low bits, G high"
   and that data goes to "consecutive components", and that `attr_word` picks
   "the low or high half of the LDS word". The reading that joins them is:
   dword `c` of a row holds halves `2c` (low) and `2c + 1` (high), written by
   VSRC `c` of a compressed export and read with `attr_chan = c`,
   `attr_word = 0 or 1`. It is natural and unconfirmed (open item O1); both
   ends of this RFC use it, so the pair is self-consistent either way.
5. **Whether a 16-bit vertex output arrives as a compressed export or as
   packed dwords in plain exports.** Both write the same dwords. Only the
   caller's signature says a row is 16-bit (section 7.2), and the vertex
   lowering handles both forms.
6. **What the half `V_INTERP_P2_F16` does not write holds.** The guide says it
   is preserved, so it is the destination register's previous contents. In
   the compiler's usual form the destination is the p1 result's register
   (`D == S2`), so the preserved half is the high or low half of an f32
   intermediate that path B never forms (section 9.3).
7. **Per-instruction details of the barycentric operand**: the precision of the
   `I`/`J` VGPRs the hardware supplies. Not needed: the translator reads the
   rasterizer's interpolant, not the VGPRs (section 9.1).

A note on the extract. The text extract of section 12.12 prints each VOP3
formula one row below its opcode number (the line next to 858 shows
`V_MED3_U16`'s body). The attributions above were made by position within each
opcode's block and cross-checked against the p. 94 summary table, which
repeats the P1LL and P2 formulas without the column shift. The task text that
opened this work called the second opcode `v_interp_p1lh_f16`; the guide and
the repository's opcode table call it `V_INTERP_P1LV_F16` (`0x343`), and no
`p1lh` exists in either.

## 4. The programs, as the text describes them

A 16-bit pixel input read of one half-vector, in the usual compiler shape:

```text
v_interp_p1ll_f16 v3, v0, attr0.x          ; I in v0, word 0 of dword 0
v_interp_p2_f16   v3, v1, attr0.x, v3      ; J in v1, result in v3[15:0]
v_interp_p1ll_f16 v4, v0, attr0.x high     ; word 1 of dword 0
v_interp_p2_f16   v3, v1, attr0.x high, v4 op_sel:[0,0,0,1]   ; result in v3[31:16]
```

Four facts the shape fixes. Each f16 value is its own p1/p2 pair, so a
`float16_t4` attribute is four pairs. The p2's destination may be the p1's
register (`D == S2`) or another; its source 2 is the p1 result, explicitly,
where `v_interp_p2_f32` takes it from the destination. `opsel[3]` chooses the
half written. And the consumer is f16 arithmetic or a compressed MRT export,
which the half family and the landed fragment export already handle.

A 16-bit vertex output, in the usual compiler shape: two f32 values rounded
toward zero into one VGPR (`v_cvt_pkrtz_f16_f32`, which the guide says is
"intended for use with 16-bit compressed exports", p. 134) and one compressed
export per four halves:

```text
v_cvt_pkrtz_f16_f32 v5, v1, v2            ; {x, y}
v_cvt_pkrtz_f16_f32 v6, v3, v4            ; {z, w}
exp param1 v5, v5, v6, v6 compr           ; EN = 0xF
```

The rounding of an f32 value to f16 happens in the vertex program itself, and
it is round toward zero by the instruction's own definition. The export only
moves the halves, so the translator widens them exactly and rounds nothing on
the vertex side.

## 5. The arithmetic, exactly

### 5.1 Operand types

| Opcode | `D` | `S0` (I or J) | LDS operands | `S2` |
|---|---|---|---|---|
| `v_interp_p1ll_f16` | f32, whole dword | f32 VGPR (`SRC1` field) | `P10.f16`, `P0.f16`, both halves picked by `attr_word` of the attr in `SRC0` | none |
| `v_interp_p1lv_f16` | f32, whole dword | f32 VGPR | `P10.f16` | `P0` is half of VGPR S2, picked by `attr_word` |
| `v_interp_p2_f16` | f16, one half, other half kept | f32 VGPR | `P20.f16` | the f32 p1 result |

### 5.2 What the text fixes

The f16 operands are LDS values and the barycentric weights and the
intermediate are f32. So the math runs in f32: the f16 operands widen exactly
(every f16 value is an f32 value), the product `P10 * I` is an f32 product of
an exactly widened operand, the sum with `P0` is an f32 sum, and the result is
an **f32** that is kept as an f32 in the destination VGPR. The second step
`P20 * J + S2` is an f32 multiply-add on the f32 intermediate. Only then does
the one conversion to f16 happen, at the p2's write.

The consequence for any translation is a single sentence: **the intermediate is
not rounded to f16.** An implementation that rounds after the p1 (because it
stored the p1 result in a 16-bit register) computes something the ISA does not.

### 5.3 One rounding, not two

Take `P0 = 1.0` (f16 `0x3C00`), `P1 = P2 = 1 + 8 ulp = 1.0078125` (`0x3C08`,
the f16 spacing near 1 is 2^-10), and weights `I = J = 3/16`. In units of one
f16 ulp at 1.0:

| Step | Exact (the ISA: f32 intermediate) | Per-step f16 rounding |
|---|---|---|
| `P10 * I` | `8 * 3/16 = 1.5` | `1.5` |
| p1 = `P0 + P10 * I` | `1 + 1.5 ulp` kept as f32 | `1 + 1.5 ulp` is a tie, nearest even picks `1 + 2 ulp` |
| p2 = `p1 + P20 * J` | `1 + 1.5 + 1.5 = 1 + 3 ulp` | `1 + 2 + 1.5 = 1 + 3.5 ulp`, a tie, nearest even picks `1 + 4 ulp` |
| result | `0x3C03` | `0x3C04` |

They differ by one ulp, and the ISA's is the first column. That difference is
what the section 12 readback tells apart, and it is why "interpolate in f32,
round at the end" is the right reading and "do every operation in f16" is not.

The same sentence says what path B must not do: it must not round the value it
loads from the interface variable *and then* round again, and it must not keep
the interpolant in a 16-bit variable between the stages if the driver rounds it
there. Section 6 turns that into the choice between the two forms.

### 5.4 What stays true of the other `P` forms

`P0`, `P10` and `P20` for a *flat* read are the vertex values themselves
(`v_interp_mov_f32` selects one of the three); the 16-bit flat read has no
f16 opcode of its own and goes through the 32-bit `v_interp_mov_f32` on the
packed dword, which section 9.6 treats separately.

## 6. Two ways to carry it in Vulkan

### 6.1 Path A: `Float16` + `StorageInputOutput16` variables

The vertex output is `f16vec4` (or two `f16vec2`) at a `Location`, the pixel
input the same, and the module declares the `Float16` and
`StorageInputOutput16` capabilities. The pixel module loads an f16 and widens
it. What it needs:

- the device features `storageInputOutput16` (for the capability) and
  `shaderFloat16` (for the type; `StorageInputOutput16` alone does not give
  `OpTypeFloat 16`), enabled flag by flag in `Context` as the project's device
  feature invariant requires, and a `Features` flag so a caller can ask;
- matching widths on both stages: the vertex output and the pixel input must be
  the same width (*Interfaces Between Shader Stages*), so a half row needs
  both stages compiled in the 16-bit form and a pipeline that mixes one 16-bit
  stage with one 32-bit stage is a link error;
- Vulkan's location and component rules for 16-bit members, which differ from
  the 32-bit rules, so a layout decision made without the device is not
  portable.

Measured on AMD RX 7900 XT/XTX (RDNA3) (section 3): `storageInputOutput16` and `shaderFloat16`
are both `true`, as are the 16-bit denormal-preserve and the RTE and RTZ
rounding-mode properties. Lavapipe's values are not measured here; no decision
depends on them.

What path A cannot do is the sentence of section 5.2. The interpolant a pixel
module reads from an f16 input has already been rounded to f16 by the driver
and the fixed function (or computed by the driver's own f16 path, whose
accumulation precision and rounding the Vulkan text does not fix). The shader
can neither choose the accumulation precision nor see the f32 intermediate, so
whether a given driver gives `0x3C03` or `0x3C04` for the section 5.3 vector
is the driver's. A driver that lowers an f16 input to an f32 interpolation
and a conversion would give `0x3C03`; one that does the multiply-add in f16
would give `0x3C04`. It is a property to measure, not one to assume.

F4 measured it (section 13.4, open item O7): on AMD RX 7900 XT/XTX (RDNA3) the native pair gives
`0x3C03` for the section 5.3 vector, so the driver does not do the multiply-add
in f16. It does not follow that path A is the ISA's arithmetic: that vector
lands exactly on a representable value, which nearest-even and truncation both
return, and the same draw's non-tie half (`0x3C00`/`0x3C02`) reads `0x3C00`
where one rounding to nearest even gives `0x3C01`.

### 6.2 Path B: 32-bit variables with exact conversion

Every half is widened to an f32 at the vertex output and interpolated as an
f32 by the fixed function, and the pixel module rounds the loaded f32 to f16
once. What it needs: nothing. No `Float16`, no `StorageInputOutput16`, no
`Int16`, no device feature, no `Features` flag, no second compile variant, and
no new interface type (a half row is the `vec4<f32>` the 32-bit path already
declares). The widening is exact (every f16 is an f32) and the rounding is the
ISA's (section 5.2), done by the landed `f32_to_f16_bits` in the shader, where
it is deterministic and unit-testable on a device-free interpreter.

### 6.3 Which one follows the ISA (D1, D2)

The ISA's semantics, section 5.2, are *f16 operands, f32 arithmetic, one
rounding to f16 at the end*. Path B is that sentence: the vertex values are the
exact widened f16 operands, the fixed function accumulates in f32, and the
shader rounds once. Path A leaves both the accumulation and the rounding to the
driver.

What neither path makes exact is the interpolant. The console computes
`P0 + P10 * I + P20 * J` from its own `I` and `J`; a Vulkan device computes
the interpolation by its own fixed function, and the landed 32-bit path
already substitutes that for `v_interp_p1_f32`/`p2_f32`. So the claim is
bounded, and stated by what it covers:

| Claim | Covers | Basis |
|---|---|---|
| exact | the widening of a vertex half; the half chosen by `attr_word`; the half written and the half kept (`opsel[3]`); the rounding of a given f32 to f16 (nearest even, the canonical NaN) | shader arithmetic, unit-testable |
| exact | an attribute equal at the three vertices (its interpolant is the vertex value for any evaluation that does not add error beyond half an f16 ulp, which no f32 evaluation does) | the section 12 constant vector |
| exact | the dyadic vectors of section 12 (weights that are multiples of 1/16 on a power-of-two triangle, values of at most 11 significant bits, results at least a quarter ulp from a rounding midpoint) | to be read back on AMD RX 7900 XT/XTX (RDNA3) by F2's demo (not yet measured); the margin is the claim |
| within one f16 ulp | any other interior value of an attribute whose vertex differences are exact in f16 (same sign within a factor of two, or a common grid) | the f32 evaluation error is at most a few f32 ulps, which can only move a result across a rounding midpoint when the exact value is within that distance of it |
| not claimed | the formation and rounding of `P10`, `P20` (section 3.1 item 1), so no bound for an attribute whose vertex differences are inexact in f16 (a sign change across the primitive, a spread over more than a factor of two); the fused or unfused add | open items O3, O4 |

**Decision D1 is path B**, for four reasons in order of weight. It is the only
form whose rounding the translator controls, and the ISA's semantics are about
that rounding. It needs no device feature, so lavapipe and every other device
run the same module. It leaves the vertex/pixel interface the landed `vec4<f32>`
one, so the host's pipelines, the mesh stage's output arrays (RFC 0014) and
the fragment-output scan change nothing. And it matches the repository's
established stance (`spirv/half.rs`: every f16 value is a dword, arithmetic goes
through exact conversions, no `Float16`). Path A is not wrong, only not
needed, and F4 records, by a demo-only mode, what a driver does with the
section 5.3 vector so that a later amendment adding a device-checked
`Features::shader_io_16` (`storageInputOutput16 && shaderFloat16`) can be argued
from a measurement.

## 7. The row layout and the contract

### 7.1 Half rows (D3)

A parameter row `n` is `Location n`, a `vec4<f32>` on both stages, exactly as
for a 32-bit row. For a half row, component `2c + w` holds half `w` of the
row's dword `c`:

| Component | Dword `c` | Word `w` | `attr_chan`, `attr_word` | Export |
|---|---:|---:|---|---|
| 0 | 0 | low | `chan 0`, word 0 | VSRC0 low (R) |
| 1 | 0 | high | `chan 0`, word 1 | VSRC0 high (G) |
| 2 | 1 | low | `chan 1`, word 0 | VSRC1 low (B) |
| 3 | 1 | high | `chan 1`, word 1 | VSRC1 high (A) |

A half row has four halves in two dwords. Dwords 2 and 3 are never used
(`interp f16 channel`, `16-bit row dword`), because a compressed export only
reaches two VGPRs and because a row of eight halves would need a second
`Location`; no program in the evidence is known to want one, and a second
location would be a new row, not a larger row (section 15).

The budget is unchanged. A half row costs one `Location` and four components,
the same as a 32-bit row, and one console parameter, the same as a 32-bit row.
No device limit moves: the existing graphics path already uses `Location n` for
`param<n>` up to 31.

### 7.2 `ParamWidths` and the entry points (D4)

Whether row `n` is a half row is a fact about the program pair, not about a
module. A pixel module that reads `attr1.x` with `v_interp_mov_f32` cannot say
whether the dword is one f32 or two halves; a vertex module that writes
`exp param1` with a plain export cannot say whether the dword is an f32 or two
packed halves. The container's signature says (its 16-bit flags), and only the
caller has it. So the width is an input:

```rust
/// Which parameter rows hold two f16 values per dword.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParamWidths { half_rows: std::collections::BTreeSet<u8> }

impl ParamWidths {
    pub fn with_half_rows(rows: impl IntoIterator<Item = u8>) -> Self;
    pub fn is_half(&self, row: u8) -> bool;
}

pub fn emit_vertex_root_with(program: &Program, io: &Io, root: &RootBlock,
    bindings: &[(u8, SgprBinding)], options: VertexOptions, widths: &ParamWidths)
    -> Result<SpirvModule, ShaderError>;
pub fn emit_fragment_root_with(program: &Program, io: &Io, root: &RootBlock,
    bindings: &[(u8, SgprBinding)], widths: &ParamWidths)
    -> Result<SpirvModule, ShaderError>;
```

`emit_vertex_root` and `emit_fragment_root` are unchanged and call the `_with`
form with `ParamWidths::default()` (every row 32-bit), so every module that
translates today translates identically, and an f16 interpolation or a
compressed parameter export is refused with a name that says why (the rows are
all 32-bit). `Io` gains no field. The shape is a sketch for the F1 issue to
finalise; the decision is the separate value and the unchanged entry points.

### 7.3 The width contract between the stages (D10)

Both sides are `vec4<f32>` at one location, so Vulkan cannot tell a half row
from a 32-bit one, and a vertex stage that writes four 32-bit floats into a row
a pixel stage reads as halves produces wrong values with no validation message.
The contract is therefore a rule on the caller, with one device-free check:

- the caller builds the vertex (or mesh) stage's `ParamWidths` and the pixel
  stage's from **one** container signature (the stages' signatures name the
  same rows, and the adapter already matches them by semantic);
- `check_param_link(vs: &ParamWidths, fs: &ParamWidths, rows: &[u8])` returns
  `Unsupported { what: "param width mismatch" }` for the first row in `rows`
  (the pixel stage's declared inputs) whose width the two disagree on. It is a
  pure function over two small values; the adapter and the demos call it.

`VkHost` does not call it, and cannot: it sees two SPIR-V modules whose
interfaces are equal. That is a limit of path B and it is recorded as risk R2.
Within one module each stage checks itself (section 11): a half row read by
`v_interp_p1_f32`, or written by a non-halved 32-bit export, is refused there.

## 8. The vertex side: 16-bit exports (D5)

`exp param<n>` on a half row writes the row's `Location n` `vec4<f32>`:

1. **The source dword.** A compressed export (`compr`) supplies VSRC0 for
   components 0 and 1 and VSRC1 for components 2 and 3, each present when its
   pair's `EN` bits say so. A plain export on a half row supplies, for `EN`
   bit `c` in {0, 1}, the dword of VSRC `c` (the packed halves a program built
   with `v_cvt_pkrtz_f16_f32` or `v_pack_b32_f16`); `EN` bits 2 and 3 on a half
   row are `16-bit row dword`.
2. **The widening.** Each half is widened by the integer `half_to_f32`
   (section 1.2): exact for every finite half, subnormal and infinity, with a
   NaN becoming a quiet f32 NaN. It is not `UnpackHalf2x16`: this RFC does not rely on how a device handles an f16
   denormal input to that instruction, and the module's result must not depend
   on a device's answer; the integer form is exact by construction and
   is the one the 16-bit family already tests. (The landed fragment `compr` MRT export
   uses `UnpackHalf2x16`; that path is outside this RFC and may adopt the
   integer form in F2 if the device readback ever shows a flush.)
3. **Components not enabled** are `0.0`, as for a 32-bit row today (the landed
   vertex path initialises every channel to zero and writes the enabled ones).
   Two exports to the same row keep the last, as for a 32-bit row; this RFC
   does not change that.

Refusals, all by name and all before a module exists: a compressed export
to a row that is not a half row (`16-bit export on a 32-bit row`), a dword 2 or
3 of a half row (`16-bit row dword`), a compressed position export
(`compressed export`, unchanged), a compressed export in a stage that has no
parameter rows (unchanged), and a plain 32-bit export to a half row that is not
two packed halves cannot be detected and is the contract of section 7.3.

The vertex side has no rounding and so needs no mode assumption: the program
rounded (usually toward zero, with `v_cvt_pkrtz_f16_f32`) before the export.

## 9. The pixel side: the interpolation (D6-D9)

### 9.1 One site

The 32-bit path already reads the rasterizer's interpolant, not the `I`/`J`
VGPRs: `v_interp_p1_f32` writes a placeholder and `v_interp_p2_f32` loads the
row's `Location n` and takes component `chan`, with the decoration the
barycentric kind picks (`NoPerspective`, `Centroid`, `Sample`, `Flat`).
`M0` is read by the IR but its value is not used (the adapter refuses the one
program that computes it). The f16 pair is the same shape:

```text
p1 site:  v_interp_p1ll_f16 vP, vI, attrN.chan(.high)   ->  vP = 0 (placeholder)
p2 site:  v_interp_p2_f16   vD, vJ, attrN.chan(.high), vP [op_sel[3]]
          ->  h = round_once_to_f16( load(Location N)[ 2*chan + word ] )
              vD = old(vD) with the half opsel[3] picks replaced by h
```

The module declares the row's variable exactly once whether the program reads
it with f32 or f16 instructions (it is never both, section 11), with the
decorations of the barycentric kind of the pair.

### 9.2 Pairing

A `v_interp_p1ll_f16` is paired with the `v_interp_p2_f16` whose **source 2**
is the p1's destination value. That differs from the 32-bit pair, where the p2
reads the p1 value as its old destination; the p1-halves table the emitter
already keeps is keyed by the p1's destination value, so the lookup key
changes and the rules do not. The pair must agree on: the barycentric kind (`I`
of the p1 and `J` of the p2 are the same kind's index 0 and 1, so the
`PerspectiveCenter` / `Centroid` / `Sample` / `Linear*` decoration is one), the
attribute row, `attr_chan` **and** `attr_word`, and the EXEC mask value (as for
the 32-bit pair). A p1 value read by anything but its p2's source 2 is
`unpaired interp p1`; a p2 whose source 2 is not a p1 value is
`unpaired interp p2`; a phi of p1 values follows the 32-bit rule.

### 9.3 The write, and the half kept

The p2 writes the f16 into the half `opsel[3]` picks (0 the low half, 1 the
high half) and keeps the other half of the destination's previous value, as
every scalar f16 write of the half family does (`insert_half`, the family's
`old_dst`). In the compiler's usual form the previous value is the register
holding the p1 result (`D == S2`), or an earlier pair's direct f16 `p1`
placeholder (`D != S2`) whose active lanes cover the write without
inactive-lane `p1` taint, so on the console the kept half is a half of an
**f32 intermediate**; the lowering has no such intermediate (the p1 wrote a
placeholder, section 9.1) and keeps the placeholder's half, `0`.

This is a recorded fidelity gap, not a refusal. A correct program writes both
halves of a dword before reading it as two halves (the second pair of the
section 4 shape writes the other half), and a program that reads only the
written half is unaffected. A program that reads the kept half of a `D == S2`
or cross-pair `D != S2` f16 `p1` placeholder write and depends on the
intermediate's bits reads zero here. No compiler is known to emit that; the
post-F2 census (section 14) counts the shape (a read of a dword with one half
written by a p2 and the other never written by one) so the gap is a measured
one, and the CONTRIBUTING.md "Known fidelity gaps" entry that F2 adds names it.

### 9.4 `v_interp_p1lv_f16` (D7)

`v_interp_p1lv_f16` takes `P0` from a half of a VGPR (`S2`), not from LDS: the
guide labels it for the 16-bit-bank LDS form. Nothing in the evidence uses it
(the census's next refusal at an interpolation is `v_interp_p1ll_f16` for all
4,570). The translator has no way to know the VGPR holds a vertex's `P0` (a
value the rasterizer does not hand a shader), so the opcode is refused by name,
`interp p1lv`, rather than guessed at. It is listed so the refusal is a
decision and not an omission.

### 9.5 Modifiers and the mode register (D8)

The guide gives the three opcodes no modifier semantics beyond `op_sel[3]`. The
decoder reads `neg`, `abs`, `clamp`, `omod` and `opsel[0..2]` from the VOP3
word whatever the opcode, so the emitter refuses any of them set on an
interpolation opcode (`interp f16 modifier`), as the 32-bit path refuses an
unexpected form.

The result's rounding is `MODE.FP_ROUND[3:2]` and its denormal handling
`MODE.FP_DENORM[3:2]` if the instruction follows the half-precision modes as
the f16 arithmetic opcodes do (section 3.1 item 3). The translator models the
default of both. `s_setreg_*` is refused already, so a MODE write by register
never reaches an accepted program, but `s_round_mode` and `s_denorm_mode` are
accepted and ignored by the IR today. A program that contains an f16
interpolation **and** an `s_round_mode` whose bits `[3:2]` are not 0 (nearest
even), or an `s_denorm_mode` whose half-denormal bits `[3:2]` are not 3 (allow
input and output), is refused (`interp f16 round mode`). The rest of the
program's f16 arithmetic has the same silent gap today; this RFC closes it only
where an interpolation makes it observable, and the broader fix (a refusal or a
float-control mode for every f16 op) is not modelled here (section 15).

### 9.6 Flat reads of a half row (D9)

A flat 16-bit attribute is read with `v_interp_mov_f32` on the packed dword
(the f16 opcodes interpolate; a flat value needs no weights and the compiler
uses the move). The move returns the dword's **raw bits**. A path-B row holds
widened halves, so the move would have to repack them. Two ways, neither free:

- **Repack.** `f32_to_f16_bits` of components `2c` and `2c + 1`, low and high.
  The round trip of a non-NaN f16 through f32 is exact (including subnormals);
  a NaN half becomes the canonical `0x7E00`, which corrupts an *integer* half
  (`min16uint` and `min16int` values whose bit pattern is a NaN: 31,745-32,767
  and 64,513-65,535 as unsigned) that the row carries.
- **Carry as integers.** For a row the caller marks as integer halves, the
  vertex side converts each half with `OpConvertUToF` (or `OpConvertSToF`) and
  the pixel side with `OpConvertFToU`/`FToS`: exact for every 16-bit integer,
  `Flat` required (an integer is not interpolated), no NaN. This needs a row
  kind in `ParamWidths` that the F1 shape does not have.

The first is lossy for a rare class, the second needs a row kind. Neither is
decided in F1/F2: `v_interp_mov_f32` on a half row is refused (`interp mov on a
16-bit row`) until the post-F2 census counts it, and F3 implements the
combination the count justifies. This is the "carry the bits or refuse by name"
choice, taken as "refuse by name" first.

## 10. Interaction with what exists

### 10.1 `spirv/half.rs` and the io model

- **`half.rs` and `emit_stage/half.rs`.** Nothing is added to the
  device-free classification in `half.rs`: the interpolation opcodes are not in
  the `HalfOp` family (their sources are attributes, not 16-bit lanes). The
  lowering reuses three of the family's helpers unchanged: `half_to_f32` (the
  vertex widening), `f32_to_f16_bits` (the one rounding) with `f16_out`'s NaN
  rule, and `insert_half`/`old_dst` (the half written and kept). The module
  declares no capability the half family does not.
- **`io.rs`.** `Attribute.high` and `Export.compressed` already exist and the
  emitters ignore them (the pairing is derived from the instructions, and
  `Interp::Weighted`, a computed `I`/`J`, is refused). F1/F2 keep it that way:
  the instruction is the single source of the half and the channel, and the
  adapter's `Io.interps` is not read for them. What `Io` cannot say is the
  row width (section 7.2), which is why that is the new value. A mismatch
  between `Interp::Interpolated.attribute.high` and the instruction's own
  `attr_word` is the adapter's bug, not a translator check.
- **The census's "barycentric forms" (5.0%).** A program that reads the raw
  `I`/`J` (`raw barycentric read`, the 52 `v_fma_mixlo_f16` cases among them)
  keeps being refused; its manual interpolation needs
  `VK_KHR_fragment_shader_barycentric` (AMD RX 7900 XT/XTX (RDNA3) reports
  `fragmentShaderBarycentric = true`), which is an exact tier for a later RFC,
  not this one (section 15).

### 10.2 The mesh stage (D11)

RFC 0014 D5 makes a mesh program's `exp param<k>` the same `Location k` the
vertex stage uses, and section 8 of that RFC pairs it with the unchanged
fragment module. A half row is the same `Location` with the same four
components, so the pairing is unchanged: the mesh stage's `Output` array is a
`vec4<f32>` array of `Vmax` rows, and a half row's widened halves are
components of it. RFC 0014 section 5.5 refuses `compressed` exports in the mesh
stage (`mesh compressed export`); `emit_mesh_root_with` (#330, section 13.5)
reuses F1's export lowering and `ParamWidths`, and that refusal narrows to a
compressed export on a row that is not a half row, on `pos0` or on `prim`. 482 vertex programs carry the 16-bit flag and the census gives
no per-stage count for mesh programs, so the mesh share is unknown.

### 10.3 RFC 0013 and RFC 0008

Heap roots do not touch the interface. A half row and a heap root are
independent gates, and the 4,570-record figure of section 1.1 includes
programs that also carry a heap root; neither RFC's slices wait for the other.
The root block, the user-data SGPRs and the `M0` the interpolation reads are
untouched.

### 10.4 The adapter layer

Its `16-bit pixel inputs` and `16-bit vertex outputs` refusals are outside this
repository. Lifting them is a change in that layer that builds both stages'
`ParamWidths` from the signature (section 7.3) and calls `check_param_link`.
It follows F2 (D12); until then nothing in this repository changes what a
caller sees.

### 10.5 Hardware-initialized input VGPRs (#351)

The undefined-input gate of #351 is scoped by a caller-supplied count,
`ParamWidths::with_hardware_vgprs(n)`: how many low VGPRs the hardware
initializes at wave start for the stage (a pixel shader's input-enable
metadata, a vertex shader's VGPR component count, a mesh shader's likewise).
With `Some(n)` the gate refuses a read of an undeclared program-input VGPR
below `n`; registers at or past `n` are undefined on the console too, so
their `OpUndef` is faithful, and with no count the gate is inert. The
declared-barycentric checks (the raw-read guard and the f16 p2 kept half)
are not scoped: a declared barycentric is hardware-loaded by declaration.
A census delta against the unscoped rule refused 309 previously translated
programs (301 pixel, 8 vertex), every one reading general-purpose
temporaries the hardware never initializes — the dominant shape is a pixel
program with V0/V1 declared barycentric and V2/V3 declared position inputs,
then a masked write to V4 whose old value flows into a later read — and none
reading an undeclared hardware input, which is why the count, not the
stage, bounds the gate. The adapter layer that builds `ParamWidths` from
the container signature supplies the count from the same metadata.

## 11. Refusals

New stable names, all `ShaderError::Unsupported { offset, what }` raised before
a module exists (the existing names stay):

| `what` | Raised for |
|---|---|
| `interp f16 on a 32-bit row` | `v_interp_p1ll_f16` or `v_interp_p2_f16` on a row that is not a half row (including every row of the default `ParamWidths`) |
| `interp f32 on a 16-bit row` | `v_interp_p1_f32` or `v_interp_p2_f32` on a half row |
| `interp mov on a 16-bit row` | `v_interp_mov_f32` on a half row (D9; F3 lifts it) |
| `interp f16 channel` | an f16 interpolation whose `attr_chan` is 2 or 3 |
| `interp p1lv` | `v_interp_p1lv_f16` (D7) |
| `interp f16 modifier` | `neg`, `abs`, `clamp`, `omod` or `opsel[0..2]` on an interpolation opcode, and `opsel[3]` on the p1 (F2 amendment) |
| `interp f16 round mode` | an f16 interpolation in a program with any `s_round_mode` but 0 or any `s_denorm_mode` but 0xF (F2 amendment, section 13.3) |
| `unpaired interp p2` | a `v_interp_p2_f16` whose source 2 is not a `v_interp_p1ll_f16` result, including an f32 pair's p1, and a `v_interp_p2_f32` whose p1 is an f16 one (the p1 form is `unpaired interp p1`, as today) |
| `interp attribute mismatch` | the pair's attribute, channel or word differ (the existing name, now also covering the word) |
| `16-bit export on a 32-bit row` | a compressed `exp param<n>` on a row that is not a half row |
| `16-bit row dword` | a dword 2 or 3 of a half row, on an export, in the vertex and the mesh stage (an interpolation read of one is `interp f16 channel`, F2 amendment) |
| `compressed export enable` | a compressed `exp param<n>` on a half row whose `EN` enables one half of a VGPR pair and not the other, in the vertex and the mesh stage (F1 amendment, section 13.2) |
| `param width mismatch` | `check_param_link` (section 7.3), between a vertex or a mesh stage and the pixel stage |
| `split half row` | a split row (#363) used by a plain export of dwords 2 or 3, or by a pixel channel 2 or 3, whose pair `r`, `r + 1` is not declared as two half rows (section 13.6) |
| `split half row conflict` | `Location r + 1` of a split row written (vertex/mesh) or read (pixel, either interpolation form) as an element of its own (section 13.6) |

The existing `interp f16` and `compressed export` names keep their meaning for
what stays refused (a compressed position or depth export, a compressed export
in a stage with no parameter rows). The `high` refusal of `parse_vintrp` (the
32-bit decode of an attribute's high bit) becomes a half-row rule for the f16
opcodes and stays a refusal for the 32-bit ones.

## 12. The proof

### 12.1 The oracle

A CPU function written from section 5.2, not from the lowering: three f16
vertex values `v0, v1, v2` (as bits), the weights `i` and `j` (exact
rationals), and the half to compute:

```text
exact   = v0 + i * (v1 - v0) + j * (v2 - v0)         // exact rational, one value
single  = round_nearest_even_f16(exact)              // the ISA: f32 intermediate, one rounding
stepped = rne16( rne16(v0 + i * (v1 - v0)) + j * (v2 - v0) )   // the alternative the ISA does not describe
```

`exact` uses the decoder's convention that the delta is the exact difference (section 3.1 item 1); the oracle is only authoritative for vectors whose vertex differences are exact in f16, and every vector of section 12.2 is one (same sign, within a factor of two). A vector with an inexact delta would need the O3 answer first. `exact` is computed in `i128` rationals (or `f64` where the operands are
dyadic with at most 11 significant bits and the weights multiples of 1/16, for
which `f64` is exact). `single` is what the shader must produce; `stepped` is
computed to show each vector can tell them apart. The oracle is independent of
`gfx10-spv`; the demo and the unit tests share it.

### 12.2 The vectors

A right triangle with legs of 8 pixels on a power-of-two grid (`P0` at the
origin, `P1` at `(8, 0)`, `P2` at `(0, 8)`, `w = 1`), so pixel `(x, y)` has
`i = (x + 0.5) / 8`, `j = (y + 0.5) / 8`, both multiples of 1/16 and
`i + j < 1` for `x + y <= 6`. One half row of four halves:

| Half | Vertex values (`P0`, `P1 = P2`) | At pixel (1,1): `i = j = 3/16` | `single` | `stepped` |
|---|---|---|---|---|
| 0, the tie | `0x3C00` (1.0), `0x3C08` (1.0078125) | exact `1 + 3 ulp` | `0x3C03` | `0x3C04` |
| 1, constant | `0x3555`, `0x3555` | `P0` at every pixel | `0x3555` | `0x3555` |
| 2, a non-tie | `0x3C00`, `0x3C02` | exact `1 + 0.75 ulp`, 0.25 ulp from the midpoint | `0x3C01` | `0x3C00` |
| 3, negative, a tie | `0xC000` (-2.0), `0xC008` | exact `-(2 + 3 ulp)` | `0xC003` | `0xC004` |

(An f16 ulp is `2^-10` in `[1, 2)` and `2^-9` in `[2, 4)`.) Halves 0, 2 and 3
tell the two roundings apart; half 1 is the exact-for-any-evaluation vector;
halves 0 and 3 land exactly on a midpoint under the per-step rounding and
exactly on a representable value under the ISA's, so a one-ulp error in the
fixed function cannot make the ISA's value wrong. The pixel loop also checks
every pixel with `x + y <= 6` (28 of them) against `single` as a second tier.

### 12.3 The readback

An exact channel is required: `gfxstage`'s default target is `R8G8B8A8Unorm`,
which cannot show one f16 ulp. The `--f16io` mode renders to
`R16G16B16A16Float` (a mapped neutral format, RFC 0011) and reads back the
four halves of each pixel as bits. The pixel program writes the p2 results
into two dwords (`op_sel[3]` 0 and 1 into one VGPR each) and exports them with
the landed `compr` MRT export, which delivers the f16 bits unchanged (an f32 that
is exactly an f16, converted back by the output merger, is that f16).

Two tiers, each printed in the `device: ... |` line:

- **Exact tier (hard failure).** Pixel `(1,1)` of halves 0-3 equals `single`
  of section 12.2, bit for bit; half 1 equals `0x3555` at all 28 pixels; the
  kept half of an `opsel[3]` write is the value the program left in a
  destination register distinct from source 2 (the `D == S2` form is checked on
  the written half only, section 9.3). The vertex side's widening is read back through a second draw that
  exports constants `{0x0001, 0x7BFF, 0xFBFF, 0x03FF}` (a subnormal, the largest
  finite, its negative, the largest subnormal) as one half row and reads them
  in a pixel program through the f32 path (a pixel stage deliberately given
  `ParamWidths::default()` to see the raw component) into an `R32G32B32A32Float`
  target: each component equals the exact f32 of that half.
- **Tolerance tier.** The tolerance vectors are chosen so every vertex
  difference is exact in f16 (same sign, within a factor of two), so `exact`
  does not depend on how the hardware forms the delta. Every other interior
  pixel of those vectors is within one f16 ulp of
  `single`, and the demo prints how many were exact. A pixel the demo can show
  is within a few f32 ulps of a midpoint is allowed to land on either side.

The unit tier, device-free, runs in `crates/gfx10-spv`: the emitted module for
each of the half-selection, half-kept, pairing and refusal shapes is checked by
its refusals' `what` and by `spirv-val`, and the rounding itself (a given f32
to f16 bits, ties, subnormals, overflow to infinity, a NaN to `0x7E00`) is
run through the existing compute interpreter by `v_cvt_f16_f32`'s shared
`f32_to_f16_bits`, against the oracle's `rne16`. The interpolation site is not
interpretable (the interpreter is compute-only: a fragment input has no
value), which is why the device demo carries the stage proof (CONTRIBUTING.md: where
a change can be exercised through the host, the proof is a demo, with unit tests
as the supplement). [RFC 0016](0016-gfx10-reference-interpreter.md) absorbs
the CPU oracle of this section into a shared interpreter and extends it past
compute.

### 12.4 Lavapipe

F1-F3 need no device feature, so `gfxstage --f16io --validation` runs on
lavapipe from `scripts/linux-validation.sh`. The exact tier is expected to hold
there (llvmpipe interpolates in f32); the tolerance tier is what a software
rasterizer's evaluation order is allowed to move, and the demo prints the
counts. Lavapipe's `storageInputOutput16`, `shaderFloat16` and
`fragmentShaderBarycentric` are not measured on the dev machine: the script
prints the three lines from `vulkaninfo` as it does for the other optional
features (`samplerMirrorClampToEdge`, `customBorderColors`), so the CI log
carries the answer, and F4's native-path mode prints a named `SKIPPED:` line
where a feature is missing. Nothing in F1-F3 reads them.

### 12.5 What each outcome means

| Readback | Meaning |
|---|---|
| exact tier passes | the lowering is the ISA's arithmetic at the stage level: one rounding, the right half, the right half kept |
| `stepped` appears at pixel (1,1) of half 0 or 3 | the lowering rounded the intermediate (a 16-bit variable or a double rounding) |
| a half-1 pixel differs from `0x3555` | the evaluation added more than half an f16 ulp of error, which no f32 interpolation does: a device or a layout bug |
| tolerance tier fails by more than one ulp | the layout or the pairing is wrong (a swapped half or channel is several ulps), not the device's interpolation |

## 13. Slices

Sizes are estimates of added production lines (`.rs` under `crates/`,
excluding tests, `tests/` trees, `src/bin/` demos and non-Rust files). No slice
adds a demo binary: the merge gate's list of demo binaries is part of its
tooling, and each slice extends `gfxstage` or `probe`.

| Slice | Crate | Content | Est. lines | Demo | Split point |
|---|---|---|---:|---|---|
| **F1** 16-bit vertex exports (landed, #310) | `gfx10-spv` | `ParamWidths`, `emit_vertex_root_with`, the half-row export lowering (compressed and packed plain), the section 8 and 11 refusals, `check_param_link` | 350 | `gfxstage --f16io` (the widening readback of section 12.3) | none needed |
| **F2** f16 interpolation (landed, #315) | `gfx10-spv` | `emit_fragment_root_with`, the p1ll/p2 pair, pairing by source 2, the half write, the modifier and mode refusals, the CONTRIBUTING.md fidelity-gap entry | 500 | `gfxstage --f16io` (the exact and tolerance tiers) | the mode refusal and the pairing's phi handling move to F2b if over |
| **F3** flat reads | `gfx10-spv` | **landed (#512)**: `v_interp_mov_f32` `p0` on 16-bit channels repacked to `(lo, hi)` `f16` bits (`PerVertexKHR` and split slot 1 included) | ~100 | `gfxstage --f16io` (`F3 flat half mov`) | default IEEE RNE only; `s_round_mode`/`s_denorm_mode` policy unchanged |
| **F4** the native-path measurement (landed, #320) | `gantry-host` (demo) | a demo-only hand-assembled `Float16` + `StorageInputOutput16` pair run on the section 5.3 vector; prints `native_f16_io: matches_isa=...` or a named `SKIPPED:`; `probe` prints the two feature flags per device. No production line, no `Features` change | 0 production | `gfxstage --f16io --native`, `probe` | independent of F1-F3 |

F1 and F2 can merge in either order, since F1's demo reads its half row with a
pixel program that never uses the f16 opcodes (its `ParamWidths` is the
default), and F2's demo uses a vertex program that writes the half row with
plain 32-bit exports of widened values built into the demo (no F1 needed). The
two together are the full pair, and the `gfxstage --f16io` mode runs both once
both have landed. F3 needs F2. F4 has no dependency and may be skipped without
changing any other slice.

### 13.1 The slice proofs

Each proof is a readback on `--device <N> --validation` of a hand-encoded pair,
compared with the section 12.1 oracle, printing one `device: ... |` line like
every other demo. The words are written out by hand from the ISA encoding.

| Slice | Program and readback |
|---|---|
| F1 | a vertex program that exports the four constants of section 12.3 with a compressed export, and the same four as two packed plain exports, to two half rows; a pixel program reading both through the 32-bit path into an `R32G32B32A32Float` target: every component equals the exact f32 of its half (the subnormal and the negative included); the refusals each assert their `what` |
| F2 | the section 12.2 triangle with the four-half row, drawn into `R16G16B16A16Float`: the exact tier at pixel (1,1) and the constant half at 28 pixels, then the tolerance tier over the interior; the `opsel[3]` write of each half and the kept half; each refusal of section 11 asserts its `what` |
| F3 | the same row read flat with `v_interp_mov_f32` on the packed dword, and an integer row whose halves include `0x7C01` and `0xFFFF`: the repacked dword equals the vertex's packed dword for every non-NaN half, and the integer path returns every value exactly |
| F4 | the native pair on the section 5.3 vector prints `native_f16_io: matches_isa=true value=0x3C03` or `matches_isa=false value=0x3C04` on AMD RX 7900 XT/XTX (RDNA3), a named `SKIPPED:` where the features are missing |

Every code slice also carries the `Coverage:` line `gfx10-spv` slices need and
the `Demo:` line every `crates/` change needs (the merge gate's rules,
unchanged). `docs/demos.md`'s `gfxstage` row and the `--f16io` flag in its flag
table, the README status row and the CONTRIBUTING.md refusal and fidelity-gap entries
are the slice's own documentation, updated in the slice.

### 13.2 F1 as landed (#310)

F1 is `ParamWidths` (`with_half_rows`, `is_half`), `emit_vertex_root_with`,
`check_param_link` and the half-row export lowering, all in
`gfx10-spv/src/spirv/emit_stage/graphics.rs`, about 130 production lines.
`emit_vertex_root` calls the `_with` form with `ParamWidths::default()`, and the
two emit identical words (a test pins it). Decisions F1 took where this RFC was
silent, none of which changes a signature above:

- **A half-enabled compressed pair is refused.** The guide's `EN` table for a
  compressed export gives the valid values 0x0, 0x3, 0xC and 0xF (section 3, the
  COMPR row): a VGPR's two halves are enabled together. A compressed export on a
  half row whose `EN` enables one half of a pair is refused by the new name
  `compressed export enable` rather than writing one half and zeroing the
  other. The 32-bit fragment `compr` MRT path is not touched.
- **The check order.** A compressed position export is `compressed export`
  (unchanged) whatever the widths; a compressed parameter export on a row
  outside `ParamWidths` is `16-bit export on a 32-bit row`; on a half row the
  enable check and, for a plain export, the `16-bit row dword` check follow.
- **The oracle.** `spirv/tests/half_export.rs` runs the emitted vertex module
  on the repository's SPIR-V interpreter with all 65,536 f16 patterns in every
  half position (compressed form: every pattern; packed form: a stride) against
  a widening written from the format's sign, exponent and mantissa fields, and
  `the_demo_pair_reads_back_the_exact_f32_of_every_half` runs the demo's vertex
  and pixel programs word for word, and the demo repeats the section 12.3
  constants through the host.
- **The demo reads flat.** `gfxstage --f16io` reads each half-row component with
  `v_interp_mov_f32` (the provoking vertex's value), not the interpolated
  `v_interp_p1_f32`/`p2_f32` pair: interpolating three equal vertex values in
  f32 can differ from the value by an ulp, and the F1 proof is about the widened
  bits. It adds a second compressed row of `+inf`, `-inf`, `-0` and `1.0` and a
  32-bit row (row 3) to show that only the declared rows are half rows, which
  goes beyond section 13.1's row.
- **The demo is a module of `gfxstage`** (`bin/gfxstage/f16io.rs`, as `texload
  --waterfall` is), not a new binary.

### 13.3 F2 as landed (#315)

F2 is `emit_fragment_root_with` and the f16 pair in
`gfx10-spv/src/spirv/emit_stage/graphics.rs` (about 290 production lines, so the
mode refusal and the pairing's phi handling stayed in this slice and there is no
F2b). `emit_fragment_root` calls the `_with` form with `ParamWidths::default()`
and the two emit identical words (a test pins it). Decisions F2 took where this
RFC was silent or wrong:

- **The emitter refuses `s_round_mode` and `s_denorm_mode` outright.** Section
  1.2 and 9.5 said both are "accepted and ignored"; that holds for the IR only,
  and every SPIR-V emitter answers them with their own names. A program that
  carries an f16 interpolation next to one would therefore never have reached a
  mode check. F2 accepts exactly the two default encodings as no-ops, and only in
  a program with an f16 interpolation: `s_round_mode 0` (every precision to
  nearest even) and `s_denorm_mode 0xF` (every precision allows input and output
  denormals). Any other value, in either bit pair, is `interp f16 round mode`
  (the single-precision bits matter too: the interpolation's f32 arithmetic is
  the device's, so a flushing or rounding mode the program set would otherwise be
  silently ignored). Without an f16 interpolation both opcodes stay refused by
  their own names, so no program that translated before changes.
- **`opsel[3]` on the p1 is refused.** The p1's result is a whole f32 dword and
  the guide gives its `op_sel[3]` no meaning, so it is `interp f16 modifier`
  with the three other `op_sel` bits. On the p2 it is the half written.
- **An interpolation read of dword 2 or 3 is `interp f16 channel`.** The table
  in section 11 listed both names for it; the p1/p2's `attr_chan` is the only way
  to name such a dword, so `16-bit row dword` stays an export refusal.
- **A p2 into its own p1 register reads the placeholder as a literal zero.** The
  p1's slot is not defined on every path (a phi of p1 values, no EXEC model), and
  the placeholder is the value there, so the lowering inserts into `0` rather
  than into the p1's value. Under a narrowed EXEC the lanes outside the mask keep
  the destination's value from before the p1, as every VGPR write does.
- **The p2's old destination is a real operand.** `exec.rs::uses_destination`
  names `v_interp_p2_f16` beside the other half-preserving opcodes, so a
  destination that arrives through a phi (no EXEC model) stays live and its
  kept half follows the arm taken; a destination with a live kept half whose
  value is undefined refuses as `old value is not defined`. Under `#484`
  (`spirv/half_live.rs::HalfLive`), when a `v_interp_p2_f16` writes under
  all-active `EXEC` with a provably dead kept half, `0` is substituted for the
  kept half instead of reading `old_dst`, and the direct-input refusal is
  narrowed to `bary_tainted` live kept halves (verified by Draw 4 of
  `gfxstage --f16io` and `spirv/tests/half_interp.rs`).
- **The pairing is the 32-bit pair's, keyed by source 2.** A p2 names its p1 by
  source 2, the barycentric kind, the row, `attr_chan` and `attr_word` and the
  EXEC value must agree, an f32 p1 does not pair with an f16 p2 or the reverse
  (`unpaired interp p2`), and a phi of p1 values follows the 32-bit rule.
- **The demo draws the section 12.2 triangle into a 32x32 target** (a 64-bit
  texel row is then a 256-byte pitch), prints one line with the F1 and F2 results
  and a second target holds the kept halves. The vertex stage is F1's compressed
  export, fed from a vertex buffer of bit patterns carried as `Float32x2`. On the
  dev device every half of all 28 pixels was exact; the tolerance tier's counts
  are printed, not asserted.

### 13.4 F4 as landed (#320)

F4 is demo and probe only: `gfxstage --f16io --native` (`gfxstage/f16native.rs`)
and `probe`'s `16-bit io:` line. No production line and no `Features` change
(D1); `Context` still enables neither feature.

- **The pair.** A hand-assembled vertex module writes one `f16vec4` at
  `Location 0` (the four halves of section 12.2, selected by `VertexIndex` over
  the same 8-pixel-leg triangle in a 32x32 target) and a pixel module reads it and
  widens it with `OpFConvert` to a `vec4<f32>`; both declare `Float16` and
  `StorageInputOutput16`. The target is `R32G32B32A32Sfloat`, so the f16 the
  driver interpolated is read back exactly and narrowed on the CPU (every f16 is
  an f32). The words are built by a few lines of in-demo assembler, and
  `spirv-val --target-env vulkan1.3` accepts both modules.
- **A device of its own.** The demo's `Context` enables neither
  `storageInputOutput16` nor `shaderFloat16`, so the mode creates a second logical
  device on the same physical device, from the `Context`'s instance (its debug
  messenger and validation count therefore cover it), enabling exactly those two
  features and dynamic rendering. Where the device lacks one the mode prints
  `SKIPPED: native_f16_io: the device lacks <feature>` and the run still passes.
- **What it prints.** First `native_f16_io: matches_isa=<bool> value=0x....`,
  the line section 13.1 names: `matches_isa` is `true` when pixel (1,1) of half 0
  equals one rounding of the section 5.3 vector (`0x3C03`) and `false`
  otherwise (`0x3C04` is the per-step value). The `device:` line then carries the
  four halves at that pixel against both oracle values, `all_four_halves_match_isa`
  (all four halves equal the section 12.2 `single` values) and, over the 28
  interior pixels of the four halves (112 values), how many equal one rounding to
  nearest even and how many equal the exact value rounded toward zero.
- **What fails the run.** Only sanity checks: the constant half must be `0x3555`
  at all 28 pixels and no half may be more than 4 f16 ulps from the oracle's
  single rounding (a swapped half or a wrong triangle is hundreds). The roundings
  are measured, not judged.
- **Measured on AMD RX 7900 XT/XTX (RDNA3)** (RX 7900 XT, `--validation`, 0 validation errors):
  `native_f16_io: matches_isa=true value=0x3C03`; pixel (1,1) halves
  `[0x3C03, 0x3555, 0x3C00, 0xC003]` against one rounding
  `[0x3C03, 0x3555, 0x3C01, 0xC003]` and per-step `[0x3C04, 0x3555, 0x3C00, 0xC004]`;
  `all_four_halves_match_isa=false`; over the 112 values, 96 equal one rounding to
  nearest even and all 112 equal the exact value rounded toward zero (the
  constant half exact, worst 1 ulp from the oracle). The probe reports both
  features `true` on devices 0, 1 and 2.
- **Lavapipe.** `scripts/linux-validation.sh` prints whether lavapipe reports
  `storageInputOutput16`, `shaderFloat16` and `fragmentShaderBarycentric` (O6) and
  runs `gfxstage --f16io --native --validation`, which measures where both exist
  and prints the `SKIPPED:` line where one does not. The CI log carries the
  answer; nothing asserts it.

### 13.5 The mesh stage as landed (#330)

`emit_mesh_root_with(.., shape, options, widths)` is D11's reuse (RFC 0014
section 12.7 has the details; about 60 production lines in `emit_stage/mesh.rs`
and a shared `half_row_enable` and `widen_half_row` in `graphics.rs`, which the
vertex export now calls too). `emit_mesh_root` is the default-widths call and
emits identical words. Decisions it took where this RFC was silent:

- **The mesh stage keeps its own name for a compressed export of a row that is
  not a half row.** Section 10.2 says the refusal narrows; it stays
  `mesh compressed export` (not `16-bit export on a 32-bit row`) for such a row,
  for `pos0` and for `prim`, so no program the mesh stage refused before changes
  its refusal. The half-row rules are F1's (`16-bit row dword`,
  `compressed export enable`).
- **Components not enabled are not written**, the mesh stage's rule for a
  32-bit row too, where the vertex stage writes zero (section 8, item 3): an
  output array slot is undefined until exported.
- **The proof** is a demo and eight unit tests, in
  `gfxstage --mesh` (`gfxstage/meshhalf.rs`): a compressed and a packed export
  of the section 12.3 halves from a mesh program, read by the F2 pair and
  compared bit for bit in `R16G16B16A16Float` on AMD RX 7900 XT/XTX (RDNA3) under validation
  (RFC 0014 section 12.7).

### 13.6 Split half rows as landed (#363)

A plain (uncompressed) export of four dwords to a caller-declared 16-bit
row carries a second real packed pair in dwords 2 and 3, which section 7.1
refuses (`16-bit row dword`) because one `Location` holds four halves. The
caller can now declare the row split, on both stages, as
`ParamWidths::with_half_rows([r, r + 1]).with_split_half_rows([r])` (the
split declaration alone makes neither row a half row, and the default and
every existing description keep their meaning): dwords 0 and 1 are the
half row at `Location r` and dwords 2 and 3 the half row at `Location
r + 1`, widened exactly as section 8, in the vertex and mesh stages alike.
The 3-dword form is accepted the same way (dword 2 is the second row's
dword 0; its dword 1 is zero in the vertex stage and unwritten in the mesh
stage), as is any plain enable set, each enabled dword landing in its
row. The pixel side reads `attr r` channels 2 and 3 from `Location r + 1`
channels 0 and 1 through the same f16 pair, and `check_param_link` also
compares the split declaration. Refused by name: a split row whose pair
is not declared as two half rows (`split half row`), and `Location r + 1`
written or read directly as an element of its own under a split
declaration (`split half row conflict`). Two further bounds on the
declaration (round-1 review): a split row is at most row 31, since
`r + 1` would declare `Location 32` past the last parameter target; and
the declaration is a caller fact valid only when the vertex/mesh program
actually exports dwords 2 and 3 of `r` — a program declared split for a
row it never so writes is refused (`split half row`), so the declaration
cannot leave the pixel side's second row without an output. Without a split declaration the
previous refusals stand, which is also the one-away class's outcome (the
next declared row is another element, so dwords 2 and 3 stay
`16-bit row dword` / `interp f16 channel`; renumbering Locations across
both stages is separate work). The proof is `spirv/tests/half_split.rs`
and three mesh tests in `spirv/tests/mesh.rs` on the interpreter, and
`gfxstage --f16io` / `gfxstage --mesh` passing eight halves through rows
`r` and `r + 1` on AMD RX 7900 XT/XTX (RDNA3).

### 13.7 Decoupled Locations (#437) and per-dword mixed-width rows (#471)

Two follow-up slices generalize `ParamWidths` while keeping pure 32-bit (`half_mask == 0`)
and pure 16-bit (`half_mask == 0xF`) SPIR-V output word-identical:

- **#437 (Location remapping & partial multi-export):** `ParamWidths::{with_param_locations,
  with_split_half_row_targets, pack_locations}` decouples console parameter rows (`0..=31`)
  from Vulkan `Location`s (`0..=31`), lifting adjacent-row conflicts (`param31`, consecutive
  split rows, and occupied neighbor rows). Multi-export partial Vertex `OutLoc`s preserve
  earlier components via entry zero-initialization and per-component `OpAccessChain` stores.
- **#471 (Per-dword mixed-width rows):** `ParamWidths` tracks per-dword 4-bit masks
  (`with_half_row_masks`, `half_mask`, `pack_row_masks`), refusing `half_mask & !0xF != 0`
  as `"half row mask"`. `row_channel_layout(half_mask)` packs every 16-bit dword as two
  consecutive components in one slot and every 32-bit dword as one component in one slot
  without straddling (`0b0001`/`0b0010`/`0b0100`/`0b1000` with `EN <= 0x7` fit in 1
  `Location`). Vertex, Mesh, and Fragment (`v_interp_*_f16`, `v_interp_*_f32`, `v_interp_mov_f32`,
  and `PerVertexKHR` promotion) look up `(slot, base)` through the shared layout, enabling
  independent `slot 0` / `slot 1` interpolation modes while preserving `"conflicting
  interpolation mode"` within one `Location` and checking `vs.half_mask(row) == fs.half_mask(row)`
  in `check_param_link`. Proof is in `spirv/tests/half_mixed.rs` and `gfxstage --f16io` /
  `gfxstage --mesh`.

### 13.8 F3 as landed (#512)

`v_interp_mov_f32` (`p0`, flat read) on a 16-bit channel (including split slot 1 via
`resolve_split_second` and `PerVertexKHR`-promoted locations) is now accepted in default IEEE
round-to-nearest-even (`s_round_mode` / `s_denorm_mode` changes still refuse `"round mode"` /
`"denorm mode"`, and non-`p0` `v_interp_mov_f32` still refuses `"interp mov src"`). The backend
loads the widened `f32` pair `(base, base + 1)` from the flat input `Location`, repacks each
component with IEEE RNE `OpFConvert` (`f32 -> f16`) into the low and high 16-bit halves of the
destination `u32` (`(hi_bits << 16) | lo_bits`), and records `uses_half_mov` independently of
`uses_f16_interp` so the vertex-level `Flat` decoration works without requiring native `f16`
I/O. Proof is in `spirv/tests/{half_interp.rs, half_mixed.rs, half_split.rs, graphics.rs}`
and `gfxstage --f16io` (`F3 flat half mov`).

## 14. Order and the census

F1 then F2, then the post-F2 census run: a shape-only re-run of the synthetic suite at
the new revision with the adapter's two 16-bit gates lifted in a local copy,
reporting, by name, how many of the 4,570 `v_interp_p1ll_f16` records and the
482 vertex records now clear the gate; how many are left behind a heap root
(RFC 0013), a mesh stage (RFC 0014), a loop shape or any other refusal; and how
many contain each of the three shapes this RFC refuses or bounds (a flat read
of a half row, a plain packed export, a read of the half a p2 leaves untouched).
Those counts decide F3 and settle risk R3. This RFC predicts none of them.

The honest expectation, from section 1.1: the 16-bit gate alone does not move
the 11.71% by 19.9 points, because the records behind it carry other gates too
(the heap-root gate first, and 685 of the 10,497 records translate once all
four adapter gates are lifted at once). F1 and F2 are the part of the 16-bit
gate that is this repository's to do; the rest of the movement needs RFC 0013's
slices.

## 15. Not modelled yet

Each item is a new refusal name, a new entry point, a new row kind or a later
RFC, and none changes a signature above.

- **Eight halves in one `Location`** (dwords 2 and 3 of a half row). The
  split form (#363, section 13.6) carries dwords 2 and 3 in a second
  `Location` when the caller declares the row split; one `Location`
  holding eight halves is still refused.
- **`v_interp_p1lv_f16`** (section 9.4).
- **Manual and pull-model interpolation** with `VK_KHR_fragment_shader_barycentric`
  (AMD RX 7900 XT/XTX (RDNA3): `fragmentShaderBarycentric = true`): per-vertex raw values and
  barycentrics would let a shader form `P10`, `P20` and the sums itself, the
  exact tier for the interpolant (open items O3, O4). A later RFC, with the
  census's 1,311 barycentric-form records.
- **A float-control mode for every f16 operation.** `s_round_mode` and
  `s_denorm_mode` are ignored for the whole f16 family today; section 9.5
  refuses them only next to an interpolation. A refusal or an execution mode
  everywhere is separate work.
- **A device-checked `Features::shader_io_16`** and a native 16-bit interface
  (path A). F4's measurement (section 13.4) does not argue for one: the driver
  on AMD RX 7900 XT/XTX (RDNA3) passes the section 5.3 vector but rounds a non-representable
  interpolant toward zero (all 112 values of the tolerance grid), so path A would
  not carry the ISA's nearest-even rounding there. A flag would need a use that
  tolerates that, or a device whose rounding is measured to be nearest even.
- **`minimum-precision` interpolation modes** (`D3D_MIN_PRECISION_*` on a
  signature element) beyond the 16-bit flag: the adapter decides which rows are
  half rows.
- **The fragment `compr` MRT export's use of `UnpackHalf2x16`**, which F2 may
  replace with the integer widening if a device ever flushes.

## 16. Open items

| # | Item | What settles it |
|---:|---|---|
| O1 | The mapping of a compressed export's VSRC0/VSRC1 halves to `attr_chan` and `attr_word` (section 3.1 item 4) is a reading of two guide sentences. | A program pair whose D3D12 source is known (the owner's own capture, or an offline compile of a reference shader with AMD's public tools): the pixel program's output at a known vertex value says which half lands where. Both stages of this RFC use one rule, so the demos pass either way; a wrong rule would mis-order real programs. |
| O2 | Whether `v_interp_p2_f16` follows `MODE.FP_ROUND[3:2]` and `FP_DENORM[3:2]` (section 3.1 item 3). | The same independent source with a program that sets a non-default half-precision mode before an interpolation. Until then the translator refuses that combination (section 9.5). |
| O3 | How `P10` and `P20` are formed and rounded. | A program pair whose vertex values make the delta inexact in f16 (opposite signs such as `-1` and `1 + 2^-10`, or values more than a factor of two apart) and whose pixel output is known from the D3D12 source: the result distinguishes an exact difference from an f16-rounded one. Until then the F2 tolerance tier is limited to attributes whose differences are exact in f16 (section 3.1 item 1), and an attribute that changes sign across a primitive has no stated bound. |
| O4 | Whether the p1 and p2 multiply-adds are fused. | The same source; a vector whose product and sum round differently. The one-ulp tolerance tier bounds the effect meanwhile. |
| O5 | How many programs read a half row flat, export plain packed dwords, or read the half a p2 leaves untouched. | The post-F2 census (section 14). Decides F3 and the section 9.3 gap. |
| O6 | Lavapipe's `storageInputOutput16`, `shaderFloat16`, `fragmentShaderBarycentric`. | The CI log of F1's script change (section 12.4). Nothing in F1-F3 depends on it. |
| O7 | Whether a driver gives `0x3C03` or `0x3C04` for the section 5.3 vector through an f16 input. | **Settled by F4 (#320, AMD RX 7900 XT/XTX (RDNA3), RX 7900 XT): `0x3C03`.** The native pair gives the one-rounding value, not the per-step `0x3C04`, so the driver does not multiply-add in f16. The same draw's non-tie half reads `0x3C00` (nearest even would be `0x3C01`), and 96 of 112 interior values equal nearest even where all 112 equal the exact value rounded toward zero: the driver interpolates at f32-like precision and narrows toward zero. The section 5.3 vector cannot tell the two narrowings apart (its exact value is representable). One driver on one device; path A earns no `Features` flag from this (section 15). |

## 17. Documents this change updates

- `README.md`: the RFC index line (`0002-0015`) and a status row for 16-bit
  shader I/O, next to the mesh row.
- `docs/architecture.md`: the design-record table row.
- [RFC 0003](0003-spirv-backend.md): the graphics-stages bullet points at this
  RFC for 16-bit interfaces.
- [RFC 0014](0014-mesh-shaders.md): the census row, section 5.5's
  `mesh compressed export` sentence and risk R7 point at this RFC.

No code and no test changes: `Io`, the entry points, `Features` and the demos are
as they are, and the slices change them one issue at a time.

Verification of this change: `python -B -I tools/privacy_scan.py .` reports 0
hits, and every relative link in the touched files resolves. `RUSTDOCFLAGS="-D
warnings" cargo doc` fails on `main` today on a
`rustdoc::redundant_explicit_links` lint in
`crates/gantry-host-api/src/descriptor.rs`; that is a pre-existing finding in
code this docs-only change does not touch and is not fixed here.

## 18. Risks

| # | Risk | Mitigation |
|---:|---|---|
| R1 | Path B's interpolant is the rasterizer's, so an interior value can differ from the console's by up to one f16 ulp when the vertex differences are exact in f16 (and by an unbounded-by-this-RFC amount when a delta is inexact, O3), and a program that depends on a bit-exact varying (a hash of an interpolated value, an exact compare) would differ. The 32-bit path already has the same property. | Stated in D2 and section 6.3, bounded by the tolerance tier, measured on the dev device. The exact tier covers what the shader controls. |
| R2 | The vertex/pixel width contract is the caller's (section 7.3): a mismatch is a silent wrong value, since both sides are `vec4<f32>` and Vulkan and `VkHost` cannot see it. | `check_param_link` as a pure function the adapter and the demos call; the two `ParamWidths` come from one signature; per-module checks refuse a half row read as f32 and the reverse. A module-level marker the host could scan is possible later and costs a SPIR-V annotation. |
| R3 | A program that reads the half a p2 leaves untouched (`D == S2`) reads zero here, not the f32 intermediate's bits (section 9.3). | Recorded as a fidelity gap, counted by the post-F2 census (O5); no compiler is known to emit the dependent shape. |
| R4 | The O1 mapping of exported halves to `attr_chan`/`attr_word` may be wrong for real programs while every demo passes (both ends use it). | The open item and its independent check; the mapping is one table (section 7.1) and one constant in each lowering. |
| R5 | `s_round_mode`/`s_denorm_mode` are ignored for every other f16 opcode. A program that sets a non-default half mode and interpolates is refused, but one that sets it and does only f16 arithmetic still rounds to the default. | Pre-existing (section 15); the interpolation refusal keeps this RFC from adding a new silent case. |
| R6 | The tolerance tier on a software rasterizer (lavapipe) may count fewer exact pixels than the hardware. | The tier is a bound (one ulp), not a count; the counts are printed, not asserted. |
| R7 | The 4,570 and 482 records do not all translate once the 16-bit refusals are gone (section 1.1): the figure is the records stopped by the gates, not the records F1 and F2 convert. | Section 14's post-F2 census reports the records left behind by name; this RFC predicts none of the counts. |
