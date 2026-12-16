# RFC 0020 — Open Clean-Room Shader Conformance & Differential Suite

- **Status:** Proposed (Target: `v0.2.0`)
- **Crates:** `gfx10-spv`, `gantry-host`

## Problem

Gantry's current shader proofs rely on hand-assembled GFX10.3 machine words in unit tests and demos. While exact and clean-room, hand-encoded sequences do not systematically stress compiler-generated register allocation, deep CFG topologies, or HLSL/GLSL-to-RDNA2 codegen patterns.

## Proposed Design

1. **Open shader suite:** Author an MIT-licensed suite of HLSL/GLSL/OpenCL compute, vertex, fragment, and mesh shaders (math, PBR lighting, shadow PCF, skinning, parallel prefix sum, raymarching, clustered culling, bindless sampling, 16-bit packed I/O).
2. **Reproducible compilation:** Compile the suite to GFX10.3 (`gfx1030`) machine code using open-source **LLVM `amdgpu`** (`clang` / `llc -mcpu=gfx1030`) and/or **Mesa ACO / DXC+RGA** to produce deterministic test fixtures.
3. **Three-way differential oracle:**
   - **Validity:** Every emitted SPIR-V module passes `spirv-val --target-env vulkan1.3`.
   - **Reference semantics:** Compare emitted SPIR-V execution against the RFC 0016 CPU GFX10 reference interpreter.
   - **Hardware execution:** Run compiled shaders on `VkHost` (`llvmpipe` in CI + Tier-1 RDNA3) and assert bit-exact / ULP-bounded CPU readbacks.
4. **Visual regression demo suite:** Expand visual PNG regression proofs alongside numeric readbacks to cover `MeshEXT`, bindless BCn/sampler atlases, and wave/DPP/LDS/barycentric rendering.
5. **CI metrics:** Record `spirv-val` pass counts, suite coverage, and compile latency in CI artifacts and release notes.

## Exit Criteria

- CI job running `spirv-val` and `llvmpipe` readback across the open shader suite with 0 failures and 0 validation errors.
