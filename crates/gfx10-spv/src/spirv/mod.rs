//! GFX10 to SPIR-V emitters (`emit`, `emit_io`, `emit_compute*`,
//! `emit_vertex_root`, `emit_fragment_root`, `emit_address_probe`).
//!
//! The IR in [`crate::ir`] is already SSA: every [`Value`]
//! is one register dword at one point in the program, instructions carry the
//! values they read and write, and loop-carried state is in [`crate::ir::Phi`]s. That
//! maps onto SPIR-V directly — one `OpType`/`OpConstant`/`OpPhi` id per IR
//! value, and no register variables at all for straight-line code.
//!
//! Implemented slices and sweeps:
//!
//! - **S1**: module header, capability, memory model, entry point, function
//!   and block structure (`OpBranch`, `OpReturn`).
//! - **S2**: literal moves, basic float ops and hardware exports (`exp`) via
//!   `emit_io`.
//! - **S3 / Fidelity / Sweeps 1 & 4**: vector and scalar ALU, VOP3/SDWA/DPP
//!   float modifiers, legacy denormal flush & quadrant-reduced `v_sin`/`v_cos`,
//!   all 16 `f32` compares, `v_cmp[x]_class_f32`, 32-bit/16-bit converts,
//!   portable pure-32-bit scalar/packed 16-bit VALU (`half`), and 64-bit
//!   carry/borrow & compares (`wide`), without `Float16`/`Int16`.
//! - **S4 / S4b / S4c**: structured divergence (`crate::cfg::plan`), phis,
//!   compares/select, per-invocation EXEC masks, and EXEC-predicated global
//!   and MUBUF memory.
//! - **S5a / S5b / S5c / #240 / #264**: scalar memory (`s_load_dword*`,
//!   `s_buffer_load_dword*`), raw & structured MUBUF (`idxen`/`offen`/
//!   `OOB_SELECT`), sub-dword buffer/global loads and Device-CAS stores, 32-bit
//!   buffer/global integer atomics, and bounded `Function`-storage `scratch_*`.
//! - **S5e / #212 / #244 / #254 / #262**: RFC 0005 aliased set-0 textures,
//!   samplers, and storage images (`1D`, `1DArray`, `2D`, `2DArray`, `3D`,
//!   `Cube`, `CubeArray`, `R32Uint` storage & atomics, `image_sample*`,
//!   `image_gather4*`, `image_load_mip`, `image_get_resinfo`, `image_get_lod`,
//!   cube ALU, `unorm`/`a16`, NSA).
//! - **TV1 / #278**: RFC 0012 `tbuffer_{load,store}_format_*` with a static
//!   `FORMAT` (`typed_buffer.rs`, `emit_stage/typed.rs`): shared `decode` and
//!   `encode` functions driven by a format row, over the MUBUF address and
//!   bounds path.
//! - **S6**: wave decisions (`s_cbranch_{exec,vcc}{z,nz}`), `v_mbcnt`,
//!   lane broadcasts, and exact subgroup size requests.
//! - **S7 / #264 / #266**: LDS (`Workgroup` `[u32; N]`, wide/pair/subword
//!   loads & stores, dword atomics including `ds_rsub`/`ds_wrxchg`, add-tid),
//!   DPP cross-lane moves, `ds_swizzle_b32`/`ds_bpermute_b32` (Compute and
//!   Graphics without LDS), `s_barrier`, and scalar SCC including 64-bit scalar
//!   shifts/`s_bfm_b64`/bit-scans (`wide`).
//! - **#214 / #246 / #248**: stage-neutral `emit_stage` core with RFC 0008
//!   `RootBlock` / `SgprBinding` root signatures across `emit_compute_root`,
//!   `emit_vertex_root`, and `emit_fragment_root` (`v_interp_*`, `s_wqm_*`,
//!   `OpDemoteToHelperInvocation`, implicit-LOD sampling).
//! - **#310 (RFC 0015 F1)**: `emit_vertex_root_with` and `ParamWidths`: a
//!   compressed or packed export to a caller-declared half row is widened
//!   exactly into the row's `Location`; `check_param_link` checks both stages'
//!   widths.
//! - **#315 (RFC 0015 F2)**: `emit_fragment_root_with`: a
//!   `v_interp_p1ll_f16` / `v_interp_p2_f16` pair on a caller-declared half row
//!   reads the row's `Location`, rounds once to f16 and writes the half
//!   `op_sel[3]` selects.
//! - **#330 (RFC 0014 section 12.7)**: `emit_mesh_root_with`: the mesh stage
//!   takes `ParamWidths`, so a compressed or packed parameter export to a
//!   caller-declared half row is widened exactly as the vertex stage's.
//! - **#363**: `ParamWidths::with_split_half_rows`: a plain 4-dword export
//!   to a split half row `r` writes dwords 0-1 to `Location r` and dwords
//!   2-3 to `Location r + 1` (vertex and mesh alike), and the pixel stage's
//!   `attr r` channels 2 and 3 read `Location r + 1`; a split pair that is
//!   not two half rows is `split half row` and any direct use of `r + 1` is
//!   `split half row conflict`; a split at row 31 would declare
//!   `Location 32` and is refused the same way, as is a split row the
//!   output program never writes dwords 2/3 of.
//! - **#437**: `ParamWidths::{with_param_locations, with_split_half_row_targets,
//!   pack_locations}` decouples console parameter rows from Vulkan `Location`s
//!   so split 16-bit rows work beside occupied adjacent rows, consecutive
//!   split rows, and at `param31`; multi-export partial Vertex `OutLoc`s
//!   preserve earlier components via entry zero-initialization and per-component
//!   `OpAccessChain` stores.
//! - **#471**: `ParamWidths::{with_half_row_masks, half_mask, pack_row_masks}`
//!   generalizes whole-row `half_rows` to per-dword 4-bit `half_mask`s across
//!   Vertex, Mesh, and Fragment via non-straddling `row_channel_layout`,
//!   allowing 1-Location mixed rows (`0b0001`/`0b0010`/`0b0100` with `EN=0x7`)
//!   and independent slot-0/slot-1 interpolation modes.
//! - **#373**: `ParamWidths::with_raw_barycentrics`: opt-in raw reads of
//!   perspective-centre barycentrics `(i, j)` via `BaryCoordKHR.y`/`.z`
//!   (`FragmentBarycentricKHR` + `SPV_KHR_fragment_shader_barycentric`
//!   emitted only when raw-read); other barycentric kinds and evaluation
//!   points keep `"raw barycentric read"`, and existing modules stay
//!   word-identical while the flag is off.
//! - **S8a-S8d (RFC 0014)**: `emit_mesh_root`: one `MeshEXT` entry point for a
//!   mesh program, lane-local or wave-state, the join form for a group of
//!   several waves, and (S8d) LDS and `s_barrier` lowered as in compute.
//!
//! Stage and I/O conventions are the contract with the host: a vertex shader
//! writes `gl_Position` from the position export, a fragment shader returns
//! its colour exports in order, and a compute shader uses the requested
//! workgroup size. Those are fixed by the stage contract, not invented per
//! shader.

mod alu_spec;
mod emit_stage;
mod exec;
mod half;
mod half_live;
mod helper_lane;
mod memory_helpers;
mod pc_rel;
mod resource_prov;
mod root;
mod setreg;
#[cfg(test)]
mod tests;
mod typed_buffer;
mod wave_reduce;
mod wide;
mod wqm;

use crate::ShaderError;
use crate::gfx10::{Dpp, Fields, Operand, inline_float};
use crate::io::{Io, Target};
use crate::ir::{Exit, Inst, Program, Reg, Value};
use alu_spec::{
    ABS_MASK, INF_BITS, MIN_NORMAL, MIX_SUBNORMAL_SCALE, MIX_U32S, SHIFT_MASK, SIGN_BIT, Ty,
    alu_spec,
};
use memory_helpers::{
    GlobalOp, LdsKind, MubufOp, ScratchOp, VSHARP_HALF_LIMIT, buffer_load_dwords,
    is_ds_wave_shuffle, is_lds, lds_access, parse_global, parse_scratch, s_buffer_dword_offset,
};
use std::collections::HashMap;
use typed_buffer::{
    is_runtime_format, mubuf_op, runtime_format_literals, typed_access, typed_literals,
};

const MESH_ONLY: ShaderError = ShaderError::Unsupported {
    offset: 0,
    what: "mesh stage",
};
pub use emit_stage::{MeshOptions, MeshShape, MeshTopology, emit_mesh_root, emit_mesh_root_with};
pub use emit_stage::{
    ParamWidths, PosChannel, PosSemantic, PositionOutputs, VertexOptions, check_param_link,
    emit_compute, emit_compute_root, emit_compute_with_initial_round, emit_compute_with_lds,
    emit_fragment_root, emit_fragment_root_with, emit_vertex_root, emit_vertex_root_with,
};
pub use root::{
    ComputeRoot, HeapBinding, HeapKind, RootBlock, RootField, RootMember, RootShape, SgprBinding,
    StageRoot,
};

/// How helper-lane, unlaunched-lane, and bringup approximation gaps are handled.
///
/// The default is [`Self::Strict`], preserving exact static soundness refusals
/// across every stage. [`Self::Approximate`] is an explicit opt-in bringup
/// policy that relaxes unproven Fragment helper-lane/WQM/movrel refusals
/// (guarding unproven WQM memory/image stores and demotes with
/// `!HelperInvocation`, exempting fragment `exp` output stores whose helper
/// lanes Vulkan discards, and masking Fragment ballots with `!HelperInvocation`),
/// permits masked image samples, permits unproven `permlane` / unlaunched
/// mask-bit reads (masking unlaunched bits to 0), and substitutes `0` when a
/// PC-derived register is read as an old destination or narrowed-EXEC/d16 data
/// value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HelperLanePolicy {
    /// Refuse operations whose helper-lane, WQM, unlaunched-lane, or PC-data
    /// exactness cannot be statically proven (default).
    #[default]
    Strict,
    /// Explicit opt-in bringup approximation: relaxes unproven helper-lane,
    /// WQM, masked-sample, permlane/unlaunched mask-bit, fragment movrel, and
    /// PC-derived old-destination/data refusals as documented on the enum.
    Approximate,
}

/// How `image_bvh_intersect_ray` and `image_bvh64_intersect_ray` are lowered.
///
/// The default is [`Self::Refuse`], preserving exact opcode-name refusals and
/// zero SPIR-V changes for existing callers. Future RFC 0017 software
/// traversal (BV2–BV4) can add a dedicated variant without breaking callers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BvhMode {
    /// Refuse `image_bvh_intersect_ray` and `image_bvh64_intersect_ray` by
    /// exact opcode name (default).
    #[default]
    Refuse,
    /// Explicit opt-in miss stub: validate all public RDNA 2 §8.2.10 static
    /// restrictions and operand definitions, then write `0xFFFF_FFFF`
    /// (`INVALID_NODE`) to all 4 destination VGPRs (EXEC-masked), with zero
    /// node-layout assumptions and zero RT extensions.
    StubMiss,
}

/// Per-instruction-site static sampler binding (RFC 0008 §5).
///
/// Directs the emitter to resolve the sampler operand of the `image_sample*`,
/// `image_gather4*`, or `image_get_lod` instruction at `(block, inst)` in
/// `program.blocks[block].insts[inst]` from entry `index` of
/// [`RootBlock::sampler_table`] (`index < count`), ignoring the physical SGPRs
/// named by the instruction's `sampler` operand at that site.
///
/// Unlike [`SgprBinding::StaticSampler`], this requires no free SGPRs and
/// places no restriction on other uses of those SGPRs elsewhere in the
/// program.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StaticSamplerSite {
    pub block: usize,
    pub inst: usize,
    pub index: u32,
    pub count: u32,
}

/// Host-guaranteed read-only / non-aliasing resource contract for Fragment
/// helper-lane faithfulness analysis.
///
/// Default is empty (strictly conservative: any image write poisons all
/// texel-reading image ops, and any buffer/global write poisons all
/// non-`.rodata` buffer/global loads). Each variant carries an explicit
/// Vulkan 1.3 host precondition that the caller must uphold for the draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReadOnlyResource {
    /// `RootShape::Descriptor` at `RootBlock` field `field`: host guarantees
    /// its backing byte range is never written by any invocation in this draw.
    RootDescriptor { field: usize },
    /// Byte slice `[offset, offset + bytes)` inside descriptor table range
    /// `range` of `RootShape::Table` at `RootBlock` field `field`: host
    /// guarantees every descriptor (V# or T#) loaded from within this byte
    /// range of that table range targets read-only memory/images disjoint from
    /// every write/atomic in this draw.
    TableRange {
        field: usize,
        range: u32,
        offset: u32,
        bytes: u32,
    },
    /// Root 64-bit GPU VA stored in `RootShape::Constants` at `(field, lo_dword)`
    /// (and `lo_dword + 1`): host guarantees `global_load*` derived strictly
    /// from this base pointer targets read-only memory disjoint from every
    /// write/atomic in this draw, and all offsets from that base stay within
    /// the read-only buffer.
    RootPointer { field: usize, lo_dword: u32 },
    /// Host guarantees that no `VkImage` bound as a writable storage image
    /// (set 0 binding 2) is also sampled via `image_sample*` or
    /// `image_gather4*` (set 0 binding 0) in this draw (e.g. all sampled
    /// textures are in `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL`).
    /// Does NOT exempt `image_load*` (which may read RW storage images).
    SampledImagesDisjointFromStorageWrites,
    /// Stricter companion to `SampledImagesDisjointFromStorageWrites`: host
    /// additionally guarantees that no `image_load*` / `image_load_mip` in
    /// this draw targets any `VkImage` written by `image_store*` /
    /// `image_atomic_*` in this draw.
    ImageLoadsDisjointFromStorageWrites,
}

/// Numeric component class of a Fragment stage colour render-target output
/// (`mrt0`..`mrt7`).
///
/// GFX10 `exp mrtN` carries no format metadata: for integer render targets
/// (`R32Uint`, `R32G32Uint`, `R16Sint`, etc.) Vulkan requires the Fragment
/// `Output` variable at `Location N` to be `uvec4` or `ivec4` rather than
/// `vec4`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColorOutputKind {
    /// Floating-point / normalized render target (`vec4`, the default).
    #[default]
    Float,
    /// Unsigned integer render target (`uvec4`).
    Uint,
    /// Signed integer render target (`ivec4`).
    Sint,
}

/// Stage-neutral emitter options (private fields + builder methods so future
/// knobs stay non-breaking).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmitOptions {
    bvh_mode: BvhMode,
    initial_half_round: u8,
    static_sampler_sites: Vec<StaticSamplerSite>,
    readonly_resources: Vec<ReadOnlyResource>,
    helper_lane_policy: HelperLanePolicy,
    color_output_kinds: [ColorOutputKind; 8],
}

impl Default for EmitOptions {
    fn default() -> Self {
        Self {
            bvh_mode: BvhMode::Refuse,
            initial_half_round: setreg::FP_ROUND_RNE,
            static_sampler_sites: Vec::new(),
            readonly_resources: Vec::new(),
            helper_lane_policy: HelperLanePolicy::Strict,
            color_output_kinds: [ColorOutputKind::Float; 8],
        }
    }
}

impl EmitOptions {
    /// Select how `image_bvh_intersect_ray` and `image_bvh64_intersect_ray` are
    /// lowered.
    pub fn with_bvh_mode(mut self, mode: BvhMode) -> Self {
        self.bvh_mode = mode;
        self
    }

    /// Configured BVH lowering mode.
    pub fn bvh_mode(&self) -> BvhMode {
        self.bvh_mode
    }

    /// Override the initial double/half `FP_ROUND[3:2]` mode at wave launch.
    pub fn with_initial_half_round(mut self, mode: u8) -> Self {
        self.initial_half_round = mode;
        self
    }

    /// Configured initial double/half `FP_ROUND[3:2]` mode.
    pub fn initial_half_round(&self) -> u8 {
        self.initial_half_round
    }

    /// Override the sampler operand at specific image instruction sites with
    /// entries from [`RootBlock::sampler_table`].
    pub fn with_static_sampler_sites(
        mut self,
        sites: impl IntoIterator<Item = StaticSamplerSite>,
    ) -> Self {
        self.static_sampler_sites.extend(sites);
        self
    }

    /// Configured per-site static sampler overrides.
    pub fn static_sampler_sites(&self) -> &[StaticSamplerSite] {
        &self.static_sampler_sites
    }

    /// Declare host-guaranteed read-only or non-aliasing resources for Fragment
    /// helper-lane faithfulness analysis.
    pub fn with_readonly_resources(
        mut self,
        resources: impl IntoIterator<Item = ReadOnlyResource>,
    ) -> Self {
        self.readonly_resources.extend(resources);
        self
    }

    /// Configured read-only / non-aliasing resource contracts.
    pub fn readonly_resources(&self) -> &[ReadOnlyResource] {
        &self.readonly_resources
    }

    /// Select how Fragment helper-lane participation and WQM exactness gaps are
    /// handled.
    pub fn with_helper_lane_policy(mut self, policy: HelperLanePolicy) -> Self {
        self.helper_lane_policy = policy;
        self
    }

    /// Configured Fragment helper-lane policy.
    pub fn helper_lane_policy(&self) -> HelperLanePolicy {
        self.helper_lane_policy
    }

    /// Declare numeric component classes for Fragment `mrt0`..`mrt7` outputs.
    pub fn with_color_output_kinds(mut self, kinds: [ColorOutputKind; 8]) -> Self {
        self.color_output_kinds = kinds;
        self
    }

    /// Configured Fragment `mrt0`..`mrt7` output classes.
    pub fn color_output_kinds(&self) -> [ColorOutputKind; 8] {
        self.color_output_kinds
    }
}

/// [`emit_compute_root`] with explicit [`EmitOptions`].
#[allow(clippy::too_many_arguments)]
pub fn emit_compute_root_with(
    program: &Program,
    io: &Io,
    root: &RootBlock,
    bindings: &[(u8, SgprBinding)],
    local_size: [u32; 3],
    lds_bytes: u32,
    options: EmitOptions,
) -> Result<SpirvModule, ShaderError> {
    emit_stage::emit_stage_with_emit_options(
        program,
        io,
        emit_stage::RootMode::Root(StageRoot {
            block: root,
            bindings,
        }),
        emit_stage::StageConfig::Compute {
            local_size,
            lds_bytes,
        },
        VertexOptions::default(),
        &ParamWidths::default(),
        options,
    )
}

/// [`emit_compute_with_lds`] with explicit [`EmitOptions`].
#[allow(clippy::too_many_arguments)]
pub fn emit_compute_with_options(
    program: &Program,
    io: &Io,
    push_dwords: u32,
    local_size: [u32; 3],
    lds_bytes: u32,
    options: EmitOptions,
) -> Result<SpirvModule, ShaderError> {
    emit_stage::emit_stage_with_emit_options(
        program,
        io,
        emit_stage::RootMode::Legacy(push_dwords),
        emit_stage::StageConfig::Compute {
            local_size,
            lds_bytes,
        },
        VertexOptions::default(),
        &ParamWidths::default(),
        options,
    )
}

/// [`emit_vertex_root_with`] with explicit [`EmitOptions`].
#[allow(clippy::too_many_arguments)]
pub fn emit_vertex_root_with_options(
    program: &Program,
    io: &Io,
    root: &RootBlock,
    bindings: &[(u8, SgprBinding)],
    vertex_options: VertexOptions,
    widths: &ParamWidths,
    options: EmitOptions,
) -> Result<SpirvModule, ShaderError> {
    emit_stage::emit_stage_with_emit_options(
        program,
        io,
        emit_stage::RootMode::Root(StageRoot {
            block: root,
            bindings,
        }),
        emit_stage::StageConfig::Vertex,
        vertex_options,
        widths,
        options,
    )
}

/// [`emit_fragment_root_with`] with explicit [`EmitOptions`].
#[allow(clippy::too_many_arguments)]
pub fn emit_fragment_root_with_options(
    program: &Program,
    io: &Io,
    root: &RootBlock,
    bindings: &[(u8, SgprBinding)],
    widths: &ParamWidths,
    options: EmitOptions,
) -> Result<SpirvModule, ShaderError> {
    emit_stage::emit_stage_with_emit_options(
        program,
        io,
        emit_stage::RootMode::Root(StageRoot {
            block: root,
            bindings,
        }),
        emit_stage::StageConfig::Fragment,
        VertexOptions::default(),
        widths,
        options,
    )
}

/// [`emit_mesh_root_with`] with explicit [`EmitOptions`].
#[allow(clippy::too_many_arguments)]
pub fn emit_mesh_root_with_options(
    program: &Program,
    io: &Io,
    root: &RootBlock,
    bindings: &[(u8, SgprBinding)],
    shape: MeshShape,
    mesh_options: MeshOptions,
    widths: &ParamWidths,
    options: EmitOptions,
) -> Result<SpirvModule, ShaderError> {
    emit_stage::emit_stage_with_emit_options(
        program,
        io,
        emit_stage::RootMode::Root(StageRoot {
            block: root,
            bindings,
        }),
        emit_stage::StageConfig::Mesh(shape),
        VertexOptions {
            flip_y: mesh_options.flip_y,
        },
        widths,
        options,
    )
}

/// Which pipeline stage the program is for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stage {
    Vertex,
    Fragment,
    Compute,
    Mesh,
}

impl Stage {
    fn execution_model(self) -> u32 {
        match self {
            // SPIR-V ExecutionModel: Vertex = 0, Fragment = 4, GLCompute = 5.
            Stage::Vertex => 0,
            Stage::Fragment => 4,
            Stage::Compute => 5,
            Stage::Mesh => 5365,
        }
    }
}

/// A finished SPIR-V module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpirvModule {
    pub words: Vec<u32>,
    /// The fixed texture ABI the module declares, if any (RFC 0005).
    pub texture: Option<TextureReflection>,
    /// RFC 0006 section 4.6: the exact subgroup width a wave-state module
    /// needs (64 for wave64, 32 otherwise). `None` means lane-local, which
    /// runs at the device default and may split into wave32 halves.
    pub required_subgroup_size: Option<u32>,
    /// RFC 0007 section 5.2: the byte size of the module's `Workgroup` array,
    /// rounded up to a whole dword; 0 when the module declares no LDS.
    pub lds_array_bytes: u32,
    /// RFC 0007 section 6.1: whether the module emits
    /// `OpGroupNonUniformShuffle` for a DPP cross-lane move.
    pub uses_subgroup_shuffle: bool,
    /// Whether the module emits `OpGroupNonUniformBallot` for an EXEC mask
    /// (an S6a/S6b wave decision or a `fi = 0` DPP).
    pub uses_subgroup_ballot: bool,
    /// Whether the module emits `OpGroupNonUniform*` arithmetic reductions
    /// (`SMin`/`UMin`/`SMax`/`UMax`/`BitwiseAnd`/`BitwiseOr`).
    pub uses_subgroup_arithmetic: bool,
}

/// RFC 0005's fixed texture ABI, as one translated module declares it.
///
/// This is a fixed record, not a list of the shader's descriptors: the T# and
/// S# values are runtime data, so the module declares the same set and
/// bindings for every shader that uses image or sampler instructions. The
/// host uses it to pick the layout and the descriptor-buffer pipeline flag.
/// The types are fixed by the RFC and aliased across image dimensions: binding
/// 0 is a `UniformConstant` runtime array of `OpTypeImage %float <dim> ... 1
/// Unknown` (covering `1D`, `1DArray`, `2D`, `2DArray`, `3D`, `Cube`,
/// `CubeArray`), binding 1 is a `UniformConstant` runtime array of
/// `OpTypeSampler`, and binding 2 is a `UniformConstant` runtime array of
/// `OpTypeImage %float/%uint <dim> ... 2 Unknown/R32ui` storage images (`1D`,
/// `1DArray`, `2D`, `2DArray`, `3D`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TextureReflection {
    /// The runtime-owned descriptor set (`DescriptorSet` decoration).
    pub set: u32,
    /// The `SAMPLED_IMAGE` runtime array (the image slots).
    pub image_binding: u32,
    /// The `SAMPLER` runtime array (the sampler slots).
    pub sampler_binding: u32,
    /// The `STORAGE_IMAGE` runtime array (the storage image slots).
    pub storage_image_binding: u32,
    /// Whether the module loads images (`image_load`/`image_sample`).
    pub uses_images: bool,
    /// Whether the module consumes samplers (`image_sample`, S5e2).
    pub uses_samplers: bool,
    /// Whether the module accesses storage images (binding 2).
    pub uses_storage_images: bool,
}

impl TextureReflection {
    /// SPIR-V `DescriptorSet` for the fixed texture set.
    pub const SET: u32 = 0;
    /// SPIR-V `Binding` of the sampled-image runtime array.
    pub const IMAGE_BINDING: u32 = 0;
    /// SPIR-V `Binding` of the sampler runtime array.
    pub const SAMPLER_BINDING: u32 = 1;
    /// SPIR-V `Binding` of the storage-image runtime array.
    pub const STORAGE_IMAGE_BINDING: u32 = 2;

    /// S5e1's reflection: the image array only, no samplers.
    pub const fn image_only() -> Self {
        Self {
            set: Self::SET,
            image_binding: Self::IMAGE_BINDING,
            sampler_binding: Self::SAMPLER_BINDING,
            storage_image_binding: Self::STORAGE_IMAGE_BINDING,
            uses_images: true,
            uses_samplers: false,
            uses_storage_images: false,
        }
    }

    /// S5e2's reflection: `image_sample` consumes both arrays.
    pub const fn image_and_sampler() -> Self {
        Self {
            set: Self::SET,
            image_binding: Self::IMAGE_BINDING,
            sampler_binding: Self::SAMPLER_BINDING,
            storage_image_binding: Self::STORAGE_IMAGE_BINDING,
            uses_images: true,
            uses_samplers: true,
            uses_storage_images: false,
        }
    }

    /// Storage-only reflection: `image_store` consumes binding 2 only.
    pub const fn storage_only() -> Self {
        Self {
            set: Self::SET,
            image_binding: Self::IMAGE_BINDING,
            sampler_binding: Self::SAMPLER_BINDING,
            storage_image_binding: Self::STORAGE_IMAGE_BINDING,
            uses_images: false,
            uses_samplers: false,
            uses_storage_images: true,
        }
    }
}

// SPIR-V opcodes used by this slice.
const OP_CAPABILITY: u32 = 17;
const OP_MEMORY_MODEL: u32 = 14;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_TYPE_VOID: u32 = 19;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_FUNCTION: u32 = 54;
/// SPIR-V FunctionControl::DontInline (`0x2`): emit on outlined helpers so
/// compilers that honor the hint avoid re-inlining them into the entry point.
const FN_CONTROL_DONT_INLINE: u32 = 0x2;
const OP_FUNCTION_PARAMETER: u32 = 55;
const OP_FUNCTION_END: u32 = 56;
const OP_FUNCTION_CALL: u32 = 57;
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_RETURN: u32 = 253;
const OP_RETURN_VALUE: u32 = 254;
const OP_UNREACHABLE: u32 = 255;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_EXT_INST_IMPORT: u32 = 11;
const OP_EXT_INST: u32 = 12;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_DECORATE: u32 = 71;
const OP_COMPOSITE_CONSTRUCT: u32 = 80;
const DECORATION_LOCATION: u32 = 30;
/// SPIR-V ExecutionMode OriginUpperLeft: Vulkan's framebuffer origin.
const EXECUTION_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
/// SPIR-V ExecutionMode LocalSize.
const EXECUTION_MODE_LOCAL_SIZE: u32 = 17;
const STORAGE_OUTPUT: u32 = 3;

const MAGIC: u32 = 0x0723_0203;
/// SPIR-V 1.6: Vulkan 1.3 accepts it without extra features.
const VERSION: u32 = 0x0001_0600;
/// Capability Shader, memory model Logical, addressing model GLSL450.
const CAPABILITY_SHADER: u32 = 1;
const CAPABILITY_FLOAT64: u32 = 10;
const MEMORY_MODEL_LOGICAL: u32 = 0;
const ADDRESSING_GLSL450: u32 = 1;

// SPIR-V opcodes and types the multi-block emitter needs.
const OP_UNDEF: u32 = 1;
const OP_TYPE_BOOL: u32 = 20;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_U_CONVERT: u32 = 113;
const OP_S_CONVERT: u32 = 114;
const OP_CONVERT_U_TO_PTR: u32 = 120;
const OP_IADD: u32 = 128;
const OP_IMUL: u32 = 132;
const MEMORY_ACCESS_ALIGNED: u32 = 2;
const OP_CONSTANT_TRUE: u32 = 41;
const OP_CONSTANT_FALSE: u32 = 42;
const OP_COPY_OBJECT: u32 = 83;
const OP_BITCAST: u32 = 124;
const OP_IS_NAN: u32 = 156;
const OP_BITWISE_AND: u32 = 199;
const OP_NOT: u32 = 200;
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u32 = 195;
const OP_SELECT: u32 = 169;
const OP_LOGICAL_EQUAL: u32 = 164;
const OP_LOGICAL_NOT_EQUAL: u32 = 165;
const OP_LOGICAL_OR: u32 = 166;
const OP_LOGICAL_AND: u32 = 167;
const OP_LOGICAL_NOT: u32 = 168;
const OP_I_EQUAL: u32 = 170;
const OP_I_NOT_EQUAL: u32 = 171;
const OP_U_GREATER_THAN: u32 = 172;
const OP_S_GREATER_THAN: u32 = 173;
const OP_U_GREATER_THAN_EQUAL: u32 = 174;
const OP_S_GREATER_THAN_EQUAL: u32 = 175;
const OP_U_LESS_THAN: u32 = 176;
const OP_S_LESS_THAN: u32 = 177;
const OP_U_LESS_THAN_EQUAL: u32 = 178;
const OP_S_LESS_THAN_EQUAL: u32 = 179;
const OP_F_ORD_EQUAL: u32 = 180;
const OP_F_UNORD_EQUAL: u32 = 181;
const OP_F_ORD_NOT_EQUAL: u32 = 182;
const OP_F_UNORD_NOT_EQUAL: u32 = 183;
const OP_F_ORD_LESS_THAN: u32 = 184;
const OP_F_UNORD_LESS_THAN: u32 = 185;
const OP_F_ORD_GREATER_THAN: u32 = 186;
const OP_F_UNORD_GREATER_THAN: u32 = 187;
const OP_F_ORD_LESS_THAN_EQUAL: u32 = 188;
const OP_F_UNORD_LESS_THAN_EQUAL: u32 = 189;
const OP_F_ORD_GREATER_THAN_EQUAL: u32 = 190;
const OP_F_UNORD_GREATER_THAN_EQUAL: u32 = 191;
const OP_PHI: u32 = 245;
const OP_LOOP_MERGE: u32 = 246;
const OP_SELECTION_MERGE: u32 = 247;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_SWITCH: u32 = 251;
const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
const OP_BITWISE_OR: u32 = 197;

// S7b: the dword LDS atomics (RFC 0007 section 5.5).
const OP_ATOMIC_LOAD: u32 = 227;
const OP_ATOMIC_COMPARE_EXCHANGE: u32 = 230;
const OP_ATOMIC_I_ADD: u32 = 234;
const OP_ATOMIC_I_SUB: u32 = 235;
const OP_ATOMIC_S_MIN: u32 = 236;
const OP_ATOMIC_U_MIN: u32 = 237;
const OP_ATOMIC_S_MAX: u32 = 238;
const OP_ATOMIC_U_MAX: u32 = 239;
const OP_ATOMIC_AND: u32 = 240;
const OP_ATOMIC_OR: u32 = 241;
const OP_ATOMIC_XOR: u32 = 242;
/// Relaxed: the atomic is indivisible, and the `s_barrier` (S7d) supplies the
/// acquire-release edge. Vulkan forbids `Relaxed | WorkgroupMemory` on an
/// atomic (VUID-StandaloneSpirv-MemorySemantics-10871), so no storage-class
/// bit is set; the pointer is Workgroup storage and the barrier's
/// `AcquireRelease | WorkgroupMemory` names the edge.
const MEMORY_SEMANTICS_RELAXED: u32 = 0;
/// S7d: one `s_barrier` becomes one `OpControlBarrier` (RFC 0007 section 5.6).
const OP_CONTROL_BARRIER: u32 = 224;
/// `AcquireRelease | WorkgroupMemory`: every LDS write before the barrier is
/// visible to every invocation after it (RFC 0007 section 5.6). `spirv-val`
/// requires a non-relaxed order to name one of Vulkan's storage classes, and
/// `WorkgroupMemory` is `0x100` (`CrossWorkgroupMemory` is `0x200`).
const MEMORY_SEMANTICS_WORKGROUP_ACQUIRE_RELEASE: u32 = 0x108;

// RFC 0006 section 4.2: a wave decision materialises the mask with one ballot,
// and the branch tests its zero. The ballot is a uvec4 bitfield in
// ScopeSubgroup, not a 64-bit integer.
const OP_GROUP_NON_UNIFORM_BALLOT: u32 = 339;
/// S6b: broadcast one invocation's value (lane 0 or an explicit lane).
const OP_GROUP_NON_UNIFORM_BROADCAST: u32 = 337;
/// S6b: the first active lane of a ballot, for `v_readfirstlane_b32`.
const OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB: u32 = 343;
/// S7c: one DPP instruction's cross-lane move (RFC 0007 section 6.1).
const OP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 345;
/// S7c: whether a DPP source lane is active, for `fi = 0`.
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT: u32 = 341;
const OP_GROUP_NON_UNIFORM_S_MIN: u32 = 353;
const OP_GROUP_NON_UNIFORM_U_MIN: u32 = 354;
const OP_GROUP_NON_UNIFORM_S_MAX: u32 = 356;
const OP_GROUP_NON_UNIFORM_U_MAX: u32 = 357;
const OP_GROUP_NON_UNIFORM_BITWISE_AND: u32 = 359;
const OP_GROUP_NON_UNIFORM_BITWISE_OR: u32 = 360;
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u32 = 365;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u32 = 366;
const GROUP_OP_REDUCE: u32 = 0;
const OP_BIT_COUNT: u32 = 205;
const OP_BITWISE_XOR: u32 = 198;
const OP_I_SUB: u32 = 130;
const OP_I_MUL: u32 = 132;
const CAPABILITY_GROUP_NON_UNIFORM: u32 = 61;
const CAPABILITY_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAPABILITY_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
/// S7c: the DPP shuffle's capability.
const CAPABILITY_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const SCOPE_SUBGROUP: u32 = 3;
/// SPIR-V `Scope` Workgroup: the LDS atomic's scope (RFC 0007 section 5.5).
const SCOPE_WORKGROUP: u32 = 2;
/// `SubgroupLocalInvocationId`: the lane index `v_mbcnt` masks below.
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;

// RFC 0005's fixed texture set and the S5e1/S5e2/storage image shapes.
const CAPABILITY_SAMPLED_1D: u32 = 43;
const CAPABILITY_IMAGE_1D: u32 = 44;
const CAPABILITY_STORAGE_IMAGE_READ_WITHOUT_FORMAT: u32 = 55;
const CAPABILITY_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;
const CAPABILITY_SHADER_NON_UNIFORM: u32 = 5301;
const CAPABILITY_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
const CAPABILITY_SAMPLED_IMAGE_ARRAY_NON_UNIFORM: u32 = 5307;
const CAPABILITY_STORAGE_IMAGE_ARRAY_NON_UNIFORM: u32 = 5309;
const CAPABILITY_MIN_LOD: u32 = 42;
const CAPABILITY_SAMPLED_CUBE_ARRAY: u32 = 45;
const CAPABILITY_IMAGE_QUERY: u32 = 50;
const CAPABILITY_INT64_ATOMICS: u32 = 12;
const CAPABILITY_INT64_IMAGE_EXT: u32 = 5016;
const OP_TYPE_IMAGE: u32 = 25;
const OP_TYPE_SAMPLER: u32 = 26;
const OP_TYPE_SAMPLED_IMAGE: u32 = 27;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
/// RFC 0007 section 5.1: the LDS array's `OpTypeArray`.
const OP_TYPE_ARRAY: u32 = 28;
const OP_IMAGE_TEXEL_POINTER: u32 = 60;
const OP_IMAGE_FETCH: u32 = 95;
const OP_IMAGE_READ: u32 = 98;
const OP_IMAGE_WRITE: u32 = 99;
const OP_SAMPLED_IMAGE: u32 = 86;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u32 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u32 = 88;
const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u32 = 89;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u32 = 90;
const OP_IMAGE_GATHER: u32 = 96;
const OP_IMAGE_DREF_GATHER: u32 = 97;
const OP_IMAGE_QUERY_SIZE_LOD: u32 = 103;
const OP_IMAGE_QUERY_SIZE: u32 = 104;
const OP_IMAGE_QUERY_LOD: u32 = 105;
const OP_IMAGE_QUERY_LEVELS: u32 = 106;
const OP_ATOMIC_EXCHANGE: u32 = 229;
const IMAGE_OPERAND_BIAS: u32 = 1;
/// `OpImageFetch`/`OpImageSampleExplicitLod`'s `Lod` image operand.
const IMAGE_OPERAND_LOD: u32 = 2;
const IMAGE_OPERAND_GRAD: u32 = 4;
const IMAGE_OPERAND_CONST_OFFSET: u32 = 8;
const IMAGE_OPERAND_MIN_LOD: u32 = 128;
const IMAGE_FORMAT_R32UI: u32 = 33;
const IMAGE_FORMAT_R64UI: u32 = 40;
/// GFX10 `SQ_IMG_RSRC_WORD1` `FORMAT` [28:20] for `VK_FORMAT_R32_UINT` (`IMG_FORMAT_32_UINT`).
const FORMAT_R32_UINT: u32 = 0x14;
/// GFX10 `SQ_IMG_RSRC_WORD1` `FORMAT` [28:20] for non-`R32Uint` unsigned integer formats (`IMG_FORMAT_8_8_8_8_UINT`).
const FORMAT_UINT_UNKNOWN: u32 = 0x3C;
/// GFX10 `SQ_IMG_RSRC_WORD1` `FORMAT` [28:20] for stencil-only views (`IMG_FORMAT_8_UINT`).
const FORMAT_STENCIL_UINT: u32 = 0x05;
/// GFX10 `SQ_IMG_RSRC_WORD1` `FORMAT` [28:20] for signed integer formats (`IMG_FORMAT_32_SINT`).
const FORMAT_SINT_UNKNOWN: u32 = 0x15;
/// Bit 29 of `SQ_IMG_RSRC_WORD1`, set on storage (`binding 2`) T# records so
/// `image_load`, `image_load_mip`, and `image_get_resinfo` dispatch to binding 2.
/// `FORMAT` occupies `[28:20]` and `WIDTH_LO` occupies `[31:30]`.
const STORAGE_IMAGE_FLAG: u32 = 1 << 29;
/// S# `word 1` bit 0: set when sampler state is float-only (border, linear, aniso, compare).
pub(super) const SAMPLER_FLOAT_ONLY: u32 = 1;
const STORAGE_CLASS_IMAGE: u32 = 11;
const SCOPE_DEVICE: u32 = 1;
const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;
const DECORATION_NON_UNIFORM: u32 = 5300;
const STORAGE_UNIFORM_CONSTANT: u32 = 0;
/// SPIR-V StorageClass Workgroup, the LDS address space (RFC 0007).
const STORAGE_WORKGROUP: u32 = 4;
const STORAGE_PRIVATE: u32 = 6;
/// SPIR-V StorageClass Function, used for private per-invocation scratch.
const STORAGE_FUNCTION: u32 = 7;
/// MIMG `dim`: 0 is 1D, 1 is 2D, 2 is 3D, 3 is Cube/CubeArray, 4 is 1D array, 5 is 2D array (6/7 MSAA).
const IMAGE_DIM_1D: u32 = 0;
const IMAGE_DIM_2D: u32 = 1;
const IMAGE_DIM_3D: u32 = 2;
const IMAGE_DIM_CUBE: u32 = 3;
const IMAGE_DIM_1D_ARRAY: u32 = 4;
const IMAGE_DIM_2D_ARRAY: u32 = 5;

/// Supported MIMG image dimensions mapped onto SPIR-V `OpTypeImage` `(Dim, Arrayed)`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum ImageShape {
    D1 = 0,
    D1Array = 1,
    D2 = 2,
    D2Array = 3,
    D3 = 4,
    Cube = 5,
    CubeArray = 6,
}

impl ImageShape {
    const COUNT: usize = 7;
    const ALL: [Self; Self::COUNT] = [
        Self::D1,
        Self::D1Array,
        Self::D2,
        Self::D2Array,
        Self::D3,
        Self::Cube,
        Self::CubeArray,
    ];

    fn from_mimg_dim(dim: u8) -> Option<Self> {
        match u32::from(dim) {
            IMAGE_DIM_1D => Some(Self::D1),
            IMAGE_DIM_2D => Some(Self::D2),
            IMAGE_DIM_3D => Some(Self::D3),
            IMAGE_DIM_1D_ARRAY => Some(Self::D1Array),
            IMAGE_DIM_2D_ARRAY => Some(Self::D2Array),
            _ => None,
        }
    }

    const fn index(self) -> usize {
        self as usize
    }

    /// SPIR-V `(Dim, Arrayed)` operands for `OpTypeImage`.
    const fn spirv_dim_arrayed(self) -> (u32, u32) {
        match self {
            Self::D1 => (0, 0),
            Self::D1Array => (0, 1),
            Self::D2 => (1, 0),
            Self::D2Array => (1, 1),
            Self::D3 => (2, 0),
            Self::Cube => (3, 0),
            Self::CubeArray => (3, 1),
        }
    }

    /// Coordinate component count passed to SPIR-V `OpImage*` instructions.
    const fn components(self) -> u8 {
        match self {
            Self::D1 => 1,
            Self::D1Array | Self::D2 => 2,
            Self::D2Array | Self::D3 | Self::Cube => 3,
            Self::CubeArray => 4,
        }
    }

    /// Spatial axis count (excluding array layers/cubes) for mip extent scaling.
    const fn spatial_components(self) -> usize {
        match self {
            Self::D1 | Self::D1Array => 1,
            Self::D2 | Self::D2Array | Self::Cube | Self::CubeArray => 2,
            Self::D3 => 3,
        }
    }

    /// GFX10 MIMG address coordinate count (3 for Cube/CubeArray: `(s, t, face_id)`).
    const fn mimg_coords(self) -> u8 {
        match self {
            Self::D1 => 1,
            Self::D1Array | Self::D2 => 2,
            Self::D2Array | Self::D3 | Self::Cube | Self::CubeArray => 3,
        }
    }

    /// Derivative vector component count for `_d` / `OpImageSampleExplicitLod Grad`.
    const fn grad_components(self) -> u8 {
        match self {
            Self::D1 | Self::D1Array => 1,
            Self::D2 | Self::D2Array => 2,
            Self::D3 | Self::Cube | Self::CubeArray => 3,
        }
    }

    /// GFX10 MIMG derivative component count in VADDR (Cube uses 2D `(ds, dt)`).
    const fn mimg_grad_components(self) -> u8 {
        match self {
            Self::D1 | Self::D1Array => 1,
            Self::D2 | Self::D2Array | Self::Cube | Self::CubeArray => 2,
            Self::D3 => 3,
        }
    }

    /// Offset scalar/vector component count for `ConstOffset`.
    const fn offset_components(self) -> u8 {
        match self {
            Self::D1 | Self::D1Array => 1,
            Self::D2 | Self::D2Array => 2,
            Self::D3 => 3,
            Self::Cube | Self::CubeArray => 0,
        }
    }

    /// Non-arrayed spatial coordinate count for `OpImageQueryLod`.
    const fn query_lod_components(self) -> u8 {
        match self {
            Self::D1 | Self::D1Array => 1,
            Self::D2 | Self::D2Array => 2,
            Self::D3 | Self::Cube | Self::CubeArray => 3,
        }
    }

    const fn is_1d(self) -> bool {
        matches!(self, Self::D1 | Self::D1Array)
    }

    const fn is_cube(self) -> bool {
        matches!(self, Self::Cube | Self::CubeArray)
    }

    const fn is_storage_supported(self) -> bool {
        !matches!(self, Self::Cube | Self::CubeArray)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
struct SampleModifiers {
    compare: bool,
    grad: bool,
    bias: bool,
    lod: bool,
    lod_zero: bool,
    clamp: bool,
    offset: bool,
}

impl SampleModifiers {
    fn is_implicit_lod(self) -> bool {
        !self.lod && !self.lod_zero && !self.grad
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ImageAtomicSpec {
    spirv_op: u32,
    compare_exchange: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum MimgOp {
    Load { mip: bool },
    Store { mip: bool },
    GetResinfo,
    GetLod,
    Sample(SampleModifiers),
    Gather4(SampleModifiers),
    Atomic(ImageAtomicSpec),
}

impl MimgOp {
    fn uses_sampler(self) -> bool {
        matches!(self, Self::Sample(_) | Self::Gather4(_) | Self::GetLod)
    }

    fn allows_cube(self) -> bool {
        matches!(
            self,
            Self::Sample(_) | Self::Gather4(_) | Self::GetLod | Self::GetResinfo
        )
    }
}

/// Table-driven parser for supported GFX10.3 MIMG opcodes.
fn parse_mimg(name: &str) -> Option<MimgOp> {
    match name {
        "image_load" => return Some(MimgOp::Load { mip: false }),
        "image_load_mip" => return Some(MimgOp::Load { mip: true }),
        "image_store" => return Some(MimgOp::Store { mip: false }),
        "image_store_mip" => return Some(MimgOp::Store { mip: true }),
        "image_get_resinfo" => return Some(MimgOp::GetResinfo),
        "image_get_lod" => return Some(MimgOp::GetLod),
        "image_atomic_swap" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                spirv_op: OP_ATOMIC_EXCHANGE,
                compare_exchange: false,
            }));
        }
        "image_atomic_cmpswap" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                spirv_op: OP_ATOMIC_COMPARE_EXCHANGE,
                compare_exchange: true,
            }));
        }
        "image_atomic_add" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                spirv_op: OP_ATOMIC_I_ADD,
                compare_exchange: false,
            }));
        }
        "image_atomic_sub" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                spirv_op: OP_ATOMIC_I_SUB,
                compare_exchange: false,
            }));
        }
        "image_atomic_smin" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                spirv_op: OP_ATOMIC_S_MIN,
                compare_exchange: false,
            }));
        }
        "image_atomic_umin" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                spirv_op: OP_ATOMIC_U_MIN,
                compare_exchange: false,
            }));
        }
        "image_atomic_smax" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                spirv_op: OP_ATOMIC_S_MAX,
                compare_exchange: false,
            }));
        }
        "image_atomic_umax" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                spirv_op: OP_ATOMIC_U_MAX,
                compare_exchange: false,
            }));
        }
        "image_atomic_and" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                spirv_op: OP_ATOMIC_AND,
                compare_exchange: false,
            }));
        }
        "image_atomic_or" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                spirv_op: OP_ATOMIC_OR,
                compare_exchange: false,
            }));
        }
        "image_atomic_xor" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                spirv_op: OP_ATOMIC_XOR,
                compare_exchange: false,
            }));
        }
        _ => {}
    }
    let (is_gather, rest) = if let Some(rest) = name.strip_prefix("image_sample") {
        (false, rest)
    } else if let Some(rest) = name.strip_prefix("image_gather4") {
        (true, rest)
    } else {
        return None;
    };
    let mut mods = SampleModifiers::default();
    for token in rest.split('_').filter(|t| !t.is_empty()) {
        match token {
            "c" => mods.compare = true,
            "d" if !is_gather => mods.grad = true,
            "b" => mods.bias = true,
            "l" => mods.lod = true,
            "lz" => mods.lod_zero = true,
            "cl" => mods.clamp = true,
            "o" => mods.offset = true,
            _ => return None,
        }
    }
    Some(if is_gather {
        MimgOp::Gather4(mods)
    } else {
        MimgOp::Sample(mods)
    })
}
/// GLSL.std.450 `UMin`.
const GLSL_U_MIN: u32 = 38;

struct Writer {
    words: Vec<u32>,
    next_id: u32,
}

impl Writer {
    fn new() -> Self {
        Self {
            words: vec![MAGIC, VERSION, 0, 0, 0],
            next_id: 1,
        }
    }

    fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn op(&mut self, opcode: u32, operands: &[u32]) {
        let word_count = operands.len() as u32 + 1;
        self.words.push((word_count << 16) | opcode);
        self.words.extend_from_slice(operands);
    }

    /// A SPIR-V literal string: UTF-8 plus a NUL, padded to whole words.
    fn string(&mut self, text: &str) -> Vec<u32> {
        let mut bytes = text.as_bytes().to_vec();
        bytes.push(0);
        while bytes.len() % 4 != 0 {
            bytes.push(0);
        }
        bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect()
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

/// Translate one decoded program for `stage`.
///
/// Returns [`ShaderError::Unsupported`] for anything this slice does not
/// handle yet, so a caller can fall back instead of emitting a wrong module.
pub fn emit(program: &Program, stage: Stage) -> Result<SpirvModule, ShaderError> {
    if program.blocks.is_empty() {
        return Err(ShaderError::Malformed("program has no blocks"));
    }
    // Validate before emitting, so a partial module is never returned.
    for block in &program.blocks {
        if !block.phis.is_empty() {
            return Err(ShaderError::Unsupported {
                offset: block.offset,
                what: "phis",
            });
        }
        if let Some(inst) = block.insts.first() {
            return Err(ShaderError::Unsupported {
                offset: block.offset,
                what: inst.name(),
            });
        }
    }
    for block in &program.blocks {
        match block.exit {
            Exit::End | Exit::Jump(_) => {}
            Exit::Branch { .. } => {
                return Err(ShaderError::Unsupported {
                    offset: block.offset,
                    what: "conditional branch",
                });
            }
            Exit::Indirect => {
                return Err(ShaderError::Unsupported {
                    offset: block.offset,
                    what: "indirect branch",
                });
            }
        }
    }

    let mut writer = Writer::new();
    writer.op(OP_CAPABILITY, &[CAPABILITY_SHADER]);
    writer.op(OP_MEMORY_MODEL, &[MEMORY_MODEL_LOGICAL, ADDRESSING_GLSL450]);

    let main = writer.id();
    let mut entry = vec![stage.execution_model(), main];
    entry.extend(writer.string("main"));
    writer.op(OP_ENTRY_POINT, &entry);

    // A fragment entry point needs its origin; a compute entry point needs a
    // workgroup size. Without them the module is invalid Vulkan SPIR-V.
    match stage {
        Stage::Fragment => writer.op(OP_EXECUTION_MODE, &[main, EXECUTION_MODE_ORIGIN_UPPER_LEFT]),
        Stage::Compute => writer.op(
            OP_EXECUTION_MODE,
            &[main, EXECUTION_MODE_LOCAL_SIZE, 1, 1, 1],
        ),
        Stage::Vertex => {}
        // The mesh stage has its own entry point, `emit_mesh_root`.
        Stage::Mesh => return Err(MESH_ONLY),
    }

    let void = writer.id();
    writer.op(OP_TYPE_VOID, &[void]);
    let function_type = writer.id();
    writer.op(OP_TYPE_FUNCTION, &[function_type, void]);

    // Labels exist before the branches that name them.
    let labels: Vec<u32> = program.blocks.iter().map(|_| writer.id()).collect();

    writer.op(OP_FUNCTION, &[void, main, 0, function_type]);
    for (index, block) in program.blocks.iter().enumerate() {
        writer.op(OP_LABEL, &[labels[index]]);
        match block.exit {
            Exit::Jump(target) => {
                let target = labels
                    .get(target)
                    .copied()
                    .ok_or(ShaderError::Malformed("branch target is not a block"))?;
                writer.op(OP_BRANCH, &[target]);
            }
            Exit::End => writer.op(OP_RETURN, &[]),
            Exit::Branch { .. } | Exit::Indirect => unreachable!("checked above"),
        }
    }
    writer.op(OP_FUNCTION_END, &[]);

    Ok(SpirvModule {
        words: writer.finish(),
        texture: None,
        required_subgroup_size: None,
        lds_array_bytes: 0,
        uses_subgroup_shuffle: false,
        uses_subgroup_ballot: false,
        uses_subgroup_arithmetic: false,
    })
}

/// S2: emit a shader whose body is moves of literals and whose outputs are
/// the container's exports.
///
/// A console fragment shader that returns a constant is exactly this: the
/// compiler issues one `v_mov_b32` per channel and one `exp mrt<n>`. The
/// export instruction itself has no SPIR-V equivalent; `io.exports` carries
/// the values that leave the shader, so the emitter stores those.
pub fn emit_io(program: &Program, io: &Io, stage: Stage) -> Result<SpirvModule, ShaderError> {
    let block = match program.blocks.as_slice() {
        [block] => block,
        _ => {
            return Err(ShaderError::Unsupported {
                offset: program.blocks.first().map_or(0, |block| block.offset),
                what: "io shader with several blocks",
            });
        }
    };
    if !block.phis.is_empty() {
        return Err(ShaderError::Unsupported {
            offset: block.offset,
            what: "phis",
        });
    }
    if block.exit != Exit::End {
        return Err(ShaderError::Unsupported {
            offset: block.offset,
            what: "io shader that does not end",
        });
    }

    // Validate the body and collect every literal it needs, because the
    // constants must be declared before the function that uses them.
    let mut constants_used = vec![0u32]; // zero backs unwritten channels
    for inst in &block.insts {
        // S7c lowers DPP only in `emit_compute`; this one-block I/O emitter
        // has no shuffle, mask or bound select, so it refuses the modifier
        // rather than emitting the base move without it.
        if let Fields::Valu(value) = &inst.fields
            && value.dpp.is_some()
        {
            return Err(ShaderError::Unsupported {
                offset: block.offset,
                what: "valu dpp",
            });
        }
        if valu_has_modifiers(inst) {
            return Err(ShaderError::Unsupported {
                offset: block.offset,
                what: "valu modifier",
            });
        }
        let name = inst.name();
        match name {
            "v_mov_b32" | "s_mov_b32" => {
                let source = operands(inst)
                    .first()
                    .copied()
                    .ok_or(ShaderError::Unsupported {
                        offset: block.offset,
                        what: name,
                    })?;
                check_operand(inst, source, block.offset, &mut constants_used)?;
            }
            "v_add_f32" | "v_sub_f32" | "v_mul_f32" => {
                let sources = operands(inst);
                if sources.len() < 2 {
                    return Err(ShaderError::Unsupported {
                        offset: block.offset,
                        what: name,
                    });
                }
                for &source in &sources[..2] {
                    check_operand(inst, source, block.offset, &mut constants_used)?;
                }
            }
            name if name.starts_with("exp")
                || name.starts_with("s_endpgm")
                || name == "s_code_end" => {}
            name => {
                return Err(ShaderError::Unsupported {
                    offset: block.offset,
                    what: name,
                });
            }
        }
    }

    // One output variable per colour target, in first-use order.
    let mut outputs: Vec<(u32, u32)> = Vec::new(); // (location, variable id)
    for export in &io.exports {
        if export.compressed {
            return Err(ShaderError::Unsupported {
                offset: block.offset,
                what: "compressed export",
            });
        }
        match export.target {
            Target::Null => {}
            Target::Color(slot) => {
                let location = u32::from(slot);
                if !outputs.iter().any(|&(known, _)| known == location) {
                    outputs.push((location, 0));
                }
            }
            _ => {
                return Err(ShaderError::Unsupported {
                    offset: block.offset,
                    what: "export target",
                });
            }
        }
    }

    let mut writer = Writer::new();
    writer.op(OP_CAPABILITY, &[CAPABILITY_SHADER]);
    writer.op(OP_MEMORY_MODEL, &[MEMORY_MODEL_LOGICAL, ADDRESSING_GLSL450]);

    for output in &mut outputs {
        output.1 = writer.id();
    }
    let main = writer.id();
    let mut entry = vec![stage.execution_model(), main];
    entry.extend(writer.string("main"));
    entry.extend(outputs.iter().map(|&(_, id)| id));
    writer.op(OP_ENTRY_POINT, &entry);

    // A fragment entry point must state which origin its FragCoord uses; a
    // compute entry point needs a workgroup size.
    match stage {
        Stage::Fragment => {
            writer.op(OP_EXECUTION_MODE, &[main, EXECUTION_MODE_ORIGIN_UPPER_LEFT]);
        }
        Stage::Compute => {
            writer.op(
                OP_EXECUTION_MODE,
                &[main, EXECUTION_MODE_LOCAL_SIZE, 1, 1, 1],
            );
        }
        Stage::Vertex => {}
        // The mesh stage has its own entry point, `emit_mesh_root`.
        Stage::Mesh => return Err(MESH_ONLY),
    }

    // Decorations belong to the annotations section, before types and
    // variables; spirv-val rejects them anywhere else.
    for &(location, id) in &outputs {
        writer.op(OP_DECORATE, &[id, DECORATION_LOCATION, location]);
    }

    let void = writer.id();
    writer.op(OP_TYPE_VOID, &[void]);
    let float = writer.id();
    writer.op(OP_TYPE_FLOAT, &[float, 32]);
    let vec4 = writer.id();
    writer.op(OP_TYPE_VECTOR, &[vec4, float, 4]);
    let pointer = writer.id();
    writer.op(OP_TYPE_POINTER, &[pointer, STORAGE_OUTPUT, vec4]);
    let function_type = writer.id();
    writer.op(OP_TYPE_FUNCTION, &[function_type, void]);

    let mut constants: HashMap<u32, u32> = HashMap::new();
    for bits in constants_used {
        if !constants.contains_key(&bits) {
            let id = writer.id();
            writer.op(OP_CONSTANT, &[float, id, bits]);
            constants.insert(bits, id);
        }
    }

    for &(_, id) in &outputs {
        writer.op(OP_VARIABLE, &[pointer, id, STORAGE_OUTPUT]);
    }

    let label = writer.id();
    writer.op(OP_FUNCTION, &[void, main, 0, function_type]);
    writer.op(OP_LABEL, &[label]);

    // Emit the body in order; each written value gets the id of the
    // instruction (or constant) that produced it.
    let mut ids: HashMap<Value, u32> = HashMap::new();
    for inst in &block.insts {
        let name = inst.name();
        match name {
            "v_mov_b32" | "s_mov_b32" => {
                let source = operands(inst)[0];
                let id =
                    operand_id(source, inst, &ids, &constants).ok_or(ShaderError::Unsupported {
                        offset: block.offset,
                        what: "move source",
                    })?;
                for (_, value) in &inst.writes {
                    ids.insert(*value, id);
                }
            }
            "v_add_f32" | "v_sub_f32" | "v_mul_f32" => {
                let sources = operands(inst);
                let left = operand_id(sources[0], inst, &ids, &constants).ok_or(
                    ShaderError::Unsupported {
                        offset: block.offset,
                        what: "alu source",
                    },
                )?;
                let right = operand_id(sources[1], inst, &ids, &constants).ok_or(
                    ShaderError::Unsupported {
                        offset: block.offset,
                        what: "alu source",
                    },
                )?;
                let opcode = match name {
                    "v_add_f32" => OP_FADD,
                    "v_sub_f32" => OP_FSUB,
                    _ => OP_FMUL,
                };
                let id = writer.id();
                writer.op(opcode, &[float, id, left, right]);
                for (_, value) in &inst.writes {
                    ids.insert(*value, id);
                }
            }
            _ => {}
        }
    }

    for export in &io.exports {
        if matches!(export.target, Target::Null) {
            continue;
        }
        let location = match export.target {
            Target::Color(slot) => u32::from(slot),
            _ => 0,
        };
        let zero = *constants.get(&0).expect("zero constant");
        let mut channels = [zero; 4];
        for (channel, value) in export.values.iter().enumerate() {
            if let Some(value) = value {
                channels[channel] = *ids.get(value).ok_or(ShaderError::Unsupported {
                    offset: block.offset,
                    what: "export value",
                })?;
            }
        }
        let composite = writer.id();
        writer.op(
            OP_COMPOSITE_CONSTRUCT,
            &[
                vec4,
                composite,
                channels[0],
                channels[1],
                channels[2],
                channels[3],
            ],
        );
        let variable = outputs
            .iter()
            .find(|&&(known, _)| known == location)
            .map(|&(_, id)| id)
            .expect("output reserved");
        writer.op(OP_STORE, &[variable, composite]);
    }
    writer.op(OP_RETURN, &[]);
    writer.op(OP_FUNCTION_END, &[]);

    Ok(SpirvModule {
        words: writer.finish(),
        texture: None,
        required_subgroup_size: None,
        lds_array_bytes: 0,
        uses_subgroup_shuffle: false,
        uses_subgroup_ballot: false,
        uses_subgroup_arithmetic: false,
    })
}

fn operands(inst: &Inst) -> &[Operand] {
    match &inst.fields {
        Fields::Valu(value) => value.src.as_slice(),
        Fields::Sop { src, .. } => src.as_slice(),
        _ => &[],
    }
}

/// Validate one operand and remember its literal, if it has one.
fn check_operand(
    inst: &Inst,
    operand: Operand,
    offset: usize,
    constants: &mut Vec<u32>,
) -> Result<(), ShaderError> {
    if let Some(bits) = inline_bits(&operand) {
        constants.push(bits);
        return Ok(());
    }
    let reg = match operand {
        Operand::Vector { reg, .. } => Reg::V(reg),
        Operand::Scalar { code, .. } => Reg::S(code),
        _ => {
            return Err(ShaderError::Unsupported {
                offset,
                what: "operand",
            });
        }
    };
    inst.read(reg).ok_or(ShaderError::Unsupported {
        offset,
        what: "operand value",
    })?;
    Ok(())
}

fn operand_id(
    operand: Operand,
    inst: &Inst,
    ids: &HashMap<Value, u32>,
    constants: &HashMap<u32, u32>,
) -> Option<u32> {
    if let Some(bits) = inline_bits(&operand) {
        return constants.get(&bits).copied();
    }
    let reg = match operand {
        Operand::Vector { reg, .. } => Reg::V(reg),
        Operand::Scalar { code, .. } => Reg::S(code),
        _ => return None,
    };
    let value = inst.read(reg)?;
    ids.get(&value).copied()
}

/// The unsigned 32-bit value an inline integer constant operand names:
/// `128..=192` -> `0..=64`, `193..=208` -> `-1..=-16` sign-extended to `u32`.
pub(super) fn inline_int(code: u8) -> Option<u32> {
    match code {
        128..=192 => Some(u32::from(code) - 128),
        193..=208 => Some((-(i32::from(code) - 192)) as u32),
        _ => None,
    }
}

/// The literal an operand names, when it is an inline constant or a literal.
/// Float codes 240-248 come from the decoder's table, which SP3 text shares.
fn inline_bits(operand: &Operand) -> Option<u32> {
    match operand {
        Operand::Const(code) => {
            inline_int(*code).or_else(|| inline_float(*code).map(|(bits, _)| bits))
        }
        Operand::Literal(bits) => Some(*bits),
        _ => None,
    }
}

const OP_FADD: u32 = 129;
const OP_FSUB: u32 = 131;
const OP_FMUL: u32 = 133;

/// S3b1: a compute module that proves the physical-address path.
///
/// The shader reads a 64-bit address from an 8-byte push constant, converts
/// it with `OpConvertUToPtr`, loads a `u32` from that address, adds one and
/// stores it back. That is the shape every later memory instruction takes
/// (RFC 0004): descriptors are bytes, addresses are values, and the load is a
/// `PhysicalStorageBuffer` access.
///
/// This is scaffolding for the host check, not a translation of IR; S3b2
/// replaces it with `global_load_dword`/`global_store_dword` lowering.
pub fn emit_address_probe() -> SpirvModule {
    const OP_EXTENSION: u32 = 10;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_MEMBER_DECORATE: u32 = 72;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_CONVERT_U_TO_PTR: u32 = 120;
    const OP_IADD: u32 = 128;
    const CAPABILITY_INT64: u32 = 11;
    const CAPABILITY_PHYSICAL_STORAGE: u32 = 5347;
    const MEMORY_MODEL_PHYSICAL_STORAGE64: u32 = 5348;
    const ADDRESSING_PHYSICAL_STORAGE: u32 = 5349;
    const STORAGE_PUSH_CONSTANT: u32 = 9;

    const DECORATION_BLOCK: u32 = 2;
    const DECORATION_OFFSET: u32 = 35;
    const EXECUTION_MODE_LOCAL_SIZE: u32 = 17;

    let mut writer = Writer::new();
    writer.op(OP_CAPABILITY, &[CAPABILITY_SHADER]);
    writer.op(OP_CAPABILITY, &[CAPABILITY_INT64]);
    writer.op(OP_CAPABILITY, &[CAPABILITY_PHYSICAL_STORAGE]);
    let extension = writer.string("SPV_KHR_physical_storage_buffer");
    writer.op(OP_EXTENSION, &extension);

    writer.op(
        OP_MEMORY_MODEL,
        &[MEMORY_MODEL_PHYSICAL_STORAGE64, ADDRESSING_GLSL450],
    );

    let main = writer.id();
    // SPIR-V 1.4+ lists every global the entry point uses.
    let push = writer.id();
    let mut entry = vec![Stage::Compute.execution_model(), main];
    entry.extend(writer.string("main"));
    entry.push(push);
    writer.op(OP_ENTRY_POINT, &entry);
    writer.op(
        OP_EXECUTION_MODE,
        &[main, EXECUTION_MODE_LOCAL_SIZE, 1, 1, 1],
    );

    let push_type = writer.id();
    writer.op(OP_DECORATE, &[push_type, DECORATION_BLOCK]);
    writer.op(OP_MEMBER_DECORATE, &[push_type, 0, DECORATION_OFFSET, 0]);

    let void = writer.id();
    writer.op(OP_TYPE_VOID, &[void]);
    let u32_type = writer.id();
    writer.op(OP_TYPE_INT, &[u32_type, 32, 0]);
    let u64_type = writer.id();
    writer.op(OP_TYPE_INT, &[u64_type, 64, 0]);
    let one = writer.id();
    writer.op(OP_CONSTANT, &[u32_type, one, 1]);
    let zero = writer.id();
    writer.op(OP_CONSTANT, &[u32_type, zero, 0]);
    writer.op(OP_TYPE_STRUCT, &[push_type, u64_type]);
    let push_pointer = writer.id();
    writer.op(
        OP_TYPE_POINTER,
        &[push_pointer, STORAGE_PUSH_CONSTANT, push_type],
    );
    let push_value_pointer = writer.id();
    writer.op(
        OP_TYPE_POINTER,
        &[push_value_pointer, STORAGE_PUSH_CONSTANT, u64_type],
    );
    let value_pointer = writer.id();
    writer.op(
        OP_TYPE_POINTER,
        &[value_pointer, ADDRESSING_PHYSICAL_STORAGE, u32_type],
    );
    let function_type = writer.id();
    writer.op(OP_TYPE_FUNCTION, &[function_type, void]);

    writer.op(OP_VARIABLE, &[push_pointer, push, STORAGE_PUSH_CONSTANT]);

    let label = writer.id();
    writer.op(OP_FUNCTION, &[void, main, 0, function_type]);
    writer.op(OP_LABEL, &[label]);
    let member = writer.id();
    writer.op(OP_ACCESS_CHAIN, &[push_value_pointer, member, push, zero]);
    let address = writer.id();
    writer.op(OP_LOAD, &[u64_type, address, member]);
    let pointer = writer.id();
    writer.op(OP_CONVERT_U_TO_PTR, &[value_pointer, pointer, address]);
    let value = writer.id();
    writer.op(OP_LOAD, &[u32_type, value, pointer, 2, 4]);
    let sum = writer.id();
    writer.op(OP_IADD, &[u32_type, sum, value, one]);
    writer.op(OP_STORE, &[pointer, sum, 2, 4]);
    writer.op(OP_RETURN, &[]);
    writer.op(OP_FUNCTION_END, &[]);

    SpirvModule {
        words: writer.finish(),
        texture: None,
        required_subgroup_size: None,
        lds_array_bytes: 0,
        uses_subgroup_shuffle: false,
        uses_subgroup_ballot: false,
        uses_subgroup_arithmetic: false,
    }
}

/// Collect the literals the body needs, by the type each is used at: the
/// constants section comes before the function and cannot grow later.
fn literals(program: &Program, is_graphics: bool) -> (Vec<u32>, Vec<u32>, Vec<u64>) {
    fn add(operand: &Operand, ty: Ty, u32s: &mut Vec<u32>, f32s: &mut Vec<u32>) {
        if let Some(bits) = inline_bits(operand) {
            match ty {
                Ty::U32 | Ty::Bool => u32s.push(bits),
                Ty::F32 => f32s.push(bits),
            }
        }
    }
    fn push_soffset_literal(soffset: &Operand, u32s: &mut Vec<u32>) {
        if let Operand::Const(code) = *soffset
            && code != 128
            && let Some(bits) = inline_int(code)
        {
            u32s.push(bits);
        }
    }
    // Used by conversions and mask arithmetic even when the program has no
    // such literal. 0xFFFF_FFFC is the dword-alignment mask every SMEM and
    // buffer address component is masked with.
    let mut u32s = vec![0, 1, 4, 0xFFFF_FFFC, u32::MAX];
    if exec::integer_mask_use(program, is_graphics).lane {
        // The per-lane bit extraction of an integer pair used as a wave
        // mask (#379) shifts by `lane & 31` and selects on `lane >= 32`.
        u32s.extend([31, 32]);
    }
    let mut f32s = vec![1.0f32.to_bits()];
    let mut u64s = Vec::new();
    for block in &program.blocks {
        for inst in &block.insts {
            let name = inst.name();
            let sources = operands(inst);
            if let Fields::Valu(value) = &inst.fields {
                let mix = name == "v_fma_mix_f32";
                if !mix && value.abs != 0 {
                    u32s.push(alu_spec::ABS_MASK);
                }
                if !mix && value.neg != 0 {
                    u32s.push(alu_spec::SIGN_BIT);
                }
                if value.clamp {
                    u32s.extend([alu_spec::INF_BITS, 1.0f32.to_bits()]);
                }
                if let Some(scale) = omod_scale(value.omod) {
                    f32s.push(scale);
                }
                if let Some(sdwa) = value.sdwa {
                    let src_count = sdwa_src_count(inst);
                    for i in 0..src_count {
                        let sel = sdwa.src_sel[i];
                        let sext = (sdwa.sext >> i) & 1 != 0;
                        match sel {
                            0..=3 => {
                                let shift = 8 * u32::from(sel);
                                u32s.push(0xFF);
                                if shift > 0 {
                                    u32s.push(shift);
                                }
                                if sext {
                                    u32s.push(24);
                                    if 24 > shift {
                                        u32s.push(24 - shift);
                                    }
                                }
                            }
                            4..=5 => {
                                let shift = 16 * u32::from(sel - 4);
                                u32s.push(0xFFFF);
                                if shift > 0 {
                                    u32s.push(shift);
                                }
                                if sext {
                                    u32s.push(16);
                                }
                            }
                            _ => {}
                        }
                    }
                    match sdwa.dst_sel {
                        0..=3 => {
                            let shift = 8 * u32::from(sdwa.dst_sel);
                            u32s.push(0xFF);
                            if shift > 0 {
                                u32s.push(shift);
                            }
                            if sdwa.dst_unused == 1 {
                                u32s.push(24);
                                if 24 > shift {
                                    u32s.push(24 - shift);
                                }
                            } else if sdwa.dst_unused == 2 {
                                u32s.push(!(0xFFu32 << shift));
                            }
                        }
                        4..=5 => {
                            let shift = 16 * u32::from(sdwa.dst_sel - 4);
                            u32s.push(0xFFFF);
                            if shift > 0 {
                                u32s.push(shift);
                            }
                            if sdwa.dst_unused == 1 {
                                u32s.push(16);
                            } else if sdwa.dst_unused == 2 {
                                u32s.push(!(0xFFFFu32 << shift));
                            }
                        }
                        _ => {}
                    }
                }
            }
            if half::is_half_op(name) || name == "v_interp_p2_f16" {
                // The p2's one rounding to f16 and the half it inserts use
                // the family's constants (RFC 0015 section 9).
                half::half_literals(inst, &mut u32s, &mut f32s, &mut u64s);
            }
            if wide::is_wide_op(name) {
                wide::wide_literals(inst, &mut u32s, &mut f32s, &mut u64s);
            }
            if let Fields::Valu(value) = &inst.fields
                && let Some(dpp) = value.dpp
            {
                // S7c: the source-lane formula's masks and shift amounts, and
                // the instruction's own static control. The row mask is
                // reduced to the rows this wave has (RFC 0007 section 3.2).
                u32s.extend(1..=16);
                u32s.extend([0xFFFF_FFF0, 0xFFFF_FFF8]);
                match dpp {
                    Dpp::Row {
                        ctrl,
                        row_mask,
                        bank_mask,
                        ..
                    } => {
                        let rows = if program.wave64 { 0xF } else { 0x3 };
                        u32s.push(u32::from(ctrl));
                        u32s.push(u32::from(row_mask) & rows);
                        u32s.push(u32::from(bank_mask));
                    }
                    Dpp::Lanes { sel, .. } => u32s.push(sel),
                }
                // A failed fetch selects a zero source of the base op's type.
                f32s.push(0);
            }
            match name {
                // A signed SMEM byte offset is added to the 64-bit address.
                // The ISA ignores the low two bits of an S_LOAD address, so
                // the addend is dword-aligned before it is collected. A
                // buffer load also checks every dword's offset against the
                // descriptor size, so those offsets are u32 constants.
                "s_load_dword"
                | "s_load_dwordx2"
                | "s_load_dwordx4"
                | "s_load_dwordx8"
                | "s_load_dwordx16"
                | "s_buffer_load_dword"
                | "s_buffer_load_dwordx2"
                | "s_buffer_load_dwordx4"
                | "s_buffer_load_dwordx8"
                | "s_buffer_load_dwordx16" => {
                    if let Fields::Smem {
                        offset, soffset, ..
                    } = &inst.fields
                    {
                        if name.starts_with("s_buffer_load") {
                            push_soffset_literal(soffset, &mut u32s);
                        } else {
                            u32s.push(16);
                        }
                        let aligned = *offset & !3;
                        if aligned != 0 {
                            u64s.push(i64::from(aligned) as u64);
                        }
                        // The address addend is dword-aligned, but the ISA's
                        // per-dword bound check uses the raw byte offset: a
                        // size that is not a multiple of 4 makes an unaligned
                        // offset at or past the size out of bounds.
                        for i in 0..buffer_load_dwords(name) {
                            u64s.push(s_buffer_dword_offset(*offset, i));
                        }
                        if buffer_load_dwords(name) != 0 {
                            // The V# address mask, the stride's shift and
                            // 14-bit mask, sign-extend shift, and canonical half limit.
                            u32s.extend([0xFFFF, 16, 0x3FFF]);
                            u64s.extend([16, VSHARP_HALF_LIMIT]);
                        }
                    }
                }
                name if is_lds(name) => {
                    if let Fields::Ds {
                        offset0, offset1, ..
                    } = &inst.fields
                    {
                        // Single-address forms carry a 16-bit byte offset that
                        // is added before the shift; pair forms carry two
                        // element-sized offsets added after it (RFC 0007
                        // section 5.3). The add-tid forms and the atomics are
                        // single-address. The array length and the shift by 2
                        // are collected by the LDS-aware emit call.
                        match lds_access(name) {
                            Some(access) if access.pair => {
                                u32s.push(u32::from(*offset0) * access.stride);
                                u32s.push(u32::from(*offset1) * access.stride);
                            }
                            _ => {
                                u32s.push(u32::from(*offset1) << 8 | u32::from(*offset0));
                            }
                        }
                        if let Some(access) = lds_access(name)
                            && matches!(access.kind, LdsKind::Subword(_))
                        {
                            u32s.extend([
                                0,
                                1,
                                2,
                                3,
                                8,
                                16,
                                24,
                                0xFF,
                                0xFFFF,
                                0x00FF_FFFF,
                                0xFFFF_FF00,
                                SCOPE_WORKGROUP,
                                MEMORY_SEMANTICS_RELAXED,
                            ]);
                            if access.d16_high.is_some() {
                                u32s.push(0xFFFF_0000);
                            }
                            u64s.push(4);
                        }
                    }
                }
                name if is_ds_wave_shuffle(name) => {
                    if let Fields::Ds {
                        offset0, offset1, ..
                    } = &inst.fields
                    {
                        let off16 = u32::from(*offset1) << 8 | u32::from(*offset0);
                        u32s.extend([
                            SCOPE_SUBGROUP,
                            2,
                            3,
                            31,
                            32,
                            64,
                            0xFF,
                            0xFFFF_FFE0,
                            0xFFFF_FFFC,
                            off16,
                            off16 & 0xFF,
                            off16 & 0x1F,
                            (off16 >> 5) & 0x1F,
                            (off16 >> 10) & 0x1F,
                        ]);
                    }
                }
                name if emit_stage::is_permlane(name) => {
                    if let Fields::Valu(v) = &inst.fields {
                        for s in v.src.iter().skip(1).take(2) {
                            add(s, Ty::U32, &mut u32s, &mut f32s);
                        }
                    }
                    u32s.extend([2, 7, 8, 15, 16, 0xFFFF_FFF0]);
                }
                _ if is_runtime_format(inst) => {
                    if let Fields::Buffer { soffset, .. } = &inst.fields {
                        push_soffset_literal(soffset, &mut u32s);
                    }
                    if let Some((op, _)) = typed_access(inst) {
                        runtime_format_literals(inst, op, &mut u32s, &mut f32s, &mut u64s);
                    }
                }
                _ if mubuf_op(inst).is_some() => {
                    let op = mubuf_op(inst).expect("checked");
                    if let Some((typed, row)) = typed_access(inst) {
                        typed_literals(row, typed.d16, &mut u32s, &mut f32s, &mut u64s);
                    }
                    if let Fields::Buffer {
                        offset, soffset, ..
                    } = &inst.fields
                    {
                        push_soffset_literal(soffset, &mut u32s);
                        let access = op.access_bytes();
                        // V# decode constants (base_hi/stride and OOB_SELECT),
                        // plus u64 immediate, access width, dword alignment
                        // mask and 48-bit address limit.
                        u32s.extend([0, 2, 3, 4, 16, 28, 0xFFFF, 0x3FFF, 0xFFFF_FFFC]);
                        u64s.extend([
                            0,
                            1,
                            3,
                            4,
                            16,
                            u64::from(*offset),
                            u64::from(*offset & !3),
                            u64::from(access),
                            0xFFFF_FFFF_FFFF_FFFC,
                            VSHARP_HALF_LIMIT,
                        ]);
                        match op {
                            MubufOp::LoadSubword(_)
                            | MubufOp::StoreSubword { .. }
                            | MubufOp::LoadSubwordD16 { .. }
                            | MubufOp::StoreSubwordD16 { .. } => {
                                u32s.extend([
                                    0,
                                    1,
                                    3,
                                    8,
                                    16,
                                    24,
                                    0xFF,
                                    0xFFFF,
                                    0x00FF_FFFF,
                                    0xFFFF_FF00,
                                    SCOPE_DEVICE,
                                    MEMORY_SEMANTICS_RELAXED,
                                ]);
                                if matches!(
                                    op,
                                    MubufOp::LoadSubwordD16 { .. }
                                        | MubufOp::StoreSubwordD16 { .. }
                                ) {
                                    u32s.push(0xFFFF_0000);
                                }
                            }
                            MubufOp::Atomic(_) => {
                                u32s.extend([0, SCOPE_DEVICE, MEMORY_SEMANTICS_RELAXED]);
                            }
                            MubufOp::LoadDwords(_) | MubufOp::StoreDwords(_) => {}
                        }
                    }
                }
                "image_load" => {
                    // RFC 0005's T# decode constants, the format-class dispatch
                    // constants, the stencil `.a` constant (`1`), the zero
                    // component of `uvec4_zero`, and the shift for packed `a16`.
                    u32s.extend([
                        0,
                        1,
                        2,
                        3,
                        20,
                        30,
                        0x1FF,
                        0x3FFF,
                        FORMAT_R32_UINT,
                        FORMAT_UINT_UNKNOWN,
                        FORMAT_STENCIL_UINT,
                        FORMAT_SINT_UNKNOWN,
                        STORAGE_IMAGE_FLAG,
                    ]);
                    if let Fields::Image { dim, a16, d16, .. } = &inst.fields {
                        if *d16 {
                            let (d16_u32, d16_f32) = alu_spec::AluOp::F32ToF16 {
                                rtz: false,
                                pack: true,
                            }
                            .constants();
                            u32s.extend(d16_u32);
                            u32s.extend([0xFFFF, 0xFFFF_8000, 0x7FFF]);
                            f32s.extend(d16_f32);
                        }
                        if let Some(shape) = ImageShape::from_mimg_dim(*dim) {
                            if *a16 {
                                u32s.push(0xFFFF);
                                if shape.components() >= 2 {
                                    u32s.push(16);
                                }
                            }
                            if matches!(
                                shape,
                                ImageShape::D2 | ImageShape::D2Array | ImageShape::D3
                            ) {
                                u32s.extend([14, 0xFFFF]);
                            }
                            if matches!(
                                shape,
                                ImageShape::D1Array | ImageShape::D2Array | ImageShape::D3
                            ) {
                                u32s.push(0x1FFF);
                            }
                            if matches!(shape, ImageShape::D1Array | ImageShape::D2Array) {
                                u32s.push(16);
                            }
                        }
                    }
                }
                "image_load_mip" => {
                    u32s.extend([
                        0,
                        1,
                        2,
                        3,
                        20,
                        31,
                        0x1FF,
                        FORMAT_R32_UINT,
                        FORMAT_UINT_UNKNOWN,
                        FORMAT_STENCIL_UINT,
                        FORMAT_SINT_UNKNOWN,
                        STORAGE_IMAGE_FLAG,
                    ]);
                    if let Fields::Image { dim, a16, d16, .. } = &inst.fields {
                        if *a16 && ImageShape::from_mimg_dim(*dim).is_some() {
                            u32s.extend([0xFFFF, 16]);
                        }
                        if *d16 {
                            let (d16_u32, d16_f32) = alu_spec::AluOp::F32ToF16 {
                                rtz: false,
                                pack: true,
                            }
                            .constants();
                            u32s.extend(d16_u32);
                            u32s.extend([0xFFFF, 0xFFFF_8000, 0x7FFF]);
                            f32s.extend(d16_f32);
                        }
                    }
                }
                "image_store" | "image_store_mip" => {
                    u32s.extend([
                        20,
                        0x1FF,
                        FORMAT_R32_UINT,
                        FORMAT_UINT_UNKNOWN,
                        FORMAT_SINT_UNKNOWN,
                    ]);
                    if let Fields::Image {
                        dim,
                        a16,
                        d16,
                        dmask,
                        ..
                    } = &inst.fields
                    {
                        if *dmask != 0xF {
                            f32s.push(0);
                        }
                        if *a16 && let Some(shape) = ImageShape::from_mimg_dim(*dim) {
                            let count = shape.components() + u8::from(name == "image_store_mip");
                            u32s.push(0xFFFF);
                            if count >= 2 {
                                u32s.push(16);
                            }
                        }
                        if *d16 {
                            let (d16_u32, d16_f32) = alu_spec::AluOp::F16ToF32.constants();
                            u32s.extend(d16_u32);
                            u32s.extend([0xFFFF, 16]);
                            f32s.extend(d16_f32);
                        }
                    }
                }
                "image_get_resinfo" => {
                    u32s.extend([
                        0,
                        1,
                        2,
                        3,
                        20,
                        28,
                        31,
                        7,
                        5,
                        0x1FF,
                        FORMAT_R32_UINT,
                        FORMAT_UINT_UNKNOWN,
                        FORMAT_STENCIL_UINT,
                        FORMAT_SINT_UNKNOWN,
                        STORAGE_IMAGE_FLAG,
                    ]);
                    if let Fields::Image { dim, .. } = &inst.fields
                        && u32::from(*dim) == IMAGE_DIM_CUBE
                    {
                        u32s.push(6);
                    }
                }
                "exp" => {
                    f32s.push(0);
                }
                name if parse_mimg(name).is_some() => {
                    let op = parse_mimg(name).expect("checked");
                    if matches!(op, MimgOp::GetLod | MimgOp::Sample(_) | MimgOp::Gather4(_)) {
                        u32s.extend([
                            0,
                            1,
                            20,
                            0x1FF,
                            FORMAT_R32_UINT,
                            FORMAT_UINT_UNKNOWN,
                            FORMAT_STENCIL_UINT,
                            FORMAT_SINT_UNKNOWN,
                        ]);
                    }
                    if let Fields::Image { dim, a16, d16, .. } = &inst.fields {
                        f32s.push(0);
                        if matches!(
                            op,
                            MimgOp::Gather4(mods)
                                if !mods.bias && !mods.clamp && (mods.lod || mods.offset)
                        ) && matches!(
                            ImageShape::from_mimg_dim(*dim),
                            Some(ImageShape::D2 | ImageShape::D2Array)
                        ) {
                            u32s.extend([18, 26, 31]);
                            f32s.extend([0.5f32.to_bits(), 1.5f32.to_bits()]);
                        }
                        if u32::from(*dim) == IMAGE_DIM_CUBE {
                            u32s.extend([28, 7, 5]);
                            f32s.extend(
                                [1.5f32, 2.0, 8.0, 1.0, -1.0, 3.0, 4.0, 5.0]
                                    .into_iter()
                                    .map(f32::to_bits),
                            );
                        }
                        if *a16 {
                            match op {
                                MimgOp::GetLod | MimgOp::Sample(_) | MimgOp::Gather4(_) => {
                                    let (a16_u32, a16_f32) = alu_spec::AluOp::F16ToF32.constants();
                                    u32s.extend(a16_u32);
                                    u32s.extend([0xFFFF, 16]);
                                    f32s.extend(a16_f32);
                                }
                                MimgOp::Atomic(_) => {
                                    u32s.extend([0xFFFF, 16]);
                                }
                                _ => {}
                            }
                        }
                        if *d16 && matches!(op, MimgOp::Sample(_) | MimgOp::Gather4(_)) {
                            let (d16_u32, d16_f32) = alu_spec::AluOp::F32ToF16 {
                                rtz: false,
                                pack: true,
                            }
                            .constants();
                            u32s.extend(d16_u32);
                            u32s.extend([0xFFFF, 0xFFFF_8000, 0x7FFF]);
                            f32s.extend(d16_f32);
                        }
                    }
                    if let MimgOp::Atomic(_) = op {
                        u32s.extend([0, SCOPE_DEVICE, MEMORY_SEMANTICS_RELAXED]);
                    }
                }
                name if parse_global(name).is_some() => {
                    let op = parse_global(name).expect("checked");
                    // The 12-bit signed immediate is added to the 64-bit
                    // address.
                    if let Fields::Flat { offset, .. } = &inst.fields
                        && *offset != 0
                    {
                        u64s.push(i64::from(*offset) as u64);
                    }
                    match op {
                        GlobalOp::LoadSubword(_) | GlobalOp::StoreSubword { .. } => {
                            u32s.extend([
                                0,
                                1,
                                3,
                                8,
                                16,
                                24,
                                0xFF,
                                0xFFFF,
                                0x00FF_FFFF,
                                0xFFFF_FF00,
                                SCOPE_DEVICE,
                                MEMORY_SEMANTICS_RELAXED,
                            ]);
                            u64s.extend([3, 4, 0xFFFF_FFFF_FFFF_FFFC]);
                        }
                        GlobalOp::Atomic(_) => {
                            u32s.extend([0, SCOPE_DEVICE, MEMORY_SEMANTICS_RELAXED]);
                        }
                        GlobalOp::LoadDwords(_) | GlobalOp::StoreDwords(_) => {}
                    }
                }
                name if parse_scratch(name).is_some() => {
                    let op = parse_scratch(name).expect("checked");
                    if let Fields::Flat { offset, .. } = &inst.fields
                        && *offset != 0
                    {
                        u32s.push(i32::from(*offset) as u32);
                    }
                    u32s.extend([0, 1, 2, 3, 4]);
                    if matches!(
                        op,
                        ScratchOp::LoadSubword(_) | ScratchOp::StoreSubword { .. }
                    ) {
                        u32s.extend([8, 16, 24, 0xFF, 0xFFFF, 0x00FF_FFFF, 0xFFFF_FF00]);
                        u64s.push(4);
                    }
                }
                "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
                    // The source and addend may be inline constants; the
                    // below-the-lane mask needs 31 and 32.
                    for source in sources.iter().take(2) {
                        add(source, Ty::U32, &mut u32s, &mut f32s);
                    }
                    u32s.extend([31, 32]);
                }
                "v_readlane_b32" | "v_writelane_b32" => {
                    // Source and lane index may be inline constants; the lane
                    // is masked to the wave width.
                    for source in sources.iter().take(2) {
                        add(source, Ty::U32, &mut u32s, &mut f32s);
                    }
                    u32s.extend([31, 63]);
                }
                "v_readfirstlane_b32" => {
                    if let Some(source) = sources.first() {
                        add(source, Ty::U32, &mut u32s, &mut f32s);
                    }
                }
                "v_mov_b32" | "s_mov_b32" => {
                    if let Some(source) = sources.first() {
                        add(source, Ty::U32, &mut u32s, &mut f32s);
                    }
                }
                "s_movk_i32" | "s_addk_i32" | "s_mulk_i32" => {
                    if let Fields::Sop { imm: Some(imm), .. } = &inst.fields {
                        u32s.push(i32::from(*imm as i16) as u32);
                    }
                }
                "s_bitset0_b32" | "s_bitset1_b32" => {
                    if let Some(source) = sources.first() {
                        add(source, Ty::U32, &mut u32s, &mut f32s);
                    }
                    u32s.extend([SHIFT_MASK, 1]);
                }
                "s_bitset0_b64" | "s_bitset1_b64" => {
                    if let Some(source) = sources.first() {
                        add(source, Ty::U32, &mut u32s, &mut f32s);
                    }
                    u32s.extend([31, 32, 63, 1]);
                }
                name if compare_spec(name).is_some() => {
                    let spec = compare_spec(name).expect("checked");
                    match spec.half {
                        Some(HalfCmp::F16) => {
                            half::half_literals(inst, &mut u32s, &mut f32s, &mut u64s);
                            if matches!(spec.kind, CompareKind::ClassF16) {
                                u32s.extend([0x0400, 0x0200, 2, 3, 4, 5, 6, 7, 8, 9]);
                                if let Some(mask) = sources.get(1) {
                                    add(mask, Ty::U32, &mut u32s, &mut f32s);
                                }
                            }
                        }
                        Some(HalfCmp::I16 | HalfCmp::U16) => {
                            u32s.extend([16, 0xFFFF]);
                            for source in sources.iter().take(2) {
                                if let Some(half) = half::half_constant(source) {
                                    u32s.push(half);
                                }
                                if let Operand::Literal(bits) = source {
                                    u32s.push(bits >> 16);
                                }
                                if let Some(bits) = inline_bits(source) {
                                    u32s.push(bits);
                                }
                            }
                        }
                        None if name.starts_with("s_cmpk_") => {
                            if let Some(source) = sources.first() {
                                add(source, spec.args[0], &mut u32s, &mut f32s);
                            }
                            if let Fields::Sop { imm: Some(imm), .. } = &inst.fields {
                                let bits = if spec.signed_imm {
                                    i32::from(*imm as i16) as u32
                                } else {
                                    u32::from(*imm)
                                };
                                u32s.push(bits);
                            }
                        }
                        None => {
                            for (source, ty) in sources.iter().zip(spec.args) {
                                add(source, ty, &mut u32s, &mut f32s);
                            }
                            match spec.kind {
                                CompareKind::ClassF32 => {
                                    u32s.extend([
                                        ABS_MASK,
                                        INF_BITS,
                                        0x0080_0000,
                                        0x0040_0000,
                                        1,
                                        2,
                                        3,
                                        4,
                                        5,
                                        6,
                                        7,
                                        8,
                                        9,
                                    ]);
                                }
                                CompareKind::BitCmp { .. } => {
                                    u32s.extend([SHIFT_MASK, 1]);
                                }
                                CompareKind::Op(_)
                                | CompareKind::Const(_)
                                | CompareKind::Ordered { .. }
                                | CompareKind::ClassF16 => {}
                            }
                        }
                    }
                }
                "v_cndmask_b32" | "s_cselect_b32" => {
                    for source in sources.iter().take(2) {
                        add(source, Ty::U32, &mut u32s, &mut f32s);
                    }
                }
                "s_cselect_b64" | "s_xor_b64" => {
                    // An inline integer source is the sign-extended 64-bit
                    // operand `wide_pair` reads; a register pair or a
                    // literal needs no constant (the literal is refused).
                    for source in sources.iter().take(2) {
                        if let Some((lo, hi)) = wide::inline_int64(source) {
                            u32s.extend([lo, hi]);
                        }
                    }
                }
                "s_wqm_b32" => {
                    if let Some(source) = sources.first() {
                        add(source, Ty::U32, &mut u32s, &mut f32s);
                    }
                }
                "s_wqm_b64" => {
                    if let Some(source) = sources.first()
                        && let Some((lo, hi)) = wide::inline_int64(source)
                    {
                        u32s.extend([lo, hi]);
                    }
                }
                "s_mov_b64" | "s_not_b64" | "s_and_b64" | "s_or_b64" | "s_andn2_b64"
                | "s_orn2_b64" | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64"
                | "s_andn1_wrexec_b64" | "s_andn2_wrexec_b64" => {
                    // An inline integer source of a mask conversion is the
                    // sign-extended 64-bit operand the bit extraction reads;
                    // a register pair needs no constant. (31 and 32, for the
                    // extraction itself, are registered with the base set
                    // above exactly when a conversion needs the lane.)
                    for source in sources.iter().take(2) {
                        if let Some((lo, hi)) = wide::inline_int64(source) {
                            u32s.extend([lo, hi]);
                        }
                    }
                    if name == "s_mov_b64"
                        && !inst
                            .writes
                            .iter()
                            .any(|(reg, _)| is_exec_reg(*reg) || is_vcc_reg(*reg))
                        && let Some(Operand::Literal(bits)) = sources.first()
                    {
                        u32s.push(*bits);
                    }
                }
                name if matches!(exec::saveexec_op(name), Some((_, false))) => {
                    if let Some(source) = sources.first()
                        && let Some((lo, hi)) = wide::inline_int64(source)
                    {
                        u32s.extend([lo, hi]);
                    }
                }
                "s_andn1_wrexec_b32" | "s_andn2_wrexec_b32" => {
                    if let Some(source) = sources.first() {
                        add(source, Ty::U32, &mut u32s, &mut f32s);
                    }
                }
                name if matches!(exec::saveexec_op(name), Some((_, true))) => {
                    if let Some(source) = sources.first() {
                        add(source, Ty::U32, &mut u32s, &mut f32s);
                    }
                }
                "s_cmp_eq_u64" | "s_cmp_lg_u64" => {
                    for source in sources.iter().take(2) {
                        if let Operand::Literal(bits) = *source {
                            u32s.push(bits);
                        } else if let Some((lo, hi)) = wide::inline_int64(source) {
                            u32s.extend([lo, hi]);
                        }
                    }
                }
                "v_fmac_f32" => {
                    for source in sources.iter().take(2) {
                        add(source, Ty::F32, &mut u32s, &mut f32s);
                    }
                }
                "v_mac_f32" => {
                    // The legacy multiply-add flushes denormals, so it needs
                    // the sign bit and the smallest normal as constants.
                    for source in sources.iter().take(2) {
                        add(source, Ty::F32, &mut u32s, &mut f32s);
                    }
                    u32s.push(SIGN_BIT);
                    f32s.push(MIN_NORMAL);
                }
                "v_fma_mix_f32" => {
                    // A source whose opsel_hi bit is clear is an f32 operand;
                    // the bit is set exactly when the source is one f16 half
                    // (or inline/literal f16 constant) and is read as u32 bits.
                    if let Fields::Valu(value) = &inst.fields {
                        for (i, source) in value.src.iter().take(3).enumerate() {
                            if value.opsel_hi >> i & 1 == 0 {
                                add(source, Ty::F32, &mut u32s, &mut f32s);
                            } else {
                                if let Some(half) = half::half_constant(source) {
                                    u32s.push(half);
                                }
                                if let Operand::Literal(bits) = source {
                                    u32s.push(bits >> 16);
                                }
                                if let Some(bits) = inline_bits(source) {
                                    u32s.push(bits);
                                }
                            }
                        }
                    }
                    u32s.extend(MIX_U32S);
                    f32s.push(MIX_SUBNORMAL_SCALE);
                }
                name if alu_spec(name).is_some() => {
                    let spec = alu_spec(name).expect("checked");
                    for (source, ty) in sources.iter().zip(spec.args) {
                        add(source, *ty, &mut u32s, &mut f32s);
                    }
                    if (matches!(
                        spec.op,
                        alu_spec::AluOp::F16ToF32 | alu_spec::AluOp::PackF16
                    ) && matches!(&inst.fields, Fields::Valu(v) if v.opsel != 0))
                        || (matches!(
                            spec.op,
                            alu_spec::AluOp::F16ToF32 | alu_spec::AluOp::PackF16
                        ) && sources
                            .iter()
                            .take(spec.args.len())
                            .any(|s| matches!(s, Operand::Const(240..=248))))
                    {
                        for source in sources.iter().take(spec.args.len()) {
                            if let Some(half) = half::half_constant(source) {
                                u32s.push(half);
                            }
                            if let Operand::Literal(bits) = source {
                                u32s.push(bits >> 16);
                            }
                            if matches!(source, Operand::Const(193..=208)) {
                                u32s.push(0xFFFF);
                            }
                        }
                    }
                    if let Fields::Valu(v) = &inst.fields
                        && v.clamp
                    {
                        if matches!(name, "v_add_nc_i32" | "v_sub_nc_i32") {
                            u32s.extend([0x8000_0000, 0x7FFF_FFFF]);
                        }
                        if let alu_spec::AluOp::MulMad24 { signed, .. } = spec.op {
                            if signed {
                                u64s.extend([0xFFFF_FFFF_8000_0000, 0x0000_0000_7FFF_FFFF]);
                            } else {
                                u64s.push(0x0000_0000_FFFF_FFFF);
                            }
                        }
                    }
                    if matches!(spec.op, alu_spec::AluOp::F32ToF16 { pack: false, .. })
                        && matches!(&inst.fields, Fields::Valu(v) if v.opsel & 8 != 0)
                    {
                        u32s.push(0xFFFF);
                    }
                    let (more_u32s, more_f32s) = spec.op.constants();
                    u32s.extend(more_u32s);
                    f32s.extend(more_f32s);
                    u64s.extend_from_slice(spec.op.u64_constants());
                }
                _ => {}
            }
        }
    }
    u32s.sort_unstable();
    u32s.dedup();
    f32s.sort_unstable();
    f32s.dedup();
    u64s.sort_unstable();
    u64s.dedup();
    (u32s, f32s, u64s)
}

fn is_mask_reg(reg: Reg) -> bool {
    match reg {
        Reg::Scc => true,
        Reg::S(code) => {
            code == crate::ir::VCC
                || code == crate::ir::VCC + 1
                || code == crate::ir::EXEC
                || code == crate::ir::EXEC + 1
        }
        Reg::V(_) => false,
    }
}

/// An ordinary scalar register or SCC: a wave-wide value, not a per-lane mask.
fn is_scalar_reg(reg: Reg) -> bool {
    matches!(reg, Reg::Scc | Reg::S(_)) && !is_vcc_reg(reg) && !is_exec_reg(reg)
}

/// Whether `operand` names a pair whose low dword the type table has as a
/// boolean: VCC, EXEC, or a scalar pair a mask save wrote (`s_and_saveexec`).
/// The whole-mask flags (`src_vccz`/`src_execz`) are not pairs of registers.
fn bool_pair(inst: &Inst, operand: &Operand, types: &HashMap<Value, Ty>) -> bool {
    let code = match *operand {
        Operand::Scalar { code, dwords } if dwords == 2 => code,
        _ => return false,
    };
    inst.read(Reg::S(code))
        .and_then(|value| types.get(&value).copied())
        == Some(Ty::Bool)
}

fn is_exec_reg(reg: Reg) -> bool {
    match reg {
        Reg::S(code) => code == crate::ir::EXEC || code == crate::ir::EXEC + 1,
        _ => false,
    }
}

/// Whether a VALU instruction carries any modifier (`emit_io` refuses all
/// modifiers).
fn valu_has_modifiers(inst: &Inst) -> bool {
    let Fields::Valu(value) = &inst.fields else {
        return false;
    };
    let mix = inst.name() == "v_fma_mix_f32";
    let source_modifier = match value.dpp {
        Some(Dpp::Lanes { .. }) => value.opsel != 0 || value.opsel_hi != 0,
        Some(Dpp::Row { .. }) => {
            value.neg != 0 || value.abs != 0 || value.opsel != 0 || value.opsel_hi != 0
        }
        None => {
            !mix && (value.neg != 0 || value.abs != 0 || value.opsel != 0 || value.opsel_hi != 0)
        }
    };
    value.clamp || value.omod != 0 || value.sdwa.is_some() || source_modifier
}

/// Output scale factor (`omod`: 1 -> *2.0, 2 -> *4.0, 3 -> *0.5) as `f32` bits.
fn omod_scale(omod: u8) -> Option<u32> {
    match omod & 3 {
        1 => Some(2.0f32.to_bits()),
        2 => Some(4.0f32.to_bits()),
        3 => Some(0.5f32.to_bits()),
        _ => None,
    }
}

fn valu_has_float_modifiers(value: &crate::gfx10::Valu) -> bool {
    value.abs != 0 || value.neg != 0 || value.clamp || value.omod != 0
}

fn sdwa_src_count(inst: &Inst) -> usize {
    match inst.machine.encoding {
        crate::gfx10::Encoding::Vop1 => 1,
        _ => 2,
    }
}

/// Whether a VALU instruction in `emit_compute` (and stage emitters) carries
/// a modifier that is not lowered: unsupported `opsel`, invalid SDWA
/// combinations, or float/output/sext modifiers on incompatible operands or
/// results.
fn valu_unsupported_modifier(inst: &Inst) -> bool {
    let Fields::Valu(value) = &inst.fields else {
        return false;
    };
    let name = inst.name();
    if name.starts_with("v_interp_") {
        // Interpolation decodes its own modifiers (`op_sel[3]` is the p2's
        // half) and refuses the rest by name (RFC 0015 section 9.5).
        return false;
    }
    if name == "v_fma_mix_f32" {
        return value.sdwa.is_some() || value.dpp.is_some() || value.abs != 0;
    }
    if name == "v_mad_legacy_f32" && (value.sdwa.is_some() || value.dpp.is_some()) {
        return true;
    }
    if emit_stage::is_permlane(name) {
        // RDNA 2 ISA §12.12: 32-bit VOP3 `v_permlane{,x}16_b32` only uses
        // `op_sel[0]` (`FI`) and `op_sel[1]` (`BOUND_CTRL`); `op_sel[3:2]` are
        // unused and ignored.
        return !(inst.machine.encoding == crate::gfx10::Encoding::Vop3
            && value.opsel_hi == 0
            && value.neg_hi == 0
            && value.sdwa.is_none()
            && value.dpp.is_none()
            && !valu_has_float_modifiers(value));
    }
    if half::is_half_op(name) {
        return half::half_unsupported_modifier(inst);
    }
    if wide::is_wide_op(name) {
        return wide::wide_unsupported_modifier(inst);
    }
    if emit_stage::is_f64_op(name) {
        return emit_stage::f64_unsupported_modifier(inst);
    }
    let is_known_no_mod_valu = matches!(
        name,
        "v_movrels_b32"
            | "v_movreld_b32"
            | "v_swap_b32"
            | "v_readfirstlane_b32"
            | "v_readlane_b32"
            | "v_writelane_b32"
            | "v_mbcnt_lo_u32_b32"
            | "v_mbcnt_hi_u32_b32"
    );
    let is_known_valu = is_known_no_mod_valu
        || matches!(
            name,
            "v_mov_b32" | "v_cndmask_b32" | "v_fmac_f32" | "v_mac_f32"
        )
        || compare_spec(name).is_some()
        || alu_spec(name).is_some();
    if !is_known_valu {
        // Let `emit_stage::body()` report the actual unimplemented opcode name
        // instead of masking VOP3P `opsel_hi` or VOP3 source modifiers as
        // `"valu modifier"`.
        return false;
    }
    if value.opsel_hi != 0 || value.neg_hi != 0 {
        return true;
    }
    let allowed_opsel: u8 = if inst.machine.encoding == crate::gfx10::Encoding::Vop3 {
        match name {
            "v_pack_b32_f16" => 0b0011,
            "v_cvt_f32_f16" => 0b0001,
            "v_cvt_f16_f32" => 0b1000,
            _ if compare_spec(name).is_some_and(|spec| spec.half.is_some()) => {
                if matches!(
                    compare_spec(name).expect("checked").kind,
                    CompareKind::ClassF16
                ) {
                    0b0001
                } else {
                    0b0011
                }
            }
            _ => 0,
        }
    } else {
        0
    };
    if value.opsel & !allowed_opsel != 0 {
        return true;
    }
    if value.dpp.is_some() && value.sdwa.is_some() {
        return true;
    }
    if value.dpp.is_some() && emit_stage::dpp_base(name).is_none() {
        return valu_has_float_modifiers(value);
    }
    if value.sdwa.is_none() && !valu_has_float_modifiers(value) {
        return false;
    }
    let has_float = valu_has_float_modifiers(value);
    let (arg_tys, result_ty, src_count): (&[Ty], Option<Ty>, usize) = match name {
        "v_mov_b32" => {
            if operands(inst)
                .first()
                .is_some_and(|op| mask_operand(op).is_some())
            {
                return true;
            }
            if has_float {
                (&[Ty::F32], Some(Ty::F32), 1)
            } else {
                (&[Ty::U32], Some(Ty::U32), 1)
            }
        }
        "v_cndmask_b32" => (&[Ty::F32, Ty::F32], None, 2),
        "v_fmac_f32" | "v_mac_f32" => (&[Ty::F32, Ty::F32], Some(Ty::F32), 2),
        _ if compare_spec(name).is_some() => {
            let spec = compare_spec(name).expect("checked");
            let args = match spec.half {
                Some(HalfCmp::F16) => {
                    if matches!(spec.kind, CompareKind::ClassF16) {
                        &[Ty::F32, Ty::U32][..]
                    } else {
                        &[Ty::F32, Ty::F32][..]
                    }
                }
                Some(HalfCmp::I16 | HalfCmp::U16) => &[Ty::U32, Ty::U32][..],
                None => match spec.args {
                    [Ty::F32, Ty::F32] => &[Ty::F32, Ty::F32][..],
                    [Ty::F32, Ty::U32] => &[Ty::F32, Ty::U32][..],
                    _ => &[Ty::U32, Ty::U32][..],
                },
            };
            (args, None, 2)
        }
        _ if alu_spec(name).is_some() => {
            let spec = alu_spec(name).expect("checked");
            let args = match name {
                // `v_cvt_f32_f16` and `v_pack_b32_f16` read 16-bit float halves
                // stored as low bits of `Ty::U32`, but VOP3 `abs`/`neg` still
                // operate on their half-float sign bit.
                "v_cvt_f32_f16" => &[Ty::F32][..],
                "v_pack_b32_f16" => &[Ty::F32, Ty::F32][..],
                _ => spec.args,
            };
            (args, Some(spec.result), operands(inst).len())
        }
        _ => return true,
    };
    if let Some(sdwa) = value.sdwa {
        if !matches!(
            inst.machine.encoding,
            crate::gfx10::Encoding::Vop1
                | crate::gfx10::Encoding::Vop2
                | crate::gfx10::Encoding::Vopc
        ) || matches!(
            name,
            "v_madmk_f32" | "v_madak_f32" | "v_fmamk_f32" | "v_fmaak_f32" | "v_readfirstlane_b32"
        ) {
            return true;
        }
        let sdwa_srcs = sdwa_src_count(inst);
        if sdwa.dst_sel > 6 || sdwa.dst_unused > 2 {
            return true;
        }
        if (0..sdwa_srcs).any(|i| sdwa.src_sel[i] > 6) {
            return true;
        }
        if value
            .src
            .iter()
            .take(sdwa_srcs)
            .any(|op| matches!(op, Operand::Literal(_)))
        {
            return true;
        }
        if (value.abs | value.neg | sdwa.sext) >> sdwa_srcs != 0 {
            return true;
        }
        if compare_spec(name).is_some() && (sdwa.dst_sel != 6 || sdwa.dst_unused != 0) {
            return true;
        }
        if name == "v_mov_b32" {
            if sdwa.sext != 0 && has_float {
                return true;
            }
        } else if name == "v_cndmask_b32" {
            if (sdwa.sext & (value.abs | value.neg)) != 0 {
                return true;
            }
        } else {
            for i in 0..sdwa_srcs {
                if (sdwa.sext >> i) & 1 != 0 && arg_tys.get(i) != Some(&Ty::U32) {
                    return true;
                }
            }
        }
    }
    let float_cmp_clamp_ok = inst.machine.encoding == crate::gfx10::Encoding::Vop3
        && compare_spec(name).is_some_and(|spec| {
            !matches!(spec.kind, CompareKind::ClassF32 | CompareKind::ClassF16)
                && (spec.args == [Ty::F32, Ty::F32] || spec.half == Some(HalfCmp::F16))
        });
    let clamp_ok = result_ty == Some(Ty::F32)
        || float_cmp_clamp_ok
        || matches!(
            name,
            "v_cvt_f16_f32"
                | "v_cvt_pkrtz_f16_f32"
                | "v_add_nc_u32"
                | "v_sub_nc_u32"
                | "v_subrev_nc_u32"
                | "v_add_nc_i32"
                | "v_sub_nc_i32"
                | "v_mul_u32_u24"
                | "v_mul_i32_i24"
                | "v_mad_u32_u24"
                | "v_mad_i32_i24"
        );
    let omod_ok = result_ty == Some(Ty::F32) || name == "v_cvt_f16_f32";
    if (value.clamp && !clamp_ok) || (value.omod != 0 && !omod_ok) {
        return true;
    }
    for i in 0..3 {
        if ((value.neg | value.abs) >> i) & 1 != 0
            && (i >= src_count || arg_tys.get(i) != Some(&Ty::F32))
        {
            return true;
        }
    }
    false
}

/// A source operand that is a whole-mask flag rather than this invocation's
/// bit: `vccz` (251) and `execz` (252). Their console meaning is `mask == 0`
/// across the wave; without a wave reduction they are refused.
fn mask_flag(operand: &Operand) -> bool {
    matches!(*operand, Operand::Const(251) | Operand::Const(252))
}

/// The per-lane boolean masks: SCC, and VCC's two dwords. Writing a raw
/// integer into one would spread the same value over every invocation.
fn is_vcc_reg(reg: Reg) -> bool {
    matches!(reg, Reg::S(code) if code == crate::ir::VCC || code == crate::ir::VCC + 1)
}

fn mask_operand(operand: &Operand) -> Option<Reg> {
    match *operand {
        Operand::Const(253) => Some(Reg::Scc),
        _ => None,
    }
}

/// How a compare lowers: the SPIR-V operation, its two source types, and
/// whether `s_cmpk_*` sign-extends (`_i32`) or zero-extends (`_u32`) `simm16`.
#[derive(Clone, Copy)]
enum CompareKind {
    Op(u32),
    Const(bool),
    Ordered { unordered: bool },
    ClassF32,
    ClassF16,
    BitCmp { zero: bool },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HalfCmp {
    F16,
    I16,
    U16,
}

#[derive(Clone, Copy)]
struct CompareSpec {
    kind: CompareKind,
    args: [Ty; 2],
    signed_imm: bool,
    half: Option<HalfCmp>,
}

fn compare_spec(name: &str) -> Option<CompareSpec> {
    if name == "s_bitcmp0_b32" || name == "s_bitcmp1_b32" {
        return Some(CompareSpec {
            kind: CompareKind::BitCmp {
                zero: name == "s_bitcmp0_b32",
            },
            args: [Ty::U32, Ty::U32],
            signed_imm: false,
            half: None,
        });
    }
    let is_cmpk = name.starts_with("s_cmpk_");
    let kind = name
        .strip_prefix("v_cmp_")
        .or_else(|| name.strip_prefix("v_cmpx_"))
        .or_else(|| name.strip_prefix("s_cmp_"))
        .or_else(|| name.strip_prefix("s_cmpk_"))?;
    let spec = |kind, args| CompareSpec {
        kind,
        args,
        signed_imm: is_cmpk && name.ends_with("_i32"),
        half: None,
    };
    let half_spec = |kind, half| CompareSpec {
        kind,
        args: [Ty::U32, Ty::U32],
        signed_imm: false,
        half: Some(half),
    };
    let cmp = |op, ty| spec(CompareKind::Op(op), [ty, ty]);
    let cmp16 = |op, half| half_spec(CompareKind::Op(op), half);
    Some(match kind {
        "class_f32" => spec(CompareKind::ClassF32, [Ty::F32, Ty::U32]),
        "class_f16" => half_spec(CompareKind::ClassF16, HalfCmp::F16),
        "f_i32" | "f_u32" => spec(CompareKind::Const(false), [Ty::U32, Ty::U32]),
        "t_i32" | "t_u32" => spec(CompareKind::Const(true), [Ty::U32, Ty::U32]),
        "eq_u32" | "eq_i32" => cmp(OP_I_EQUAL, Ty::U32),
        "ne_u32" | "ne_i32" | "lg_u32" | "lg_i32" => cmp(OP_I_NOT_EQUAL, Ty::U32),
        "gt_u32" => cmp(OP_U_GREATER_THAN, Ty::U32),
        "ge_u32" => cmp(OP_U_GREATER_THAN_EQUAL, Ty::U32),
        "lt_u32" => cmp(OP_U_LESS_THAN, Ty::U32),
        "le_u32" => cmp(OP_U_LESS_THAN_EQUAL, Ty::U32),
        "gt_i32" => cmp(OP_S_GREATER_THAN, Ty::U32),
        "ge_i32" => cmp(OP_S_GREATER_THAN_EQUAL, Ty::U32),
        "lt_i32" => cmp(OP_S_LESS_THAN, Ty::U32),
        "le_i32" => cmp(OP_S_LESS_THAN_EQUAL, Ty::U32),
        "f_f32" => spec(CompareKind::Const(false), [Ty::F32, Ty::F32]),
        "tru_f32" => spec(CompareKind::Const(true), [Ty::F32, Ty::F32]),
        "o_f32" => spec(
            CompareKind::Ordered { unordered: false },
            [Ty::F32, Ty::F32],
        ),
        "u_f32" => spec(CompareKind::Ordered { unordered: true }, [Ty::F32, Ty::F32]),
        "eq_f32" => cmp(OP_F_ORD_EQUAL, Ty::F32),
        "lg_f32" => cmp(OP_F_ORD_NOT_EQUAL, Ty::F32),
        "lt_f32" => cmp(OP_F_ORD_LESS_THAN, Ty::F32),
        "gt_f32" => cmp(OP_F_ORD_GREATER_THAN, Ty::F32),
        "le_f32" => cmp(OP_F_ORD_LESS_THAN_EQUAL, Ty::F32),
        "ge_f32" => cmp(OP_F_ORD_GREATER_THAN_EQUAL, Ty::F32),
        "nlg_f32" => cmp(OP_F_UNORD_EQUAL, Ty::F32),
        "neq_f32" => cmp(OP_F_UNORD_NOT_EQUAL, Ty::F32),
        "nge_f32" => cmp(OP_F_UNORD_LESS_THAN, Ty::F32),
        "nle_f32" => cmp(OP_F_UNORD_GREATER_THAN, Ty::F32),
        "ngt_f32" => cmp(OP_F_UNORD_LESS_THAN_EQUAL, Ty::F32),
        "nlt_f32" => cmp(OP_F_UNORD_GREATER_THAN_EQUAL, Ty::F32),
        "f_f16" => half_spec(CompareKind::Const(false), HalfCmp::F16),
        "tru_f16" => half_spec(CompareKind::Const(true), HalfCmp::F16),
        "o_f16" => half_spec(CompareKind::Ordered { unordered: false }, HalfCmp::F16),
        "u_f16" => half_spec(CompareKind::Ordered { unordered: true }, HalfCmp::F16),
        "eq_f16" => cmp16(OP_F_ORD_EQUAL, HalfCmp::F16),
        "lg_f16" => cmp16(OP_F_ORD_NOT_EQUAL, HalfCmp::F16),
        "lt_f16" => cmp16(OP_F_ORD_LESS_THAN, HalfCmp::F16),
        "gt_f16" => cmp16(OP_F_ORD_GREATER_THAN, HalfCmp::F16),
        "le_f16" => cmp16(OP_F_ORD_LESS_THAN_EQUAL, HalfCmp::F16),
        "ge_f16" => cmp16(OP_F_ORD_GREATER_THAN_EQUAL, HalfCmp::F16),
        "nlg_f16" => cmp16(OP_F_UNORD_EQUAL, HalfCmp::F16),
        "neq_f16" => cmp16(OP_F_UNORD_NOT_EQUAL, HalfCmp::F16),
        "nge_f16" => cmp16(OP_F_UNORD_LESS_THAN, HalfCmp::F16),
        "nle_f16" => cmp16(OP_F_UNORD_GREATER_THAN, HalfCmp::F16),
        "ngt_f16" => cmp16(OP_F_UNORD_LESS_THAN_EQUAL, HalfCmp::F16),
        "nlt_f16" => cmp16(OP_F_UNORD_GREATER_THAN_EQUAL, HalfCmp::F16),
        "lt_i16" => cmp16(OP_S_LESS_THAN, HalfCmp::I16),
        "eq_i16" => cmp16(OP_I_EQUAL, HalfCmp::I16),
        "le_i16" => cmp16(OP_S_LESS_THAN_EQUAL, HalfCmp::I16),
        "gt_i16" => cmp16(OP_S_GREATER_THAN, HalfCmp::I16),
        "ne_i16" => cmp16(OP_I_NOT_EQUAL, HalfCmp::I16),
        "ge_i16" => cmp16(OP_S_GREATER_THAN_EQUAL, HalfCmp::I16),
        "lt_u16" => cmp16(OP_U_LESS_THAN, HalfCmp::U16),
        "eq_u16" => cmp16(OP_I_EQUAL, HalfCmp::U16),
        "le_u16" => cmp16(OP_U_LESS_THAN_EQUAL, HalfCmp::U16),
        "gt_u16" => cmp16(OP_U_GREATER_THAN, HalfCmp::U16),
        "ne_u16" => cmp16(OP_I_NOT_EQUAL, HalfCmp::U16),
        "ge_u16" => cmp16(OP_U_GREATER_THAN_EQUAL, HalfCmp::U16),
        _ => return None,
    })
}
