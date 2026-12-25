//! Stage-neutral emitter options ([`EmitOptions`], [`HelperLanePolicy`],
//! [`BvhMode`], [`StaticSamplerSite`], [`ReadOnlyResource`],
//! [`ColorOutputKind`]) and `*_with_options` stage entry wrappers.

#[cfg(doc)]
use super::{
    emit_compute_root, emit_compute_with_lds, emit_fragment_root_with, emit_mesh_root_with,
    emit_vertex_root_with,
};
use super::{
    MeshOptions, MeshShape, ParamWidths, RootBlock, SgprBinding, SpirvModule, StageRoot,
    VertexOptions, emit_stage, setreg,
};
use crate::ShaderError;
use crate::io::Io;
use crate::ir::Program;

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
