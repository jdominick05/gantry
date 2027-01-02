//! Stage-neutral emitter options ([`EmitOptions`], [`HelperLanePolicy`],
//! [`HelperInlinePolicy`], [`BvhMode`], [`BvhAddressMode`], [`BvhFloatMode`],
//! [`BvhTelemetry`], [`BvhSpec`], [`F32DenormMode`], [`StaticSamplerSite`],
//! [`ReadOnlyResource`], [`ColorOutputKind`]) and `*_with_options` stage entry wrappers.

use super::{
    FN_CONTROL_DONT_INLINE, FN_CONTROL_NONE, MeshOptions, MeshShape, ParamWidths, RootBlock,
    SgprBinding, SpirvModule, StageRoot, VertexOptions, emit_stage, setreg,
};
#[cfg(doc)]
use super::{
    emit_compute_root, emit_compute_with_lds, emit_fragment_root_with, emit_mesh_root_with,
    emit_vertex_root_with,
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

/// Node-layout and semantic table for software BVH lowering (RFC 0017 §5.1).
///
/// Every cell is `Option<...>` and starts empty (`None`) in [`Self::EMPTY`]
/// (RFC 0017 D4 / BV1). [`Self::rdna2_public_spec`] populates the OD-1
/// verified `PublicSpec` (`box16`, `box32`, triangle layouts, pointer encoding,
/// miss sentinel) and `Model` (`model_only`) cells from RFC 0017 §5.1. Every
/// field is `Copy` so [`BvhMode`] remains `Copy + Eq`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BvhSpec {
    /// Bytes per pointer unit (`granule`, RFC 0017 §5.1 / §5.2).
    pub granule_bytes: Option<u32>,
    /// Whether the pointer's address part is relative to the T# base
    /// (`granule`, RFC 0017 §5.1 / Q-3).
    pub pointer_base_relative: Option<bool>,
    /// Bit mask extracting the node type tag from a pointer (`type_of(ptr)`).
    pub type_mask: Option<u32>,
    /// Bit shift extracting the node type tag from a pointer (`type_of(ptr)`).
    pub type_shift: Option<u8>,
    /// Encoded node-type tag for a 64-byte `box16` node (`type_of(ptr)`).
    pub box16_node_type: Option<u32>,
    /// Encoded node-type tag for a 128-byte `box32` node (`type_of(ptr)`).
    pub box_node_type: Option<u32>,
    /// Encoded base node-type tag for a triangle node (`type_of(ptr)`).
    pub tri_node_type: Option<u32>,
    /// Bit shift of the pointer's address part (`addr_of(ptr)`).
    pub addr_shift: Option<u8>,
    /// Bit shift mapping a pointer to the node index bounded by T# `Size`
    /// (`index_of(ptr)`, Q-21).
    pub index_shift: Option<u8>,
    /// Sentinel value marking an unused child slot in a box node
    /// (`empty_child(i)`, Q-21).
    pub empty_child: Option<u32>,
    /// Byte size of a `box16` node (`box_size`).
    pub box16_size: Option<u32>,
    /// Byte offsets of the four child pointers inside a `box16` node
    /// (`box_child(i)`).
    pub box16_child_offsets: Option<[u32; 4]>,
    /// Byte offsets of the four packed-f16 child bounding boxes inside a
    /// `box16` node (`box_bounds(i)`).
    pub box16_bounds_offsets: Option<[u32; 4]>,
    /// Byte size of a `box32` node (`box_size`).
    pub box_size: Option<u32>,
    /// Byte offsets of the four child pointers inside a `box32` node
    /// (`box_child(i)`).
    pub box_child_offsets: Option<[u32; 4]>,
    /// Byte offsets of the four child bounding boxes inside a `box32` node
    /// (`box_bounds(i)`).
    pub box_bounds_offsets: Option<[u32; 4]>,
    /// Bit width per coordinate of a child's bounds in a `box32` node
    /// (`box_bounds(i)`).
    pub box_bounds_bits: Option<u8>,
    /// Byte size of a triangle node (`tri_size`).
    pub tri_size: Option<u32>,
    /// Byte offsets of the three vertices inside a triangle node
    /// (`tri_vertex(k)`).
    pub tri_vertex_offsets: Option<[u32; 3]>,
    /// Byte offset of `triangle_id` inside a triangle node (`tri_id`).
    pub tri_id_offset: Option<u32>,
    /// Pointer value returned for a missed child (`miss_pointer`, Q-4).
    pub miss_pointer: Option<u32>,
    /// Tie-breaking rule for children at equal distance (`tie_rule`, Q-5).
    pub tie_rule: Option<u8>,
    /// Result ordering when T# box sorting is disabled (`unsorted_order`, Q-5).
    pub unsorted_order: Option<u8>,
    /// Growing rule fixed allowance steps `A` (`grow_rule`, Q-6).
    pub grow_allowance_steps: Option<u32>,
    /// Triangle intersection formula selector (`tri_formula`, Q-7).
    pub tri_formula: Option<u8>,
    /// Four dwords returned for an out-of-range pointer, unknown node type,
    /// or wrong runtime descriptor type (`invalid`, OD-3).
    pub invalid: Option<[u32; 4]>,
}

impl BvhSpec {
    /// Empty specification with every RFC 0017 §5.1 cell unset.
    pub const EMPTY: Self = Self {
        granule_bytes: None,
        pointer_base_relative: None,
        type_mask: None,
        type_shift: None,
        box16_node_type: None,
        box_node_type: None,
        tri_node_type: None,
        addr_shift: None,
        index_shift: None,
        empty_child: None,
        box16_size: None,
        box16_child_offsets: None,
        box16_bounds_offsets: None,
        box_size: None,
        box_child_offsets: None,
        box_bounds_offsets: None,
        box_bounds_bits: None,
        tri_size: None,
        tri_vertex_offsets: None,
        tri_id_offset: None,
        miss_pointer: None,
        tie_rule: None,
        unsorted_order: None,
        grow_allowance_steps: None,
        tri_formula: None,
        invalid: None,
    };

    /// Construct an empty specification with every RFC 0017 §5.1 cell unset.
    pub const fn new() -> Self {
        Self::EMPTY
    }

    /// RFC 0017 §5.1 RDNA 2 / GFX10 (`PublicSpec` + `Model`) node-layout
    /// specification recorded under OD-1 / OD-2 / OD-3.
    ///
    /// Populates `box16` (tag `4`, 64 B), `box32` (tag `5`, 128 B), and
    /// `triangle` (tags `0..=3`, 64 B) layouts with 64-byte pointer granules,
    /// `0xFFFF_FFFF` empty/miss/invalid sentinels, ascending child-index
    /// tie-breaking and unsorted ordering, and fixed growth allowance `A = 4`.
    pub const fn rdna2_public_spec() -> Self {
        Self {
            granule_bytes: Some(64),
            pointer_base_relative: Some(true),
            type_mask: Some(0x7),
            type_shift: Some(0),
            box16_node_type: Some(4),
            box_node_type: Some(5),
            tri_node_type: Some(0),
            addr_shift: Some(3),
            index_shift: Some(3),
            empty_child: Some(u32::MAX),
            box16_size: Some(64),
            box16_child_offsets: Some([0, 4, 8, 12]),
            box16_bounds_offsets: Some([16, 28, 40, 52]),
            box_size: Some(128),
            box_child_offsets: Some([0, 4, 8, 12]),
            box_bounds_offsets: Some([16, 40, 64, 88]),
            box_bounds_bits: Some(32),
            tri_size: Some(64),
            tri_vertex_offsets: Some([0, 12, 24]),
            tri_id_offset: Some(60),
            miss_pointer: Some(u32::MAX),
            tie_rule: Some(0),
            unsorted_order: Some(0),
            grow_allowance_steps: Some(4),
            tri_formula: Some(0),
            invalid: Some([u32::MAX; 4]),
        }
    }

    /// Whether every RFC 0017 §5.1 cell in this specification is populated.
    pub const fn is_complete(&self) -> bool {
        self.granule_bytes.is_some()
            && self.pointer_base_relative.is_some()
            && self.type_mask.is_some()
            && self.type_shift.is_some()
            && self.box16_node_type.is_some()
            && self.box_node_type.is_some()
            && self.tri_node_type.is_some()
            && self.addr_shift.is_some()
            && self.index_shift.is_some()
            && self.empty_child.is_some()
            && self.box16_size.is_some()
            && self.box16_child_offsets.is_some()
            && self.box16_bounds_offsets.is_some()
            && self.box_size.is_some()
            && self.box_child_offsets.is_some()
            && self.box_bounds_offsets.is_some()
            && self.box_bounds_bits.is_some()
            && self.tri_size.is_some()
            && self.tri_vertex_offsets.is_some()
            && self.tri_id_offset.is_some()
            && self.miss_pointer.is_some()
            && self.tie_rule.is_some()
            && self.unsorted_order.is_some()
            && self.grow_allowance_steps.is_some()
            && self.tri_formula.is_some()
            && self.invalid.is_some()
    }
}

/// How `image_bvh_intersect_ray` and `image_bvh64_intersect_ray` are lowered.
///
/// The default is [`Self::Refuse`], preserving exact opcode-name refusals and
/// zero SPIR-V changes for existing callers.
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
    /// Explicit opt-in software BVH lowering parameterized by a [`BvhSpec`]
    /// (RFC 0017).
    ///
    /// Validates all public RDNA 2 §8.2.10 static restrictions and operand
    /// definitions. Incomplete specifications (such as [`BvhSpec::EMPTY`]) fail
    /// closed with `"bvh node spec"` rather than falling through to
    /// [`Self::StubMiss`]. Complete specifications (such as
    /// [`BvhSpec::rdna2_public_spec`]) emit a single out-of-line `DontInline`
    /// software helper per module for `box16` / `box32` and triangle (`0..=3`)
    /// nodes.
    Software(BvhSpec),
}

/// How software BVH node virtual addresses are resolved before
/// `PhysicalStorageBuffer64` loads (RFC 0017 D8 / §6.4).
///
/// The default is [`Self::Direct`], preserving byte-identical SPIR-V output for
/// existing callers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BvhAddressMode {
    /// Dereference the guarded `base + addr_of(ptr)` device address directly
    /// (default).
    #[default]
    Direct,
    /// Emit one `DontInline` hook function named `"gantry_bvh_translate_va"`
    /// (via `OpName`) with signature `(guest_va: u64, byte_len: u32) -> u64`.
    ///
    /// Applied only when [`BvhMode::Software`] emits a BVH helper. The T#
    /// `Size` and 48-bit canonical checks run before calling the hook; a `0`
    /// return value maps to [`BvhSpec::invalid`] with zero physical loads. The
    /// default clean-room body returns `guest_va` when non-zero and
    /// `[guest_va, guest_va + byte_len]` stays within 48-bit canonical range,
    /// or `0` on out-of-range/overflow. Downstream runtimes or SPIR-V passes
    /// may replace this single function's body to perform dynamic per-ray
    /// guest-VA to host-BDA lookup for 2-level child BLAS pointers that static
    /// T#-base rebasing cannot express.
    GuestVaHook,
}

/// Floating-point lowering mode for software BVH node tests (RFC 0017 D7).
///
/// The default is [`Self::CheckedPortable`], preserving byte-identical SPIR-V
/// output and requiring zero float-control device properties beyond Vulkan 1.3.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BvhFloatMode {
    /// Integer-guarded checked `add`/`sub`/`mul` primitives (RFC 0017 §5.6)
    /// with zero float-control execution modes (default).
    #[default]
    CheckedPortable,
    /// Opt-in native `f32` `OpFAdd`/`OpFSub`/`OpFMul` (`NoContraction`) under
    /// SPIR-V `SignedZeroInfNanPreserve` (32-bit).
    ///
    /// Callers must gate selection on
    /// `shaderSignedZeroInfNanPreserveFloat32` (exposed as
    /// `Features::shader_signed_zero_inf_nan_preserve_float32` on `HostGpu`).
    /// Preserves all `Size`/EXEC/type guards and `box16`/`box32`/triangle
    /// semantics while dropping the §5.6 checked range classes.
    NativeFloatPreserve,
}

/// A bound on the software BVH node tests that one invocation runs.
///
/// A structure that is not sound, for example one whose child pointer leads
/// back up, keeps a traversal loop fed for ever and the device is lost. Once
/// an invocation has run `calls` node tests with EXEC active, every further
/// test returns [`BvhSpec::invalid`] and reads nothing, so a loop that ends
/// when its stack runs empty ends.
///
/// The bound is per invocation, not per ray. It does not end a loop that walks
/// nodes without testing them, such as a climb along parent links or a chain of
/// instance nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BvhCallLimit {
    /// Node tests an invocation may run.
    pub calls: std::num::NonZeroU32,
    /// Where an invocation that passes the bound is counted, once, as a
    /// `u32` atomic at this byte offset (a multiple of 4) from the address of
    /// [`BvhTelemetry`]. Nothing is counted when it is `None` or telemetry is
    /// off. A test that the bound refuses is not an invalid node.
    pub counter_offset: Option<u32>,
}

/// Optional telemetry target for [`EmitOptions::with_loop_limit`].
///
/// The 64-bit device address of the telemetry buffer is read from
/// [`super::RootField::Constants`] field `field` at dwords
/// `[lo_dword, lo_dword + 1]` (the same convention as
/// [`BvhTelemetry::CountersAt`], so a caller may point at the same buffer or a
/// dedicated one). Past a loop's iteration limit, when that address is
/// non-zero:
/// - word `word_offset` (byte offset `4 * word_offset`) is incremented by `1`
///   via Device-scope relaxed `OpAtomicIAdd` (counting invocations stopped by
///   a loop bound), and
/// - word `word_offset + 1` (byte offset `4 * (word_offset + 1)`) is updated
///   via Device-scope relaxed `OpAtomicUMax` with `ordinal + 1` (the 1-based
///   structured loop ordinal, so a zero-initialized word distinguishes no hit
///   (`0`) from loop `0` (`1`), loop `1` (`2`), and so on).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LoopLimitReport {
    /// Index of the [`super::RootField::Constants`] field holding the 64-bit
    /// telemetry buffer device address.
    pub field: u32,
    /// First dword of the `(lo, hi)` address pair inside `field`.
    pub lo_dword: u32,
    /// Starting 32-bit word offset inside the telemetry buffer (`word_offset`
    /// receives the hit count, `word_offset + 1` receives the max 1-based loop
    /// ordinal).
    pub word_offset: u32,
}

/// Opt-in diagnostic counter telemetry for software BVH node tests.
///
/// The default is [`Self::Off`], preserving byte-identical SPIR-V output and
/// zero runtime overhead for existing callers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BvhTelemetry {
    /// Do not emit BVH telemetry counters (default).
    #[default]
    Off,
    /// Atomically increment a fixed `u32[16]` (`64`-byte) counter block located
    /// at the 64-bit buffer device address stored in `RootField::Constants`
    /// field `field` at dwords `[lo_dword, lo_dword + 1]`.
    ///
    /// Counter layout (each `u32`, incremented via Device-scope relaxed
    /// `OpAtomicIAdd` when `bda != 0` and the lane is EXEC-active):
    /// - `[0]` (off `0`): `box16_tests` (non-empty `box16` child slab tests)
    /// - `[1]` (off `4`): `box32_tests` (non-empty `box32` child slab tests)
    /// - `[2]` (off `8`): `tri_tests` (triangle node tests entered)
    /// - `[3]` (off `12`): `tri_hits` (triangle node tests where `hit` is true)
    /// - `[4]` (off `16`): `box_hits` (non-empty box child slab tests that hit)
    /// - `[5]` (off `20`): `invalid_nodes` (active lanes reaching `invalid_blk`
    ///   or `GuestVaHook` returning `0`)
    /// - `[6]` (off `24`): `tri_bad_or_degenerate` (active lanes in `tri_tests`
    ///   where T1/T2 input guards failed or `t_denom == 0.0`)
    /// - `[7]` (off `28`): `translate_invalid_nodes` (active lanes where
    ///   [`BvhAddressMode::GuestVaHook`] returned `0`, a subset of
    ///   `invalid_nodes`)
    /// - `[8]` (off `32`): `box_inverted_bounds_rejected` (non-empty box child
    ///   tests with valid ray and non-NaN bounds where canonical `min > max` on
    ///   at least one axis)
    /// - `[9]` (off `36`): `box_hit_child_box` (`box_hits` whose child pointer
    ///   tag matches `box16_node_type` or `box_node_type`)
    /// - `[10]` (off `40`): `box_hit_child_tri` (`box_hits` whose child pointer
    ///   tag lies in `tri_node_type..tri_node_type + 4`)
    /// - `[11]` (off `44`): `box_hit_child_instance` (`box_hits` whose child
    ///   pointer tag is `6`, extracted via `type_shift` and `type_mask`)
    /// - `[12]` (off `48`): `box_hit_child_other` (`box_hits` with any other
    ///   child pointer tag, e.g. tag `7`)
    /// - `[13]` (off `52`): `box_nan_bounds_rejected` (non-empty box child
    ///   tests with valid ray where at least one bound is NaN)
    /// - `[14]` (off `56`): `box_ray_bad_rejected` (non-empty box child tests
    ///   where the ray failed R1 input guards)
    /// - `[15]` (off `60`): `box_miss_slab` (non-empty box child tests with
    ///   valid ray and valid non-inverted bounds that missed the slab test)
    ///
    /// Exact partition invariants:
    /// - `box_hits + box_miss_slab + box_inverted_bounds_rejected +
    ///   box_nan_bounds_rejected + box_ray_bad_rejected == box16_tests +
    ///   box32_tests`
    /// - `box_hit_child_box + box_hit_child_tri + box_hit_child_instance +
    ///   box_hit_child_other == box_hits`
    CountersAt { field: u32, lo_dword: u32 },
    /// The counters of [`Self::CountersAt`], plus a sample of whole rays: the
    /// inputs, node words and result of each intersection, for up to
    /// [`bvh_samples::MAX_RAYS`](super::bvh_samples::MAX_RAYS) invocations
    /// and [`bvh_samples::MAX_STEPS`](super::bvh_samples::MAX_STEPS)
    /// intersections each.
    ///
    /// The sample region starts `sample_offset` bytes after the counter
    /// block's device address. The offset is a multiple of 4 and at least
    /// [`bvh_samples::MIN_SAMPLE_OFFSET`](super::bvh_samples::MIN_SAMPLE_OFFSET),
    /// and the caller's buffer must hold
    /// [`bvh_samples::REGION_BYTES`](super::bvh_samples::REGION_BYTES) from
    /// there. `shader_tag` is copied into every record.
    ///
    /// Nothing is recorded until the host arms the region, and it chooses
    /// whether the first rays to ask are recorded or every `n`th one. See
    /// [`bvh_samples`](super::bvh_samples) for arming, the record layout and
    /// the decoder. A zero device address and inactive lanes record nothing.
    CountersAndRaySamplesAt {
        field: u32,
        lo_dword: u32,
        sample_offset: u32,
        shader_tag: u32,
    },
}

impl BvhTelemetry {
    /// Root `(field, lo_dword)` of the device address, when anything is
    /// recorded.
    pub(in crate::spirv) fn address_source(self) -> Option<(u32, u32)> {
        match self {
            Self::Off => None,
            Self::CountersAt { field, lo_dword }
            | Self::CountersAndRaySamplesAt {
                field, lo_dword, ..
            } => Some((field, lo_dword)),
        }
    }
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

/// How legacy f32 denormal-flushing instructions (`v_mul_legacy_f32`,
/// `v_fma_legacy_f32`, `v_fmac_legacy_f32`, `v_mad_f32`, `v_madmk_f32`,
/// `v_madak_f32`, `v_mac_f32`, `v_rcp_f32`, `v_rcp_iflag_f32`) enforce
/// flush-to-zero semantics.
///
/// The default is [`Self::Software`], preserving byte-identical SPIR-V output
/// and requiring zero float-control device properties beyond Vulkan 1.3.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum F32DenormMode {
    /// Emit the outlined `flush_denormal` software helper (default).
    #[default]
    Software,
    /// Opt-in hardware FTZ via SPIR-V `DenormFlushToZero 32`
    /// (`OpCapability DenormFlushToZero` / `OpExecutionMode DenormFlushToZero 32`).
    ///
    /// Callers must gate selection on
    /// `Features::shader_denorm_flush_to_zero_float32`. Because
    /// `DenormFlushToZero 32` is entry-point-wide, the emitter automatically
    /// falls back to [`Self::Software`] when the program contains no
    /// `flush_denormal` ops, emits a software BVH helper (including
    /// [`BvhFloatMode::NativeFloatPreserve`]), uses `s_denorm_mode` or
    /// `s_setreg*` touching `MODE.FP_DENORM`, uses `f64` operations, uses
    /// `v_ldexp_f32` with `omod != 0` (whose post-op `OpFMul` can flush
    /// subnormal results), or uses denormal-sensitive `f32` ops
    /// (`v_div_{scale,fmas,fixup}_f32`, and `v_cmp[x]_class_f32` unless its
    /// mask is a known constant that cannot tell a denormal from a zero).
    ///
    /// Pure integer bit-manipulation ops (`v_ldexp_f32` with `omod == 0`,
    /// `v_frexp_mant_f32`, `v_frexp_exp_i32_f32`) do not trigger fallback.
    ///
    /// Under `HardwareFtz32`, a legacy multiply of two unknown operands and a
    /// legacy fused multiply-add test for zero with float compares, which are
    /// shorter than tests of the operand bits and which a driver can fold into
    /// its own legacy multiply. A denormal times infinity or NaN is `+0.0` there
    /// only if the device flushes compare operands, which the execution mode
    /// allows but does not require (the `fidelity` demo checks a device). A
    /// constant or repeated multiply operand needs no such flushing.
    HardwareFtz32,
}

/// Call-site fanout threshold above which [`HelperClass::SmallGuarded`]
/// helpers remain `DontInline` under [`HelperInlinePolicy::InlineEligible`].
pub(in crate::spirv) const SMALL_GUARDED_HIGH_FANOUT_SITES: usize = 8;

/// Structural size and safety class of an outlined SPIR-V helper function.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::spirv) enum HelperClass {
    /// Small branchless ALU, pure bounds, or read-only helpers:
    /// `flush_denormal`, `legacy_mul`, `mubuf_byte_off`, `mubuf_bounds`,
    /// `rodata_load`, and `rt_load_d16_half`.
    SmallBranchless,
    /// Single-branch guarded load/store/stage helpers: `buffer_load`,
    /// `smem_heap_load_dword`, `guarded_load`, `guarded_store`, `lds_load`,
    /// `lds_store`, `scratch_load`, `scratch_store`, `demote`, and mesh
    /// primitive/publish/arm/vertex stores. `sites` is the static number of
    /// instruction sites / dword calls targeting that helper family; values
    /// `<= SMALL_GUARDED_HIGH_FANOUT_SITES` (`8`) are eligible for inlining
    /// under [`HelperInlinePolicy::InlineEligible`].
    SmallGuarded { sites: usize },
    /// Heavy, looping, atomic, subword, typed-format, image-dispatch, mesh
    /// init, or software BVH traversal helpers. Always `DontInline` under
    /// [`HelperInlinePolicy::InlineEligible`].
    Heavy,
    /// Named hook function (`gantry_bvh_translate_va`) whose body downstream
    /// callers may replace by `OpName`. **Always** `DontInline` under every
    /// [`HelperInlinePolicy`] (including [`HelperInlinePolicy::InlineAll`]).
    NamedHook,
}

/// Function-control policy (`DontInline` vs `None`) emitted on outlined SPIR-V
/// helper functions.
///
/// Entry points (`main`) always emit `FunctionControl::None` (`0x0`). The named
/// `gantry_bvh_translate_va` hook (`BvhAddressMode::GuestVaHook`) **always**
/// emits `FunctionControl::DontInline` (`0x2`) under every policy because
/// downstream callers replace its body by name.
///
/// **Safety invariant:** All bounds checks, EXEC masks, canonical 48-bit VA
/// checks, descriptor-heap guards, LDS guards, and BVH `Size`/type guards
/// remain intact and unconditionally enforced inside every helper body under
/// every policy. This option changes only the SPIR-V `OpFunction` control mask.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HelperInlinePolicy {
    /// Emit `FunctionControl::DontInline` (`0x2`) on every outlined helper
    /// function. Preserves opt-in out-of-line lowering for diagnostics.
    DontInlineAll,
    /// Emit `FunctionControl::None` (`0x0`) on small branchless helpers
    /// (`flush_denormal`, `legacy_mul`, `mubuf_byte_off`, `mubuf_bounds`,
    /// `rodata_load`, `rt_load_d16_half`) and on single-branch guarded
    /// memory/stage helpers (`buffer_load`, `smem_heap_load_dword`,
    /// `guarded_load`, `guarded_store`, `lds_load`, `lds_store`,
    /// `scratch_load`, `scratch_store`, `demote`, mesh scalar/vertex stores)
    /// when their static call-site density is at most `8`. Heavy, looping,
    /// atomic, subword, typed-format, image-dispatch, high-fanout guarded
    /// (`> 8` sites), and software BVH helpers remain `DontInline`.
    /// `gantry_bvh_translate_va` always remains `DontInline` (default).
    #[default]
    InlineEligible,
    /// Emit `FunctionControl::None` (`0x0`) on every outlined helper function
    /// **except** `gantry_bvh_translate_va`, which always remains `DontInline`.
    InlineAll,
}

impl HelperInlinePolicy {
    /// Resolve the SPIR-V `OpFunction` `FunctionControl` bitmask for a helper
    /// of the given [`HelperClass`].
    pub(in crate::spirv) const fn function_control(self, class: HelperClass) -> u32 {
        match (self, class) {
            (_, HelperClass::NamedHook) => FN_CONTROL_DONT_INLINE,
            (Self::DontInlineAll, _) => FN_CONTROL_DONT_INLINE,
            (Self::InlineAll, _) => FN_CONTROL_NONE,
            (Self::InlineEligible, HelperClass::SmallBranchless) => FN_CONTROL_NONE,
            (Self::InlineEligible, HelperClass::SmallGuarded { sites }) => {
                if sites <= SMALL_GUARDED_HIGH_FANOUT_SITES {
                    FN_CONTROL_NONE
                } else {
                    FN_CONTROL_DONT_INLINE
                }
            }
            (Self::InlineEligible, HelperClass::Heavy) => FN_CONTROL_DONT_INLINE,
        }
    }
}

/// Stage-neutral emitter options (private fields + builder methods so future
/// knobs stay non-breaking).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmitOptions {
    bvh_mode: BvhMode,
    bvh_address_mode: BvhAddressMode,
    bvh_float_mode: BvhFloatMode,
    bvh_telemetry: BvhTelemetry,
    bvh_call_limit: Option<BvhCallLimit>,
    bvh_loop_limit: Option<std::num::NonZeroU32>,
    loop_limit: Option<std::num::NonZeroU32>,
    loop_limit_report: Option<LoopLimitReport>,
    f32_denorm_mode: F32DenormMode,
    helper_inline_policy: HelperInlinePolicy,
    initial_half_round: u8,
    static_sampler_sites: Vec<StaticSamplerSite>,
    readonly_resources: Vec<ReadOnlyResource>,
    helper_lane_policy: HelperLanePolicy,
    color_output_kinds: [ColorOutputKind; 8],
    root_view_limits: bool,
}

impl Default for EmitOptions {
    fn default() -> Self {
        Self {
            bvh_mode: BvhMode::Refuse,
            bvh_address_mode: BvhAddressMode::Direct,
            bvh_float_mode: BvhFloatMode::CheckedPortable,
            bvh_telemetry: BvhTelemetry::Off,
            bvh_call_limit: None,
            bvh_loop_limit: None,
            loop_limit: None,
            loop_limit_report: None,
            f32_denorm_mode: F32DenormMode::Software,
            helper_inline_policy: HelperInlinePolicy::InlineEligible,
            initial_half_round: setreg::FP_ROUND_RNE,
            static_sampler_sites: Vec::new(),
            readonly_resources: Vec::new(),
            helper_lane_policy: HelperLanePolicy::Strict,
            color_output_kinds: [ColorOutputKind::Float; 8],
            root_view_limits: false,
        }
    }
}

impl EmitOptions {
    /// Bound buffer loads by the root view their base comes from. A program that takes the
    /// address of a [`super::RootShape::Descriptor`] field and builds the rest of the
    /// descriptor itself (typically with `NUM_RECORDS` all ones) otherwise reads without any
    /// limit. With this, such a load returns 0 unless it starts at or after the field's base and
    /// ends at or before that base plus the field's third dword, which the host must then fill
    /// with the number of bytes that may be read from the base: not less than the program can
    /// validly reach. A scalar load (`s_buffer_load*`) whose descriptor's base lies below the
    /// view returns 0 even where its offset leads back into it. `s_load*`, `global_*`, stores
    /// and atomics are not bounded; see [`super::root_view_load_counts`] for what else is not.
    pub fn with_root_view_limits(mut self) -> Self {
        self.root_view_limits = true;
        self
    }

    /// Whether root views bound the loads that take their base from them.
    pub fn root_view_limits(&self) -> bool {
        self.root_view_limits
    }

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

    /// Select how software BVH node virtual addresses are resolved before
    /// `PhysicalStorageBuffer64` loads.
    pub fn with_bvh_address_mode(mut self, mode: BvhAddressMode) -> Self {
        self.bvh_address_mode = mode;
        self
    }

    /// Configured software BVH address resolution mode.
    pub fn bvh_address_mode(&self) -> BvhAddressMode {
        self.bvh_address_mode
    }

    /// Select the floating-point lowering mode for software BVH node tests.
    pub fn with_bvh_float_mode(mut self, mode: BvhFloatMode) -> Self {
        self.bvh_float_mode = mode;
        self
    }

    /// Configured software BVH floating-point mode.
    pub fn bvh_float_mode(&self) -> BvhFloatMode {
        self.bvh_float_mode
    }

    /// Select opt-in diagnostic telemetry counters for software BVH node tests.
    pub fn with_bvh_telemetry(mut self, telemetry: BvhTelemetry) -> Self {
        self.bvh_telemetry = telemetry;
        self
    }

    /// Configured software BVH telemetry mode.
    pub fn bvh_telemetry(&self) -> BvhTelemetry {
        self.bvh_telemetry
    }

    /// Bound the software BVH node tests of one invocation. Unbounded by
    /// default, which leaves the emitted words as they were.
    pub fn with_bvh_call_limit(mut self, limit: BvhCallLimit) -> Self {
        self.bvh_call_limit = Some(limit);
        self
    }

    /// Configured bound on software BVH node tests.
    pub fn bvh_call_limit(&self) -> Option<BvhCallLimit> {
        self.bvh_call_limit
    }

    /// Bound the iterations of the loops that hold a software BVH node test,
    /// in compute modules, for one invocation. Unbounded by default.
    ///
    /// This is what ends a traversal that [`BvhCallLimit`] cannot: every loop
    /// with a node test in it counts each of its iterations, whether that
    /// iteration tests a node or not. Past `iterations` of them the
    /// invocation returns, and what it had still to store is not stored. A
    /// wave runs its loops in step, so its invocations leave together. Loops
    /// with no node test in them, and modules without one, are emitted as
    /// before.
    pub fn with_bvh_loop_limit(mut self, iterations: std::num::NonZeroU32) -> Self {
        self.bvh_loop_limit = Some(iterations);
        self
    }

    /// Configured bound on the iterations of traversal loops.
    pub fn bvh_loop_limit(&self) -> Option<std::num::NonZeroU32> {
        self.bvh_loop_limit
    }

    /// Bound the iterations of every structured loop in compute modules,
    /// counted per loop entry. Unbounded by default.
    ///
    /// Each structured loop keeps its own counter starting at `0` whenever the
    /// loop is entered from outside and incrementing by `1` on each back-edge,
    /// so sequential loops and inner loops entered repeatedly never accumulate
    /// toward a shared budget. Nested loops count independently: an inner loop
    /// resets to `0` on each outer iteration.
    ///
    /// Up to `iterations` loop-body iterations execute per entry; on entry
    /// `iterations + 1` (`count >= iterations`) the invocation reports via
    /// [`Self::with_loop_limit_report`] (if configured) and returns
    /// (`OpReturn`), leaving any later stores unwritten. Programs outside
    /// compute, or compute programs with `s_barrier` or a wave ordering
    /// operation (`ds_gws*`/`ds_ordered*`), are left unmodified and report the
    /// refusal reason in [`SpirvModule::loop_bound`].
    pub fn with_loop_limit(mut self, iterations: std::num::NonZeroU32) -> Self {
        self.loop_limit = Some(iterations);
        self
    }

    /// Configured per-entry bound on structured compute loops.
    pub fn loop_limit(&self) -> Option<std::num::NonZeroU32> {
        self.loop_limit
    }

    /// Record loop-limit hits from [`Self::with_loop_limit`] into a
    /// caller-named telemetry buffer. Ignored when [`Self::with_loop_limit`] is
    /// unset or refused.
    pub fn with_loop_limit_report(mut self, report: LoopLimitReport) -> Self {
        self.loop_limit_report = Some(report);
        self
    }

    /// Configured telemetry target for [`Self::with_loop_limit`].
    pub fn loop_limit_report(&self) -> Option<LoopLimitReport> {
        self.loop_limit_report
    }

    /// Select how legacy f32 denormal-flushing ops enforce flush-to-zero.
    pub fn with_f32_denorm_mode(mut self, mode: F32DenormMode) -> Self {
        self.f32_denorm_mode = mode;
        self
    }

    /// Configured f32 denormal-flushing mode.
    pub fn f32_denorm_mode(&self) -> F32DenormMode {
        self.f32_denorm_mode
    }

    /// Select the SPIR-V `FunctionControl` inlining policy for outlined helper
    /// functions.
    pub fn with_helper_inline_policy(mut self, policy: HelperInlinePolicy) -> Self {
        self.helper_inline_policy = policy;
        self
    }

    /// Configured outlined helper function inlining policy.
    pub fn helper_inline_policy(&self) -> HelperInlinePolicy {
        self.helper_inline_policy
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
