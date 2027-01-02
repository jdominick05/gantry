//! The stage-neutral emitter: `StageEmit`, the phase orchestrator, shared
//! operand/guard/write helpers, and `body` dispatch. Shared emitter machinery
//! lives in [`analysis`], [`setup`], [`header`], [`decls`], [`helpers`],
//! [`structure`], and [`ladder`]; stage entry points live in [`compute`],
//! [`graphics`], and [`mesh`]; and instruction lowering lives in one child
//! module per family ([`alu`], [`half`], [`wide`], [`memory`], [`heap`],
//! [`typed`], [`image`], [`wave`], [`lds`]).
mod alu;
mod analysis;
mod bvh;
mod compute;
mod decls;
mod graphics;
mod half;
mod half_extra;
mod header;
mod heap;
mod helpers;
mod root_view;
pub use root_view::root_view_load_counts;
mod image;
mod ladder;
mod lds;
mod loop_limit;
mod memory;
mod mesh;
mod pc_rel;
mod pos_outputs;
mod setup;
mod structure;
mod typed;
mod wave;
mod wide;

use super::alu_spec::*;
use super::exec::*;
use super::helper_lane::*;
use super::memory_helpers::*;
use super::root::{PushSource, StageRoot};
use super::typed_buffer::{
    ScalarDefs, is_runtime_format, mubuf_op, parse_typed_buffer, program_uses_packed_float,
    program_uses_runtime_add_tid, program_uses_runtime_format, table_row_words, typed_access,
};
use super::wqm::*;
use super::*;
pub(super) use alu::{
    PackB16, SadOp, dot_literals, dot_refusal, f64_unsupported_modifier, is_dot_op, is_f64_op,
    is_null_dst, is_wide_media_op, uses_dot4_capability, wide_media_literals,
    wide_media_unsupported_modifier,
};
pub(super) use analysis::valu_plain_no_mods;
use analysis::{
    DeadOldLanes, LanePtrState, PtrClass, VgprLanePtrs, analyze_dead_old_lanes, analyze_root_ptrs,
    analyze_scratch, augment_all_active, check_static_sampler_reads, is_ordinary_root_ptr_dst,
    is_root_ptr_arithmetic, resolve_const_lane, root_view_loads,
};
use graphics::{GraphicsPlan, emit_demote_helper};
use header::{
    AtomicImageFnIds, AtomicStorageImageIds, CubeResinfoHelperIds, CubeSampleHelperKey,
    CubeSampleIds, HeaderIds, ImageIds, LdsIds, LoadHelperIds, LoadMipHelperIds,
    NonCubeResinfoHelperIds, ReservedHeader, SampleHelperKey, SampleIds, SamplerIds,
    StorageHelperIds, StorageHelperImageIds, StorageImageIds, StorageStoreIds,
};
use helpers::{HelperTypes, storage_coord_type};
use mesh::{MeshEmit, MeshPlan, MeshTypes};
use setup::PreparedStage;
use std::collections::{BTreeMap, BTreeSet};
use typed::TypedFns;

pub use compute::{
    emit_compute, emit_compute_root, emit_compute_with_initial_round, emit_compute_with_lds,
};
pub use graphics::{
    ParamWidths, VertexOptions, check_param_link, emit_fragment_root, emit_fragment_root_with,
    emit_vertex_root, emit_vertex_root_with,
};

#[cfg(test)]
pub(super) use graphics::row_channel_layout;
pub use mesh::{MeshOptions, MeshShape, MeshTopology, emit_mesh_root, emit_mesh_root_with};
pub use pos_outputs::{PosChannel, PosSemantic, PositionOutputs};
pub(super) use wave::{dpp_base, is_permlane, permlane_keeps_old};
#[cfg(test)]
pub(super) use wave::{dpp8_source, dpp16_source};

/// S4: compute programs with branches, phis and per-lane masks.
///
/// Control flow is planned by [`crate::cfg`]: reducible CFGs become structured
/// SPIR-V (selections and loops), and anything the planner cannot prove is
/// refused. A program whose entry block is a loop header gets one synthetic
/// entry block that branches to it, because SPIR-V requires the function's
/// first block not to be a branch target. A compare writes one boolean per
/// invocation (VCC or SCC);
/// `v_cndmask_b32` selects with it and a branch tests it. EXEC is the same
/// kind of per-invocation boolean: entry starts it `true`, `v_cmpx_*` and the
/// mask operations write it, `s_cbranch_execz/execnz` branch on it, and every
/// VGPR write becomes `OpSelect(exec, new, old)` so lanes outside it keep
/// their old value.
///
/// SGPRs `s0..s{push_dwords-1}` are a push-constant block; `Input::
/// ThreadIdInGroup(n)` is `gl_LocalInvocationID.n`. Global accesses take a
/// 64-bit address and use `PhysicalStorageBuffer64`, as RFC 0004 describes.
///
/// S6a: an `s_cbranch_execz/execnz` is a wave decision. The lane bit stays
/// canonical, and the branch materialises the wave mask with one
/// `OpGroupNonUniformBallot` of the lane bit, ORs the first two bitfields and
/// branches on their zero test. Every other branch is scalar-uniform, so every
/// invocation runs the same block in the same order; a save, a restore and a
/// scalar write inside a guarded region therefore execute for the whole wave.
/// A restore stays a per-invocation lane-bit copy, which is exact once the
/// branch is uniform: each invocation's saved bit is its own EXEC bit. A
/// module with a wave decision reports the IR's wave width (64 for wave64, 32
/// otherwise) as its required subgroup size; the host refuses a device that
/// cannot provide exactly that width rather than splitting the wave.
///
/// S6b: the whole-mask consumers that need the mask itself. `s_cbranch_vccz/
/// vccnz` is the same ballot-and-zero-test on the VCC lane bit. `v_mbcnt_lo/hi_
/// u32_b32` count the bits of a source dword below this invocation's lane (the
/// ISA's ThreadMask), so a raw VCC or EXEC half is materialised with one ballot
/// and an ordinary dword or inline literal is used as is; the lane index comes
/// from `SubgroupLocalInvocationId`. `v_readfirstlane_b32` broadcasts the value
/// of the first active lane (the ballot's lowest set bit) and `v_readlane_b32`
/// broadcasts an explicit lane. The mask pair itself stays per-invocation
/// booleans: no new pair type is introduced, and arbitrary 64-bit pairs, raw
/// mask dword moves and whole-mask flags remain refused by name.
///
/// S7c: DPP cross-lane moves (RFC 0007 section 6). DPP is a source modifier on
/// a VALU opcode, so the base op's arm is split: the DPP wrapper computes the
/// per-lane source id from `SubgroupLocalInvocationId` and the static control,
/// moves the value with one `OpGroupNonUniformShuffle`, and applies the row and
/// bank destination masks, the `bound_ctrl` zero-source rule and the `fi`
/// inactive-lane rule as `OpSelect`s around the unchanged base arithmetic. A
/// wave64 keeps its four rows; a wave32 has two, and the encoder's usual
/// `row_mask = 0xF` is reduced to the rows that exist. A `fi = 1` module reads
/// an inactive lane's register value: exact in a whole wave, and in a partial
/// wave (every Vertex and Fragment module, a compute group that is not whole
/// waves) a lane the subgroup does not hold is out of bounds, a pixel
/// `quad_perm` reads with `OpGroupNonUniformQuadBroadcast`, and a program whose
/// EXEC can enable an unlaunched lane, or whose pixel `fi = 1` source is not
/// helper-exact (a `quad_perm` source must be defined under a `WqmWide` EXEC
/// from exact operands, a program input, or written only under a `HelperOff`
/// EXEC; a cross-quad source requires every EXEC value `HelperOff` and no
/// program-input source), is refused ("dpp unlaunched lane",
/// "dpp helper lane"; RFC 0007 section 6.5).
/// The base-op table is
/// `v_mov_b32`, the f32 adds/multiply-adds, the integer adds/bitwise/min/max,
/// and `v_cndmask_b32`; every other base op, control word or modifier is
/// refused by name rather than dropping the DPP.
///
/// S7d: `s_barrier` is one `OpControlBarrier` in the IR block and instruction
/// order it was given (RFC 0007 section 5.6). Both the execution and the
/// memory scope are `Workgroup`, and the semantics are `AcquireRelease |
/// WorkgroupMemory`, so every LDS write before the barrier is visible to every
/// invocation after it. The barrier adds no block, no phi, no helper and no
/// selection, and a barrier-only program declares no Workgroup array. It is
/// not a group operation: no ballot is taken and the module does not request
/// a subgroup width. The ISA's own rule that every wave reaches the barrier is
/// not re-checked; global memory is not ordered.
///
/// S5b: `s_buffer_load_dword/x2/x4` read a 4-dword buffer descriptor in
/// SGPRs. The first dword is the base low; the second packs the base high in
/// bits 15:0 and the 14-bit `STRIDE` in bits 29:16; the third is `NUM_RECORDS`
/// and the fourth carries `OOB_SELECT` in bits 29:28. The address is the base —
/// only the second dword's low 16 bits, so the stride and upper fields never
/// enter the pointer — plus the signed 21-bit immediate with its low two bits
/// cleared. The effective byte limit is computed in `u64` (`num_records` when
/// `stride == 0`, or `num_records * stride` when `stride != 0`). Each
/// destination dword is loaded when its own byte offset is below that byte
/// limit and is 0 otherwise. That is the ISA's per-dword bounds check: a dword
/// at or past the limit is not read, so a negative (sign-extended) offset is
/// out of bounds too. The check is in a helper function called per dword, so it
/// stays at run time and never splits the caller's block. A nonzero `soffset`
/// is refused because the ISA excludes it from the bounds check.
///
/// S5c/#240: `buffer_load_dword/x2/x3/x4` and `buffer_store_dword/x2/x3/x4` read the
/// same V# for raw (`stride == 0`) and structured (`stride > 0`) buffers,
/// decoding `[vindex]` (`idxen`), `[vindex, voffset]` (`idxen && offen`),
/// `[voffset]` (`offen`), or 0 address VGPRs. `in_elem_off64 = voffset64 +
/// u64(immediate)` and `byte_off64 = vindex64 * u64(stride) + in_elem_off64`
/// are computed in `u64`, while the physical address masks the immediate's and
/// final offset's low two bits independently. One check covers the whole access:
/// `OOB_SELECT = (word3 >> 28) & 3` enforces raw byte bounds (modes 0/1/3) or
/// `num_records != 0` (mode 2) when `stride == 0`, and structured element+stride
/// (mode 0), index-only (mode 1), `num_records != 0` (mode 2), or raw byte
/// bounds (mode 3) when `stride > 0`, alongside `address >= base` and
/// `address + access <= 2^48` (no 64-bit wrap or 48-bit carry across any
/// dword). A load with a failed check returns 0 and a store is dropped without
/// touching memory, so a null descriptor's base is never dereferenced.
///
/// S5d: the ALU tail. `v_cvt_f32_ubyte0..3` shifts the selected byte down and
/// converts it as unsigned; `v_bfe_u32` is the ISA's
/// `(src >> offset[4:0]) & ((1 << width[4:0]) - 1)` (both fields 5 bits, so a
/// width of 32 wraps to 0, and a field crossing bit 31 keeps the hardware's
/// logical-shift-then-mask result); `v_mad_u32_u24` masks both products to 24
/// bits and wraps the 32-bit sum; and `v_fma_mix_f32` selects each source's
/// f16 half by `opsel`/`opsel_hi` and converts it to f32 with integer
/// operations, because the `Float16` capability would need the optional
/// `shaderFloat16` device feature. A mix form the ISA does not define (an f16
/// select on a constant, or a half select on an f32 source) is refused by
/// name instead of guessed.
///
/// Fidelity: the legacy float ops are canonicalised per operation, so the
/// non-legacy ops keep their emitted form. `v_mul_legacy_f32`,
/// `v_mac_f32` and `v_mad_f32` flush a denormal operand or result to signed
/// zero (`abs(x) < 2^-126` selecting the sign bit), and the two multiply-adds
/// are `OpFMul` + `OpFAdd` decorated `NoContraction` because the ISA rounds
/// the product before the add. `v_fma_f32`/`v_fmac_f32` keep one GLSL `Fma`.
/// `v_sin_f32`/`v_cos_f32` reduce `fract(revolutions) * 4` to a quadrant and
/// evaluate GLSL `Sin`/`Cos` on the fraction scaled to `[0, pi/2]`, so a huge
/// finite operand never overflows the radians and an exact quarter turn is
/// exact.
///
/// S4c: vector memory is predicated by EXEC. A `global_*` or raw MUBUF load
/// whose mask is narrowed runs only for active lanes — the guarded helper
/// returns 0 outside the mask and the destination keeps its old value through
/// `OpSelect` — and a store runs only inside a helper's guarded block, so a
/// masked-off lane records nothing. The guard is one more boolean combined
/// with the MUBUF bounds check. Entry state (EXEC is still its program input,
/// all lanes active) and a program that never changes or tests EXEC keep the
/// unconditional path. An EXEC phi at a guard's merge is the taken arm's
/// mask: RFC 0006's uniform branch means every invocation runs that arm, so
/// the phi is wave state and the access is predicated on it. SMEM is scalar
/// and stays unmasked.
///
/// S5e1: `image_load` through RFC 0005's fixed texture set. Every module that
/// loads an image declares set 0, binding 0: a `UniformConstant` runtime array
/// of `%float 2D 0 0 0 1 Unknown` images, indexed by the T# word the shader
/// already loads from memory. Word 0 of the T# is the image-array slot; word 1
/// [31:30] plus word 2 [11:0] hold `width - 1` and word 2 [27:14] holds
/// `height - 1`, which are the only other fields the shader reads (the
/// runtime validates the format, tiling and mip fields). The load is
/// `OpImageFetch` at LOD 0, so it never needs a sampler or `OpImageRead`
/// (`OpImageRead` requires `Sampled` 0 or 2, and a sampled image is
/// `Sampled=1`). Bindless slots are not dynamically uniform, so the loaded
/// image is decorated `NonUniform`. Coordinates are clamped with GLSL `UMin`
/// for the fetch and then discarded by an `OpSelect` outside the extent,
/// which gives the ISA's zero result without `robustImageAccess`.
#[derive(Clone, Copy)]
pub(super) enum RootMode<'a> {
    Legacy(u32),
    Root(StageRoot<'a>),
}

/// Stage-specific configuration for [`emit_stage`].
#[derive(Clone, Copy)]
pub(super) enum StageConfig {
    Compute {
        local_size: [u32; 3],
        lds_bytes: u32,
    },
    Vertex,
    Fragment,
    Mesh(MeshShape),
}

impl StageConfig {
    fn stage(self) -> Stage {
        match self {
            Self::Compute { .. } => Stage::Compute,
            Self::Vertex => Stage::Vertex,
            Self::Fragment => Stage::Fragment,
            Self::Mesh(_) => Stage::Mesh,
        }
    }

    fn local_size(self) -> Option<[u32; 3]> {
        match self {
            Self::Compute { local_size, .. } => Some(local_size),
            Self::Mesh(shape) => Some([shape.group_size, 1, 1]),
            Self::Vertex | Self::Fragment => None,
        }
    }

    fn lds_bytes(self) -> u32 {
        match self {
            Self::Compute { lds_bytes, .. } => lds_bytes,
            Self::Mesh(shape) => shape.lds_bytes,
            Self::Vertex | Self::Fragment => 0,
        }
    }
}

/// Stage-neutral GFX10-to-SPIR-V lowering entry point parameterized by
/// [`StageConfig`] and [`RootMode`].
pub(super) fn emit_stage(
    program: &Program,
    io: &Io,
    root_mode: RootMode<'_>,
    config: StageConfig,
) -> Result<SpirvModule, ShaderError> {
    emit_stage_with_options(
        program,
        io,
        root_mode,
        config,
        VertexOptions::default(),
        &ParamWidths::default(),
        crate::spirv::setreg::FP_ROUND_RNE,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_stage_with_options(
    program: &Program,
    io: &Io,
    root_mode: RootMode<'_>,
    config: StageConfig,
    vertex_options: VertexOptions,
    widths: &ParamWidths,
    initial_half_round: u8,
) -> Result<SpirvModule, ShaderError> {
    emit_stage_with_emit_options(
        program,
        io,
        root_mode,
        config,
        vertex_options,
        widths,
        EmitOptions::default().with_initial_half_round(initial_half_round),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_stage_with_emit_options(
    program: &Program,
    io: &Io,
    root_mode: RootMode<'_>,
    config: StageConfig,
    vertex_options: VertexOptions,
    widths: &ParamWidths,
    options: EmitOptions,
) -> Result<SpirvModule, ShaderError> {
    let mut setup = setup::prepare_stage(program, io, root_mode, config, widths, options)?;
    let mut writer = Writer::new();
    if setup
        .loop_limit
        .as_ref()
        .is_some_and(|l| l.per_entry.iter().any(|&needed| needed))
    {
        writer.enable_branch_preds();
    }
    let header = header::reserve_and_write_header(&mut writer, program, config, &mut setup);
    let decls = decls::emit_declarations(&mut writer, program, &setup, header);

    let (all_active, hi_all_active) = augment_all_active(
        program,
        &setup.wqm.all_active,
        &setup.mask_high,
        setup.plan.entry_preheader,
    );
    let mut read_blocks: HashMap<Value, Vec<usize>> = HashMap::new();
    let mut phi_uses: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
    for (bi, block) in program.blocks.iter().enumerate() {
        for inst in &block.insts {
            let may_read_masked_old = matches!(parse_mimg(inst.name()), Some(MimgOp::Atomic(_)))
                || inst.name().starts_with("global_atomic_")
                || inst.name().starts_with("buffer_atomic_")
                || inst.name().starts_with("flat_atomic_");
            let elide_old = !setup.keeps_old
                || (!setup.efem_entry_exec
                    && !may_read_masked_old
                    && dpp_of(inst).is_none()
                    && exec_is_all_active(
                        program,
                        inst,
                        setup.uses_exec,
                        &all_active,
                        &hi_all_active,
                    )
                    && !old_value_flows(
                        program,
                        inst,
                        setup.uses_exec,
                        &all_active,
                        &hi_all_active,
                    ));
            for &(reg, v) in &inst.reads {
                if !setup.uses_exec && is_exec_reg(reg) {
                    continue;
                }
                if elide_old
                    && let Reg::V(r) = reg
                    && !uses_destination(program, inst, r)
                    && inst.writes.iter().any(|(w, _)| *w == Reg::V(r))
                {
                    continue;
                }
                let list = read_blocks.entry(v).or_default();
                if list.last() != Some(&bi) {
                    list.push(bi);
                }
            }
        }
        for phi in &block.phis {
            if !setup.live.contains(&phi.value) || setup.root_ptrs.contains_key(&phi.value) {
                continue;
            }
            for (&pred, &arg) in block.preds.iter().zip(&phi.args) {
                phi_uses.entry(arg).or_default().push((bi, pred));
            }
        }
    }

    let mut slot_pre_referenced: std::collections::HashSet<Value> =
        std::collections::HashSet::new();
    for (i, lp) in setup.plan.loops.iter().enumerate() {
        if setup.plan.needs_continue_phis(i) {
            continue;
        }
        let latch = lp.latches[0];
        let header = &program.blocks[lp.header];
        for phi in &header.phis {
            if !setup.live.contains(&phi.value) || setup.root_ptrs.contains_key(&phi.value) {
                continue;
            }
            if decls.casts.contains_key(&(latch, lp.header, phi.value)) {
                continue;
            }
            for (&pred, &arg) in header.preds.iter().zip(&phi.args) {
                if pred == latch && arg != phi.value {
                    slot_pre_referenced.insert(setup.pc_rel.mixed_phi_arg(phi.value, arg));
                }
            }
        }
    }

    let mut dce_protected: std::collections::HashSet<Value> = std::collections::HashSet::new();
    if program.wave64 {
        for (succ, block) in program.blocks.iter().enumerate() {
            for phi in &block.phis {
                if !setup.live.contains(&phi.value) {
                    continue;
                }
                let Reg::S(code) = phi.reg else {
                    continue;
                };
                if setup.types.get(&phi.value).copied() != Some(Ty::Bool)
                    || (code >= crate::ir::VCC && !is_vcc_reg(phi.reg) && !is_exec_reg(phi.reg))
                {
                    continue;
                }
                let partner_code = if code % 2 == 0 { code + 1 } else { code - 1 };
                for (pos, (&pred, &raw_arg)) in block.preds.iter().zip(&phi.args).enumerate() {
                    if !decls.casts.contains_key(&(pred, succ, phi.value)) {
                        continue;
                    }
                    let arg = setup.pc_rel.mixed_phi_arg(phi.value, raw_arg);
                    let arg_ty = setup.types.get(&arg).copied().unwrap_or(Ty::U32);
                    if arg_ty != Ty::U32 {
                        continue;
                    }
                    let partner = block
                        .phis
                        .iter()
                        .find(|p| p.reg == Reg::S(partner_code))
                        .and_then(|p| p.args.get(pos).copied())
                        .or_else(|| crate::cfg::value_at_end(program, pred, Reg::S(partner_code)));
                    if let Some(p_val) = partner {
                        dce_protected.insert(p_val);
                    }
                }
            }
        }
    }

    let mut loops_by_header = vec![None; program.blocks.len()];
    for (i, lp) in setup.plan.loops.iter().enumerate() {
        loops_by_header[lp.header] = Some(i);
    }

    let dead_old_lanes = analyze_dead_old_lanes(
        program,
        setup.stage,
        setup.uses_exec,
        setup.split_wave64_exec,
        setup.efem_entry_exec,
        decls.movrel_var.is_some(),
        &all_active,
        &hi_all_active,
        &setup.live,
        &slot_pre_referenced,
        &dce_protected,
        &decls.decorated_slot_ids,
        &decls.slots,
        &setup.pc_rel,
        &setup.root_ptrs,
        &setup.vgpr_lane_ptrs,
    );

    let emitter = StageEmit {
        stage: setup.stage,
        program,
        plan: &setup.plan,
        loops_by_header: &loops_by_header,
        labels: &decls.labels,
        slots: std::cell::RefCell::new(decls.slots),
        types: &setup.types,
        casts: &decls.casts,
        entry_args: &decls.entry_args,
        entry_undefs: &decls.entry_undefs,
        u32_constants: &decls.u32_constants,
        f32_constants: &decls.f32_constants,
        f64_constants: &decls.f64_constants,
        u64_constants: &decls.u64_constants,
        i32_constants: &decls.i32_constants,
        ivec2_constants: &decls.ivec2_constants,
        ivec3_constants: &decls.ivec3_constants,
        const_offsets: &decls.const_offsets,
        buffer_load: decls.buffer_load_fn,
        buffer_atomic_load: decls.buffer_atomic_load_fn,
        smem_load_x4: decls.smem_load_x4_fn,
        mubuf_byte_off: decls.mubuf_byte_off_fn,
        mubuf_bounds_fn: decls.mubuf_bounds_fn,
        heap_load_dword: decls.heap_load_dword_fn,
        heap_atomic_load_dword: decls.heap_atomic_load_dword_fn,
        guarded_load: decls.guarded_load_fn,
        guarded_load_x: decls.guarded_load_x_fns,
        guarded_atomic_load: decls.guarded_atomic_load_fn,
        guarded_atomic_load_x: decls.guarded_atomic_load_x_fns,
        global_atomic_load: decls.global_atomic_load_fn,
        global_atomic_load_x: decls.global_atomic_load_x_fns,
        guarded_store: decls.guarded_store_fn,
        guarded_store_x: decls.guarded_store_x_fns,
        flush_denormal_fn: decls.flush_denormal_fn,
        legacy_mul_fn: decls.legacy_mul_fn,
        transcendental_fns: decls.transcendental_fns,
        rfl_helpers: decls.rfl_helpers,
        legacy_mul_product: decls.legacy_mul_product,
        legacy_products: decls.legacy_products,
        images: decls.image_ids,
        uint_images: decls.uint_image_ids,
        sint_images: decls.sint_image_ids,
        samplers: decls.sampler_ids,
        image_sample_sites: &decls.image_sample_sites,
        image_samples: &decls.image_samples,
        storage: decls.storage_ids,
        uint_storage: decls.uint_storage_ids,
        uint_unknown_storage: decls.uint_unknown_storage_ids,
        sint_storage: decls.sint_storage_ids,
        atomic_images: decls.atomic_image_ids,
        atomic_fns: &decls.atomic_fns,
        atomic64_images: decls.atomic64_image_ids,
        atomic64_fns: &decls.atomic64_fns,
        cube_resinfo_helper: decls.cube_resinfo_helper,
        noncube_resinfo_helpers: decls.noncube_resinfo_helpers,
        load_helpers: decls.load_helpers,
        load_mip_helpers: decls.load_mip_helpers,
        cube_sample_sites: &decls.cube_sample_sites,
        cube_samples: &decls.cube_samples,
        uvec2_type: decls.uvec2_type,
        i32_type: decls.i32_type,
        ivec4_type: decls.ivec4_type,
        v3float_type: decls.v3float_type,
        texel_type: decls.texel_type,
        legacy_mads: &decls.legacy_mads,
        lds: decls.lds,
        lds_load: decls.lds_load,
        lds_store: decls.lds_store,
        lds_atomic_fns: &decls.lds_atomic_fns,
        lds_dwords: setup.lds_dwords,
        lds_wait_barriers: &setup.lds_wait_barriers,
        lds_subword_loads: decls.helpers.lds_subword_loads.map(|x| x.map(|(f, _)| f)),
        lds_subword_stores: decls.helpers.lds_subword_stores.map(|x| x.map(|(f, _)| f)),
        phys_atomic_fns: &decls.phys_atomic_fns,
        phys_subword_loads: decls.helpers.phys_subword_loads.map(|x| x.map(|(f, _)| f)),
        phys_wait_subword_loads: decls
            .helpers
            .phys_wait_subword_loads
            .map(|x| x.map(|(f, _)| f)),
        phys_subword_stores: decls.helpers.phys_subword_stores.map(|x| x.map(|(f, _)| f)),
        typed_fns: decls.typed_fns,
        rt_load_fns: decls.rt_load_fns,
        rt_atomic_load_fns: decls.rt_atomic_load_fns,
        rt_load_d16_half_fn: decls.rt_load_d16_half_fn,
        unaligned_wide_store_fn: decls.unaligned_wide_store_fn,
        format_table: decls.format_table,
        format_table_elem_ptr: decls.format_table_elem_ptr,
        rodata_load: decls.rodata_load_fn,
        scratch_var: decls.scratch_var,
        scratch_array_ptr: decls.scratch_array_ptr,
        scratch_dwords: setup.scratch_dwords,
        movrel_var: decls.movrel_var,
        movrel_array_ptr: decls.movrel_array_ptr,
        movrel_elem_ptr: decls.movrel_elem_ptr,
        movrel_regs: setup.movrel_regs,
        scratch_load: decls.scratch_load_fn,
        scratch_store: decls.scratch_store_fn,
        scratch_subword_loads: decls
            .helpers
            .scratch_subword_loads
            .map(|x| x.map(|(f, _)| f)),
        scratch_subword_stores: decls
            .helpers
            .scratch_subword_stores
            .map(|x| x.map(|(f, _)| f)),
        sgprs: &setup.sgprs,
        push_members: &setup.push_members,
        root_ptrs: &setup.root_ptrs,
        dead_ptr_arms: &setup.dead_ptr_arms,
        vgpr_lane_ptrs: &setup.vgpr_lane_ptrs,
        pc_rel: &setup.pc_rel,
        const_u32: &setup.const_u32,
        scalar_const_u32: &setup.scalar_const_u32,
        table_addr_parts: &decls.table_addr_parts,
        static_sampler_groups: &setup.static_sampler_groups,
        static_sampler_sites: &setup.static_sampler_sites,
        heap_parts: &decls.heap_parts,
        thread_ids: &setup.thread_ids,
        group_ids: &setup.group_ids,
        index_constants: &decls.index_constants,
        root_views: &setup.root_views,
        push: decls.header.push,
        push_member_pointer: decls.push_member_pointer,
        push_uvec2_pointer: decls.push_uvec2_pointer,
        push_uvec4_pointer: decls.push_uvec4_pointer,
        local_invocation: decls.header.local_invocation,
        workgroup_id: decls.header.workgroup_id,
        glsl: decls.header.glsl,
        u32_type: decls.u32_type,
        u64_type: decls.u64_type,
        f32_type: decls.f32_type,
        f64_type: decls.f64_type,
        bool_type: decls.bool_type,
        void_type: decls.void,
        value_pointer: decls.value_pointer,
        bvh_uvec4_pointer: decls.bvh_uvec4_pointer,
        bvh_v4float_pointer: decls.bvh_v4float_pointer,
        shift32: decls.shift32,
        one: decls.one,
        zero: decls.zero,
        true_id: decls.true_id,
        false_id: decls.false_id,
        vec3_type: decls.vec3_type,
        live: &setup.live,
        slot_pre_referenced: &slot_pre_referenced,
        decorated_slot_ids: &decls.decorated_slot_ids,
        dce_protected: &dce_protected,
        skipped_dead_values: std::cell::RefCell::new(std::collections::HashSet::new()),
        read_blocks: &read_blocks,
        phi_uses: &phi_uses,
        values: &setup.values,
        scratch_undef_sgprs: &setup.scratch_undef_sgprs,
        mask_high: &setup.mask_high,
        lane_varying: &setup.lane_varying,
        uses_subgroup_ballot: setup.wave_decision || setup.dpp_ballot || setup.int_mask.ballot,
        ballot_preds: std::cell::RefCell::new(HashMap::new()),
        ballot_halves: std::cell::RefCell::new(HashMap::new()),
        unlaunched_masks: &setup.unlaunched_masks,
        dpp_exists: setup.dpp_exists,
        uvec4_type: decls.uvec4_type,
        uvec2_zero: decls.uvec2_zero,
        uvec3_zero: decls.uvec3_zero,
        uvec4_zero: decls.uvec4_zero,
        subgroup_lane: decls.header.subgroup_lane,
        hoisted_lane_id: std::cell::Cell::new(None),
        hoisted_lane_low: std::cell::Cell::new(None),
        hoisted_lane_bit_mask: std::cell::Cell::new(None),
        hoisted_lane_is_hi: std::cell::Cell::new(None),
        hoisted_lane_ops: std::cell::RefCell::new(Vec::new()),
        helper_invocation: decls.header.helper_invocation,
        uses_exec: setup.uses_exec,
        all_active: &all_active,
        hi_all_active: &hi_all_active,
        dead_old_lanes,
        dominators: dominators::Dominators::of_uncounted(program),
        current_block: std::cell::Cell::new(None),
        in_inline_branch: std::cell::Cell::new(false),
        cur_block_bitcasts: std::cell::RefCell::new(Vec::new()),
        bitcast_cache: std::cell::RefCell::new(HashMap::new()),
        phi_dedup_cache: std::cell::RefCell::new(HashMap::new()),
        split_wave64_exec: setup.split_wave64_exec,
        efem_entry_exec: setup.efem_entry_exec,
        entry_exec_id: std::cell::Cell::new(None),
        keeps_old: setup.keeps_old,
        ladder_undefs: decls.ladder_undefs,
        merge_undefs: decls.merge_undefs,
        ladder_preds: std::cell::RefCell::new(HashMap::new()),
        merge_ladder_preds: std::cell::RefCell::new(HashMap::new()),
        merge_ladder_sel: std::cell::RefCell::new(HashMap::new()),
        merge_ladder_info: std::cell::RefCell::new(HashMap::new()),
        ladder_lifted: std::cell::RefCell::new(HashMap::new()),
        merge_phis: std::cell::RefCell::new(HashMap::new()),
        continue_phis: std::cell::RefCell::new(HashMap::new()),
        continue_ladder_preds: std::cell::RefCell::new(HashMap::new()),
        continue_trampolines: std::cell::RefCell::new(HashMap::new()),
        exit_trampolines: std::cell::RefCell::new(HashMap::new()),
        v4float_type: decls.texel_type,
        v2float_type: decls.v2float_type,
        flip_y: vertex_options.flip_y,
        wqm: &setup.wqm,
        helper_faithful: &setup.helper_faithful,
        fragment_exec_classes: setup.fragment_exec_classes.as_ref(),
        wave_reduce: &setup.wave_reduce,
        half_live: &setup.half_live,
        graphics: &setup.graphics,
        rtz_interp_p2: &setup.rtz_interp_p2,
        wait_loads: &setup.wait_loads,
        bvh_mode: setup.bvh_mode,
        bvh_float_mode: setup.bvh_float_mode,
        bvh_spec: setup.bvh_spec,
        bvh_telemetry_members: setup.bvh_telemetry_members,
        bvh_helper: decls.bvh_helper,
        bvh_loop: decls.bvh_loop,
        loop_limit: decls.loop_limit,
        loop_counters: std::cell::RefCell::new(HashMap::new()),
        hw_ftz32: setup.hw_ftz32,
        helper_inline_policy: setup.helper_inline_policy,
        helper_lane_policy: setup.helper_lane_policy,
        mesh: decls.mesh.as_ref(),
        mesh_counts: std::cell::Cell::new(None),
        current_site: std::cell::Cell::new((0, 0)),
        scalar_defs: ScalarDefs::new(program),
        checked_ladder_phis: Default::default(),
    };

    emitter.emit_helpers(&mut writer, &decls.helpers, setup.packed_float)?;
    writer.op(
        OP_FUNCTION,
        &[decls.void, decls.header.main, 0, decls.function_type],
    );
    let mut defined = std::collections::HashSet::new();
    for node in &setup.plan.nodes {
        emitter.emit_node(&mut writer, &mut defined, *node)?;
    }
    writer.op(OP_FUNCTION_END, &[]);
    {
        let lane_ops = emitter.hoisted_lane_ops.borrow();
        if !lane_ops.is_empty() {
            let after_id = emitter
                .hoisted_lane_id
                .get()
                .expect("hoisted lane id for hoisted lane ops");
            writer.splice_after_def(decls.header.main, after_id, &lane_ops);
        }
    }

    let uses_images = decls.image_ids.iter().any(Option::is_some);
    let uses_storage_images = decls.storage_ids.iter().any(Option::is_some)
        || decls.atomic_image_ids.iter().any(Option::is_some)
        || decls.atomic64_image_ids.iter().any(Option::is_some);
    let uses_texture = uses_images || uses_storage_images;
    Ok(SpirvModule {
        words: crate::spirv::prune::dead_phis(crate::spirv::cse::eliminate_common_subexprs(
            writer.finish(),
        )),
        texture: uses_texture.then(|| TextureReflection {
            set: TextureReflection::SET,
            image_binding: TextureReflection::IMAGE_BINDING,
            sampler_binding: TextureReflection::SAMPLER_BINDING,
            storage_image_binding: TextureReflection::STORAGE_IMAGE_BINDING,
            uses_images,
            uses_samplers: decls.samplers.is_some(),
            uses_storage_images,
        }),
        // A lane-local mesh module reads its lane from `LocalInvocationIndex`,
        // so an add-tid address needs no subgroup width there (RFC 0014 S8d).
        required_subgroup_size: (setup.wave_decision
            || (setup.uses_addtid && !setup.is_mesh)
            || (setup.uses_runtime_add_tid && !setup.is_mesh)
            || (setup.int_mask.lane && !setup.is_mesh)
            || (setup.int_mask.ballot && !setup.is_mesh)
            || setup.uses_shuffle
            || setup.uses_writelane
            || setup.uses_wave_reduction
            || setup.mesh_wave_state
            || !setup.lds_wait_barriers.is_empty())
        .then(|| if program.wave64 { 64 } else { 32 }),
        lds_array_bytes: if setup.uses_lds {
            4 * setup.lds_dwords
        } else {
            0
        },
        uses_subgroup_shuffle: setup.uses_ds_shuffle
            || setup.uses_dpp_shuffle
            || setup.uses_permlane,
        uses_subgroup_ballot: setup.wave_decision || setup.dpp_ballot || setup.int_mask.ballot,
        uses_subgroup_vote: setup.uses_subgroup_vote,
        uses_subgroup_arithmetic: setup.uses_wave_reduction,
        bvh_loop_bound: setup.bvh_loop_bound,
        loop_bound: setup.loop_bound,
    })
}

/// A translated program body. It holds no mutable state; `defined` travels
/// with the writer so a block can be emitted while the plan is borrowed.
pub(super) struct StageEmit<'a> {
    stage: Stage,
    program: &'a Program,
    plan: &'a crate::cfg::Plan,
    loops_by_header: &'a [Option<usize>],
    labels: &'a [u32],
    slots: std::cell::RefCell<HashMap<Value, u32>>,
    types: &'a HashMap<Value, Ty>,
    casts: &'a HashMap<(usize, usize, Value), u32>,
    /// Per-phi value ids for the synthetic entry preheader's edge into block 0.
    entry_args: &'a HashMap<Value, u32>,
    /// `OpUndef` ids the entry preheader writes for a phi with no input.
    entry_undefs: &'a [(u32, Ty)],
    u32_constants: &'a HashMap<u32, u32>,
    f32_constants: &'a HashMap<u32, u32>,
    f64_constants: &'a HashMap<u64, u32>,
    u64_constants: &'a HashMap<u64, u32>,
    i32_constants: &'a HashMap<i32, u32>,
    ivec2_constants: &'a HashMap<[i32; 2], u32>,
    ivec3_constants: &'a HashMap<[i32; 3], u32>,
    const_offsets: &'a BTreeMap<(usize, usize), [i32; 3]>,
    /// The S5b bounds-checked dword load, when the program has one.
    buffer_load: Option<u32>,
    /// Device-scope acquire atomic variant of `buffer_load` for wait loops.
    buffer_atomic_load: Option<u32>,
    /// Outlined raw 4-dword scalar load (`OpLoad v4uint Aligned 4`) with null-address guard.
    smem_load_x4: Option<u32>,
    /// Shared MUBUF/typed-buffer byte offset and bounds-check helpers.
    mubuf_byte_off: Option<u32>,
    mubuf_bounds_fn: Option<u32>,
    /// Shared descriptor-heap per-dword guarded load helper.
    heap_load_dword: Option<u32>,
    /// Device-scope acquire atomic variant of `heap_load_dword` for wait loops.
    heap_atomic_load_dword: Option<u32>,
    /// S4c/S5c's guarded dword load and store, when used: the MUBUF
    /// whole-access check and a narrowed EXEC mask are one boolean.
    guarded_load: Option<u32>,
    guarded_load_x: [Option<u32>; 3],
    /// Device-scope acquire atomic variant of `guarded_load` for wait loops.
    guarded_atomic_load: Option<u32>,
    guarded_atomic_load_x: [Option<u32>; 3],
    /// Alignment-safe Device-scope acquire atomic load for `global_load_dword*`
    /// wait loops (aligned fast path, two aligned atomics when unaligned).
    global_atomic_load: Option<u32>,
    global_atomic_load_x: [Option<u32>; 3],
    guarded_store: Option<u32>,
    guarded_store_x: [Option<u32>; 3],
    /// Shared denormal flush (`f32 -> f32`) and legacy multiply (`f32, f32 -> f32`)
    /// helpers, emitted only when the program uses them.
    flush_denormal_fn: Option<u32>,
    legacy_mul_fn: Option<u32>,
    /// The guard functions of `v_log_f32`, `v_sqrt_f32` and `v_rsq_f32`, in the
    /// order of their GLSL operations.
    transcendental_fns: [Option<u32>; 3],
    /// Outlined `v_readfirstlane_b32` helper functions when repeated above
    /// threshold.
    rfl_helpers: wave::ReadfirstlaneHelpers,
    /// Pre-reserved `OpFMul` result id inside `legacy_mul_fn`, decorated
    /// `NoContraction` in the header.
    legacy_mul_product: Option<u32>,
    /// Products of the legacy multiplies written at their site, by (block, inst).
    legacy_products: std::collections::BTreeMap<(usize, usize), u32>,
    /// RFC 0005's fixed texture set (sampled images per `ImageShape`), when declared.
    images: [Option<ImageIds>; ImageShape::COUNT],
    /// Aliased `%uint` sampled images on binding 0 for integer/stencil loads and resinfo.
    uint_images: [Option<ImageIds>; ImageShape::COUNT],
    /// Aliased `%int` sampled images on binding 0 for signed integer loads and resinfo.
    sint_images: [Option<ImageIds>; ImageShape::COUNT],
    /// RFC 0005's sampler half, when the module consumes samplers.
    samplers: Option<SamplerIds>,
    /// Per-site semantic key and deduplicated sampling helpers.
    image_sample_sites: &'a BTreeMap<(usize, usize), SampleHelperKey>,
    image_samples: &'a BTreeMap<SampleHelperKey, SampleIds>,
    /// RFC 0005 binding 2 storage images, per `ImageShape`.
    storage: [Option<StorageImageIds>; ImageShape::COUNT],
    /// Binding 2 `R32ui` storage image store helpers, per `ImageShape`.
    uint_storage: [Option<StorageImageIds>; ImageShape::COUNT],
    /// Binding 2 `%uint Unknown` storage image store helpers, per `ImageShape`.
    uint_unknown_storage: [Option<StorageImageIds>; ImageShape::COUNT],
    /// Binding 2 `%int Unknown` storage image store helpers, per `ImageShape`.
    sint_storage: [Option<StorageImageIds>; ImageShape::COUNT],
    /// Binding 2 `R32ui` storage images for `image_atomic_*`.
    atomic_images: [Option<AtomicStorageImageIds>; ImageShape::COUNT],
    atomic_fns: &'a BTreeMap<(usize, ImageAtomicOp), AtomicImageFnIds>,
    /// Binding 2 `R64ui` storage images for 64-bit `image_atomic_*`.
    atomic64_images: [Option<AtomicStorageImageIds>; ImageShape::COUNT],
    atomic64_fns: &'a BTreeMap<(usize, ImageAtomicOp), AtomicImageFnIds>,
    cube_resinfo_helper: Option<CubeResinfoHelperIds>,
    noncube_resinfo_helpers: [Option<NonCubeResinfoHelperIds>; ImageShape::COUNT],
    load_helpers: [Option<LoadHelperIds>; ImageShape::COUNT],
    load_mip_helpers: [Option<LoadMipHelperIds>; ImageShape::COUNT],
    cube_sample_sites: &'a BTreeMap<(usize, usize), CubeSampleHelperKey>,
    cube_samples: &'a BTreeMap<CubeSampleHelperKey, CubeSampleIds>,
    uvec2_type: Option<u32>,
    i32_type: Option<u32>,
    ivec4_type: Option<u32>,
    v3float_type: Option<u32>,
    texel_type: Option<u32>,
    /// Per legacy multiply-add (`v_mad_f32`, `v_mac_f32`, `v_madmk_f32`,
    /// `v_madak_f32`): the ids of its rounded product and sum, decorated
    /// `NoContraction`.
    legacy_mads: &'a BTreeMap<(usize, usize), (Option<u32>, u32)>,
    /// RFC 0007's Workgroup array, when the module declares it.
    lds: Option<LdsIds>,
    /// The guarded LDS load and store helpers.
    lds_load: Option<u32>,
    lds_store: Option<u32>,
    /// One S7b atomic helper per LDS atomic op used.
    lds_atomic_fns: &'a BTreeMap<LdsAtomic, (u32, u32)>,
    /// The array's length in dwords (`N`): every access is bounded by it.
    lds_dwords: u32,
    /// Sites where `s_waitcnt` / `s_waitcnt_lgkmcnt` emits a subgroup LDS barrier.
    lds_wait_barriers: &'a std::collections::HashSet<(usize, usize)>,
    lds_subword_loads: [Option<u32>; 4],
    lds_subword_stores: [Option<u32>; 2],
    phys_atomic_fns: &'a BTreeMap<PhysAtomicSpec, (u32, u32)>,
    phys_subword_loads: [Option<u32>; 4],
    phys_wait_subword_loads: [Option<u32>; 4],
    phys_subword_stores: [Option<u32>; 2],
    /// RFC 0012's typed-buffer conversion helpers (`decode`, `encode`), when a
    /// module has a typed access.
    typed_fns: Option<TypedFns>,
    /// Shared runtime-format `buffer_load_format_*` helpers (up to 4 components
    /// and 1-component specialization) returning `uvec4` of decoded, `DST_SEL`-
    /// swizzled components, and the optional `d16` half-conversion helper,
    /// emitted only when used.
    rt_load_fns: [Option<u32>; 2],
    rt_atomic_load_fns: [Option<u32>; 2],
    rt_load_d16_half_fn: Option<u32>,
    unaligned_wide_store_fn: Option<u32>,
    /// RFC 0012's `Private` `[uvec4; 128]` runtime-format lookup table and its
    /// element pointer type, when a module has a runtime-format access.
    format_table: Option<u32>,
    format_table_elem_ptr: Option<u32>,
    rodata_load: Option<u32>,
    scratch_var: Option<u32>,
    scratch_array_ptr: Option<u32>,
    scratch_dwords: u32,
    movrel_var: Option<u32>,
    movrel_array_ptr: Option<u32>,
    movrel_elem_ptr: Option<u32>,
    movrel_regs: [bool; 256],
    scratch_load: Option<u32>,
    scratch_store: Option<u32>,
    scratch_subword_loads: [Option<u32>; 4],
    scratch_subword_stores: [Option<u32>; 2],
    sgprs: &'a [(u8, Value, PushSource)],
    push_members: &'a [(u32, RootMember)],
    root_ptrs: &'a HashMap<Value, PtrClass>,
    dead_ptr_arms: &'a analysis::DeadPtrArms,
    vgpr_lane_ptrs: &'a VgprLanePtrs,
    pc_rel: &'a crate::spirv::pc_rel::PcRelPlan,
    const_u32: &'a HashMap<Value, u32>,
    /// Pure `collect_const_u32` map (without `augment_root_const_u32`
    /// uninitialized-SGPR-to-zero assumptions), used for scalar constant
    /// propagation in `operand()`.
    scalar_const_u32: &'a HashMap<Value, u32>,
    table_addr_parts: &'a BTreeMap<usize, (u32, u32)>,
    /// #372: static-sampler S# groups by first SGPR, `(sampler-table
    /// member_index, table index)`.
    static_sampler_groups: &'a BTreeMap<u8, (usize, u32)>,
    /// #482: per-instruction-site static sampler overrides by `(block, inst)`,
    /// `(sampler-table member_index, table index)`.
    static_sampler_sites: &'a BTreeMap<(usize, usize), (usize, u32)>,
    /// Per heap-root member: the ids of the field's address low, address high
    /// and size words.
    heap_parts: &'a BTreeMap<usize, (u32, u32, u32)>,
    thread_ids: &'a [(Value, u8)],
    group_ids: &'a [(Value, u8)],
    index_constants: &'a [u32],
    root_views: &'a HashMap<(usize, usize), usize>,
    live: &'a std::collections::HashSet<Value>,
    /// Values whose pre-allocated `slot` id is already referenced by a
    /// single-latch loop header's `OpPhi` before their defining block is
    /// emitted; collapsing them must not skip defining that slot id.
    slot_pre_referenced: &'a std::collections::HashSet<Value>,
    /// Pre-allocated slot ids targeted by `OpDecorate` in the header (e.g.
    /// `NonUniform` on T#/S# slots); aliasing must never leave these ids
    /// undefined.
    decorated_slot_ids: &'a BTreeSet<u32>,
    /// Values read implicitly by `edge_casts_for_target` (Wave64 `U32 -> Bool`
    /// phi partner-arm reaching values) that pure-ALU DCE must not skip.
    dce_protected: &'a std::collections::HashSet<Value>,
    /// Dead values whose pure-ALU defining instruction was skipped by
    /// emission-level DCE (`can_skip_dead_pure_alu`).
    skipped_dead_values: std::cell::RefCell<std::collections::HashSet<Value>>,
    read_blocks: &'a HashMap<Value, Vec<usize>>,
    phi_uses: &'a HashMap<Value, Vec<(usize, usize)>>,
    values: &'a std::collections::HashSet<Value>,
    /// Unbound scratch GP SGPR inputs at/above `Io::initialized_sgprs`, emitted
    /// as `OpUndef` and refused if dereferenced as a pointer/descriptor/offset.
    scratch_undef_sgprs: &'a std::collections::HashSet<Value>,
    /// Values in the high dword of a saved mask pair: not a whole mask.
    mask_high: &'a std::collections::HashSet<Value>,
    /// Values that can differ between the lanes of a wave (`lane_varying_values`).
    lane_varying: &'a std::collections::HashSet<Value>,
    /// Whether the module declares `GroupNonUniformBallot` (wave decision, DPP
    /// ballot, or integer-mask ballot).
    uses_subgroup_ballot: bool,
    /// Maps `OpGroupNonUniformBallot` result id -> the exact per-lane boolean
    /// predicate id passed to it (already `!HelperInvocation`-masked for
    /// Fragment data ballots).
    ballot_preds: std::cell::RefCell<HashMap<u32, u32>>,
    /// Maps `OpCompositeExtract` ballot-half ids (and `OpCopyObject` copies)
    /// -> `(ballot_mask_id, half_index)`.
    ballot_halves: std::cell::RefCell<HashMap<u32, (u32, u32)>>,
    /// Unlaunched mask-bit abstract state (`write_mask_scc`).
    unlaunched_masks: &'a UnlaunchedMaskState,
    /// A `fi = 1` DPP may name a source lane the subgroup does not hold, so its
    /// fetch also needs the lane to exist.
    dpp_exists: bool,
    /// The ballot result type, when the module has a wave decision.
    uvec4_type: Option<u32>,
    /// Zero `uvec2`/`uvec3`/`uvec4` constants for guarded multi-dword loads and
    /// `image_load`/`load_mip` OOB/null returns.
    uvec2_zero: Option<u32>,
    uvec3_zero: Option<u32>,
    uvec4_zero: Option<u32>,
    /// `SubgroupLocalInvocationId`, when `v_mbcnt` needs the lane index.
    subgroup_lane: Option<u32>,
    /// `SubgroupLocalInvocationId` (masked by `mesh.plan.lane_mask()` when
    /// active), hoisted once into the entry block when `subgroup_lane` is set.
    hoisted_lane_id: std::cell::Cell<Option<u32>>,
    /// `hoisted_lane_id & 31`, lazily scheduled into the entry block.
    hoisted_lane_low: std::cell::Cell<Option<u32>>,
    /// `1u32 << (hoisted_lane_id & 31)`, lazily scheduled into the entry block.
    hoisted_lane_bit_mask: std::cell::Cell<Option<u32>>,
    /// `hoisted_lane_id >= 32` for wave64, lazily scheduled into the entry block.
    hoisted_lane_is_hi: std::cell::Cell<Option<u32>>,
    /// Entry-block instructions defining the hoisted lane-derived SSA values,
    /// spliced immediately after `hoisted_lane_id` in `main`.
    hoisted_lane_ops: std::cell::RefCell<Vec<(u32, Vec<u32>)>>,
    /// `HelperInvocation` (`Volatile`), when `Stage::Fragment` masks data ballots.
    helper_invocation: Option<u32>,
    push: u32,
    push_member_pointer: u32,
    push_uvec2_pointer: Option<u32>,
    push_uvec4_pointer: Option<u32>,
    local_invocation: Option<u32>,
    workgroup_id: Option<u32>,
    glsl: u32,
    u32_type: u32,
    u64_type: u32,
    f32_type: u32,
    f64_type: Option<u32>,
    bool_type: u32,
    void_type: u32,
    value_pointer: u32,
    bvh_uvec4_pointer: Option<u32>,
    bvh_v4float_pointer: Option<u32>,
    shift32: u32,
    one: u32,
    zero: u32,
    true_id: u32,
    false_id: u32,
    vec3_type: u32,
    /// Whether any instruction changes or tests EXEC. When none does, entry's
    /// `true` is the only value it has, so vector writes stay unconditional.
    uses_exec: bool,
    all_active: &'a std::collections::HashSet<Value>,
    hi_all_active: &'a std::collections::HashSet<Value>,
    /// Masked VGPR writes whose inactive (`!EXEC`) lanes are provably never
    /// observed anywhere in the program; `select_write` skips `OpSelect` and
    /// `old_id` coercion for these values.
    dead_old_lanes: DeadOldLanes,
    /// Dominator tree of the input program for dominance-safe `OpBitcast` reuse.
    dominators: dominators::Dominators,
    /// Current plain IR block index when emitting inside a non-ladder,
    /// non-synthetic block; `None` disables `bitcast_cache` reuse/insert.
    current_block: std::cell::Cell<Option<usize>>,
    /// True while emitting an instruction that may emit inline `OpLabel`s.
    in_inline_branch: std::cell::Cell<bool>,
    /// Keys inserted into `bitcast_cache` during the current block, for O(1)
    /// cleanup after inline-label instructions.
    cur_block_bitcasts: std::cell::RefCell<Vec<(u32, u32)>>,
    /// Dominance-safe `OpBitcast` cache keyed by `(src_id, dst_type_id)` and
    /// storing `(def_block, bitcast_id)`.
    bitcast_cache: std::cell::RefCell<HashMap<(u32, u32), Vec<(usize, u32)>>>,
    /// Per-block `OpPhi` deduplication cache cleared at every `OpLabel`,
    /// keyed by `(result_type_id, sorted (pred_label, val_id) edges)`.
    phi_dedup_cache: std::cell::RefCell<HashMap<(u32, Vec<(u32, u32)>), u32>>,
    /// Wave64 non-Fragment split-half 32-bit `EXEC_LO` / `EXEC_HI` mode.
    split_wave64_exec: bool,
    /// Exact Fragment Entry-EXEC Mode: entry EXEC is `!HelperInvocation`.
    efem_entry_exec: bool,
    /// SSA id of `!HelperInvocation` emitted at function entry under EFEM.
    entry_exec_id: std::cell::Cell<Option<u32>>,
    /// Whether a VGPR write keeps the old destination for some lane: EXEC is
    /// modelled, or a DPP masks/fails a fetch. The old values are OpUndef
    /// inputs in that case.
    keeps_old: bool,
    /// Module-scope OpUndef ids `(u32, f32, bool)` for ladder merges.
    ladder_undefs: Option<(u32, u32, u32)>,
    /// Module-scope OpUndef ids `(u32, f32, bool)` for the dispatch merge
    /// phis of a multi-exit loop (#349), on edges that do not reach the
    /// successor a phi belongs to.
    merge_undefs: Option<(u32, u32, u32)>,
    /// Ladder-collapsed phi inputs keyed by `(target_block, ir_pred_block, phi_value)`.
    /// Maps to `(accumulated_id, spirv_pred_label)`.
    ladder_preds: std::cell::RefCell<HashMap<(usize, usize, Value), (u32, u32)>>,
    /// Ladder-collapsed phi inputs for an edge that leaves a synthetic loop
    /// through a ladder, keyed by `(merge node, successor block, ir pred
    /// block, phi value)`. Maps to `(accumulated_id, ladder header label)`:
    /// the ladder's last header is the synthetic merge's real predecessor
    /// for that edge, not the step block that named the successor.
    merge_ladder_preds: std::cell::RefCell<HashMap<(usize, usize, usize, Value), (u32, u32)>>,
    /// Selector SPIR-V id at a ladder's last header for a multi-exit
    /// dispatch merge, keyed by `(merge node, h_last_label)`.
    merge_ladder_sel: std::cell::RefCell<HashMap<(usize, u32), u32>>,
    /// Maps `(merge node, from_block)` -> `(h_last_label, ladder_idx)` for
    /// edges leaving a ladder into a multi-exit dispatch merge.
    merge_ladder_info: std::cell::RefCell<HashMap<(usize, usize), (u32, usize)>>,
    /// Values lifted via `swapped` phis to dominate `h_last` of each ladder.
    ladder_lifted: std::cell::RefCell<HashMap<usize, std::collections::HashSet<Value>>>,
    /// The id that carries a phi of a loop's outside successor out of a
    /// synthetic merge block, keyed by `(merge node, phi value)`.
    merge_phis: std::cell::RefCell<HashMap<(usize, Value), u32>>,
    /// Pre-reserved `OpPhi` result ids at `Node::Continue(which)` for
    /// multi-latch loops, keyed by `(which, header_phi_value)`.
    continue_phis: std::cell::RefCell<HashMap<(usize, Value), u32>>,
    /// Ladder-collapsed phi inputs for a multi-latch loop's continue edge,
    /// keyed by `(which, ir_latch_block, header_phi_value)` -> `(acc_id, h_last_label)`.
    continue_ladder_preds: std::cell::RefCell<HashMap<(usize, usize, Value), (u32, u32)>>,
    /// Trampoline labels emitted inside a multi-exit `OpSwitch` for
    /// `Target::Continue(outer)` cases so the continue block is not a switch
    /// case construct, keyed by `(merge_node, outer_loop)`.
    continue_trampolines: std::cell::RefCell<HashMap<(usize, usize), u32>>,
    /// Trampoline labels emitted inside a multi-exit `OpSwitch` for direct
    /// outer-loop merge exits (`Target::Block(outer.after)` or
    /// `Target::Merge(outer.merge)`) so the outer merge block is not named as
    /// a switch case construct, keyed by `(merge_node, target_node)`.
    exit_trampolines: std::cell::RefCell<HashMap<(usize, usize), u32>>,
    v4float_type: Option<u32>,
    v2float_type: Option<u32>,
    flip_y: bool,
    wqm: &'a WqmState,
    /// Coupled helper-lane faithfulness state (RFC 0007 section 6.5 / 6.6):
    /// masked implicit-LOD sample coordinates and permlane inputs check this.
    helper_faithful: &'a HelperFaithful,
    /// Precomputed EXEC class analysis for `Stage::Fragment`.
    fragment_exec_classes: Option<&'a FragmentExecClasses>,
    wave_reduce: &'a crate::spirv::wave_reduce::WaveReductionPlan,
    half_live: &'a crate::spirv::half_live::HalfLive,
    graphics: &'a GraphicsPlan,
    /// `(block_idx, inst_idx)` sites of `v_interp_p2_f16` running under
    /// tracked `MODE.FP_ROUND[3:2] = 3` (RTZ).
    rtz_interp_p2: &'a std::collections::HashSet<(usize, usize)>,
    /// `(block_idx, inst_idx)` sites of coherent loads deciding a wait loop.
    wait_loads: &'a std::collections::HashSet<(usize, usize)>,
    bvh_mode: BvhMode,
    bvh_float_mode: BvhFloatMode,
    bvh_spec: Option<bvh::ResolvedBvhSpec>,
    bvh_telemetry_members: Option<(usize, usize)>,
    bvh_helper: Option<bvh::BvhHelperIds>,
    bvh_loop: Option<bvh::BvhLoopIds>,
    loop_limit: Option<loop_limit::LoopLimitIds>,
    /// Per-loop `(iter, iter_next)` SSA ids emitted by `emit_loop_counter_phi`
    /// and consumed by `emit_loop_bound_check`.
    loop_counters: std::cell::RefCell<HashMap<usize, (u32, u32)>>,
    hw_ftz32: bool,
    helper_inline_policy: HelperInlinePolicy,
    helper_lane_policy: HelperLanePolicy,
    /// RFC 0014: the mesh stage's plan and ids, when the stage is `Mesh`.
    mesh: Option<&'a MeshEmit>,
    /// `OpSetMeshOutputsEXT`'s clamped vertex and primitive counts, once the
    /// allocation request has been emitted.
    mesh_counts: std::cell::Cell<Option<(u32, u32)>>,
    /// The `(block_idx, inst_idx)` site of the instruction currently being
    /// emitted by `body`.
    current_site: std::cell::Cell<(usize, usize)>,
    scalar_defs: ScalarDefs<'a>,
    /// Phis whose arms a ladder has checked.
    checked_ladder_phis: std::cell::RefCell<std::collections::HashSet<Value>>,
}

/// The id of a constant the literal pre-pass collected, by its bits.
///
/// The pre-pass writes the constants section before the body, so the body may
/// only ask for a literal the pre-pass registered. A miss is an emitter
/// invariant violation, not a legitimate shader refusal: it means an
/// instruction body was added without its pre-pass arm.
pub(super) fn constant_from(
    table: &HashMap<u32, u32>,
    bits: u32,
    _offset: usize,
) -> Result<u32, ShaderError> {
    table
        .get(&bits)
        .copied()
        .ok_or(ShaderError::Malformed("literal missing from the pre-pass"))
}

/// Whether an instruction has a side effect the console would run on a
/// lane its EXEC enables: a store or atomic (global, buffer, tbuffer,
/// scratch, image, LDS write/atomic), an export, or a mesh send. Loads and
/// reads are not side effects.
fn is_side_effecting_inst(name: &str) -> bool {
    name == "exp"
        || name == "s_sendmsg"
        || name.contains("_store")
        || name.contains("_atomic")
        || (name.starts_with("ds_")
            && !name.starts_with("ds_read")
            && !name.starts_with("ds_swizzle")
            && !name.starts_with("ds_bpermute")
            && name != "ds_nop")
}

impl StageEmit<'_> {
    pub(super) fn is_wait_load(&self) -> bool {
        self.wait_loads.contains(&self.current_site.get())
    }

    pub(super) fn helper_fn_control(&self, class: HelperClass) -> u32 {
        self.helper_inline_policy.function_control(class)
    }

    fn ty(&self, value: Value) -> Ty {
        self.types.get(&value).copied().unwrap_or(Ty::U32)
    }

    fn type_id(&self, ty: Ty) -> u32 {
        match ty {
            Ty::U32 => self.u32_type,
            Ty::F32 => self.f32_type,
            Ty::Bool => self.bool_type,
        }
    }

    fn slot(&self, value: Value, offset: usize) -> Result<u32, ShaderError> {
        self.slots
            .borrow()
            .get(&value)
            .copied()
            .ok_or(ShaderError::Unsupported {
                offset,
                what: "value",
            })
    }

    /// The id of a constant the literal pre-pass collected, by its bits.
    fn constant(&self, ty: Ty, bits: u32, offset: usize) -> Result<u32, ShaderError> {
        let table = match ty {
            Ty::F32 => self.f32_constants,
            Ty::U32 | Ty::Bool => self.u32_constants,
        };
        constant_from(table, bits, offset)
    }

    /// A value's id at the requested type, converting when the produced type
    /// differs. The returned id may be a temporary; callers that need to
    /// define a particular id use [`Self::put`].
    fn operand(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        operand: Operand,
        want: Ty,
        inst: &Inst,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        if mask_flag(&operand) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "mask flag operand",
            });
        }
        if let Operand::Scalar { code, .. } = operand
            && is_exec_reg(Reg::S(code))
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask read",
            });
        }
        if let Some(bits) = inline_bits(&operand) {
            return match want {
                Ty::U32 => constant_from(self.u32_constants, bits, offset),
                Ty::F32 => constant_from(self.f32_constants, bits, offset),
                Ty::Bool => Ok(if bits == 0 {
                    self.false_id
                } else {
                    self.true_id
                }),
            };
        }
        if let Some(reg) = mask_operand(&operand) {
            let value = inst.read(reg).ok_or(ShaderError::Unsupported {
                offset,
                what: "mask operand",
            })?;
            if !defined.contains(&value) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "mask operand is not defined",
                });
            }
            return Ok(self.coerce(writer, self.slot(value, offset)?, self.ty(value), want));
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
        let value = inst.read(reg).ok_or(ShaderError::Unsupported {
            offset,
            what: "operand value",
        })?;
        if !defined.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "operand is not defined",
            });
        }
        // A saved mask pair is one boolean per invocation, not the whole-mask
        // dword the hardware holds; ordinary arithmetic cannot see it.
        if want != Ty::Bool && self.ty(value) == Ty::Bool {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask read",
            });
        }
        // Scalar constant propagation (gantry#221 Part B): substitute
        // provably constant ordinary SGPRs when a matching bit-exact constant
        // id is already declared. Never unfold VGPR copies (const_prop.rs:79),
        // EXEC/VCC/M0, bool masks, root pointers, or pc_rel values.
        if let Reg::S(code) = reg
            && !is_exec_reg(Reg::S(code))
            && !is_vcc_reg(Reg::S(code))
            && code != crate::ir::M0
            && self.ty(value) != Ty::Bool
            && !self.root_ptrs.contains_key(&value)
            && !self.pc_rel.is_pc(value)
            && let Some(&bits) = self.scalar_const_u32.get(&value)
            && let Some(const_id) = match want {
                Ty::U32 => self.u32_constants.get(&bits).copied(),
                Ty::F32 => self.f32_constants.get(&bits).copied(),
                Ty::Bool => None,
            }
        {
            return Ok(const_id);
        }
        Ok(self.coerce(writer, self.slot(value, offset)?, self.ty(value), want))
    }

    pub(super) fn reset_block_caches(&self) {
        self.current_block.set(None);
        self.cur_block_bitcasts.borrow_mut().clear();
        self.phi_dedup_cache.borrow_mut().clear();
    }

    pub(super) fn set_current_block(&self, block: Option<usize>) {
        self.current_block.set(block);
        self.cur_block_bitcasts.borrow_mut().clear();
    }

    pub(super) fn can_elide_exec_select(&self, inst: &Inst) -> bool {
        !self.efem_entry_exec
            && exec_is_all_active(
                self.program,
                inst,
                self.uses_exec,
                self.all_active,
                self.hi_all_active,
            )
            && !old_value_flows(
                self.program,
                inst,
                self.uses_exec,
                self.all_active,
                self.hi_all_active,
            )
    }

    pub(super) fn guarded_vec_type(&self, dwords: u32, offset: usize) -> Result<u32, ShaderError> {
        match dwords {
            2 => self.uvec2_type.ok_or(ShaderError::Unsupported {
                offset,
                what: "uvec2 type",
            }),
            3 => Ok(self.vec3_type),
            4 => self.uvec4_type.ok_or(ShaderError::Unsupported {
                offset,
                what: "uvec4 type",
            }),
            _ => Err(ShaderError::Unsupported {
                offset,
                what: "guarded vector width",
            }),
        }
    }

    pub(super) fn can_elide_exec_select_value(&self, inst: &Inst, value: Value) -> bool {
        self.can_elide_exec_select(inst) || self.dead_old_lanes.elided.contains(&value)
    }

    pub(super) fn resolved_old_value(&self, inst: &Inst, reg: Reg) -> Result<Value, ShaderError> {
        let site = self.current_site.get();
        if let Reg::V(r) = reg
            && let Some(&fwd) = self.dead_old_lanes.old_override.get(&(site.0, site.1, r))
        {
            return Ok(fwd);
        }
        inst.read(reg).ok_or(ShaderError::Unsupported {
            offset: inst.machine.offset,
            what: "old value",
        })
    }

    pub(super) fn trivial_phi_value(self_id: Option<u32>, edges: &[(u32, u32)]) -> Option<u32> {
        let mut unique: Option<u32> = None;
        for &(val, _) in edges {
            if Some(val) == self_id {
                continue;
            }
            match unique {
                None => unique = Some(val),
                Some(prev) if prev == val => {}
                Some(_) => return None,
            }
        }
        unique
    }

    pub(super) fn lookup_cached_phi(&self, ty_id: u32, edges: &[(u32, u32)]) -> Option<u32> {
        let mut key_edges = edges.to_vec();
        key_edges.sort_unstable_by_key(|&(v, lbl)| (lbl, v));
        self.phi_dedup_cache
            .borrow()
            .get(&(ty_id, key_edges))
            .copied()
    }

    pub(super) fn record_cached_phi(&self, ty_id: u32, edges: &[(u32, u32)], result: u32) {
        let mut key_edges = edges.to_vec();
        key_edges.sort_unstable_by_key(|&(v, lbl)| (lbl, v));
        self.phi_dedup_cache
            .borrow_mut()
            .entry((ty_id, key_edges))
            .or_insert(result);
    }

    fn coerce(&self, writer: &mut Writer, id: u32, from: Ty, to: Ty) -> u32 {
        if from == to {
            return id;
        }
        match (from, to) {
            (Ty::U32, Ty::F32) | (Ty::F32, Ty::U32) => {
                let to_ty = self.type_id(to);
                if let Some(cur) = self.current_block.get() {
                    if let Some(entries) = self.bitcast_cache.borrow().get(&(id, to_ty))
                        && let Some(&(_, cached)) = entries
                            .iter()
                            .find(|&&(def, _)| self.dominators.dominates(def, cur))
                    {
                        return cached;
                    }
                    let result = writer.id();
                    writer.op(OP_BITCAST, &[to_ty, result, id]);
                    if !self.in_inline_branch.get() {
                        self.bitcast_cache
                            .borrow_mut()
                            .entry((id, to_ty))
                            .or_default()
                            .push((cur, result));
                        self.cur_block_bitcasts.borrow_mut().push((id, to_ty));
                    }
                    return result;
                }
                let result = writer.id();
                writer.op(OP_BITCAST, &[to_ty, result, id]);
                result
            }
            (Ty::U32, Ty::Bool) => {
                let result = writer.id();
                writer.op(OP_I_NOT_EQUAL, &[self.bool_type, result, id, self.zero]);
                result
            }
            (Ty::Bool, Ty::U32) => {
                let result = writer.id();
                writer.op(OP_SELECT, &[self.u32_type, result, id, self.one, self.zero]);
                result
            }
            (Ty::Bool, Ty::F32) => {
                let value = self.coerce(writer, id, Ty::Bool, Ty::U32);
                self.coerce(writer, value, Ty::U32, Ty::F32)
            }
            (Ty::F32, Ty::Bool) => {
                let value = self.coerce(writer, id, Ty::F32, Ty::U32);
                self.coerce(writer, value, Ty::U32, Ty::Bool)
            }
            (Ty::U32, Ty::U32) | (Ty::F32, Ty::F32) | (Ty::Bool, Ty::Bool) => {
                unreachable!("same type")
            }
        }
    }

    /// Write a boolean mask dword into the existing integer id `dst` as its
    /// packed lane bits (#379): one ballot's half for the phi dword's half
    /// of the pair, the tracked wave32 upper bits for a wave32 high dword,
    /// refusing partial-wave unlaunched bits that are not provably zero as
    /// the bit scans do.
    fn put_mask_ballot(
        &self,
        writer: &mut Writer,
        dst: u32,
        src_value: Value,
        src: u32,
        is_hi: bool,
        offset: usize,
    ) -> Result<(), ShaderError> {
        if !self.program.wave64 && is_hi {
            let bits = self.wave32_upper_bits(writer, src_value, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.u32_type, dst, bits]);
            return Ok(());
        }
        self.check_partial_unlaunched(src_value, offset)?;
        let mask = self.ballot_data_mask(writer, src, offset)?;
        let half = self.ballot_half(writer, mask, u32::from(is_hi));
        writer.op(OP_COPY_OBJECT, &[self.u32_type, dst, half]);
        Ok(())
    }

    /// Whether `value`'s current slot id may be rebound to alias another
    /// already-dominating SPIR-V id instead of emitting `OpCopyObject`.
    ///
    /// Never alias when `value` is pre-referenced by a single-latch loop
    /// header `OpPhi` or when its current slot id is decorated in the header.
    pub(super) fn can_alias_slot(&self, value: Value, current_dst_id: u32) -> bool {
        !self.slot_pre_referenced.contains(&value)
            && !self.decorated_slot_ids.contains(&current_dst_id)
    }

    /// Write `src` into `value`'s slot, aliasing `self.slots[value] = src`
    /// instead of emitting `OpCopyObject` when `from == to` and the slot is
    /// neither pre-referenced nor header-decorated.
    pub(super) fn put_value(
        &self,
        writer: &mut Writer,
        value: Value,
        src: u32,
        from: Ty,
        to: Ty,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let dst = self.slot(value, offset)?;
        if from == to && src == dst {
            return Ok(());
        }
        if from == to && self.can_alias_slot(value, dst) {
            self.slots.borrow_mut().insert(value, src);
            return Ok(());
        }
        self.put(writer, dst, src, from, to);
        Ok(())
    }

    /// Alias `value` to same-type `src` instead of emitting `OpCopyObject`
    /// when safe; otherwise emit `OpCopyObject` into `self.slot(value)`.
    pub(super) fn copy_value(
        &self,
        writer: &mut Writer,
        value: Value,
        src: u32,
        ty: Ty,
        offset: usize,
    ) -> Result<(), ShaderError> {
        self.put_value(writer, value, src, ty, ty, offset)
    }

    /// Write `src` into the existing id `dst`, converting from `from` to `to`.
    fn put(&self, writer: &mut Writer, dst: u32, src: u32, from: Ty, to: Ty) {
        if from == to {
            if dst != src {
                writer.op(OP_COPY_OBJECT, &[self.type_id(to), dst, src]);
                if from == Ty::U32
                    && let Some(&origin) = self.ballot_halves.borrow().get(&src)
                {
                    self.ballot_halves.borrow_mut().insert(dst, origin);
                }
            }
            return;
        }
        match (from, to) {
            (Ty::U32, Ty::F32) | (Ty::F32, Ty::U32) => {
                writer.op(OP_BITCAST, &[self.type_id(to), dst, src]);
            }
            (Ty::U32, Ty::Bool) => {
                writer.op(OP_I_NOT_EQUAL, &[self.bool_type, dst, src, self.zero]);
            }
            (Ty::Bool, Ty::U32) => {
                writer.op(OP_SELECT, &[self.u32_type, dst, src, self.one, self.zero]);
            }
            (Ty::Bool, Ty::F32) => {
                let temp = writer.id();
                writer.op(OP_SELECT, &[self.u32_type, temp, src, self.one, self.zero]);
                writer.op(OP_BITCAST, &[self.f32_type, dst, temp]);
            }
            (Ty::F32, Ty::Bool) => {
                let temp = writer.id();
                writer.op(OP_BITCAST, &[self.u32_type, temp, src]);
                writer.op(OP_I_NOT_EQUAL, &[self.bool_type, dst, temp, self.zero]);
            }
            (Ty::U32, Ty::U32) | (Ty::F32, Ty::F32) | (Ty::Bool, Ty::Bool) => {
                unreachable!("same type")
            }
        }
    }

    /// The EXEC boolean a memory access must be guarded by, or `None` when the
    /// access is unconditional.
    ///
    /// S4c predicates a global or raw MUBUF load/store on the mask in force at
    /// the instruction. Entry state (the instruction reads EXEC's program
    /// Write a new vector value into its slot under EXEC: lanes outside the
    /// mask keep the old value the IR records as a read. `new_id` is a
    /// temporary, and `dst` the value's slot.
    fn select_write(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        reg: Reg,
        value: Value,
        new_id: u32,
        ty: Ty,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        if !self.uses_exec {
            return Ok(());
        }
        if self.can_elide_exec_select_value(inst, value) {
            return self.copy_value(writer, value, new_id, ty, offset);
        }
        let Some(exec) = self.exec_mask(writer, defined, inst)? else {
            return Ok(());
        };
        let old = self.resolved_old_value(inst, reg)?;
        let old_id = if !defined.contains(&old)
            || (self.helper_lane_policy == HelperLanePolicy::Approximate && self.pc_rel.is_pc(old))
        {
            if self.helper_lane_policy == HelperLanePolicy::Approximate && self.pc_rel.is_pc(old) {
                self.coerce(writer, self.zero, Ty::U32, ty)
            } else {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "old value is not defined",
                });
            }
        } else {
            self.coerce(writer, self.slot(old, offset)?, self.ty(old), ty)
        };
        if new_id == old_id {
            return self.copy_value(writer, value, new_id, ty, offset);
        }
        let dst = self.slot(value, offset)?;
        writer.op(OP_SELECT, &[self.type_id(ty), dst, exec, new_id, old_id]);
        Ok(())
    }

    /// Finish a VGPR write: define `value`, then mask its new value with EXEC
    /// when the program models a mask.
    fn finish_vector(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        value: Value,
        new_id: u32,
        ty: Ty,
    ) -> Result<(), ShaderError> {
        defined.insert(value);
        if !self.uses_exec {
            return Ok(());
        }
        let offset = inst.machine.offset;
        let Some(&(reg, _)) = inst
            .writes
            .iter()
            .find(|(reg, written)| matches!(reg, Reg::V(_)) && *written == value)
        else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "vector write",
            });
        };
        self.select_write(writer, defined, inst, reg, value, new_id, ty)
    }

    pub(super) fn phi_mask_arm_allowed(
        &self,
        phi: &crate::ir::Phi,
        block: &crate::ir::Block,
        pos: usize,
        arg: Value,
    ) -> bool {
        let ty = self.ty(phi.value);
        let arg_ty = self.ty(arg);
        if (arg_ty == Ty::Bool) == (ty == Ty::Bool) {
            return true;
        }
        let Reg::S(code) = phi.reg else {
            return false;
        };
        if code < crate::ir::VCC {
            return (ty == Ty::U32 && arg_ty == Ty::Bool) || (ty == Ty::Bool && arg_ty == Ty::U32);
        }
        if is_vcc_reg(phi.reg) || is_exec_reg(phi.reg) {
            if is_vcc_reg(phi.reg) && ty == Ty::U32 && arg_ty == Ty::Bool {
                return true;
            }
            if ty == Ty::Bool && arg_ty == Ty::U32 {
                if self.stage == Stage::Compute {
                    return true;
                }
                let is_all_mask_const =
                    |v: Value| matches!(self.const_u32.get(&v).copied(), Some(0 | u32::MAX));
                if !is_all_mask_const(arg) {
                    return false;
                }
                if self.program.wave64 {
                    let partner_code = code ^ 1;
                    let partner = block
                        .phis
                        .iter()
                        .find(|p| p.reg == Reg::S(partner_code))
                        .and_then(|p| p.args.get(pos).copied())
                        .or_else(|| {
                            block.preds.get(pos).and_then(|&pred| {
                                crate::cfg::value_at_end(self.program, pred, Reg::S(partner_code))
                            })
                        });
                    if let Some(p_val) = partner
                        && self.ty(p_val) == Ty::U32
                        && !is_all_mask_const(p_val)
                    {
                        return false;
                    }
                }
                return true;
            }
        }
        false
    }

    pub(super) fn sync_movrel_store(
        &self,
        writer: &mut Writer,
        reg: u8,
        val_id: u32,
        ty: Ty,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let Some(var) = self.movrel_var else {
            return Ok(());
        };
        let Some(elem_ptr) = self.movrel_elem_ptr else {
            return Ok(());
        };
        if !self.movrel_regs[usize::from(reg)] {
            return Ok(());
        }
        let idx = self.constant(Ty::U32, u32::from(reg), offset)?;
        let ptr = writer.id();
        writer.op(OP_ACCESS_CHAIN, &[elem_ptr, ptr, var, idx]);
        let coerced = self.coerce(writer, val_id, ty, Ty::U32);
        writer.op(OP_STORE, &[ptr, coerced]);
        Ok(())
    }

    fn sync_movrel_writes(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        for &(reg, value) in &inst.writes {
            if let Reg::V(r) = reg
                && self.movrel_regs[usize::from(r)]
                && defined.contains(&value)
            {
                let (val_id, val_ty) = if !self.uses_exec
                    && inst.name() == "v_interp_p1_f32"
                    && !self.live.contains(&value)
                {
                    (self.zero, Ty::U32)
                } else {
                    (self.slot(value, offset)?, self.ty(value))
                };
                self.sync_movrel_store(writer, r, val_id, val_ty, offset)?;
            }
        }
        Ok(())
    }

    fn body(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
    ) -> Result<(), ShaderError> {
        self.current_site.set(site);
        let inline_labels = parse_mimg(inst.name()).is_some() || inst.name() == "exp";
        if inline_labels {
            self.in_inline_branch.set(true);
        }
        let result = self.body_dispatch(writer, defined, inst, site);
        if inline_labels {
            self.in_inline_branch.set(false);
        }
        result?;
        if inline_labels && let Some(cur) = self.current_block.get() {
            let mut cache = self.bitcast_cache.borrow_mut();
            for key in self.cur_block_bitcasts.borrow_mut().drain(..) {
                if let Some(entries) = cache.get_mut(&key) {
                    entries.retain(|&(def, _)| def != cur);
                    if entries.is_empty() {
                        cache.remove(&key);
                    }
                }
            }
        }
        if self.movrel_var.is_some() && inst.name() != "v_movreld_b32" {
            self.sync_movrel_writes(writer, defined, inst)?;
        }
        Ok(())
    }

    fn body_dispatch(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
    ) -> Result<(), ShaderError> {
        if self.wave_reduce_step(writer, defined, inst, site)? {
            return Ok(());
        }
        let offset = inst.machine.offset;
        let name = inst.name();
        // A relative move's preserved window registers keep their old values
        // through an `OpSelect`, but the old-value reads are not operands
        // (`operand_reads` excludes them), so the helper-lane analyses
        // (`helper_exact_values`, `uses_destination`) cannot tell a preserved
        // register from an unrelated write and could mark a window value
        // helper-exact when its old value is not. Refuse relative addressing
        // in the Fragment stage under Strict policy; Approximate policy
        // lowers movrel cleanly via the function-scope register array.
        if self.stage == Stage::Fragment
            && self.helper_lane_policy == HelperLanePolicy::Strict
            && matches!(name, "v_movrels_b32" | "v_movreld_b32" | "v_swap_b32")
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "movrel in fragment",
            });
        }
        if alu::is_dot_op(name)
            && let Some(what) = alu::dot_refusal(inst)
        {
            return Err(ShaderError::Unsupported { offset, what });
        }
        // Modifiers that are not lowered (`omod`, SDWA, unsupported `opsel`,
        // DPP modifiers, or float modifiers on integer/bitwise ops) are
        // refused cleanly.
        if valu_unsupported_modifier(inst) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "valu modifier",
            });
        }
        // A scalar move to `NULL` writes nothing, so what it names is never
        // read: neither a mask dword nor a root pointer can matter.
        if matches!(
            name,
            "s_mov_b32" | "s_mov_b64" | "s_cmov_b32" | "s_cmov_b64"
        ) && inst.writes.is_empty()
            && is_null_dst(inst)
        {
            return Ok(());
        }
        self.check_root_ptr_reads(inst)?;
        self.check_pc_rel_reads(inst)?;
        if self.stage == Stage::Fragment && self.helper_lane_policy == HelperLanePolicy::Strict {
            self.wqm.check_fragment_side_effect(defined, inst)?;
        }
        // S7c: a DPP modifier is lowered around the base op's value, not as a
        // separate opcode (RFC 0007 section 6.4).
        if matches!(&inst.fields, Fields::Valu(value) if value.dpp.is_some()) {
            return self.dpp(writer, defined, inst, site);
        }
        // An EXEC that may enable a lane the subgroup does not hold runs
        // that lane on the console: a side effect there has no Vulkan
        // invocation to run it, so it refuses by name in a partial wave
        // (#379 review). A provably-whole wave and a provably-zero
        // unlaunched-bits EXEC keep the instruction.
        if is_side_effecting_inst(name) && self.exec_may_enable_unlaunched_at(inst, site) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "unlaunched lane side effect",
            });
        }
        if self.can_skip_dead_pure_alu(defined, inst, site) {
            let mut skipped = self.skipped_dead_values.borrow_mut();
            for &(_, v) in &inst.writes {
                skipped.insert(v);
            }
            return Ok(());
        }
        self.check_lone_high_sources(inst)?;
        match name {
            "v_mov_b32" | "s_mov_b32" => self.alu_move(writer, defined, inst)?,
            "s_movk_i32" | "s_cmovk_i32" | "s_addk_i32" | "s_mulk_i32" => {
                self.alu_sopk(writer, defined, inst)?
            }
            "s_bitset0_b32" | "s_bitset1_b32" | "s_bitset0_b64" | "s_bitset1_b64" => {
                self.alu_bitset(writer, defined, inst)?
            }
            "s_mov_b64" => self.wave_move_mask(writer, defined, inst)?,
            "s_not_b64" => self.wave_not_mask(writer, defined, inst)?,
            "s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64" | "s_orn2_b64"
            | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64" => {
                self.wave_logic_mask(writer, defined, inst)?
            }
            "s_wqm_b64" | "s_wqm_b32" => self.wave_wqm(writer, defined, inst)?,
            name if saveexec_op(name).is_some() => self.wave_saveexec(writer, defined, inst)?,
            "s_cmp_eq_u64" | "s_cmp_lg_u64" => self.alu_cmp_u64(writer, defined, inst)?,
            "s_bitcmp0_b64" | "s_bitcmp1_b64" => self.alu_bitcmp64(writer, defined, inst)?,
            "s_andn1_wrexec_b32" | "s_andn1_wrexec_b64" | "s_andn2_wrexec_b32"
            | "s_andn2_wrexec_b64" => self.wave_wrexec(writer, defined, inst)?,
            name if super::wide::is_wide_op(name) => self.wide_inst(writer, defined, inst)?,
            name if super::half::is_half_op(name) => self.half_inst(writer, defined, inst)?,
            name if compare_spec(name).is_some() => self.alu_compare(writer, defined, inst)?,
            "v_cndmask_b32" => self.alu_cndmask(writer, defined, inst)?,
            "s_cselect_b32" | "s_cmov_b32" => self.alu_cselect(writer, defined, inst)?,
            "s_cselect_b64" | "s_cmov_b64" => self.alu_cselect_b64(writer, defined, inst)?,
            "v_movrels_b32" => self.movrel_src(writer, defined, inst)?,
            "v_movreld_b32" => self.movrel_dst(writer, defined, inst)?,
            "v_swap_b32" => self.swap_regs(writer, defined, inst)?,
            // `v_movrelsd_b32` is pinned by the ISA (section 6.6 Table 25,
            // section 12.8 opcode 68) but is out of scope for #387, so it
            // stays refused by name. The other two split M0 into fields
            // the ISA text does not pin consistently (section 6.6 says
            // M0[7:0] for the source, section 12.8 says M0[9:0]), so they
            // are refused as unsettled.
            "v_movrelsd_b32" | "v_movrelsd_2_b32" | "v_swaprel_b32" => {
                return Err(ShaderError::Unsupported { offset, what: name });
            }
            "v_readfirstlane_b32" => self.wave_readfirstlane(writer, defined, inst)?,
            "v_readlane_b32" => self.wave_readlane(writer, defined, inst)?,
            "v_writelane_b32" => self.wave_writelane(writer, defined, inst)?,
            "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
                self.wave_mbcnt(writer, defined, inst)?
            }
            "v_fmac_f32" => self.alu_fmac(writer, defined, inst, false)?,
            "v_fmac_legacy_f32" => self.alu_fmac(writer, defined, inst, true)?,
            "v_mac_f32" => self.alu_mac(writer, defined, inst, site)?,
            "v_fma_mix_f32" => self.alu_fma_mix(writer, defined, inst)?,
            name if alu::is_f64_op(name) => self.f64_inst(writer, defined, inst)?,
            name if alu::is_dot_op(name) => self.alu_dot(writer, defined, inst)?,
            name if alu::is_wide_media_op(name) => self.alu_wide_media(writer, defined, inst)?,
            name if alu_spec(name).is_some() => self.alu_inst(writer, defined, inst, site)?,
            "image_bvh_intersect_ray" => self.image_bvh_intersect(writer, defined, inst, false)?,
            "image_bvh64_intersect_ray" => self.image_bvh_intersect(writer, defined, inst, true)?,
            name if parse_mimg(name).is_some() => self.mimg_inst(writer, defined, inst, site)?,
            name if name.starts_with("v_interp_") => {
                self.interp_inst(writer, defined, inst, site)?
            }
            "exp" if self.mesh.is_some() => self.mesh_exp(writer, defined, inst, site)?,
            "s_sendmsg" if self.mesh.is_some() => self.mesh_sendmsg(writer, defined, inst)?,
            "exp" => self.exp_inst(writer, defined, inst)?,
            "s_load_dword" | "s_load_dwordx2" | "s_load_dwordx4" | "s_load_dwordx8"
            | "s_load_dwordx16" => self.smem_load(writer, defined, inst)?,
            "s_buffer_load_dword"
            | "s_buffer_load_dwordx2"
            | "s_buffer_load_dwordx4"
            | "s_buffer_load_dwordx8"
            | "s_buffer_load_dwordx16" => self.smem_buffer_load(writer, defined, inst)?,
            name if lds_access(name).is_some() => self.lds_inst(writer, defined, inst)?,
            name if is_ds_wave_shuffle(name) => self.ds_wave_shuffle(writer, defined, inst)?,
            name if is_permlane(name) => self.permlane_inst(writer, defined, inst, site)?,
            name if name.starts_with("ds_inc_") || name.starts_with("ds_dec_") => {
                self.lds_inc_dec(inst)?
            }
            name if lds_addtid(name).is_some() => self.lds_addtid_inst(writer, defined, inst)?,
            "ds_nop" => self.lds_nop(inst)?,
            name if name.starts_with("ds_") => {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: if !matches!(self.stage, Stage::Compute | Stage::Mesh) {
                        "lds in non-compute stage"
                    } else {
                        name
                    },
                });
            }
            "s_barrier" if self.mesh.is_some() => self.mesh_barrier(writer, inst, site)?,
            "s_barrier" => self.lds_barrier(writer, inst, site)?,
            "s_waitcnt" | "s_waitcnt_lgkmcnt" => self.lds_wait_barrier(writer, inst, site)?,
            "s_waitcnt_vscnt" => self.store_fence(writer, inst, site)?,
            _ if is_runtime_format(inst) => {
                self.runtime_buffer_format_inst(writer, defined, inst)?
            }
            _ if mubuf_op(inst).is_some() => self.mubuf_inst(writer, defined, inst)?,
            name if parse_global(name).is_some() => self.global_inst(writer, defined, inst)?,
            name if parse_scratch(name).is_some() => self.scratch_inst(writer, defined, inst)?,
            name if name.starts_with("s_endpgm")
                || name == "s_code_end"
                || name == "s_branch"
                || name.starts_with("s_cbranch_") => {}
            "s_getpc_b64" => self.emit_getpc(writer, defined, inst)?,
            "s_setpc_b64" => self.emit_setpc(inst, site)?,
            // The default modes an f16 interpolation assumes (RFC 0015
            // section 9.5); `GraphicsPlan::build` refused any other value.
            "s_round_mode" | "s_denorm_mode" if self.graphics.uses_f16_interp => {}
            // #371: the flat-scratch setup and the tracked MODE
            // `FP_ROUND[3:2]` writes `check_setreg` accepted emit nothing;
            // every other form was refused there by name.
            "s_setreg_b32" | "s_setreg_imm32_b32" => {}
            _ => return Err(ShaderError::Unsupported { offset, what: name }),
        }
        Ok(())
    }

    /// Conservative emission-level DCE gate for pure scalar/vector ALU and
    /// compare instructions whose every written value is dead (`!self.live`).
    /// Called only after all static soundness checks (`valu_unsupported_modifier`,
    /// `check_root_ptr_reads`, `check_pc_rel_reads`, `check_fragment_side_effect`,
    /// and DPP handling) have already passed.
    fn can_skip_dead_pure_alu(
        &self,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
    ) -> bool {
        // A site the header decorated an id for has to define that id.
        if self.movrel_var.is_some()
            || inst.writes.is_empty()
            || self.legacy_mads.contains_key(&site)
            || self.legacy_products.contains_key(&site)
        {
            return false;
        }
        let name = inst.name();
        let ops = operands(inst);
        let is_pure_compare = compare_spec(name).is_some()
            && !name.starts_with("v_cmpx_")
            && ops.len() >= 2
            && (!name.starts_with("v_cmp_")
                || (matches!(inst.writes.first(), Some(&(Reg::S(crate::ir::VCC), _)))
                    && inst
                        .writes
                        .iter()
                        .all(|&(reg, _)| is_vcc_reg(reg) || reg == Reg::Scc)
                    && (!self.program.wave64
                        || inst.writes.iter().filter(|&&(r, _)| is_vcc_reg(r)).count() == 2)));
        let is_pure_op = match name {
            "v_mov_b32" | "s_mov_b32" => !ops.is_empty(),
            "s_movk_i32" | "s_addk_i32" | "s_mulk_i32" => matches!(
                &inst.fields,
                Fields::Sop {
                    dst: Some(_),
                    imm: Some(_),
                    ..
                }
            ),
            "s_cmovk_i32" => {
                matches!(
                    &inst.fields,
                    Fields::Sop {
                        dst: Some(_),
                        imm: Some(_),
                        ..
                    }
                ) && inst.read(Reg::Scc).is_some_and(|v| defined.contains(&v))
            }
            "s_cmov_b32" | "s_cmov_b64" => {
                !ops.is_empty()
                    && matches!(&inst.fields, Fields::Sop { dst: Some(_), .. })
                    && inst.read(Reg::Scc).is_some_and(|v| defined.contains(&v))
                    && (name != "s_cmov_b64" || !matches!(ops.first(), Some(Operand::Literal(_))))
            }
            "s_bitset0_b32" | "s_bitset1_b32" | "s_bitset0_b64" | "s_bitset1_b64" => {
                matches!(&inst.fields, Fields::Sop { dst: Some(_), .. }) && !ops.is_empty()
            }
            "v_cndmask_b32" | "v_fma_mix_f32" => ops.len() >= 3,
            "s_cselect_b32" | "s_cselect_b64" => {
                ops.len() >= 2
                    && inst.read(Reg::Scc).is_some_and(|v| defined.contains(&v))
                    && (name != "s_cselect_b64"
                        || ops
                            .iter()
                            .take(2)
                            .all(|op| !matches!(op, Operand::Literal(_))))
            }
            "v_fmac_f32" | "v_fmac_legacy_f32" | "v_mac_f32" | "s_cmp_eq_u64" | "s_cmp_lg_u64"
            | "s_bitcmp0_b64" | "s_bitcmp1_b64" => ops.len() >= 2,
            _ if is_pure_compare => true,
            _ => alu_spec(name).is_some_and(|spec| ops.len() >= spec.args.len()),
        };
        if !is_pure_op {
            return false;
        }
        for &(reg, value) in &inst.writes {
            if self.live.contains(&value)
                || self.slot_pre_referenced.contains(&value)
                || self.dce_protected.contains(&value)
                || is_exec_reg(reg)
                || reg == Reg::S(crate::ir::M0)
            {
                return false;
            }
            if !is_pure_compare && is_vcc_reg(reg) {
                return false;
            }
            if let Some(&slot_id) = self.slots.borrow().get(&value)
                && self.decorated_slot_ids.contains(&slot_id)
            {
                return false;
            }
        }
        // Keep instructions whose lowering would perform a static refusal on
        // mask operands, raw mask reads, VCC/EXEC sources, or undefined
        // source operands. The destination is a source of the instructions that
        // keep or change its old value.
        let old = match &inst.fields {
            Fields::Sop { dst: Some(dst), .. }
                if name.starts_with("s_cmov")
                    || name.starts_with("s_bitset")
                    || matches!(name, "s_addk_i32" | "s_mulk_i32") =>
            {
                Some(dst)
            }
            Fields::Valu(v) if matches!(name, "v_fmac_f32" | "v_fmac_legacy_f32" | "v_mac_f32") => {
                v.dst.as_ref()
            }
            _ => None,
        };
        // The 64-bit forms refuse a float constant and `SCC` as a source.
        let wide = matches!(
            name,
            "s_cmov_b64"
                | "s_cselect_b64"
                | "s_cmp_eq_u64"
                | "s_cmp_lg_u64"
                | "s_bitcmp0_b64"
                | "s_bitcmp1_b64"
        );
        for op in ops.iter().chain(old) {
            if wide && matches!(op, Operand::Const(240..=253)) {
                return false;
            }
            if mask_flag(op) {
                return false;
            }
            if let Some(reg) = mask_operand(op) {
                if reg != Reg::Scc || inst.read(reg).is_none_or(|v| !defined.contains(&v)) {
                    return false;
                }
                continue;
            }
            match *op {
                Operand::Scalar { code, dwords } if code != crate::gfx10::NULL => {
                    for i in 0..dwords {
                        let Some(c) = code.checked_add(i) else {
                            return false;
                        };
                        if is_exec_reg(Reg::S(c)) || is_vcc_reg(Reg::S(c)) {
                            return false;
                        }
                        let Some(v) = inst.read(Reg::S(c)) else {
                            return false;
                        };
                        if !defined.contains(&v) || self.ty(v) == Ty::Bool {
                            return false;
                        }
                    }
                }
                Operand::Vector { reg, dwords } => {
                    for i in 0..dwords {
                        let Some(r) = reg.checked_add(i) else {
                            return false;
                        };
                        let Some(v) = inst.read(Reg::V(r)) else {
                            return false;
                        };
                        if !defined.contains(&v) || self.ty(v) == Ty::Bool {
                            return false;
                        }
                    }
                }
                _ => {}
            }
        }
        true
    }

    fn vgpr_lane_class(&self, value: Value) -> Option<PtrClass> {
        self.vgpr_lane_ptrs
            .get(&value)
            .and_then(|lanes| lanes.values().next().map(|s| s.class()))
    }

    fn operand_ptr_class(&self, inst: &Inst, op: &Operand) -> Option<PtrClass> {
        match *op {
            Operand::Scalar { code, dwords } => (0..dwords).find_map(|i| {
                code.checked_add(i)
                    .and_then(|c| inst.read(Reg::S(c)))
                    .and_then(|v| self.root_ptrs.get(&v).copied())
            }),
            Operand::Vector { reg, dwords } => (0..dwords).find_map(|i| {
                reg.checked_add(i)
                    .and_then(|r| inst.read(Reg::V(r)))
                    .and_then(|v| self.vgpr_lane_class(v))
            }),
            _ => None,
        }
    }

    fn check_root_ptr_reads(&self, inst: &Inst) -> Result<(), ShaderError> {
        if self.root_ptrs.is_empty() && self.vgpr_lane_ptrs.is_empty() {
            return Ok(());
        }
        let name = inst.name();
        if matches!(
            name,
            "s_mov_b32"
                | "s_load_dword"
                | "s_load_dwordx2"
                | "s_load_dwordx4"
                | "s_load_dwordx8"
                | "s_load_dwordx16"
        ) {
            if let Some(class) = inst
                .reads
                .iter()
                .find_map(|(_, value)| self.vgpr_lane_class(*value))
            {
                return Err(ShaderError::Unsupported {
                    offset: inst.machine.offset,
                    what: class.read_as_data(),
                });
            }
            return Ok(());
        }
        if name == "s_mov_b64" {
            if let Some(class) = inst
                .reads
                .iter()
                .find_map(|(_, value)| self.vgpr_lane_class(*value))
            {
                return Err(ShaderError::Unsupported {
                    offset: inst.machine.offset,
                    what: class.read_as_data(),
                });
            }
            let sources = operands(inst);
            let data: Vec<(Reg, Value)> = inst
                .writes
                .iter()
                .copied()
                .filter(|(reg, _)| *reg != Reg::Scc)
                .collect();
            let ord_pair = data.len() == 2
                && data
                    .iter()
                    .all(|&(reg, val)| is_ordinary_root_ptr_dst(reg, val, self.types));
            let pair_codes = match sources.first().copied() {
                Some(Operand::Scalar { code, dwords: 2 })
                    if code != crate::gfx10::NULL
                        && !is_exec_reg(Reg::S(code))
                        && code != crate::ir::VCC + 1 =>
                {
                    code.checked_add(1)
                        .and_then(|hi| (!is_exec_reg(Reg::S(hi))).then_some([code, hi]))
                }
                _ => None,
            };
            for &(reg, value) in &inst.reads {
                let Some(class) = self.root_ptrs.get(&value) else {
                    continue;
                };
                let exempt = ord_pair
                    && pair_codes
                        .is_some_and(|codes| reg == Reg::S(codes[0]) || reg == Reg::S(codes[1]));
                if !exempt {
                    return Err(ShaderError::Unsupported {
                        offset: inst.machine.offset,
                        what: class.read_as_data(),
                    });
                }
            }
            return Ok(());
        }
        if name == "v_writelane_b32" {
            let sources = operands(inst);
            if sources.len() < 2 {
                return Ok(());
            }
            let const_lane =
                resolve_const_lane(inst, &sources[1], self.const_u32, self.program.wave64);
            // Never allow a root pointer or pointer-bearing VGPR as lane index.
            if let Some(class) = self.operand_ptr_class(inst, &sources[1]) {
                return Err(ShaderError::Unsupported {
                    offset: inst.machine.offset,
                    what: class.read_as_data(),
                });
            }
            // Root pointer as sources[0] is allowed only for a 1-SGPR root
            // pointer written into a known constant lane.
            if let Some(class) = self.operand_ptr_class(inst, &sources[0]) {
                let scalar_root = matches!(sources[0], Operand::Scalar { dwords: 1, .. });
                if !scalar_root || const_lane.is_none() {
                    return Err(ShaderError::Unsupported {
                        offset: inst.machine.offset,
                        what: class.read_as_data(),
                    });
                }
            }
            let dst_vgpr = inst.writes.iter().find_map(|&(reg, _)| match reg {
                Reg::V(v) => Some(v),
                _ => None,
            });
            // Disallow dynamic-lane writes onto a VGPR with live pointer/mixed lanes.
            if const_lane.is_none()
                && let Some(v) = dst_vgpr
                && let Some(old_val) = inst.read(Reg::V(v))
                && let Some(class) = self.vgpr_lane_class(old_val)
            {
                return Err(ShaderError::Unsupported {
                    offset: inst.machine.offset,
                    what: class.read_as_data(),
                });
            }
            let src0_reg = match sources[0] {
                Operand::Scalar { code, dwords: 1 } => Some(Reg::S(code)),
                _ => None,
            };
            let old_reg = dst_vgpr.map(Reg::V);
            for &(reg, val) in &inst.reads {
                if let Some(class) = self.root_ptrs.get(&val) {
                    if Some(reg) == src0_reg && const_lane.is_some() {
                        continue;
                    }
                    return Err(ShaderError::Unsupported {
                        offset: inst.machine.offset,
                        what: class.read_as_data(),
                    });
                }
                if let Some(class) = self.vgpr_lane_class(val) {
                    if Some(reg) == old_reg && const_lane.is_some() {
                        continue;
                    }
                    return Err(ShaderError::Unsupported {
                        offset: inst.machine.offset,
                        what: class.read_as_data(),
                    });
                }
            }
            return Ok(());
        }
        if name == "v_readlane_b32" {
            let sources = operands(inst);
            if sources.len() < 2 {
                return Ok(());
            }
            let const_lane =
                resolve_const_lane(inst, &sources[1], self.const_u32, self.program.wave64);
            // Never allow a root pointer or pointer-bearing VGPR as lane index.
            if let Some(class) = self.operand_ptr_class(inst, &sources[1]) {
                return Err(ShaderError::Unsupported {
                    offset: inst.machine.offset,
                    what: class.read_as_data(),
                });
            }
            let src0_vgpr_lanes = match sources[0] {
                Operand::Vector { reg, dwords: 1 } => inst
                    .read(Reg::V(reg))
                    .and_then(|v| self.vgpr_lane_ptrs.get(&v)),
                _ => None,
            };
            if let Some(lanes) = src0_vgpr_lanes {
                let Some(k) = const_lane else {
                    let class = lanes.values().next().expect("non-empty lane map").class();
                    return Err(ShaderError::Unsupported {
                        offset: inst.machine.offset,
                        what: class.read_as_data(),
                    });
                };
                if let Some(&lane_state) = lanes.get(&k) {
                    match lane_state {
                        LanePtrState::Mixed(class) => {
                            return Err(ShaderError::Unsupported {
                                offset: inst.machine.offset,
                                what: class.read_as_data(),
                            });
                        }
                        LanePtrState::Ptr(class) => {
                            let has_dst = inst.writes.iter().any(|&(reg, _)| reg != Reg::Scc);
                            if !has_dst
                                || inst.writes.iter().any(|&(reg, dst_val)| {
                                    reg != Reg::Scc
                                        && !is_ordinary_root_ptr_dst(reg, dst_val, self.types)
                                })
                            {
                                return Err(ShaderError::Unsupported {
                                    offset: inst.machine.offset,
                                    what: class.read_as_data(),
                                });
                            }
                        }
                    }
                }
            }
            let src0_reg = match sources[0] {
                Operand::Vector { reg, dwords: 1 } => Some(Reg::V(reg)),
                _ => None,
            };
            for &(reg, val) in &inst.reads {
                if let Some(class) = self.root_ptrs.get(&val) {
                    return Err(ShaderError::Unsupported {
                        offset: inst.machine.offset,
                        what: class.read_as_data(),
                    });
                }
                if let Some(class) = self.vgpr_lane_class(val) {
                    if Some(reg) == src0_reg {
                        continue;
                    }
                    return Err(ShaderError::Unsupported {
                        offset: inst.machine.offset,
                        what: class.read_as_data(),
                    });
                }
            }
            return Ok(());
        }
        if let Some(class) = inst
            .reads
            .iter()
            .find_map(|(_, value)| self.root_ptrs.get(value))
        {
            return Err(ShaderError::Unsupported {
                offset: inst.machine.offset,
                what: if is_root_ptr_arithmetic(name) {
                    class.arithmetic()
                } else {
                    class.read_as_data()
                },
            });
        }
        if let Some(class) = inst
            .reads
            .iter()
            .find_map(|(_, value)| self.vgpr_lane_class(*value))
        {
            return Err(ShaderError::Unsupported {
                offset: inst.machine.offset,
                what: class.read_as_data(),
            });
        }
        Ok(())
    }
}
