use super::wave::DppBase;
use super::*;

/// Provenance of a scalar SSA value from a `v_readfirstlane_b32` whose own
/// `EXEC` mask may be zero.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RfExecOrigin {
    /// Derived strictly from `v_readfirstlane_b32` site(s) sharing this exact
    /// `(exec_lo, exec_hi)` value pair.
    Site(Value, Option<Value>),
    /// Merged across multiple distinct sites or with an untainted path.
    Ambiguous,
}

pub(super) struct PreparedStage {
    pub(super) rtz_interp_p2: std::collections::HashSet<(usize, usize)>,
    pub(super) wait_loads: std::collections::HashSet<(usize, usize)>,
    pub(super) bvh_mode: BvhMode,
    pub(super) bvh_address_mode: BvhAddressMode,
    pub(super) bvh_float_mode: BvhFloatMode,
    pub(super) bvh_spec: Option<bvh::ResolvedBvhSpec>,
    pub(super) bvh_telemetry_members: Option<(usize, usize)>,
    /// `(sample_offset, shader_tag)` when ray samples are recorded.
    pub(super) bvh_ray_samples: Option<(u32, u32)>,
    /// Set only when the module gets the software BVH helper.
    pub(super) bvh_call_limit: Option<BvhCallLimit>,
    /// The iteration bound and, by loop, whether it holds a node test.
    pub(super) bvh_loop_limit: Option<(u32, Vec<bool>)>,
    pub(super) bvh_loop_bound: BvhLoopBound,
    /// Per-entry general compute loop bound and optional telemetry target.
    pub(super) loop_limit: Option<loop_limit::LoopLimitPlan>,
    pub(super) loop_bound: LoopBound,
    pub(super) hw_ftz32: bool,
    pub(super) helper_inline_policy: HelperInlinePolicy,
    pub(super) helper_lane_policy: HelperLanePolicy,
    pub(super) stage: Stage,
    pub(super) uses_lds: bool,
    pub(super) uses_addtid: bool,
    pub(super) uses_ds_shuffle: bool,
    pub(super) uses_permlane: bool,
    pub(super) uses_writelane: bool,
    pub(super) uses_shuffle: bool,
    pub(super) uses_dpp_shuffle: bool,
    pub(super) dpp_ballot: bool,
    pub(super) dpp_quad: bool,
    pub(super) uses_wave_reduction: bool,
    pub(super) wave_reduce: crate::spirv::wave_reduce::WaveReductionPlan,
    pub(super) lds_dwords: u32,
    pub(super) plan: crate::cfg::Plan,
    pub(super) uses_exec: bool,
    pub(super) split_wave64_exec: bool,
    pub(super) efem_entry_exec: bool,
    pub(super) uses_quad_any: bool,
    pub(super) uses_quad_readfirstlane: bool,
    pub(super) keeps_old: bool,
    pub(super) int_mask: IntegerMaskUse,
    pub(super) wqm: WqmState,
    pub(super) mask_high: std::collections::HashSet<Value>,
    pub(super) live: std::collections::HashSet<Value>,
    pub(super) half_live: crate::spirv::half_live::HalfLive,
    pub(super) graphics: GraphicsPlan,
    pub(super) is_mesh: bool,
    pub(super) mesh_wave_state: bool,
    pub(super) wave_decision: bool,
    pub(super) mesh_plan: Option<MeshPlan>,
    pub(super) uses_runtime_format: bool,
    pub(super) packed_float: bool,
    pub(super) lane_varying: std::collections::HashSet<Value>,
    pub(super) rf_exec_origins: HashMap<Value, RfExecOrigin>,
    pub(super) u32_bits: Vec<u32>,
    pub(super) f32_bits: Vec<u32>,
    pub(super) u64_bits: Vec<u64>,
    pub(super) thread_ids: Vec<(Value, u8)>,
    pub(super) group_ids: Vec<(Value, u8)>,
    pub(super) sgprs: Vec<(u8, Value, PushSource)>,
    pub(super) static_sampler_groups: BTreeMap<u8, (usize, u32)>,
    pub(super) static_sampler_sites: BTreeMap<(usize, usize), (usize, u32)>,
    pub(super) push_members: Vec<(u32, RootMember)>,
    /// `(block, instruction) -> push member` of the root view that bounds a buffer load.
    pub(super) root_views: HashMap<(usize, usize), usize>,
    pub(super) root_ptrs: HashMap<Value, PtrClass>,
    pub(super) vgpr_lane_ptrs: analysis::VgprLanePtrs,
    pub(super) dead_ptr_arms: analysis::DeadPtrArms,
    pub(super) pc_rel: crate::spirv::pc_rel::PcRelPlan,
    pub(super) const_u32: HashMap<Value, u32>,
    pub(super) scalar_const_u32: HashMap<Value, u32>,
    pub(super) uses_runtime_add_tid: bool,
    pub(super) uses_lane_id: bool,
    pub(super) scratch_dwords: u32,
    pub(super) unlaunched_masks: UnlaunchedMaskState,
    pub(super) dpp_exists: bool,
    pub(super) helper_faithful: HelperFaithful,
    pub(super) fragment_exec_classes: Option<FragmentExecClasses>,
    pub(super) needs_helper_inv: bool,
    pub(super) uses_f64: bool,
    /// The program has a packed dot product.
    pub(super) uses_dot: bool,
    pub(super) f64_bits: Vec<u64>,
    pub(super) movrel_vgprs: Option<u32>,
    pub(super) movrel_regs: [bool; 256],
    pub(super) values: std::collections::HashSet<Value>,
    pub(super) scratch_undef_sgprs: std::collections::HashSet<Value>,
    pub(super) types: HashMap<Value, Ty>,
}

pub(super) fn prepare_stage(
    program: &Program,
    io: &Io,
    root_mode: RootMode<'_>,
    config: StageConfig,
    widths: &ParamWidths,
    options: EmitOptions,
) -> Result<PreparedStage, ShaderError> {
    if program.blocks.is_empty() {
        return Err(ShaderError::Malformed("program has no blocks"));
    }
    if let Some(n) = io.initialized_sgprs
        && n > crate::ir::VCC
    {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "initialized sgprs",
        });
    }
    // #371: `s_setreg` forms are exact no-ops or precise refusals, and the
    // MODE `FP_ROUND[3:2]` writes are tracked against the caller's initial
    // double/half round mode (RNE unless overridden). Checked before any
    // planning, so a refused program never starts a module.
    let rtz_interp_p2 = crate::spirv::setreg::check_setreg(program, options.initial_half_round())?;
    let wait_loads = crate::ir::coherent_wait_loads(program)?;
    let stage = config.stage();
    let is_graphics = matches!(stage, Stage::Vertex | Stage::Fragment);
    if stage != Stage::Compute && stage != Stage::Mesh {
        if let Some(inst) = program
            .blocks
            .iter()
            .flat_map(|block| &block.insts)
            .find(|inst| {
                (is_lds(inst.name()) || inst.name().starts_with("ds_"))
                    && !is_ds_wave_shuffle(inst.name())
            })
        {
            return Err(ShaderError::Unsupported {
                offset: inst.machine.offset,
                what: "lds in non-compute stage",
            });
        }
        if let Some(inst) = program
            .blocks
            .iter()
            .flat_map(|block| &block.insts)
            .find(|inst| inst.name() == "s_barrier")
        {
            return Err(ShaderError::Unsupported {
                offset: inst.machine.offset,
                what: "barrier in non-compute stage",
            });
        }
    }
    // RFC 0007 section 5.2: the Workgroup array is the program's allocation,
    // rounded up to a dword. A `ds_*` load/store without one is refused rather
    // than given a guessed size; a defect above the console's cap is refused
    // even when unused.
    // The mesh stage takes the same lowering (RFC 0014 S8d); the vertex and
    // fragment stages refuse above.
    let has_lds = matches!(stage, Stage::Compute | Stage::Mesh);
    let uses_lds = has_lds && program_uses_lds(program);
    let uses_addtid = has_lds && program_uses_lds_addtid(program);
    // S7d: one `s_barrier` is one `OpControlBarrier`; it needs scope Workgroup
    // and `AcquireRelease | WorkgroupMemory` (RFC 0007 section 5.6). It is not
    // an LDS access, so a barrier-only module declares no array.
    let uses_barrier = has_lds && program_uses_barrier(program);
    // RFC 0007 section 6: a DPP needs `SubgroupLocalInvocationId`, the exact
    // wave width and, for `fi = 0`, one ballot. `fi = 1` reads a source lane
    // whether or not EXEC enables it, which is exact for every lane the
    // subgroup holds; a lane it does not hold (a partial wave) is decided
    // below, once the unlaunched-lane analysis has run.
    let uses_ds_quad_swizzle = stage == Stage::Fragment
        && program
            .blocks
            .iter()
            .flat_map(|block| &block.insts)
            .any(|inst| ds_swizzle_quad_perm(inst).is_some());
    let uses_ds_shuffle = program
        .blocks
        .iter()
        .flat_map(|block| &block.insts)
        .any(|inst| {
            is_ds_wave_shuffle(inst.name())
                && !(stage == Stage::Fragment && ds_swizzle_quad_perm(inst).is_some())
        });
    let uses_permlane_raw = program
        .blocks
        .iter()
        .flat_map(|block| &block.insts)
        .any(|inst| is_permlane(inst.name()));
    let uses_lds_atomic = has_lds
        && program.blocks.iter().any(|block| {
            block.insts.iter().any(|inst| {
                lds_access(inst.name()).is_some_and(|access| {
                    access.atomic().is_some()
                        || (access.store && matches!(access.kind, LdsKind::Subword(_)))
                })
            })
        });
    let lds_bytes = config.lds_bytes();
    let lds_offset = program
        .blocks
        .iter()
        .flat_map(|block| &block.insts)
        .find(|inst| is_lds(inst.name()))
        .map_or(0, |inst| inst.machine.offset);
    if lds_bytes > LDS_MAX_BYTES {
        return Err(ShaderError::Unsupported {
            offset: lds_offset,
            what: "lds size",
        });
    }
    if uses_lds && lds_bytes == 0 {
        return Err(ShaderError::Unsupported {
            offset: lds_offset,
            what: "lds size",
        });
    }
    let lds_dwords = lds_bytes.div_ceil(4);
    let mut plan = crate::cfg::plan(program)?;
    let uses_exec = program_uses_exec(program);
    let split_wave64_exec = stage != Stage::Fragment && has_split_wave64_exec(program);
    let keeps_old = program_keeps_old(program);
    // Integer pairs used as wave masks (#379): the per-lane bit extraction
    // reads the lane id, and a mask materialised as packed bits ballots.
    // A graphics pipeline never applies a required subgroup size, so a
    // lane read or ballot there would silently take the device's width
    // instead of the wave's: refused by name at the conversion point
    // (`body` / the phi edge casts), in program order, so an earlier
    // refusal in the same program keeps its own name (#379 review).
    let mask_high = mask_high_values(program, is_graphics);
    let types = value_types(
        program,
        &std::collections::HashSet::new(),
        is_graphics,
        &mask_high,
    );
    let int_mask = integer_mask_use(program, is_graphics);
    let wqm = analyze_wqm_with(
        program,
        stage,
        plan.entry_preheader,
        config.local_size(),
        &mask_high,
        &types,
    )?;
    let (all_active, hi_all_active) =
        augment_all_active(program, &wqm.all_active, &mask_high, plan.entry_preheader);
    let raw_static_sites: std::collections::HashSet<(usize, usize)> = options
        .static_sampler_sites()
        .iter()
        .map(|site| (site.block, site.inst))
        .collect();
    let mut live = live_values(program, uses_exec, keeps_old, &raw_static_sites);
    let half_live =
        crate::spirv::half_live::HalfLive::build(program, uses_exec, &all_active, &hi_all_active);
    let graphics = GraphicsPlan::build(
        program,
        io,
        stage,
        &wqm,
        &all_active,
        &hi_all_active,
        uses_exec,
        plan.entry_preheader,
        &live,
        &half_live,
        widths,
        options.color_output_kinds(),
    )?;
    // RFC 0014 section 5.2: a mesh program with a whole-wave decision (a
    // ballot, an EXEC or VCC branch, `v_readlane`, a `v_mbcnt` of a real
    // mask, a DPP or LDS shuffle) is wave-state: its waves are real and it
    // takes the compute lowering of those operations. Any other mesh program
    // is lane-local, and its `v_mbcnt` (the all-ones mask) reads the thread
    // index.
    let is_mesh = stage == Stage::Mesh;
    let has_lane_wqm = has_lane_wqm(program, &types, &mask_high);
    let mesh_wave_state = is_mesh
        && (program_has_wave_decision(program, true, is_graphics)
            || program_uses_dpp(program)
            || uses_ds_shuffle
            || uses_permlane_raw
            || program
                .blocks
                .iter()
                .any(|b| b.insts.iter().any(|i| i.name() == "v_writelane_b32"))
            || int_mask.ballot
            || int_mask.lane
            || has_lane_wqm
            || mesh::mbcnt_reads_a_mask(program));
    // Which blocks sit in a loop body, for the mesh barrier placement check
    // (RFC 0014 section 5.9): `plan.loops` is empty outside a mesh program's
    // own build, and the vector is consumed only there. `Loop::body` is
    // indexed by block (its header included).
    let mut in_loop_body = vec![false; program.blocks.len()];
    for lp in &plan.loops {
        for (block, &inside) in lp.body.iter().enumerate() {
            if inside && block < in_loop_body.len() {
                in_loop_body[block] = true;
            }
        }
    }
    let mesh_plan = if let StageConfig::Mesh(shape) = config {
        Some(MeshPlan::build(
            program,
            io,
            shape,
            plan.entry_preheader,
            widths,
            mesh_wave_state,
            &in_loop_body,
        )?)
    } else {
        None
    };
    // #351: in the graphics stages a program-input VGPR the stage does not
    // define has no value this translator can name — but only the VGPRs the
    // hardware initializes at wave start carry a hardware value to lose.
    // The caller supplies that count (`ParamWidths::with_hardware_vgprs`,
    // from the stage's input-enable metadata); with no count the gate is
    // inert and every register keeps the pre-#351 `OpUndef` behaviour, and
    // registers at or past the count are undefined on the console too, so
    // `OpUndef` is faithful there as well. Within the count, an undeclared
    // input (a pixel position or barycentric-adjacent input, a vertex/
    // instance id, a mesh group) used to be emitted as `OpUndef` by the
    // keeps-old block below, silently reading an undefined value where the
    // console reads the hardware value. Refuse the
    // first real read instead: a named operand read, or a read of the old
    // destination the lowering consumes (an accumulator, a kept half, an
    // SDWA preserve; `reads_old_destination`), not the implicit
    // old-destination read of a full overwrite. Values a phi carries from
    // such an input are tainted the same way, and so is a value written over
    // it where the old value can flow into the result
    // (`old_value_flows`: a kept half or preserve, a write under EXEC not
    // known all-active, a DPP destination mask — the shared keep-old
    // predicate of the barycentric guard), so a read of any of those is the
    // first reading instruction. Declared barycentrics are exempt here:
    // their own lowering (the interpolation, or the raw-read refusal in
    // `GraphicsPlan::build`) already governs them. Compute is not gated: its
    // entry VGPRs other than the declared thread ids are genuinely
    // undefined (`io.rs`), so `OpUndef` is faithful there; an undeclared
    // thread-id VGPR in compute is out of scope (a follow-up).
    {
        let mut defined = graphics.defined_vgprs.clone();
        defined.extend(graphics.barycentrics.keys().copied());
        for (value, input) in &io.inputs {
            if matches!(
                input,
                crate::io::Input::ThreadIdInGroup(_)
                    | crate::io::Input::GroupId(_)
                    | crate::io::Input::GroupInfo
            ) {
                defined.insert(*value);
            }
        }
        let undefined: std::collections::HashSet<Value> = match widths.hardware_vgprs() {
            Some(n) => program
                .inputs
                .iter()
                .filter_map(|(reg, value)| match reg {
                    Reg::V(idx) if u32::from(*idx) < n && !defined.contains(value) => Some(*value),
                    _ => None,
                })
                .collect(),
            None => std::collections::HashSet::new(),
        };
        if stage != Stage::Compute && !undefined.is_empty() {
            let mut tainted: std::collections::HashSet<Value> = std::collections::HashSet::new();
            while {
                let mut changed = false;
                for (bi, block) in program.blocks.iter().enumerate() {
                    for phi in &block.phis {
                        if tainted.contains(&phi.value) {
                            continue;
                        }
                        let entry_tainted = plan.entry_preheader
                            && bi == 0
                            && program
                                .inputs
                                .iter()
                                .any(|(reg, arg)| *reg == phi.reg && undefined.contains(arg));
                        if entry_tainted
                            || phi.args.iter().any(|a| {
                                *a != phi.value && (undefined.contains(a) || tainted.contains(a))
                            })
                        {
                            changed |= tainted.insert(phi.value);
                        }
                    }
                    for inst in &block.insts {
                        if !old_value_flows(program, inst, uses_exec, &all_active, &hi_all_active) {
                            continue;
                        }
                        for &(reg, dst_val) in &inst.writes {
                            if let Reg::V(r) = reg
                                && !half_live.kept_half_dead_write(inst, r, dst_val)
                                && inst.read(reg).is_some_and(|old| {
                                    undefined.contains(&old) || tainted.contains(&old)
                                })
                            {
                                changed |= tainted.insert(dst_val);
                            }
                        }
                    }
                }
                changed
            } {}
            for block in &program.blocks {
                for inst in &block.insts {
                    let op_reads = crate::ir::operand_reads(program, inst);
                    for &(reg, val) in &inst.reads {
                        let Reg::V(r) = reg else { continue };
                        if !(undefined.contains(&val) || tainted.contains(&val)) {
                            continue;
                        }
                        let kept_read = reads_old_destination_reg(inst, r)
                            && inst.writes.iter().any(|&(w, dst_val)| {
                                w == reg && !half_live.kept_half_dead_write(inst, r, dst_val)
                            });
                        if op_reads.contains(&reg) || kept_read {
                            return Err(ShaderError::Unsupported {
                                offset: inst.machine.offset,
                                what: "undefined input register",
                            });
                        }
                    }
                }
            }
        }
    }
    // `v_mbcnt` masks below the lane, and the add-tid LDS address adds
    // `4 * SubgroupLocalInvocationId`, so both read the invocation's lane
    // index. A mesh module reads `LocalInvocationIndex` there instead.
    let uses_runtime_format = program_uses_runtime_format(program);
    let packed_float = program_uses_packed_float(program);
    let lane_varying = lane_varying_values(program, &types, &mask_high);
    let (mut u32_bits, mut f32_bits, mut u64_bits) = literals(program, is_graphics);
    let bvh_spec = match options.bvh_mode() {
        BvhMode::Software(spec) if bvh::program_uses_bvh(program) => {
            bvh::ResolvedBvhSpec::from_spec(spec)
        }
        _ => None,
    };
    if let Some(spec) = bvh_spec {
        bvh::collect_bvh_constants(
            spec,
            options.bvh_float_mode(),
            &mut u32_bits,
            &mut f32_bits,
            &mut u64_bits,
        );
    }
    let bvh_call_limit = options.bvh_call_limit().filter(|_| bvh_spec.is_some());
    if let Some(limit) = bvh_call_limit {
        u32_bits.push(limit.calls.get().min(u32::MAX - 1));
        if let Some(offset) = limit.counter_offset {
            if offset % 4 != 0 {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "bvh call limit counter offset",
                });
            }
            u64_bits.push(u64::from(offset));
        }
    }
    let mut bvh_loop_limit = None;
    let bvh_loop_bound = match options.bvh_loop_limit().filter(|_| bvh_spec.is_some()) {
        None => BvhLoopBound::Off,
        Some(_) if stage != Stage::Compute => {
            BvhLoopBound::Refused("bvh loop bound outside compute")
        }
        Some(limit) => match bvh::loop_bound_refusal(program) {
            Some(reason) => BvhLoopBound::Refused(reason),
            None => {
                let loops = bvh::bound_traversal_loops(program, &mut plan);
                let count = loops.iter().filter(|&&bounded| bounded).count();
                if count != 0 {
                    bvh_loop_limit = Some((limit.get(), loops));
                }
                BvhLoopBound::Loops(u32::try_from(count).unwrap_or(u32::MAX))
            }
        },
    };
    if let Some((limit, _)) = bvh_loop_limit {
        u32_bits.extend([0, 1, limit]);
    }
    let bvh_ray_samples = match options.bvh_telemetry() {
        BvhTelemetry::CountersAndRaySamplesAt {
            sample_offset,
            shader_tag,
            ..
        } if bvh_spec.is_some() => {
            if sample_offset < bvh_samples::MIN_SAMPLE_OFFSET
                || sample_offset % 4 != 0
                || sample_offset
                    .checked_add(bvh_samples::REGION_BYTES)
                    .is_none()
            {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "bvh telemetry",
                });
            }
            bvh::collect_bvh_sample_constants(
                program,
                sample_offset,
                shader_tag,
                &mut u32_bits,
                &mut u64_bits,
            );
            Some((sample_offset, shader_tag))
        }
        _ => None,
    };
    let hw_ftz32 = resolve_hw_ftz32(program, options.f32_denorm_mode(), bvh_spec.is_some());
    if hw_ftz32
        && program
            .blocks
            .iter()
            .flat_map(|block| &block.insts)
            .any(|inst| alu::uses_legacy_mul(inst.name()) || alu::uses_legacy_fma(inst.name()))
    {
        // Under HardwareFtz32 a legacy multiply compares its operands with +0.0,
        // or, with one constant factor, tests `(bits & ABS_MASK) < MIN_NORMAL`
        // as an unsigned integer compare.
        u32_bits.push(MIN_NORMAL);
        f32_bits.push(0);
    }
    if graphics.uses_half_export || mesh_plan.as_ref().is_some_and(MeshPlan::uses_half_export) {
        // The exact f16 widening of a half-row export (RFC 0015 section 8).
        u32_bits.extend(MIX_U32S);
        f32_bits.push(MIX_SUBNORMAL_SCALE);
    }
    if graphics.uses_half_mov {
        // The RNE f32 -> f16 repack constants for flat `v_interp_mov_f32` on a
        // 16-bit channel (RFC 0015 F3).
        let (mov_u32, mov_f32) = AluOp::F32ToF16 {
            rtz: false,
            pack: false,
        }
        .constants();
        u32_bits.extend(mov_u32);
        u32_bits.extend([0xFFFF, 16]);
        f32_bits.extend(mov_f32);
    }
    if graphics.has_partial_multi_out_loc {
        u32_bits.extend(0..4);
    }
    u32_bits.extend(graphics.pos_output_u32_consts());
    // The index constants of a relative-move select chain over the window
    // `base .. vgprs` (#387); a malformed base is refused in the body.
    if program.vgprs != 0 && program.vgprs <= 256 {
        for block in &program.blocks {
            for inst in &block.insts {
                let base = match (inst.name(), &inst.fields) {
                    ("v_movrels_b32", Fields::Valu(v)) => match v.src.first() {
                        Some(Operand::Vector { reg, .. }) => Some(u32::from(*reg)),
                        _ => None,
                    },
                    ("v_movreld_b32", Fields::Valu(v)) => match &v.dst {
                        Some(Operand::Vector { reg, .. }) => Some(u32::from(*reg)),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(base) = base
                    && base < u32::from(program.vgprs)
                {
                    u32_bits.extend([0, base, u32::from(program.vgprs) - base]);
                }
            }
        }
    }
    if !plan.ladders.is_empty() {
        let max_state = plan
            .ladders
            .iter()
            .map(|ladder| ladder.steps.len() + ladder.exits.len())
            .max()
            .unwrap_or(0);
        for state in 0..=max_state as u32 {
            u32_bits.push(state);
        }
    }
    if let Some(max_successors) = plan
        .merges
        .iter()
        .map(|merge| merge.successors.len())
        .filter(|&count| count > 1)
        .max()
    {
        // The selector constants of a multi-exit loop's dispatch (#349):
        // one per successor, naming it in the merge block's selector phi.
        for state in 0..max_successors as u32 {
            u32_bits.push(state);
        }
    }
    if let Some(mesh) = &mesh_plan {
        u32_bits.extend(mesh.literals());
    }
    if has_scalar_wqm(program, &types, &mask_high) {
        u32_bits.extend([1, 2, 15, 0x1111_1111]);
    }
    if uses_lds {
        // The logical shift that turns a byte address into a dword index, and
        // the array's length (RFC 0007 section 5.3).
        u32_bits.push(2);
        u32_bits.push(lds_dwords);
        for block in &program.blocks {
            for inst in &block.insts {
                if let Some(access) = lds_access(inst.name()) {
                    match access.kind {
                        LdsKind::Dwords(d) if d > 1 => {
                            if let Some(max_idx) = lds_dwords.checked_sub(d) {
                                u32_bits.push(max_idx);
                            }
                        }
                        LdsKind::Subword(sub) => {
                            if let Some(max_b) = (lds_dwords * 4).checked_sub(sub.bytes()) {
                                u32_bits.push(max_b);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    if uses_lds_atomic {
        // Scope Workgroup and relaxed semantics. Vulkan forbids
        // `Relaxed | WorkgroupMemory` on an atomic (VUID 10871), so the
        // ordering names no storage class; the pointer is Workgroup storage
        // and the S7d barrier supplies the acquire-release edge (RFC 0007
        // sections 5.5 and 5.6).
        u32_bits.push(SCOPE_WORKGROUP);
        u32_bits.push(MEMORY_SEMANTICS_RELAXED);
    }
    if uses_barrier {
        // Both scopes of the barrier are Workgroup, and its semantics are
        // AcquireRelease|WorkgroupMemory (RFC 0007 section 5.6).
        u32_bits.push(SCOPE_WORKGROUP);
        u32_bits.push(MEMORY_SEMANTICS_WORKGROUP_ACQUIRE_RELEASE);
    }
    // The constants of `s_waitcnt_vscnt`'s fence, or of the barrier that
    // carries it (`store_fence` and `lds_barrier`).
    for block in &program.blocks {
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.name() != "s_waitcnt_vscnt" {
                continue;
            }
            match block.insts.get(i + 1).map(|next| next.name()) {
                Some("s_endpgm") => continue,
                Some("s_barrier") => {
                    u32_bits.push(MEMORY_SEMANTICS_WORKGROUP_AND_DEVICE_ACQUIRE_RELEASE);
                    if matches!(stage, Stage::Mesh) {
                        u32_bits.push(MEMORY_SEMANTICS_DEVICE_ACQUIRE_RELEASE);
                    }
                }
                _ => u32_bits.push(MEMORY_SEMANTICS_DEVICE_ACQUIRE_RELEASE),
            }
            u32_bits.push(SCOPE_DEVICE);
        }
    }
    if !wait_loads.is_empty() {
        u32_bits.extend([SCOPE_DEVICE, MEMORY_SEMANTICS_DEVICE_ACQUIRE]);
        let has_global_dword_wait = wait_loads.iter().any(|&(bi, ii)| {
            matches!(
                parse_global(program.blocks[bi].insts[ii].name()),
                Some(GlobalOp::LoadDwords(_))
            )
        });
        if has_global_dword_wait {
            u32_bits.extend([3, 32]);
            u64_bits.extend([4, 0xFFFF_FFFF_FFFF_FFFC]);
        }
    }

    // Inputs: SGPRs carried in the push block. VGPR inputs need a vertex or
    // thread-id convention and are not part of this slice.
    let mut thread_ids: Vec<(Value, u8)> = Vec::new();
    let mut group_ids: Vec<(Value, u8)> = Vec::new();
    for (value, input) in &io.inputs {
        match *input {
            crate::io::Input::ThreadIdInGroup(component) => {
                if stage != Stage::Compute {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "thread id in non-compute stage",
                    });
                }
                if component >= 3 {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "thread id component",
                    });
                }
                thread_ids.push((*value, component));
            }
            crate::io::Input::GroupId(component) => {
                if stage != Stage::Compute {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "group id in non-compute stage",
                    });
                }
                if component >= 3 {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "group id component",
                    });
                }
                group_ids.push((*value, component));
            }
            crate::io::Input::GroupInfo => {
                if stage != Stage::Compute {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "group info in non-compute stage",
                    });
                }
            }
            _ => {}
        }
    }
    let mut sgprs: Vec<(u8, Value, PushSource)> = Vec::new();
    let mut sgpr_bindings: Vec<(Value, SgprBinding)> = Vec::new();
    // #372: static-sampler S# groups by their first SGPR,
    // `(sampler-table member_index, table index)`. Empty in legacy mode and
    // for a root signature without a static-sampler binding.
    let mut static_sampler_groups: BTreeMap<u8, (usize, u32)> = BTreeMap::new();
    let mut static_sampler_sites: BTreeMap<(usize, usize), (usize, u32)> = BTreeMap::new();
    let mut bvh_telemetry_members: Option<(usize, usize)> = None;
    let push_members: Vec<(u32, RootMember)> = match root_mode {
        RootMode::Legacy(push_dwords) => {
            if bvh_spec.is_some() && options.bvh_telemetry().address_source().is_some() {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "bvh telemetry",
                });
            }
            if !options.static_sampler_sites().is_empty() {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "sampler table",
                });
            }
            for &res in options.readonly_resources() {
                if matches!(
                    res,
                    ReadOnlyResource::RootDescriptor { .. }
                        | ReadOnlyResource::TableRange { .. }
                        | ReadOnlyResource::RootPointer { .. }
                ) {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "readonly resource",
                    });
                }
            }
            for (reg, value) in &program.inputs {
                match reg {
                    Reg::S(code)
                        if u32::from(*code) < push_dwords
                            && !group_ids.iter().any(|(id, _)| id == value) =>
                    {
                        sgprs.push((
                            *code,
                            *value,
                            PushSource::Scalar {
                                member_index: usize::from(*code),
                            },
                        ));
                    }
                    // Implicit reads (EXEC, VCC, ...) and a register's own value
                    // before an instruction overwrites it are not real inputs.
                    _ => {}
                }
            }
            (0..push_dwords.max(1))
                .map(|member| (4 * member, RootMember::U32))
                .collect()
        }
        RootMode::Root(StageRoot {
            block: root,
            bindings,
        }) => {
            let resolved = root.resolve_bindings(bindings)?;
            if bvh_spec.is_some()
                && let Some((field, lo_dword)) = options.bvh_telemetry().address_source()
            {
                let Some(pair) = root.constant_member_pair(field, lo_dword) else {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "bvh telemetry",
                    });
                };
                bvh_telemetry_members = Some(pair);
            }
            for &res in options.readonly_resources() {
                let valid = match res {
                    ReadOnlyResource::RootDescriptor { field } => {
                        matches!(root.fields.get(field), Some(RootField::Descriptor { .. }))
                    }
                    ReadOnlyResource::TableRange {
                        field,
                        range,
                        offset,
                        bytes,
                    } => {
                        matches!(
                            root.fields.get(field),
                            Some(RootField::Table { ranges, .. }) if range < *ranges
                        ) && bytes > 0
                            && offset.checked_add(bytes).is_some()
                    }
                    ReadOnlyResource::RootPointer { field, lo_dword } => matches!(
                        root.fields.get(field),
                        Some(RootField::Constants { count, .. })
                            if lo_dword.checked_add(2).is_some_and(|end| end <= *count)
                    ),
                    ReadOnlyResource::SampledImagesDisjointFromStorageWrites
                    | ReadOnlyResource::ImageLoadsDisjointFromStorageWrites => true,
                };
                if !valid {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "readonly resource",
                    });
                }
            }
            for (&(sgpr, binding), &(_, source)) in bindings.iter().zip(&resolved) {
                if let (
                    SgprBinding::StaticSampler { dword, .. },
                    PushSource::StaticSampler {
                        member_index,
                        index,
                    },
                ) = (&binding, &source)
                {
                    static_sampler_groups.insert(sgpr - *dword as u8, (*member_index, *index));
                }
            }
            check_static_sampler_reads(program, &static_sampler_groups)?;
            if !options.static_sampler_sites().is_empty() {
                let Some(sampler_member) = root.sampler_table_member() else {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "sampler table",
                    });
                };
                for site in options.static_sampler_sites() {
                    if site.index >= site.count {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "static sampler index",
                        });
                    }
                    let Some(inst) = program
                        .blocks
                        .get(site.block)
                        .and_then(|block| block.insts.get(site.inst))
                    else {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "static sampler site",
                        });
                    };
                    let offset = inst.machine.offset;
                    if !matches!(
                        parse_mimg(inst.name()),
                        Some(MimgOp::Sample(_) | MimgOp::Gather4(_) | MimgOp::GetLod)
                    ) {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "static sampler site",
                        });
                    }
                    let Fields::Image {
                        sampler: Some(Operand::Scalar { code, dwords: 4 }),
                        ..
                    } = &inst.fields
                    else {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "static sampler site",
                        });
                    };
                    if static_sampler_groups.contains_key(code)
                        || static_sampler_sites
                            .insert((site.block, site.inst), (sampler_member, site.index))
                            .is_some()
                    {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "duplicate static sampler site",
                        });
                    }
                }
            }
            for (sgpr, _) in &resolved {
                let collides = program.inputs.iter().any(|(reg, value)| {
                    *reg == Reg::S(*sgpr) && group_ids.iter().any(|(id, _)| id == value)
                });
                if collides {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "group id sgpr conflict",
                    });
                }
            }
            for (&(sgpr, source), &(_, binding)) in resolved.iter().zip(bindings) {
                if let Some(&(_, value)) =
                    program.inputs.iter().find(|(reg, _)| *reg == Reg::S(sgpr))
                {
                    sgprs.push((sgpr, value, source));
                    sgpr_bindings.push((value, binding));
                }
            }
            root.members()
        }
    };
    let (loop_limit, loop_bound) = loop_limit::plan_loop_limit(
        program,
        stage,
        &mut plan,
        &options,
        bvh_loop_limit.as_ref(),
        &root_mode,
        &mut u32_bits,
        &mut u64_bits,
    )?;
    let uninit_entry_sgprs: std::collections::HashSet<Value> = program
        .inputs
        .iter()
        .filter_map(|&(reg, val)| match reg {
            Reg::S(code)
                if code < crate::ir::VCC
                    && !sgprs.iter().any(|&(_, v, _)| v == val)
                    && !group_ids.iter().any(|&(v, _)| v == val)
                    && !io.inputs.iter().any(|&(v, _)| v == val) =>
            {
                Some(val)
            }
            _ => None,
        })
        .collect();
    let scalar_const_u32 = collect_const_u32(program, uses_exec);
    let (root_ptrs, vgpr_lane_ptrs, const_u32) = analyze_root_ptrs(
        program,
        &sgprs,
        &uninit_entry_sgprs,
        &types,
        plan.entry_preheader,
        uses_exec,
        &all_active,
        &hi_all_active,
        stage == Stage::Fragment && uses_exec,
    );
    let uses_runtime_add_tid = matches!(stage, Stage::Compute | Stage::Mesh)
        && program_uses_runtime_add_tid(program, &const_u32);
    let uses_writelane = program.blocks.iter().any(|block| {
        block
            .insts
            .iter()
            .any(|inst| inst.name() == "v_writelane_b32")
    });
    let mut uses_lane_id = is_mesh
        || uses_addtid
        || int_mask.lane
        || uses_ds_shuffle
        || uses_ds_quad_swizzle
        || uses_writelane
        || uses_runtime_add_tid
        || program.blocks.iter().any(|block| {
            block
                .insts
                .iter()
                .any(|inst| inst.name().starts_with("v_mbcnt_"))
        });
    if uses_lane_id && program.wave64 {
        u32_bits.extend([31, 32]);
    }
    if root_ptrs
        .values()
        .any(|class| matches!(class, PtrClass::Heap(_)))
    {
        // RFC 0013 section 7.2: the address-high mask, and the byte offsets
        // `4 * i` and `4 * i + 4` of each of up to 16 dwords of a guarded
        // heap read.
        u32_bits.push(0xFFFF);
        u64_bits.extend((0..=16).map(|dword| 4 * dword));
    }
    if !static_sampler_groups.is_empty() || !static_sampler_sites.is_empty() {
        // #372 + #429 + #482: byte offset 4 for S# word 1 (SAMPLER_FLOAT_ONLY)
        // plus each static sampler's entry offset in the S# table.
        u64_bits.push(4);
        u64_bits.extend(
            static_sampler_groups
                .values()
                .map(|&(_, index)| 16 * u64::from(index))
                .chain(
                    static_sampler_sites
                        .values()
                        .map(|&(_, index)| 16 * u64::from(index)),
                ),
        );
    }
    let scratch_dwords = analyze_scratch(
        program,
        &const_u32,
        plan.entry_preheader,
        uses_exec,
        is_graphics,
    )?;
    let mut uses_phys_cas = false;
    let mut uses_subword_helper_consts = false;
    let mut uses_mubuf_helper_consts = false;
    for block in &program.blocks {
        for inst in &block.insts {
            let name = inst.name();
            // The guarded accesses compare their base with 0.
            if buffer_load_dwords(name) != 0
                || (parse_global(name).is_some() && super::memory::base_only(inst))
            {
                u64_bits.push(0);
            }
            if is_runtime_format(inst) {
                uses_mubuf_helper_consts = true;
            }
            if let Some(op) = mubuf_op(inst) {
                uses_mubuf_helper_consts = true;
                if matches!(op, MubufOp::Atomic(_) | MubufOp::StoreSubword { .. }) {
                    uses_phys_cas = true;
                }
                if matches!(op, MubufOp::LoadSubword(_) | MubufOp::StoreSubword { .. }) {
                    uses_subword_helper_consts = true;
                }
            }
            if let Some(op) = parse_global(name) {
                if matches!(op, GlobalOp::Atomic(_) | GlobalOp::StoreSubword { .. }) {
                    uses_phys_cas = true;
                }
                if matches!(op, GlobalOp::LoadSubword(_) | GlobalOp::StoreSubword { .. }) {
                    uses_subword_helper_consts = true;
                }
            }
            if let Some(access) = lds_access(name)
                && matches!(access.kind, LdsKind::Subword(_))
            {
                uses_subword_helper_consts = true;
            }
            if let Some(op) = parse_scratch(name) {
                match op {
                    ScratchOp::LoadDwords(d) | ScratchOp::StoreDwords(d) => {
                        if let Some(limit) = scratch_dwords.checked_sub(d) {
                            u32_bits.push(limit);
                        }
                    }
                    ScratchOp::LoadSubword(_) | ScratchOp::StoreSubword { .. } => {
                        uses_subword_helper_consts = true;
                        if let Some(limit) = (scratch_dwords * 4).checked_sub(op.access_bytes()) {
                            u32_bits.push(limit);
                        }
                    }
                }
            }
        }
    }
    if scratch_dwords > 0 {
        u32_bits.push(scratch_dwords);
    }
    if uses_phys_cas {
        u32_bits.extend([SCOPE_DEVICE, MEMORY_SEMANTICS_RELAXED]);
    }
    if bvh_telemetry_members.is_some() {
        u32_bits.extend([SCOPE_DEVICE, MEMORY_SEMANTICS_RELAXED, 1]);
        u64_bits.extend([0, 4, 8, 12, 16, 20]);
    }
    if uses_subword_helper_consts {
        u32_bits.extend([0, 1, 3, 8, 16, 24, 0xFF, 0xFFFF, 0x00FF_FFFF, 0xFFFF_FF00]);
        u64_bits.push(4);
    }
    if uses_mubuf_helper_consts {
        u32_bits.extend([0, 1, 2, 3, 21, 28]);
        u64_bits.extend([0, 1, 2, 3, VSHARP_HALF_LIMIT]);
    }
    let root_views: HashMap<(usize, usize), usize> = if options.root_view_limits() {
        // The push member of each descriptor field, from the SGPRs bound to it.
        let members: HashMap<usize, usize> = sgprs
            .iter()
            .filter_map(|&(_, value, source)| {
                let PushSource::Extract { member_index, .. } = source else {
                    return None;
                };
                sgpr_bindings
                    .iter()
                    .find_map(|&(bound, binding)| match binding {
                        SgprBinding::Descriptor { field, .. } if bound == value => {
                            Some((field, member_index))
                        }
                        _ => None,
                    })
            })
            .collect();
        // The constants without assumptions about unset registers, as the count uses.
        root_view_loads(program, &sgpr_bindings, &scalar_const_u32)
            .bounded
            .into_iter()
            .filter_map(|(site, field)| Some((site, *members.get(&field)?)))
            .collect()
    } else {
        HashMap::new()
    };
    if !root_views.is_empty() {
        u32_bits.extend([16, 0xFFFF]);
        u64_bits.extend([0, 1, 2, 3, u64::MAX]);
    }
    let (movrel_vgprs, movrel_regs) = collect_movrel_plan(program);
    if let Some(vgprs) = movrel_vgprs {
        u32_bits.extend([0, vgprs]);
        let bound_inputs: std::collections::HashSet<Value> =
            io.inputs.iter().map(|&(v, _)| v).collect();
        for &(reg, value) in &program.inputs {
            if let Reg::V(r) = reg
                && movrel_regs[usize::from(r)]
                && (bound_inputs.contains(&value) || live.contains(&value))
            {
                u32_bits.push(u32::from(r));
            }
        }
        for block in &program.blocks {
            for phi in &block.phis {
                if let Reg::V(r) = phi.reg
                    && movrel_regs[usize::from(r)]
                    && live.contains(&phi.value)
                {
                    u32_bits.push(u32::from(r));
                }
            }
            for inst in &block.insts {
                let mbase = match (inst.name(), &inst.fields) {
                    ("v_movrels_b32", Fields::Valu(v)) => match v.src.first() {
                        Some(Operand::Vector { reg, .. }) => Some(u32::from(*reg)),
                        _ => None,
                    },
                    ("v_movreld_b32", Fields::Valu(v)) => match &v.dst {
                        Some(Operand::Vector { reg, .. }) => Some(u32::from(*reg)),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(b) = mbase
                    && b < vgprs
                {
                    u32_bits.extend([b, vgprs - b]);
                    if let Some(m0) = inst.read(Reg::S(crate::ir::M0))
                        && let Some(&k) = const_u32.get(&m0)
                        && k < vgprs - b
                    {
                        u32_bits.push(b + k);
                    }
                }
                for &(reg, value) in &inst.writes {
                    if let Reg::V(r) = reg
                        && movrel_regs[usize::from(r)]
                        && (inst.name() != "v_movreld_b32" || live.contains(&value))
                    {
                        u32_bits.push(u32::from(r));
                    }
                }
            }
        }
    }
    // Range proofs only trust what `operand` can substitute: the root pointer
    // constants count a register the launch never wrote as zero.
    super::alu::collect_transcendental_literals(
        program,
        stage,
        &scalar_const_u32,
        &mut u32_bits,
        &mut f32_bits,
    );
    let (uses_f64, f64_bits) = super::alu::collect_f64_literals(
        program,
        stage,
        &scalar_const_u32,
        &mut u32_bits,
        &mut f32_bits,
        &mut u64_bits,
    );
    let uses_dot = program
        .blocks
        .iter()
        .flat_map(|block| &block.insts)
        .any(|inst| super::uses_dot4_capability(inst.name()));
    let sgpr_inputs: Vec<(u8, Value)> = sgprs
        .iter()
        .map(|&(code, value, _)| (code, value))
        .collect();
    let mut values = defined_values(program, &sgpr_inputs, &thread_ids, &group_ids);
    values.extend(&graphics.defined_vgprs);
    values.extend(&graphics.bary_copy_inputs);
    let types = value_types(program, &values, is_graphics, &mask_high);
    let base_fragment_classes = (stage == Stage::Fragment)
        .then(|| FragmentExecClasses::new(program, &wqm, plan.entry_preheader));
    let unlaunched_masks = unlaunched_mask_state_with_fills(
        program,
        &const_u32,
        plan.entry_preheader,
        config.local_size(),
        stage,
        base_fragment_classes.as_ref(),
        &lane_varying,
        &values,
        &types,
        &mask_high,
    );
    let exec_known_nonzero = crate::spirv::exec::exec_known_nonzero(
        program,
        &wqm,
        plan.entry_preheader,
        &unlaunched_masks,
        stage,
    );
    let is_bound_entry_sgpr = |value: Value| {
        sgprs.iter().any(|&(_, v, _)| v == value)
            || thread_ids.iter().any(|&(v, _)| v == value)
            || group_ids.iter().any(|&(v, _)| v == value)
            || io.inputs.iter().any(|&(v, _)| v == value)
    };
    let mut uninit_entry_sgprs: std::collections::HashSet<Value> = std::collections::HashSet::new();
    for &(reg, value) in &program.inputs {
        let Reg::S(code) = reg else { continue };
        if code >= crate::ir::VCC {
            continue;
        }
        if io.initialized_sgprs.is_some_and(|n| code < n) {
            continue;
        }
        if values.contains(&value) || is_bound_entry_sgpr(value) {
            continue;
        }
        if types.get(&value).copied().unwrap_or(Ty::U32) != Ty::U32 {
            continue;
        }
        uninit_entry_sgprs.insert(value);
    }
    let pc_rel = crate::spirv::pc_rel::PcRelPlan::build(
        program,
        &const_u32,
        &types,
        plan.entry_preheader,
        uses_exec,
        &all_active,
        &hi_all_active,
        &unlaunched_masks,
        &exec_known_nonzero,
        &uninit_entry_sgprs,
    )?;
    pc_rel.collect_literals(program, &mut u32_bits, &mut u64_bits);
    if !pc_rel.dead_pc_old_dst().is_empty() || !pc_rel.disjoint_mixed_phis().is_empty() {
        live = live_values_with_dead_old_dst(
            program,
            uses_exec,
            keeps_old,
            &raw_static_sites,
            pc_rel.dead_pc_old_dst(),
            pc_rel.disjoint_mixed_phis(),
        );
    }
    let dead_ptr_arms =
        analysis::unobservable_ptr_arms(program, &root_ptrs, &types, &live, &exec_known_nonzero);
    let wave_reduce_candidates = base_fragment_classes.as_ref().map(|base_classes| {
        crate::spirv::wave_reduce::WaveReductionPlan::analyze_candidates(
            program,
            uses_exec,
            &wqm,
            &unlaunched_masks,
            base_classes,
            &const_u32,
            &live,
            stage == Stage::Fragment,
        )
    });
    // Coupled helper-lane faithfulness state (RFC 0007 section 6.5 / 6.6)
    // and Fragment whole-wave idempotent reduction confirmation.
    let mut helper_faithful = HelperFaithful::default();
    let mut wave_reduce = crate::spirv::wave_reduce::WaveReductionPlan::default();
    let fragment_exec_classes = if let Some(base_classes) = base_fragment_classes {
        let wave_reduce_candidates =
            wave_reduce_candidates.expect("fragment wave reduce candidates");
        let mut defined_inputs: std::collections::HashSet<Value> = graphics.defined_vgprs.clone();
        defined_inputs.extend(sgpr_inputs.iter().map(|&(_, v)| v));
        defined_inputs.extend(thread_ids.iter().map(|&(v, _)| v));
        defined_inputs.extend(group_ids.iter().map(|&(v, _)| v));

        let mut confirmed = wave_reduce_candidates.initial_confirmed_a1();
        let mut confirmed_plan = wave_reduce_candidates.plan_for(&confirmed);
        loop {
            helper_faithful = base_classes.helper_faithful_with_wave_reduce(
                program,
                &wqm,
                plan.entry_preheader,
                uses_exec,
                &defined_inputs,
                &const_u32,
                &static_sampler_groups,
                &static_sampler_sites,
                &graphics.per_vertex_sites,
                &graphics.bary_center_vals,
                &unlaunched_masks.set_inactive.pure_fill_writes,
                &pc_rel,
                &sgpr_bindings,
                options.readonly_resources(),
                &unlaunched_masks,
                &confirmed_plan.exempt_readlane_sites,
                &confirmed_plan.extra_faithful_values,
            );
            let readlane_tainted = crate::spirv::exec::readlane_only_tainted_values_excluding(
                program,
                |v| base_classes.is_helper_off(v),
                &confirmed_plan.exempt_readlane_sites,
            );
            let (filtered, changed) = wave_reduce_candidates.confirm_step(
                &helper_faithful,
                &base_classes,
                &wqm,
                &readlane_tainted,
                &mut confirmed,
            );
            confirmed_plan = filtered;
            if !changed {
                break;
            }
        }
        wave_reduce = confirmed_plan;
        Some(base_classes.with_helper_uniform_exempt(
            program,
            plan.entry_preheader,
            &const_u32,
            &lane_varying,
            &values,
            &types,
            &mask_high,
            &unlaunched_masks.set_inactive.pure_fill_writes,
            &wave_reduce.exempt_readlane_sites,
        ))
    } else {
        None
    };

    let uses_dpp = program_uses_dpp_exempt(program, |bi, ii| wave_reduce.is_absorbed(bi, ii));
    let uses_dpp_shuffle = program.blocks.iter().enumerate().any(|(bi, block)| {
        block.insts.iter().enumerate().any(|(ii, inst)| {
            !wave_reduce.is_absorbed(bi, ii)
                && dpp_of(inst)
                    .is_some_and(|dpp| !(stage == Stage::Fragment && is_quad_local_dpp(dpp)))
        })
    });
    let uses_dpp_masked_quad = stage == Stage::Fragment
        && program.blocks.iter().enumerate().any(|(bi, b)| {
            b.insts.iter().enumerate().any(|(ii, inst)| {
                !wave_reduce.is_absorbed(bi, ii)
                    && matches!(
                        dpp_of(inst),
                        Some(dpp @ Dpp::Row { row_mask, bank_mask, .. })
                            if is_quad_local_dpp(dpp)
                                && (row_mask != 0xF || bank_mask != 0xF)
                    )
            })
        });
    let mut dpp_ballot = program_dpp_ballots_exempt(program, stage == Stage::Fragment, |bi, ii| {
        wave_reduce.is_absorbed(bi, ii)
    }) || uses_ds_shuffle;
    let dpp_fetches_inactive = if uses_dpp && stage != Stage::Mesh {
        program_dpp_fetches_inactive_exempt(program, stage == Stage::Fragment, |bi, ii| {
            wave_reduce.is_absorbed(bi, ii)
        })
    } else {
        None
    };
    let mut dpp_quad = stage == Stage::Fragment
        && (program_dpp_quad_reads_exempt(program, |bi, ii| wave_reduce.is_absorbed(bi, ii))
            || uses_ds_quad_swizzle);
    uses_lane_id |= uses_dpp;

    // RFC 0007 section 6.5 / 6.6: a `fi = 1` DPP in a partial wave (every
    // Vertex and Fragment module, or a compute group that is not whole waves)
    // may name a source lane the subgroup does not hold. The ISA leaves that
    // read undefined unless the program enabled the lane in EXEC and wrote it;
    // strict `set.inactive` uniform fills supply `K` via `OpSelect(exists,
    // shuffled, K)`, while outside pure fills the module is refused if any
    // non-fill EXEC value can enable an unlaunched lane or two fills conflict.
    let dpp_exists = match (dpp_fetches_inactive, &unlaunched_masks.partial_active) {
        (Some(offset), Some(_)) => {
            if unlaunched_masks.exec_may_enable_unlaunched_outside_fills_with(
                program,
                &wave_reduce.exempt_exec_values,
            ) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "dpp unlaunched lane",
                });
            }
            for (bi, block) in program.blocks.iter().enumerate() {
                for (ii, inst) in block.insts.iter().enumerate() {
                    if wave_reduce.is_absorbed(bi, ii) {
                        continue;
                    }
                    if let Some(dpp) = dpp_of(inst)
                        && matches!(dpp, Dpp::Row { fi: true, .. } | Dpp::Lanes { fi: true, .. })
                        && !(stage == Stage::Fragment && is_quad_local_dpp(dpp))
                        && let Fields::Valu(v) = &inst.fields
                        && let Some(Operand::Vector { reg, dwords: 1 }) = v.src.first().copied()
                        && let Some(src0_ir) = inst.read(Reg::V(reg))
                        && unlaunched_masks.unlaunched_state(src0_ir)
                            == UnlaunchedUniformState::Conflict
                    {
                        return Err(ShaderError::Unsupported {
                            offset: inst.machine.offset,
                            what: "dpp unlaunched lane",
                        });
                    }
                }
            }
            true
        }
        _ => false,
    };
    dpp_ballot |= dpp_exists;
    if options.helper_lane_policy() == HelperLanePolicy::Strict
        && let Some(exec_classes) = &fragment_exec_classes
        && let Some(offset) = fragment_dpp_helper_refusal_with_exempt(
            program,
            exec_classes,
            &helper_faithful,
            &half_live,
            &wqm,
            Some(&unlaunched_masks.set_inactive.unlaunched_uniform),
            &unlaunched_masks,
            |bi, ii| wave_reduce.is_absorbed(bi, ii),
        )
    {
        return Err(ShaderError::Unsupported {
            offset,
            what: "dpp helper lane",
        });
    }
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            if wave_reduce.is_absorbed(bi, ii) {
                continue;
            }
            if let Some(dpp) = dpp_of(inst)
                && matches!(dpp, Dpp::Row { fi: true, .. } | Dpp::Lanes { fi: true, .. })
                && !(stage == Stage::Fragment && is_quad_local_dpp(dpp))
                && dpp_exists
                && let Fields::Valu(v) = &inst.fields
                && let Some(Operand::Vector { reg, .. }) = v.src.first().copied()
                && let Some(src0_ir) = inst.read(Reg::V(reg))
            {
                let dpp_ty = match dpp_base(inst.name()) {
                    Some(DppBase::Mov) => {
                        if v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0 {
                            Ty::F32
                        } else {
                            types.get(&src0_ir).copied().unwrap_or(Ty::U32)
                        }
                    }
                    Some(DppBase::Alu(spec)) => spec.args[0],
                    Some(DppBase::Half(_)) | Some(DppBase::Cndmask) => Ty::U32,
                    Some(DppBase::Fmac | DppBase::FmacLegacy | DppBase::Mac) => Ty::F32,
                    None => Ty::U32,
                };
                for k in [
                    unlaunched_masks.unlaunched_uniform(src0_ir),
                    fragment_exec_classes
                        .as_ref()
                        .and_then(|c| c.helper_uniform(src0_ir)),
                ]
                .into_iter()
                .flatten()
                {
                    if let HelperUniform::Const(bits) = k {
                        if dpp_ty == Ty::F32 {
                            f32_bits.push(bits);
                        } else {
                            u32_bits.push(bits);
                        }
                    }
                }
            }
        }
    }
    let mut uses_permlane = false;
    let mut uses_permlane_row = false;
    let mut permlane_quad = false;
    let mut permlane_quad_needs_lane = false;
    let mut permlane_ballots = false;
    let mut has_fragment_fi0_permlane = false;
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            if wave_reduce.is_absorbed(bi, ii) || !is_permlane(inst.name()) {
                continue;
            }
            let fi = matches!(&inst.fields, Fields::Valu(v) if (v.opsel & 1) != 0);
            if !fi {
                has_fragment_fi0_permlane = true;
            }
            let quad_local = (stage == Stage::Fragment)
                .then(|| permlane_quad_local(inst, &const_u32))
                .flatten();
            if let Some(quad) = quad_local {
                permlane_quad = true;
                permlane_quad_needs_lane |= quad.needs_lane();
                u32_bits.extend(0..4);
                if !quad.quad_uniform {
                    uses_permlane_row = true;
                    u32_bits.push(quad.s1);
                    u32_bits.push(quad.s2);
                }
            } else {
                uses_permlane = true;
                uses_permlane_row = true;
                if !fi || unlaunched_masks.partial_active.is_some() {
                    permlane_ballots = true;
                }
                if fi
                    && let Fields::Valu(v) = &inst.fields
                    && let Some(Operand::Vector { reg, dwords: 1 }) = v.src.first().copied()
                    && let Some(src0_ir) = inst.read(Reg::V(reg))
                {
                    if stage == Stage::Fragment
                        && let Some(classes) = &fragment_exec_classes
                        && let Some(HelperUniform::Const(bits)) = classes.helper_uniform(src0_ir)
                    {
                        u32_bits.push(bits);
                    }
                    if let Some(HelperUniform::Const(bits)) =
                        unlaunched_masks.unlaunched_uniform(src0_ir)
                    {
                        u32_bits.push(bits);
                    }
                }
            }
        }
    }
    let uses_shuffle =
        uses_dpp_shuffle || uses_dpp_masked_quad || uses_ds_shuffle || uses_permlane_row;
    dpp_ballot |= permlane_ballots;
    dpp_quad |= permlane_quad;
    if dpp_quad {
        u32_bits.extend(0..=4);
    }
    let wave_decision = program_has_wave_decision_for_stage_exempt(
        program,
        is_mesh && !mesh_wave_state,
        is_graphics,
        stage == Stage::Fragment,
        |bi, ii| wave_reduce.is_absorbed(bi, ii),
    );
    uses_lane_id |= uses_permlane || permlane_quad_needs_lane;
    if wave_decision
        || dpp_ballot
        || uses_shuffle
        || wqm.uses_quad_wqm
        || dpp_quad
        || int_mask.ballot
        || uses_permlane
        || permlane_quad
    {
        // `%subgroup = OpConstant %uint 3`, the scope of the ballot, DPP
        // shuffle, DS wave shuffle, and quad WQM swap.
        u32_bits.push(SCOPE_SUBGROUP);
    }
    let uses_wave_reduction = !wave_reduce.is_empty();
    if uses_wave_reduction {
        u32_bits.push(SCOPE_SUBGROUP);
        if split_wave64_exec {
            u32_bits.push(32);
        }
        if wave_reduce.needs_quad_cap() {
            u32_bits.extend([0, 1]);
        }
        for region in &wave_reduce.regions {
            u32_bits.push(region.op.identity());
            if let crate::spirv::wave_reduce::ReduceInput::Const(c) = region.input {
                u32_bits.push(c);
            }
        }
        uses_lane_id |= split_wave64_exec;
    }
    let has_fragment_fi0_cross_lane =
        program_has_fi0_dpp_exempt(program, |bi, ii| wave_reduce.is_absorbed(bi, ii))
            || permlane_ballots
            || has_fragment_fi0_permlane
            || uses_ds_quad_swizzle;
    let efem_entry_exec = stage == Stage::Fragment && (uses_exec || has_fragment_fi0_cross_lane);
    let rf_exec_origins = compute_rf_exec_origins(
        program,
        uses_exec,
        efem_entry_exec,
        &all_active,
        &hi_all_active,
    );
    let uses_subgroup_ballot = wave_decision || dpp_ballot || int_mask.ballot;
    let uses_quad_any = fragment_exec_classes.as_ref().is_some_and(|classes| {
        program_uses_quad_any(program, &types, &mask_high, &const_u32, &live, classes)
            || fragment_image_or_sbuf_uses_quad_any(
                program,
                uses_exec,
                efem_entry_exec,
                uses_subgroup_ballot,
                &all_active,
                &hi_all_active,
                &wqm,
                &lane_varying,
                &static_sampler_sites,
                &static_sampler_groups,
                &rf_exec_origins,
                classes,
            )
    });
    if uses_quad_any {
        u32_bits.push(SCOPE_SUBGROUP);
    }
    let uses_quad_readfirstlane = stage == Stage::Fragment
        && program_has_fragment_readfirstlane_quad(program, &wqm, fragment_exec_classes.as_ref());
    if uses_quad_readfirstlane {
        u32_bits.extend(0..4);
    }
    let needs_helper_inv = stage == Stage::Fragment
        && (options.helper_lane_policy() == HelperLanePolicy::Approximate
            || efem_entry_exec
            || wave_reduce.needs_helper_inv()
            || program_has_fragment_readfirstlane(program)
            || needs_fragment_helper_invocation(program, &int_mask, &types, &mask_high));
    if keeps_old {
        // A VGPR read before it is written has no defined value, and neither
        // does VCC. Their old values matter only where EXEC masks a write or
        // where a DPP keeps the old destination, and any value is as wrong as
        // the hardware's, so they get an OpUndef instead of an undefined id. A
        // GPR that `io` binds to a thread id, graphics input, or push/group
        // input is already defined.
        for (reg, value) in &program.inputs {
            if is_exec_reg(*reg) || is_vcc_reg(*reg) || matches!(reg, Reg::V(_)) {
                values.insert(*value);
            }
        }
    }
    let mut scratch_undef_sgprs: std::collections::HashSet<Value> =
        std::collections::HashSet::new();
    if let Some(n) = io.initialized_sgprs {
        let is_live_entry_phi_input = |reg: Reg| {
            plan.entry_preheader
                && program.blocks[0]
                    .phis
                    .iter()
                    .any(|phi| phi.reg == reg && live.contains(&phi.value))
        };
        for &(reg, value) in &program.inputs {
            let Reg::S(code) = reg else { continue };
            if code >= crate::ir::VCC {
                continue;
            }
            if !(live.contains(&value) || is_live_entry_phi_input(reg)) {
                continue;
            }
            let is_bound = sgprs.iter().any(|&(_, v, _)| v == value)
                || thread_ids.iter().any(|&(v, _)| v == value)
                || group_ids.iter().any(|&(v, _)| v == value)
                || io.inputs.iter().any(|&(v, _)| v == value);
            if is_bound {
                continue;
            }
            if code < n {
                let offset = program
                    .blocks
                    .iter()
                    .flat_map(|b| &b.insts)
                    .find(|inst| inst.reads.iter().any(|&(r, v)| r == reg && v == value))
                    .map_or(program.blocks[0].offset, |inst| inst.machine.offset);
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "undefined sgpr input",
                });
            }
            scratch_undef_sgprs.insert(value);
            values.insert(value);
        }
    }

    Ok(PreparedStage {
        rtz_interp_p2,
        wait_loads,
        bvh_mode: options.bvh_mode(),
        bvh_address_mode: options.bvh_address_mode(),
        bvh_float_mode: options.bvh_float_mode(),
        bvh_spec,
        bvh_telemetry_members,
        bvh_ray_samples,
        bvh_call_limit,
        bvh_loop_limit,
        bvh_loop_bound,
        loop_limit,
        loop_bound,
        hw_ftz32,
        helper_inline_policy: options.helper_inline_policy(),
        helper_lane_policy: options.helper_lane_policy(),
        stage,
        uses_lds,
        uses_addtid,
        uses_ds_shuffle,
        uses_permlane,
        uses_writelane,
        uses_shuffle,
        uses_dpp_shuffle,
        dpp_ballot,
        dpp_quad,
        uses_wave_reduction,
        wave_reduce,
        lds_dwords,
        plan,
        uses_exec,
        split_wave64_exec,
        efem_entry_exec,
        uses_quad_any,
        uses_quad_readfirstlane,
        keeps_old,
        int_mask,
        wqm,
        mask_high,
        live,
        half_live,
        graphics,
        is_mesh,
        mesh_wave_state,
        wave_decision,
        mesh_plan,
        uses_runtime_format,
        packed_float,
        lane_varying,
        rf_exec_origins,
        u32_bits,
        f32_bits,
        u64_bits,
        thread_ids,
        group_ids,
        sgprs,
        static_sampler_groups,
        static_sampler_sites,
        push_members,
        root_views,
        root_ptrs,
        vgpr_lane_ptrs,
        dead_ptr_arms,
        pc_rel,
        const_u32,
        scalar_const_u32,
        uses_runtime_add_tid,
        uses_lane_id,
        scratch_dwords,
        unlaunched_masks,
        dpp_exists,
        helper_faithful,
        fragment_exec_classes,
        needs_helper_inv,
        uses_f64,
        uses_dot,
        f64_bits,
        movrel_vgprs,
        movrel_regs,
        values,
        scratch_undef_sgprs,
        types,
    })
}

fn compute_rf_exec_origins(
    program: &Program,
    uses_exec: bool,
    efem_entry_exec: bool,
    all_active: &std::collections::HashSet<Value>,
    hi_all_active: &std::collections::HashSet<Value>,
) -> HashMap<Value, RfExecOrigin> {
    let mut origins: HashMap<Value, RfExecOrigin> = HashMap::new();
    if !uses_exec {
        return origins;
    }
    for block in &program.blocks {
        for inst in &block.insts {
            if inst.name() != "v_readfirstlane_b32" {
                continue;
            }
            if !efem_entry_exec
                && exec_is_all_active(program, inst, uses_exec, all_active, hi_all_active)
            {
                continue;
            }
            let Some(lo) = inst.read(Reg::S(crate::ir::EXEC)) else {
                continue;
            };
            let hi = program
                .wave64
                .then(|| inst.read(Reg::S(crate::ir::EXEC + 1)))
                .flatten();
            for &(reg, dst) in &inst.writes {
                if matches!(reg, Reg::S(_)) && !is_exec_reg(reg) {
                    origins.insert(dst, RfExecOrigin::Site(lo, hi));
                }
            }
        }
    }
    if origins.is_empty() {
        return origins;
    }
    let merge = |a: Option<RfExecOrigin>, b: Option<RfExecOrigin>| -> Option<RfExecOrigin> {
        match (a, b) {
            (None, x) | (x, None) => x,
            (Some(x), Some(y)) if x == y => Some(x),
            _ => Some(RfExecOrigin::Ambiguous),
        }
    };
    let mut changed = true;
    while changed {
        changed = false;
        for block in &program.blocks {
            for phi in &block.phis {
                if !matches!(phi.reg, Reg::S(_)) || is_exec_reg(phi.reg) {
                    continue;
                }
                let mut any_some = false;
                let mut any_none = false;
                let mut combined: Option<RfExecOrigin> = None;
                for &arg in &phi.args {
                    if arg == phi.value {
                        continue;
                    }
                    match origins.get(&arg).copied() {
                        Some(o) => {
                            any_some = true;
                            combined = merge(combined, Some(o));
                        }
                        None => any_none = true,
                    }
                }
                let next = if any_some && any_none {
                    Some(RfExecOrigin::Ambiguous)
                } else {
                    combined
                };
                if let Some(o) = next
                    && origins.get(&phi.value).copied() != Some(o)
                {
                    origins.insert(phi.value, o);
                    changed = true;
                }
            }
            for inst in &block.insts {
                if inst.name() == "v_readfirstlane_b32"
                    || !matches!(
                        inst.fields,
                        Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }
                    )
                {
                    continue;
                }
                let mut combined: Option<RfExecOrigin> = None;
                for &(r, v) in &inst.reads {
                    if matches!(r, Reg::S(_)) && !is_exec_reg(r) {
                        combined = merge(combined, origins.get(&v).copied());
                    }
                }
                let Some(o) = combined else {
                    continue;
                };
                for &(reg, dst) in &inst.writes {
                    if matches!(reg, Reg::S(_))
                        && !is_exec_reg(reg)
                        && origins.get(&dst).copied() != Some(o)
                    {
                        origins.insert(dst, o);
                        changed = true;
                    }
                }
            }
        }
    }
    origins
}

#[allow(clippy::too_many_arguments)]
fn fragment_image_or_sbuf_uses_quad_any(
    program: &Program,
    uses_exec: bool,
    efem_entry_exec: bool,
    uses_subgroup_ballot: bool,
    all_active: &std::collections::HashSet<Value>,
    hi_all_active: &std::collections::HashSet<Value>,
    wqm: &WqmState,
    lane_varying: &std::collections::HashSet<Value>,
    static_sampler_sites: &BTreeMap<(usize, usize), (usize, u32)>,
    static_sampler_groups: &BTreeMap<u8, (usize, u32)>,
    rf_exec_origins: &HashMap<Value, RfExecOrigin>,
    classes: &FragmentExecClasses,
) -> bool {
    let class_is_unsafe = |lo: Option<Value>, hi: Option<Value>| -> bool {
        let cls = match (lo, hi) {
            (Some(lo), Some(hi)) if program.wave64 => {
                super::wave::combine_exec_classes(classes.class_of(lo), classes.class_of(hi))
            }
            (Some(lo), _) => classes.class_of(lo),
            (None, _) => ExecClass::Unsafe,
        };
        !matches!(cls, ExecClass::HelperOff | ExecClass::WqmWide)
    };
    let op_is_uniform = |site: (usize, usize), inst: &Inst, op: &Operand, is_sampler: bool| {
        match *op {
            Operand::Scalar { code, dwords: 4 }
                if is_sampler
                    && (static_sampler_sites.contains_key(&site)
                        || static_sampler_groups.contains_key(&code)) =>
            {
                true
            }
            Operand::Scalar { code, dwords } => (0..dwords).all(|i| {
                code.checked_add(i)
                    .and_then(|c| inst.read(Reg::S(c)))
                    .is_some_and(|v| !lane_varying.contains(&v))
            }),
            _ => false,
        }
    };
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            if uses_exec
                && uses_subgroup_ballot
                && buffer_load_dwords(inst.name()) != 0
                && let Fields::Smem {
                    base: Operand::Scalar { code, .. },
                    soffset,
                    ..
                } = &inst.fields
            {
                for i in 0..3u8 {
                    if let Some(c) = code.checked_add(i)
                        && let Some(val) = inst.read(Reg::S(c))
                        && let Some(&RfExecOrigin::Site(lo, hi)) = rf_exec_origins.get(&val)
                        && class_is_unsafe(Some(lo), hi)
                    {
                        return true;
                    }
                }
                if let Operand::Scalar { code, .. } = *soffset
                    && code != crate::gfx10::NULL
                    && let Some(val) = inst.read(Reg::S(code))
                    && let Some(&RfExecOrigin::Site(lo, hi)) = rf_exec_origins.get(&val)
                    && class_is_unsafe(Some(lo), hi)
                {
                    return true;
                }
            }
            let Some(mimg) = parse_mimg(inst.name()) else {
                continue;
            };
            if !matches!(
                mimg,
                MimgOp::Load { .. }
                    | MimgOp::GetResinfo
                    | MimgOp::GetLod
                    | MimgOp::Sample(_)
                    | MimgOp::Gather4(_)
            ) {
                continue;
            }
            let img_all_active = (!uses_exec && !efem_entry_exec)
                || (efem_entry_exec
                    && uses_exec
                    && inst
                        .read(Reg::S(crate::ir::EXEC))
                        .is_some_and(|v| wqm.exact.contains(&v))
                    && exec_is_all_active(program, inst, uses_exec, all_active, hi_all_active));
            if img_all_active {
                continue;
            }
            let Fields::Image { rsrc, sampler, .. } = &inst.fields else {
                continue;
            };
            let site = (bi, ii);
            let uniform_desc = op_is_uniform(site, inst, rsrc, false)
                && sampler
                    .as_ref()
                    .is_none_or(|s| op_is_uniform(site, inst, s, true));
            let use_implicit = matches!(mimg, MimgOp::GetLod)
                || matches!(
                    mimg,
                    MimgOp::Sample(m) | MimgOp::Gather4(m) if m.is_implicit_lod()
                );
            if !uniform_desc && use_implicit {
                return true;
            }
            if uniform_desc && uses_subgroup_ballot {
                let lo = inst.read(Reg::S(crate::ir::EXEC));
                let hi = program
                    .wave64
                    .then(|| inst.read(Reg::S(crate::ir::EXEC + 1)))
                    .flatten();
                if class_is_unsafe(lo, hi) {
                    return true;
                }
            }
        }
    }
    false
}

fn program_uses_quad_any(
    program: &Program,
    types: &HashMap<Value, Ty>,
    mask_high: &std::collections::HashSet<Value>,
    const_u32: &HashMap<Value, u32>,
    live: &std::collections::HashSet<Value>,
    classes: &FragmentExecClasses,
) -> bool {
    let cmp_fold_const = |inst: &Inst, operand: &Operand| -> Option<(u32, u32)> {
        crate::spirv::wide::inline_int64(operand).or_else(|| match *operand {
            Operand::Literal(bits) => Some((bits, 0)),
            Operand::Scalar { code: 125, .. } => Some((0, 0)),
            Operand::Scalar { code, dwords: 2 }
                if code % 2 == 0 && !is_exec_reg(Reg::S(code)) && !is_vcc_reg(Reg::S(code)) =>
            {
                let lo = inst
                    .read(Reg::S(code))
                    .and_then(|v| const_u32.get(&v).copied())?;
                let hi = code
                    .checked_add(1)
                    .and_then(|c| inst.read(Reg::S(c)))
                    .and_then(|v| const_u32.get(&v).copied())?;
                Some((lo, hi))
            }
            _ => None,
        })
    };
    program.blocks.iter().any(|block| {
        let branch_quad = block
            .insts
            .iter()
            .rev()
            .find(|inst| inst.name().starts_with("s_cbranch_"))
            .and_then(|branch| match branch.name() {
                "s_cbranch_execz" | "s_cbranch_execnz" => branch.read(Reg::S(crate::ir::EXEC)),
                "s_cbranch_vccz" | "s_cbranch_vccnz" => branch.read(Reg::S(crate::ir::VCC)),
                _ => None,
            })
            .is_some_and(|v| {
                !matches!(
                    classes.class_of(v),
                    ExecClass::HelperOff | ExecClass::WqmWide
                )
            });
        if branch_quad {
            return true;
        }
        block.insts.iter().any(|inst| {
            if super::super::exec::inst_checks_mask_scc(inst, program, types, mask_high)
                && inst
                    .writes
                    .iter()
                    .find(|(reg, _)| *reg == Reg::Scc)
                    .is_some_and(|&(_, scc)| live.contains(&scc))
                && super::wave::mask_scc_exec_class(inst, program.wave64, classes)
                    == ExecClass::Unsafe
            {
                return true;
            }
            if matches!(inst.name(), "s_cmp_eq_u64" | "s_cmp_lg_u64") {
                let sources = operands(inst);
                if sources.len() >= 2 {
                    for idx in 0..2 {
                        let Operand::Scalar { code, dwords: 2 } = sources[idx] else {
                            continue;
                        };
                        if code % 2 != 0
                            || code == crate::ir::EXEC + 1
                            || code == crate::ir::VCC + 1
                        {
                            continue;
                        }
                        let Some(lo_val) = inst.read(Reg::S(code)) else {
                            continue;
                        };
                        let Some(hi_val) = code.checked_add(1).and_then(|c| inst.read(Reg::S(c)))
                        else {
                            continue;
                        };
                        let ty_of = |v| types.get(&v).copied().unwrap_or(Ty::U32);
                        let is_mask = ty_of(lo_val) == Ty::Bool
                            || is_exec_reg(Reg::S(code))
                            || (program.wave64 && ty_of(hi_val) == Ty::Bool);
                        if !is_mask {
                            continue;
                        }
                        if let Some((c_lo, c_hi)) = cmp_fold_const(inst, &sources[1 - idx]) {
                            if c_lo == u32::MAX && c_hi == u32::MAX {
                                return true;
                            }
                            if c_lo == 0 && c_hi == 0 {
                                let cls = if program.wave64 {
                                    super::wave::combine_exec_classes(
                                        classes.class_of(lo_val),
                                        classes.class_of(hi_val),
                                    )
                                } else {
                                    classes.class_of(lo_val)
                                };
                                if cls == ExecClass::Unsafe {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
            false
        })
    })
}

fn collect_movrel_plan(program: &Program) -> (Option<u32>, [bool; 256]) {
    let mut min_base: Option<u8> = None;
    for block in &program.blocks {
        for inst in &block.insts {
            let name = inst.name();
            if name == "v_movrels_b32"
                && let Fields::Valu(v) = &inst.fields
                && let Some(Operand::Vector { reg, .. }) = v.src.first()
            {
                min_base = Some(min_base.map_or(*reg, |m| m.min(*reg)));
            } else if name == "v_movreld_b32"
                && let Fields::Valu(v) = &inst.fields
                && let Some(Operand::Vector { reg, .. }) = v.dst
            {
                min_base = Some(min_base.map_or(reg, |m| m.min(reg)));
            }
        }
    }
    let Some(min_b) = min_base else {
        return (None, [false; 256]);
    };
    if program.vgprs == 0 || program.vgprs > 256 || u16::from(min_b) >= program.vgprs {
        return (None, [false; 256]);
    }
    let vgprs = u32::from(program.vgprs);
    let mut regs = [false; 256];
    regs[0] = true;
    for reg in &mut regs[usize::from(min_b)..vgprs as usize] {
        *reg = true;
    }
    (Some(vgprs), regs)
}

/// Resolve whether entry-point-wide SPIR-V `DenormFlushToZero 32` can be emitted.
///
/// Per AMD RDNA2 ISA §3.12 / Table 6 ("Float Mode Values"):
/// - **Legacy always-FTZ ops** (`alu::uses_flush_denormal`: `v_mul_legacy_f32`,
///   `v_fma_legacy_f32`, `v_fmac_legacy_f32`, `v_mad_f32`, `v_madmk_f32`,
///   `v_madak_f32`, `v_mac_f32`, `v_rcp_f32`, `v_rcp_iflag_f32`) flush f32
///   denormal inputs and outputs to signed zero regardless of
///   `MODE.FP_DENORM[1:0]`. These are exact under `DenormFlushToZero 32` as
///   far as the device flushes operands: the zero tests of the legacy
///   instructions are float compares, which rely on it.
/// - **Standard f32 ALU & transcendental ops** (`v_add_f32`, `v_sub_f32`,
///   `v_subrev_f32`, `v_mul_f32`, `v_div_f32`, `v_fma_f32`, `v_fmaak_f32`,
///   `v_fmamk_f32`, `v_fmac_f32`, `v_fma_mix_f32`, `v_min_f32`, `v_max_f32`,
///   `v_min3_f32`, `v_max3_f32`, `v_sqrt_f32`, `v_rsq_f32`, `v_rsqrt_f32`,
///   `v_exp_f32`, `v_log_f32`, `v_sin_f32`, `v_cos_f32`, `v_floor_f32`,
///   `v_ceil_f32`, `v_trunc_f32`, `v_rndne_f32`, `v_fract_f32`, `v_cube*_f32`,
///   `v_cmp*_f32`, `v_cvt_f32_{u32,i32,ubyte*}`, `v_cvt_{u32,i32,flr_i32,rpi_i32,pk_u8}_f32`)
///   obey `MODE.FP_DENORM[1:0]`; opting into `HardwareFtz32` asserts an FTZ32
///   launch mode (default Vulkan 1.3 without `DenormPreserve` already permits
///   flushing). The guards of the roots and of the logarithm take a denormal
///   operand as zero in either mode (`alu/transcendental.rs`).
/// - **Pure integer bit-manipulation ops** (`v_med3_f32`, `v_cvt_f32_f16`,
///   `v_cvt_f16_f32`, `v_cvt_pkrtz_f16_f32`, `v_pack_b32_f16`,
///   `v_frexp_mant_f32`, `v_frexp_exp_i32_f32`, and `v_ldexp_f32` with
///   `omod == 0`) are unaffected by `DenormFlushToZero 32` (`half_to_f32`'s
///   subnormal path scales by `2^-24`, which is well above f32
///   `MIN_NORMAL = 2^-126`; `v_frexp_mant_f32` outputs normalized `[0.5, 1)`
///   or passes through `0`/`±Inf`/`NaN`, so even with `omod != 0` its post
///   `OpFMul` never sees or produces a subnormal; `v_frexp_exp_i32_f32` outputs
///   `u32`).
/// - **Forced `Software` fallback:**
///   - No `flush_denormal` ops in the program (avoid unnecessary mode/cap).
///   - Software BVH helper emitted (including `BvhFloatMode::NativeFloatPreserve`,
///     since RFC 0017 §5.6 / D7 requires exact IEEE denormal/signed-zero rules).
///   - `s_denorm_mode` or `s_setreg*` touching `MODE.FP_DENORM` (bits `[7:4]` of
///     `hwRegId == 1`).
///   - `f64` ops (`is_f64_op`, including `v_cvt_f32_f64` / `v_cvt_f64_f32`).
///   - `v_ldexp_f32` with `omod != 0` (`apply_valu_post` emits `OpFMul` by
///     `2.0`/`4.0`/`0.5`, which is subject to FTZ on subnormal `ldexp` results).
///   - `v_cmp_class_f32` / `v_cmpx_class_f32` unless the mask is a known constant
///     that cannot tell a denormal from a zero ([`class_mask_ignores_flush`]).
///   - Explicitly denormal-sensitive or subnormal-preserving f32 ops:
///     `v_div_scale_f32`, `v_div_fmas_f32`, `v_div_fixup_f32`.
fn resolve_hw_ftz32(program: &Program, requested: F32DenormMode, has_bvh_helper: bool) -> bool {
    if requested != F32DenormMode::HardwareFtz32 || has_bvh_helper {
        return false;
    }
    let mut has_flush_op = false;
    let mut constants = None;
    for block in &program.blocks {
        for inst in &block.insts {
            let name = inst.name();
            if name == "s_denorm_mode" {
                return false;
            }
            if matches!(name, "s_setreg_b32" | "s_setreg_imm32_b32")
                && let Fields::Sop { imm: Some(imm), .. } = &inst.fields
            {
                let id = u32::from(imm & 0x3F);
                let offset = u32::from((imm >> 6) & 0x1F);
                let size = u32::from((imm >> 11) & 0x1F) + 1;
                // MODE (hwRegId == 1) FP_DENORM occupies bits [7:4].
                if id == 1 && offset < 8 && offset + size > 4 {
                    return false;
                }
            }
            if is_f64_op(name)
                || (name == "v_ldexp_f32" && matches!(&inst.fields, Fields::Valu(v) if v.omod != 0))
                || matches!(
                    name,
                    "v_div_scale_f32" | "v_div_fmas_f32" | "v_div_fixup_f32"
                )
            {
                return false;
            }
            if matches!(name, "v_cmp_class_f32" | "v_cmpx_class_f32") {
                let constants = constants
                    .get_or_insert_with(|| collect_const_u32(program, program_uses_exec(program)));
                if !class_mask_ignores_flush(program, inst, constants) {
                    return false;
                }
            }
            has_flush_op |= alu::uses_flush_denormal(name);
        }
    }
    has_flush_op
}

/// Whether a `v_cmp[x]_class_f32` gives the same answer whether or not its input was flushed.
///
/// Flushing turns a denormal into a zero and nothing else, and SPIR-V does not say which
/// zero. The class test itself reads the input's bits, so its answer cannot change when the
/// mask is a known constant whose bits 4 to 7 (-denormal, -zero, +zero, +denormal; RDNA2
/// `V_CMP_CLASS_F32`) are all set or all clear. NaN, infinity and "finite" tests are such
/// masks. A test for zeros alone or for denormals alone is not, and keeps the software path.
///
/// The mask is known when it is written in the instruction, comes from scalar constant
/// propagation, or comes from a `v_mov_b32` of a constant under the same `EXEC` value as the
/// compare, which every lane the compare reads has then executed.
fn class_mask_ignores_flush(
    program: &Program,
    inst: &Inst,
    constants: &std::collections::HashMap<Value, u32>,
) -> bool {
    const DENORMAL_AND_ZERO: u32 = 0xF0;
    let Fields::Valu(compare) = &inst.fields else {
        return false;
    };
    // SDWA could make the compare read a part of the mask register only.
    if compare.sdwa.is_some() {
        return false;
    }
    let mask = compare.src.get(1).and_then(|&operand| {
        inline_bits(&operand).or_else(|| match operand {
            Operand::Scalar { code, dwords: 1 } => inst
                .read(Reg::S(code))
                .and_then(|value| constants.get(&value).copied()),
            Operand::Vector { reg, dwords: 1 } => {
                let value = inst.read(Reg::V(reg))?;
                let def = program
                    .blocks
                    .iter()
                    .flat_map(|block| &block.insts)
                    .find(|def| def.writes.iter().any(|&(_, written)| written == value))?;
                let Fields::Valu(mov) = &def.fields else {
                    return None;
                };
                let same_exec = [crate::ir::EXEC, crate::ir::EXEC + 1]
                    .iter()
                    .all(|&code| def.read(Reg::S(code)) == inst.read(Reg::S(code)));
                (def.name() == "v_mov_b32"
                    && same_exec
                    && crate::spirv::half_live::valu_no_mods_no_dpp(mov))
                .then(|| mov.src.first().and_then(inline_bits))
                .flatten()
            }
            _ => None,
        })
    });
    mask.is_some_and(|mask| matches!(mask & DENORMAL_AND_ZERO, 0 | DENORMAL_AND_ZERO))
}

#[cfg(test)]
mod hw_ftz_tests {
    use super::*;

    fn prog_from_words(words: &[u32]) -> Program {
        let mut bytes = Vec::with_capacity((words.len() + 1) * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes.extend_from_slice(&0xBF81_0000u32.to_le_bytes()); // s_endpgm
        crate::ir::build(&bytes, false, 8).expect("decode test program")
    }

    #[test]
    fn resolve_hw_ftz32_fallback_rules() {
        let legacy = prog_from_words(&[0x0E00_0501]); // v_mul_legacy_f32 v0, v1, v2
        assert_eq!(legacy.blocks[0].insts[0].name(), "v_mul_legacy_f32");
        assert!(!resolve_hw_ftz32(&legacy, F32DenormMode::Software, false));
        assert!(resolve_hw_ftz32(
            &legacy,
            F32DenormMode::HardwareFtz32,
            false
        ));
        assert!(!resolve_hw_ftz32(
            &legacy,
            F32DenormMode::HardwareFtz32,
            true
        ));

        let no_legacy = prog_from_words(&[0x1006_0501]); // v_mul_f32 v3, v1, v2
        assert!(!resolve_hw_ftz32(
            &no_legacy,
            F32DenormMode::HardwareFtz32,
            false
        ));

        let allowed_cases: &[(&str, &[u32])] = &[
            ("v_ldexp_f32", &[0x0E00_0501, 0xD762_0004, 0x0000_0503]),
            ("v_frexp_mant_f32", &[0x0E00_0501, 0x7E04_8101]),
            ("v_frexp_exp_i32_f32", &[0x0E00_0501, 0x7E04_7F01]),
        ];
        for &(expected_name, words) in allowed_cases {
            let p = prog_from_words(words);
            assert!(
                p.blocks[0].insts.iter().any(|i| i.name() == expected_name),
                "expected decoded opcode {expected_name}, got {:?}",
                p.blocks[0]
                    .insts
                    .iter()
                    .map(|i| i.name())
                    .collect::<Vec<_>>()
            );
            assert!(
                resolve_hw_ftz32(&p, F32DenormMode::HardwareFtz32, false),
                "expected HardwareFtz32 allowed for {expected_name}"
            );
        }

        let cases: &[(&str, &[u32])] = &[
            ("s_denorm_mode", &[0x0E00_0501, 0xBFA5_0000]),
            ("v_ldexp_f32", &[0x0E00_0501, 0xD762_0004, 0x0800_0503]), // omod=1 (*2.0)
            ("v_ldexp_f32", &[0x0E00_0501, 0xD762_0004, 0x1000_0503]), // omod=2 (*4.0)
            ("v_ldexp_f32", &[0x0E00_0501, 0xD762_0004, 0x1800_0503]), // omod=3 (*0.5)
            ("v_cmp_class_f32", &[0x0E00_0501, 0x7D10_0501]),
            ("v_cmpx_class_f32", &[0x0E00_0501, 0x7D30_0501]),
            ("v_div_fixup_f32", &[0x0E00_0501, 0xD55F_0000, 0x040E_0501]),
            ("v_div_scale_f32", &[0x0E00_0501, 0xD56D_0000, 0x040E_0501]),
            ("v_div_fmas_f32", &[0x0E00_0501, 0xD56F_0000, 0x040E_0501]),
            ("v_add_f64", &[0x0E00_0501, 0xD564_0000, 0x0002_0902]),
            ("v_cvt_f32_f64", &[0x0E00_0501, 0x7E00_1F02]),
        ];
        for &(expected_name, words) in cases {
            let p = prog_from_words(words);
            assert!(
                p.blocks[0].insts.iter().any(|i| i.name() == expected_name),
                "expected decoded opcode {expected_name}, got {:?}",
                p.blocks[0]
                    .insts
                    .iter()
                    .map(|i| i.name())
                    .collect::<Vec<_>>()
            );
            assert!(
                !resolve_hw_ftz32(&p, F32DenormMode::HardwareFtz32, false),
                "expected Software fallback for {expected_name}"
            );
        }

        // A class compare passes only with a mask known to be blind to flushing. The first
        // word is a `v_mul_legacy_f32`, so that there is something to flush.
        let class = |words: &[u32]| {
            let p = prog_from_words(&[&[0x0E00_0501][..], words].concat());
            resolve_hw_ftz32(&p, F32DenormMode::HardwareFtz32, false)
        };
        let finite = 0x1F8;
        // v_mov_b32 v2, finite; v_cmpx_class_f32 exec, v1, v2
        assert!(class(&[0x7E04_02FF, finite, 0x7D30_0501]));
        // The mask is an input: not known.
        assert!(!class(&[0x7D10_0501]));
        // v_mov_b32 v2 from s3, an input: not known.
        assert!(!class(&[0x7E04_0203, 0x7D10_0501]));
        // EXEC changes between the move and the compare: a lane could read an older mask.
        assert!(!class(&[0x7E04_02FF, finite, 0xBEFE_0303, 0x7D10_0501]));

        // `s_setreg_imm32_b32` touching MODE (id=1) FP_DENORM (offset=4, size=2 -> imm=(1<<11)|(4<<6)|1).
        let p_denorm = prog_from_words(&[
            0x0E00_0501,
            0xBA80_0000 | (1 << 11) | (4 << 6) | 1,
            0x0000_0000,
        ]);
        assert_eq!(p_denorm.blocks[0].insts[1].name(), "s_setreg_imm32_b32");
        assert!(!resolve_hw_ftz32(
            &p_denorm,
            F32DenormMode::HardwareFtz32,
            false
        ));

        // `s_setreg_imm32_b32` touching MODE FP_ROUND[3:2] (offset=2, size=2) does NOT touch FP_DENORM[7:4].
        let p_round = prog_from_words(&[
            0x0E00_0501,
            0xBA80_0000 | (1 << 11) | (2 << 6) | 1,
            0x0000_0000,
        ]);
        assert_eq!(p_round.blocks[0].insts[1].name(), "s_setreg_imm32_b32");
        assert!(resolve_hw_ftz32(
            &p_round,
            F32DenormMode::HardwareFtz32,
            false
        ));
    }
}
