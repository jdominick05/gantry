//! Mesh stage plan (MeshPlan): validation, export planning, and literal collection.
use super::*;

/// The program's mesh facts, read once before any id is reserved.
pub(in crate::spirv::emit_stage) struct MeshPlan {
    pub(super) shape: MeshShape,
    /// The program's wave width (64 for wave64, else 32): the width of the
    /// virtual waves of section 5.2, or of the real ones in wave-state mode.
    pub(super) wave: u32,
    /// Wave-state mode (section 5.2): the waves are the device's subgroups.
    pub(super) wave_state: bool,
    /// The join block of the multi-wave form (section 5.4): the merge of the
    /// guard that selects the one sending wave. `None` for a group of one wave.
    pub(super) join: Option<usize>,
    /// The elected thread index of the late form (#362): the constant the
    /// guard's thread index is compared equal to, whose wave alone sends.
    /// `None` for the entry-elected and one-wave forms.
    late_elected: Option<u32>,
    /// The arm primitive export of the late form, as `(block, inst index)`:
    /// the one single-dword `exp prim` between the send and the join, whose
    /// word is snapshotted in the sending wave and replayed at the join.
    pub(super) late_arm_prim: Option<(usize, usize)>,
    /// The B-form arm block (#378): when the send block `S` ends in a
    /// wave-uniform branch, `Some(B)` is the block between `S` and the join
    /// holding the arm exports and the one `s_barrier` that is dropped.
    /// `None` is #362's send-block form, whose words are unchanged.
    pub(super) late_arm_block: Option<usize>,
    /// The dropped arm barrier of the B form, as `(block, inst index)`:
    /// keyed to the accepted B-form late join, and the only barrier
    /// `MeshPlan::build` does not require to be on every path.
    late_arm_barrier: Option<(usize, usize)>,
    /// The vertex output arrays and channel enables the program writes, one
    /// helper function each.
    pub(super) stores: BTreeSet<(VertexOut, u8)>,
    pub(super) params: BTreeSet<u8>,
    /// The caller's half rows (RFC 0015), and whether any export writes one:
    /// the module then needs the exact f16 widening's literals.
    pub(super) widths: ParamWidths,
    uses_half_export: bool,
    /// Per-slot `(write_count, any_partial_mask)` for `exp pos1..pos3`.
    pub(super) pos_slot_writes: [(usize, bool); 3],
    /// Summary of active `pos1..pos3` built-ins for slots targeted by at least one `exp`.
    pub(super) pos_summary: ActivePosOutputs,
    /// Whether `init_fn` must zero-initialize `position_block` aux members.
    pub(super) has_pos_aux_init: bool,
    /// `Input::MeshGroup`'s value, and `Input::MergedWaveInfo`'s.
    group: Option<Value>,
    wave_info: Option<Value>,
}

impl MeshPlan {
    /// Check the shape and the program against RFC 0014 sections 5 and 6 and
    /// collect what the module declares. `plan_entry_preheader` is whether the
    /// planner put a loop around block 0, and `in_loop_body[b]` whether block
    /// `b` is in some loop's body (`cfg::Plan::loops`) — a barrier there runs
    /// a wave-dependent number of times and is refused in a group of several
    /// waves (section 5.9).
    pub(in crate::spirv::emit_stage) fn build(
        program: &Program,
        io: &Io,
        shape: MeshShape,
        entry_preheader: bool,
        widths: &ParamWidths,
        wave_state: bool,
        in_loop_body: &[bool],
    ) -> Result<Self, ShaderError> {
        if shape.topology != MeshTopology::Triangles {
            return err(0, "mesh output topology");
        }
        let wave = if program.wave64 { 64 } else { 32 };
        if shape.group_size == 0
            || shape.group_size > MESH_LIMIT
            || (wave_state && shape.group_size % wave != 0)
        {
            return err(0, "mesh group size");
        }
        for count in [shape.max_vertices, shape.max_primitives] {
            if count == 0 || count > MESH_LIMIT {
                return err(0, "mesh output counts");
            }
        }
        if io
            .exports
            .iter()
            .any(|e| matches!(e.target, Target::PrimitiveParam { .. }))
        {
            return err(0, "mesh per-primitive attribute");
        }
        let (mut group, mut wave_info) = (None, None);
        for &(value, input) in &io.inputs {
            match input {
                Input::MeshGroup => group = Some(value),
                Input::MergedWaveInfo => wave_info = Some(value),
                _ => {}
            }
        }
        if let Some(pos) = widths.position_outputs() {
            pos.validate(true)?;
        }
        widths.validate_half_masks()?;
        let mut plan = Self {
            shape,
            wave,
            wave_state,
            join: None,
            late_elected: None,
            late_arm_prim: None,
            late_arm_block: None,
            late_arm_barrier: None,
            stores: BTreeSet::new(),
            params: BTreeSet::new(),
            widths: widths.clone(),
            uses_half_export: false,
            pos_slot_writes: [(0, false); 3],
            pos_summary: ActivePosOutputs::default(),
            has_pos_aux_init: false,
            group,
            wave_info,
        };
        // `check_wave_info_use` sees direct reads only: a phi that merges the
        // raw register would hide one.
        if let Some(info) = plan.wave_info
            && program
                .blocks
                .iter()
                .any(|b| b.phis.iter().any(|p| p.args.contains(&info)))
        {
            return err(0, "mesh wave info field");
        }
        let mut sends = Vec::new();
        let mut barriers = Vec::new();
        // Split rows some plain export writes dwords 2/3 of (#363).
        let mut split_written: BTreeSet<u8> = BTreeSet::new();
        let mut loc_owner: BTreeMap<u8, (u8, u8)> = BTreeMap::new();
        for (bi, block) in program.blocks.iter().enumerate() {
            for (ii, inst) in block.insts.iter().enumerate() {
                let (name, off) = (inst.name(), inst.machine.offset);
                if let Some(wave_info) = plan.wave_info
                    && inst.reads.iter().any(|&(_, v)| v == wave_info)
                {
                    check_wave_info_use(inst)?;
                }
                match name {
                    "s_barrier" => barriers.push((bi, ii, off)),
                    "s_sendmsg" | "s_sendmsghalt" => {
                        let Fields::Sopp { imm } = inst.fields else {
                            return err(off, "mesh message");
                        };
                        if name != "s_sendmsg" || imm != 9 {
                            return err(off, "mesh message");
                        }
                        sends.push((bi, ii));
                    }
                    "exp" => {
                        let Fields::Exp {
                            target, src, compr, ..
                        } = inst.fields
                        else {
                            return err(off, "exp");
                        };
                        let kind = export_kind(target, off, widths.position_outputs())?;
                        let enabled = src.map(|s| s.is_some());
                        match kind {
                            ExportKind::Primitive => {
                                if compr {
                                    return err(off, "mesh compressed export");
                                }
                                if enabled != [true, false, false, false] {
                                    return err(off, "mesh export target");
                                }
                            }
                            ExportKind::Vertex(VertexOut::Position) => {
                                if compr {
                                    return err(off, "mesh compressed export");
                                }
                                let en = (0..4).fold(0u8, |m, c| m | u8::from(enabled[c]) << c);
                                plan.stores.insert((VertexOut::Position, en));
                            }
                            ExportKind::Vertex(VertexOut::PosAux(slot)) => {
                                if compr {
                                    return err(off, "mesh compressed export");
                                }
                                let en = (0..4).fold(0u8, |m, c| m | u8::from(enabled[c]) << c);
                                let entry = &mut plan.pos_slot_writes[usize::from(slot - 1)];
                                entry.0 += 1;
                                entry.1 |= en != 0xF;
                                plan.stores.insert((VertexOut::PosAux(slot), en));
                            }
                            ExportKind::Vertex(VertexOut::Param(row)) => {
                                let p = plan_param_export(
                                    widths,
                                    &mut loc_owner,
                                    &mut split_written,
                                    row,
                                    &src,
                                    compr,
                                    "mesh compressed export",
                                    off,
                                )?;
                                plan.uses_half_export |= p.uses_half;
                                plan.params.insert(p.loc0);
                                if p.write_slot0 {
                                    plan.stores.insert((VertexOut::Param(p.loc0), p.en0));
                                }
                                if let Some(loc1) = p.loc1 {
                                    plan.params.insert(loc1);
                                    plan.stores.insert((VertexOut::Param(loc1), p.en1));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // #363: a split declaration the mesh program never writes (no
        // plain export of dwords 2/3 to that row) would leave the pixel
        // side's second row without an output.
        for row in widths.splits() {
            if !split_written.contains(&row) {
                return err(0, "split half row");
            }
        }
        if let Some(pos) = widths.position_outputs() {
            let used_slots = [
                plan.pos_slot_writes[0].0 > 0,
                plan.pos_slot_writes[1].0 > 0,
                plan.pos_slot_writes[2].0 > 0,
            ];
            let summary = pos.active_summary(used_slots);
            plan.pos_summary = summary;
            plan.has_pos_aux_init = pos.needs_entry_init(plan.pos_slot_writes, summary);
        }
        let &[(send_block, send_inst)] = sends.as_slice() else {
            return err(
                0,
                if sends.is_empty() {
                    "mesh alloc request missing"
                } else {
                    "mesh alloc request twice"
                },
            );
        };
        let send_offset = program.blocks[send_block].insts[send_inst].machine.offset;
        if entry_preheader {
            return err(send_offset, "mesh alloc request placement");
        }
        if shape.group_size > wave {
            // Section 5.4's join form: the send sits in a block guarded by
            // `wave_index == c`, and every export is past the join. The late
            // form (#362) instead elects the sending wave in a later guard
            // block on an empty-EXEC branch over a thread-index equality;
            // `check_late_join` proves exactly one wave is elected before
            // the same join lowering is used. The entry form is tried first
            // so its modules keep their words.
            let waves = shape.group_size.div_ceil(wave);
            match check_join(program, plan.wave_info, send_block, waves, send_offset) {
                Ok(join) => {
                    for b in [0, send_block] {
                        if let Some(inst) =
                            program.blocks[b].insts.iter().find(|i| i.name() == "exp")
                        {
                            return err(inst.machine.offset, "mesh export before alloc request");
                        }
                    }
                    plan.join = Some(join);
                }
                Err(_) => {
                    let late = check_late_join(
                        program,
                        plan.wave_info,
                        send_block,
                        send_inst,
                        waves,
                        wave,
                        shape.group_size,
                        send_offset,
                        in_loop_body,
                    )?;
                    plan.join = Some(late.join);
                    plan.late_elected = Some(late.elected);
                    plan.late_arm_prim = late.arm_prim;
                    plan.late_arm_block = late.arm_block;
                    plan.late_arm_barrier = late.arm_barrier;
                }
            }
            // A barrier waits for every wave of the group, so in a group of
            // several waves it must execute exactly once per invocation:
            // its block must lie on every path (post-dominance is not
            // uniformity) and outside every loop body, where a wave-index
            // condition can run it a different number of times per wave
            // (section 5.9).
            for &(block, ii, offset) in &barriers {
                // #378: the B form's one arm barrier is dropped, keyed to
                // the accepted B-form late join above; every other barrier
                // keeps the on-every-path rule.
                if plan.late_arm_barrier == Some((block, ii)) {
                    continue;
                }
                if in_loop_body[block] || !on_every_path(program, block) {
                    return err(offset, "mesh barrier placement");
                }
            }
            return Ok(plan);
        }
        // One wave: the send is in the entry block (which dominates every
        // export) and before the first export of that block.
        if send_block != 0 {
            return err(send_offset, "mesh alloc request placement");
        }
        for (ii, inst) in program.blocks[0].insts.iter().enumerate() {
            if inst.name() == "exp" && ii < send_inst {
                return err(inst.machine.offset, "mesh export before alloc request");
            }
        }
        Ok(plan)
    }

    /// Whether an export writes a half row, so the module needs the exact f16
    /// widening's literals (RFC 0015 section 8).
    pub(in crate::spirv::emit_stage) fn uses_half_export(&self) -> bool {
        self.uses_half_export
    }

    pub(in crate::spirv::emit_stage) fn clip_distance_len(&self) -> u32 {
        self.pos_summary.clip_distance_len
    }

    pub(in crate::spirv::emit_stage) fn cull_distance_len(&self) -> u32 {
        self.pos_summary.cull_distance_len
    }

    pub(super) fn pos_slot_multi_partial(&self, slot_idx: usize) -> bool {
        let (n, partial) = self.pos_slot_writes[slot_idx];
        n > 1 && partial
    }

    pub(super) fn pos_block_layout(&self) -> PosBlockLayout {
        let mut next = 1u32;
        let point_size_member = self.pos_summary.uses_point_size.then(|| {
            let m = next;
            next += 1;
            m
        });
        let clip_member = (self.pos_summary.clip_distance_len > 0).then(|| {
            let m = next;
            next += 1;
            m
        });
        let cull_member = (self.pos_summary.cull_distance_len > 0).then_some(next);
        PosBlockLayout {
            point_size_member,
            clip_member,
            cull_member,
        }
    }

    /// Whether the module reads `WorkgroupId` and `NumWorkgroups`.
    pub(in crate::spirv::emit_stage) fn uses_group(&self) -> bool {
        self.group.is_some()
    }

    pub(in crate::spirv::emit_stage) fn wave_info_value(&self) -> Option<Value> {
        self.wave_info
    }

    pub(in crate::spirv::emit_stage) fn group_value(&self) -> Option<Value> {
        self.group
    }

    /// The join block of a group of several waves (section 5.4).
    pub(in crate::spirv::emit_stage) fn join_block(&self) -> Option<usize> {
        self.join
    }

    /// The late form's elected thread index and arm primitive site (#362).
    pub(in crate::spirv::emit_stage) fn late_elected(&self) -> Option<u32> {
        self.late_elected
    }

    pub(in crate::spirv::emit_stage) fn late_arm_prim(&self) -> Option<(usize, usize)> {
        self.late_arm_prim
    }

    /// The B-form arm block (#378), when the send block branches to it.
    pub(in crate::spirv::emit_stage) fn late_arm_block(&self) -> Option<usize> {
        self.late_arm_block
    }

    /// The B form's dropped arm barrier site (#378), if it holds one.
    pub(in crate::spirv::emit_stage) fn late_arm_barrier(&self) -> Option<(usize, usize)> {
        self.late_arm_barrier
    }

    /// `wave - 1` in a lane-local group of several waves: the lane of an
    /// invocation is `LocalInvocationIndex & (wave - 1)` (section 5.2's virtual
    /// waves). A wave-state module reads the lane from the device.
    pub(in crate::spirv::emit_stage) fn lane_mask(&self) -> Option<u32> {
        self.join
            .filter(|_| !self.wave_state)
            .map(|_| self.wave - 1)
    }

    /// Whether the module is wave-state (section 5.2).
    pub(in crate::spirv::emit_stage) fn wave_state(&self) -> bool {
        self.wave_state
    }

    /// The literals the body and the helpers name, for the constant pre-pass.
    pub(in crate::spirv::emit_stage) fn literals(&self) -> Vec<u32> {
        let s = self.shape;
        let mut lits = vec![
            0,
            1,
            2,
            3,
            10,
            12,
            20,
            31,
            0x1FF,
            0x3FF,
            0x7FF,
            s.group_size,
            s.max_vertices,
            s.max_primitives,
        ];
        if self.wave_state {
            // The wave width of `SubgroupId * W + lane` and the wave index's
            // place in `s3`.
            lits.extend([self.wave, 24]);
        }
        if self.join.is_some() {
            // The lane mask, the wave index shift and its place in `s3`, and
            // the barrier of the join.
            lits.extend([
                self.wave - 1,
                self.wave.trailing_zeros(),
                24,
                SCOPE_WORKGROUP,
                MEMORY_SEMANTICS_WORKGROUP_ACQUIRE_RELEASE,
            ]);
            if self.late_arm_prim.is_some() {
                // The elected thread index the arm replay compares against.
                lits.push(self.late_elected.expect("a late arm prim"));
            }
        }
        if self.pos_summary.clip_distance_len > 0 {
            lits.extend(0..=self.pos_summary.clip_distance_len);
        }
        if self.pos_summary.cull_distance_len > 0 {
            lits.extend(0..=self.pos_summary.cull_distance_len);
        }
        lits
    }
}
