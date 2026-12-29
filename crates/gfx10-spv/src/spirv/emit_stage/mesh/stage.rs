//! StageEmit mesh lowering: inputs, s_sendmsg, join replay, exp, and s_barrier.
use super::*;

impl StageEmit<'_> {
    /// The thread index (section 5.2): `LocalInvocationIndex` in lane-local
    /// mode, where in a group of one wave it is also the lane and in a group
    /// of several the lane is its remainder by the wave width
    /// (`subgroup_lane_id`); `SubgroupId * W + lane` in wave-state mode.
    fn mesh_thread_index(&self, w: &mut Writer, off: usize) -> Result<u32, ShaderError> {
        let mesh = self.mesh_emit();
        if let Some(subgroup) = mesh.ids.subgroup_id {
            let (lane, id) = (self.subgroup_lane_id(w, off)?, w.id());
            w.op(OP_LOAD, &[self.u32_type, id, subgroup]);
            let width = self.constant(Ty::U32, mesh.plan.wave, off)?;
            let base = self.mesh_op(w, OP_IMUL, id, width);
            return Ok(self.mesh_op(w, OP_IADD, base, lane));
        }
        let variable = self.subgroup_lane.ok_or(ShaderError::Unsupported {
            offset: off,
            what: "subgroup lane id",
        })?;
        let id = w.id();
        w.op(OP_LOAD, &[self.u32_type, id, variable]);
        Ok(id)
    }

    fn mesh_op(&self, w: &mut Writer, op: u32, a: u32, b: u32) -> u32 {
        let id = w.id();
        w.op(op, &[self.u32_type, id, a, b]);
        id
    }

    fn mesh_glsl(&self, w: &mut Writer, inst: u32, a: u32, b: u32) -> u32 {
        let id = w.id();
        w.op(OP_EXT_INST, &[self.u32_type, id, self.glsl, inst, a, b]);
        id
    }

    fn mesh_part(&self, w: &mut Writer, v: u32, i: u32) -> u32 {
        let id = w.id();
        w.op(OP_COMPOSITE_EXTRACT, &[self.u32_type, id, v, i]);
        id
    }

    fn mesh_emit(&self) -> &MeshEmit {
        self.mesh.expect("mesh stage")
    }

    /// `Input::MeshGroup` and `Input::MergedWaveInfo` (sections 5.2 and 5.3).
    pub(in crate::spirv::emit_stage) fn emit_mesh_inputs(
        &self,
        w: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
    ) -> Result<(), ShaderError> {
        let Some(mesh) = self.mesh else {
            return Ok(());
        };
        if let Some(value) = mesh.plan.wave_info_value() {
            // The wave index sits in `s3[27:24]` and nothing else is read
            // (`check_wave_info_use`): `SubgroupId` in wave-state mode,
            // `LocalInvocationIndex / W` in a lane-local group of several
            // waves (section 5.2), 0 in one wave.
            let slot = self.slot(value, 0)?;
            if let Some(subgroup) = mesh.ids.subgroup_id {
                let (id, place) = (w.id(), self.constant(Ty::U32, 24, 0)?);
                w.op(OP_LOAD, &[self.u32_type, id, subgroup]);
                w.op(OP_SHIFT_LEFT_LOGICAL, &[self.u32_type, slot, id, place]);
            } else if mesh.plan.join_block().is_some() {
                let thread = self.mesh_thread_index(w, 0)?;
                let log = self.constant(Ty::U32, mesh.plan.wave.trailing_zeros(), 0)?;
                let wave = self.mesh_op(w, OP_SHIFT_RIGHT_LOGICAL, thread, log);
                let place = self.constant(Ty::U32, 24, 0)?;
                w.op(OP_SHIFT_LEFT_LOGICAL, &[self.u32_type, slot, wave, place]);
            } else {
                w.op(OP_COPY_OBJECT, &[self.u32_type, slot, self.zero]);
            }
            defined.insert(value);
        }
        if let (Some(value), Some(wg_var), Some(nw_var)) = (
            mesh.plan.group_value(),
            mesh.ids.workgroup_id,
            mesh.ids.num_workgroups,
        ) {
            let (wg, nw) = (w.id(), w.id());
            w.op(OP_LOAD, &[self.vec3_type, wg, wg_var]);
            w.op(OP_LOAD, &[self.vec3_type, nw, nw_var]);
            let (x, y, z) = (
                self.mesh_part(w, wg, 0),
                self.mesh_part(w, wg, 1),
                self.mesh_part(w, wg, 2),
            );
            let (nx, ny) = (self.mesh_part(w, nw, 0), self.mesh_part(w, nw, 1));
            let (y_rows, plane) = (
                self.mesh_op(w, OP_IMUL, y, nx),
                self.mesh_op(w, OP_IMUL, nx, ny),
            );
            let z_planes = self.mesh_op(w, OP_IMUL, z, plane);
            let (xy, flat) = (w.id(), w.id());
            w.op(OP_IADD, &[self.u32_type, xy, x, y_rows]);
            w.op(OP_IADD, &[self.u32_type, flat, xy, z_planes]);
            let g = self.constant(Ty::U32, mesh.plan.shape.group_size, 0)?;
            let slot = self.slot(value, 0)?;
            w.op(OP_IMUL, &[self.u32_type, slot, flat, g]);
            defined.insert(value);
        }
        Ok(())
    }

    /// `s_sendmsg` message 9 (section 5.4). In a group of one wave it sets the
    /// outputs here; in a group of several the sending wave's lane 0 publishes
    /// `M0` and the join sets them.
    pub(in crate::spirv::emit_stage) fn mesh_sendmsg(
        &self,
        w: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let off = inst.machine.offset;
        let mesh = self.mesh_emit();
        let m0 = inst
            .read(Reg::S(crate::ir::M0))
            .filter(|v| defined.contains(v))
            .ok_or(ShaderError::Unsupported {
                offset: off,
                what: "m0 is not defined",
            })?;
        let m0 = self.coerce(w, self.slot(m0, off)?, self.ty(m0), Ty::U32);
        if mesh.plan.join_block().is_none() {
            return self.mesh_set_outputs(w, m0, off);
        }
        let lane = self.subgroup_lane_id(w, off)?;
        let first = w.id();
        w.op(OP_I_EQUAL, &[self.bool_type, first, lane, self.zero]);
        let call = w.id();
        w.op(
            OP_FUNCTION_CALL,
            &[self.void_type, call, mesh.ids.publish_fn, first, m0],
        );
        // #378 section 3.4: in `S`, before the wave-uniform branch, the
        // elected thread alone stores `valid = 0` and `value = 0`, so the
        // join never reads an unwritten word when the gate is false.
        // Guarded literally by `thread == c`, never `lane == 0`.
        if mesh.ids.arm_init_fn != 0 {
            let elected = mesh.plan.late_elected().expect("a B-form arm prim");
            let n = self.mesh_thread_index(w, off)?;
            let c = self.constant(Ty::U32, elected, off)?;
            let is_elected = w.id();
            w.op(OP_I_EQUAL, &[self.bool_type, is_elected, n, c]);
            let call = w.id();
            w.op(
                OP_FUNCTION_CALL,
                &[
                    self.void_type,
                    call,
                    mesh.ids.arm_init_fn,
                    is_elected,
                    self.zero,
                ],
            );
        }
        Ok(())
    }

    /// The join of section 5.4, at the start of the block every invocation of
    /// the group reaches after the guarded send: the barrier, the published
    /// word, and the outputs.
    pub(in crate::spirv::emit_stage) fn mesh_join(&self, w: &mut Writer, block: usize) -> Result<(), ShaderError> {
        let Some(mesh) = self.mesh else {
            return Ok(());
        };
        if mesh.plan.join_block() != Some(block) {
            return Ok(());
        }
        let off = self.program.blocks[block].offset;
        let scope = self.constant(Ty::U32, SCOPE_WORKGROUP, off)?;
        let semantics = self.constant(Ty::U32, MEMORY_SEMANTICS_WORKGROUP_ACQUIRE_RELEASE, off)?;
        w.op(OP_CONTROL_BARRIER, &[scope, scope, semantics]);
        let m0 = w.id();
        w.op(OP_LOAD, &[self.u32_type, m0, mesh.ids.shared]);
        self.mesh_set_outputs(w, m0, off)?;
        // The late form's arm primitive (#362): replay the word the elected
        // lane snapshotted between the send and the join, now that the
        // counts are set and the slots initialised, under that lane's
        // thread index alone. No other lane re-emits it.
        if mesh.plan.late_arm_prim().is_some() {
            let elected = mesh.plan.late_elected().expect("a late arm prim");
            let (vertices, primitives) = self.mesh_counts.get().expect("the join set counts");
            let n = self.mesh_thread_index(w, off)?;
            let c = self.constant(Ty::U32, elected, off)?;
            let is_elected = w.id();
            w.op(OP_I_EQUAL, &[self.bool_type, is_elected, n, c]);
            // #378 section 3.4, at the join in order (barrier, counts,
            // clamp, `OpSetMeshOutputsEXT`, slot initialisation above):
            // replay only under `valid && thread == c && c < P'`, with the
            // `value` load inside that guard (the loader helper's branch,
            // so this block is never split). #362's form loads directly.
            if mesh.ids.valid != 0 {
                let in_range = w.id();
                w.op(OP_U_LESS_THAN, &[self.bool_type, in_range, c, primitives]);
                let valid_word = w.id();
                w.op(OP_LOAD, &[self.u32_type, valid_word, mesh.ids.valid]);
                let has_valid = w.id();
                w.op(
                    OP_I_NOT_EQUAL,
                    &[self.bool_type, has_valid, valid_word, self.zero],
                );
                let valid_elected = w.id();
                w.op(
                    OP_LOGICAL_AND,
                    &[self.bool_type, valid_elected, has_valid, is_elected],
                );
                let allowed = w.id();
                w.op(
                    OP_LOGICAL_AND,
                    &[self.bool_type, allowed, valid_elected, in_range],
                );
                let word = w.id();
                w.op(
                    OP_FUNCTION_CALL,
                    &[self.u32_type, word, mesh.ids.arm_load_fn, allowed],
                );
                self.mesh_prim_call(w, word, n, allowed, vertices, off)?;
            } else {
                let in_range = w.id();
                w.op(OP_U_LESS_THAN, &[self.bool_type, in_range, n, primitives]);
                let allowed = w.id();
                w.op(
                    OP_LOGICAL_AND,
                    &[self.bool_type, allowed, is_elected, in_range],
                );
                let word = w.id();
                w.op(OP_LOAD, &[self.u32_type, word, mesh.ids.arm_shared]);
                self.mesh_prim_call(w, word, n, allowed, vertices, off)?;
            }
        }
        Ok(())
    }

    /// One primitive store (section 5.6): decode `word`'s three 9-bit
    /// indices and the cull bit, cull an index at or past `vertices`, and
    /// call the guarded store for slot `n` under `cond`.
    fn mesh_prim_call(
        &self,
        w: &mut Writer,
        word: u32,
        n: u32,
        cond: u32,
        vertices: u32,
        off: usize,
    ) -> Result<(), ShaderError> {
        let mesh = self.mesh_emit();
        let c = |bits| self.constant(Ty::U32, bits, off);
        let mask = c(0x1FF)?;
        let i0 = self.mesh_op(w, OP_BITWISE_AND, word, mask);
        let s10 = self.mesh_op(w, OP_SHIFT_RIGHT_LOGICAL, word, c(10)?);
        let i1 = self.mesh_op(w, OP_BITWISE_AND, s10, mask);
        let s20 = self.mesh_op(w, OP_SHIFT_RIGHT_LOGICAL, word, c(20)?);
        let i2 = self.mesh_op(w, OP_BITWISE_AND, s20, mask);
        let top = self.mesh_op(w, OP_SHIFT_RIGHT_LOGICAL, word, c(31)?);
        let culled_bit = w.id();
        w.op(
            OP_I_NOT_EQUAL,
            &[self.bool_type, culled_bit, top, self.zero],
        );
        let m01 = self.mesh_glsl(w, GLSL_UMAX, i0, i1);
        let highest = self.mesh_glsl(w, GLSL_UMAX, m01, i2);
        let outside = w.id();
        w.op(
            OP_U_GREATER_THAN_EQUAL,
            &[self.bool_type, outside, highest, vertices],
        );
        let culled = w.id();
        w.op(
            OP_LOGICAL_OR,
            &[self.bool_type, culled, culled_bit, outside],
        );
        let kept = |w: &mut Writer, i: u32| {
            let id = w.id();
            w.op(OP_SELECT, &[self.u32_type, id, culled, self.zero, i]);
            id
        };
        let (k0, k1, k2) = (kept(w, i0), kept(w, i1), kept(w, i2));
        let call = w.id();
        w.op(
            OP_FUNCTION_CALL,
            &[self.void_type, call, mesh.ids.prim_fn, cond, n, k0, k1, k2],
        );
        Ok(())
    }

    /// Clamp the requested counts, set the mesh outputs and initialise every
    /// primitive slot to `(0, 0, 0)` (section 5.4).
    fn mesh_set_outputs(&self, w: &mut Writer, m0: u32, off: usize) -> Result<(), ShaderError> {
        let mesh = self.mesh_emit();
        let c = |bits| self.constant(Ty::U32, bits, off);
        let shape = mesh.shape();
        let vertices = self.mesh_op(w, OP_BITWISE_AND, m0, c(0x3FF)?);
        let vertices = self.mesh_glsl(w, GLSL_UMIN, vertices, c(shape.max_vertices)?);
        let shifted = self.mesh_op(w, OP_SHIFT_RIGHT_LOGICAL, m0, c(12)?);
        let primitives = self.mesh_op(w, OP_BITWISE_AND, shifted, c(0x7FF)?);
        let primitives = self.mesh_glsl(w, GLSL_UMIN, primitives, c(shape.max_primitives)?);
        let none = w.id();
        w.op(OP_I_EQUAL, &[self.bool_type, none, vertices, self.zero]);
        let primitives_id = w.id();
        w.op(
            OP_SELECT,
            &[self.u32_type, primitives_id, none, self.zero, primitives],
        );
        w.op(OP_SET_MESH_OUTPUTS, &[vertices, primitives_id]);
        let n = self.mesh_thread_index(w, off)?;
        let call = w.id();
        if mesh.plan.has_pos_aux_init {
            w.op(
                OP_FUNCTION_CALL,
                &[
                    self.void_type,
                    call,
                    mesh.ids.init_fn,
                    primitives_id,
                    vertices,
                    n,
                ],
            );
        } else {
            w.op(
                OP_FUNCTION_CALL,
                &[self.void_type, call, mesh.ids.init_fn, primitives_id, n],
            );
        }
        self.mesh_counts.set(Some((vertices, primitives_id)));
        Ok(())
    }

    /// `exp pos0`, `exp param<k>` and `exp prim` (sections 5.5 and 5.6).
    pub(in crate::spirv::emit_stage) fn mesh_exp(
        &self,
        w: &mut Writer,
        def: &std::collections::HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
    ) -> Result<(), ShaderError> {
        let off = inst.machine.offset;
        let mesh = self.mesh_emit();
        let Fields::Exp {
            target, src, compr, ..
        } = inst.fields
        else {
            return err(off, "exp");
        };
        let kind = export_kind(target, off, mesh.plan.widths.position_outputs())?;
        // The late form's arm exports (#362) run before the counts are set
        // at the join, so they cannot write an `Output` here. The arm
        // primitive's word is snapshotted under the EXEC in force (the
        // elected lane alone) and replayed at the join; a channel-less
        // position export stores nothing wherever it stands, so it is
        // dropped. `check_late_join` has already refused every other arm
        // export by name.
        if mesh.plan.late_arm_prim() == Some(site) {
            let word = self.operand(w, def, src[0].expect("planned"), Ty::U32, inst)?;
            // #378 section 3.4: in `B` the stores are guarded literally by
            // `thread == c`, never `lane == 0` and not by "the block EXEC"
            // (which equals `{c}` only because S and B write no EXEC).
            // #362's send-block form keeps its EXEC guard word-identical.
            let allowed = if mesh.plan.late_arm_block().is_some() {
                let elected = mesh.plan.late_elected().expect("a B-form arm prim");
                let n = self.mesh_thread_index(w, off)?;
                let c = self.constant(Ty::U32, elected, off)?;
                let is_elected = w.id();
                w.op(OP_I_EQUAL, &[self.bool_type, is_elected, n, c]);
                is_elected
            } else {
                match self.exec_mask(w, def, inst)? {
                    Some(exec) => exec,
                    None => self.true_id,
                }
            };
            let call = w.id();
            w.op(
                OP_FUNCTION_CALL,
                &[self.void_type, call, mesh.ids.arm_publish_fn, allowed, word],
            );
            return Ok(());
        }
        if mesh.plan.late_elected().is_some()
            && matches!(kind, ExportKind::Vertex(VertexOut::Position))
            && src.iter().all(|s| s.is_none())
        {
            return Ok(());
        }
        let (vertices, primitives) = self.mesh_counts.get().ok_or(ShaderError::Unsupported {
            offset: off,
            what: "mesh export before alloc request",
        })?;
        let n = self.mesh_thread_index(w, off)?;
        let limit = match kind {
            ExportKind::Vertex(_) => vertices,
            ExportKind::Primitive => primitives,
        };
        let in_range = w.id();
        w.op(OP_U_LESS_THAN, &[self.bool_type, in_range, n, limit]);
        let cond = match self.exec_mask(w, def, inst)? {
            Some(exec) => {
                let both = w.id();
                w.op(OP_LOGICAL_AND, &[self.bool_type, both, exec, in_range]);
                both
            }
            None => in_range,
        };
        match kind {
            ExportKind::Vertex(VertexOut::Param(row)) => {
                let (slots, en, loc1, write_slot0) =
                    self.widen_row_slots(w, def, inst, row, &src, compr, &mesh.plan.widths)?;
                let mut call_store = |out: VertexOut, mask: u8, ch: [u32; 4]| {
                    let function = mesh.ids.stores.iter().find(|(key, _)| *key == (out, mask));
                    let &(_, function) = function.expect("a planned store");
                    let call = w.id();
                    w.op(
                        OP_FUNCTION_CALL,
                        &[
                            self.void_type,
                            call,
                            function,
                            cond,
                            n,
                            ch[0],
                            ch[1],
                            ch[2],
                            ch[3],
                        ],
                    );
                };
                if write_slot0 {
                    let loc0 = mesh.plan.widths.primary_location(row);
                    call_store(VertexOut::Param(loc0), en[0], slots[0]);
                }
                if let Some(loc1) = loc1 {
                    call_store(VertexOut::Param(loc1), en[1], slots[1]);
                }
            }
            ExportKind::Vertex(out) => {
                let mut ch = [self.constant(Ty::F32, 0, off)?; 4];
                for (slot, op) in ch.iter_mut().zip(src) {
                    if let Some(op) = op {
                        *slot = self.operand(w, def, op, Ty::F32, inst)?;
                    }
                }
                if out == VertexOut::Position && self.flip_y && src[1].is_some() {
                    let flipped = w.id();
                    w.op(127, &[self.f32_type, flipped, ch[1]]);
                    ch[1] = flipped;
                }
                let en = (0..4).fold(0u8, |m, i| m | u8::from(src[i].is_some()) << i);
                let function = mesh.ids.stores.iter().find(|(key, _)| *key == (out, en));
                let &(_, function) = function.expect("a planned store");
                let call = w.id();
                w.op(
                    OP_FUNCTION_CALL,
                    &[
                        self.void_type,
                        call,
                        function,
                        cond,
                        n,
                        ch[0],
                        ch[1],
                        ch[2],
                        ch[3],
                    ],
                );
            }
            ExportKind::Primitive => {
                let word = self.operand(w, def, src[0].expect("planned"), Ty::U32, inst)?;
                self.mesh_prim_call(w, word, n, cond, vertices, off)?;
            }
        }
        Ok(())
    }

    /// `s_barrier` in a mesh program (#378 section 3.3): the B form's one
    /// arm barrier emits nothing, keyed to the accepted B-form late join
    /// (`late_arm_barrier`); every other barrier is the normal uniform
    /// `OpControlBarrier`, J's own included.
    pub(in crate::spirv::emit_stage) fn mesh_barrier(
        &self,
        w: &mut Writer,
        inst: &Inst,
        site: (usize, usize),
    ) -> Result<(), ShaderError> {
        if let Some(mesh) = self.mesh
            && mesh.plan.late_arm_barrier() == Some(site)
        {
            return Ok(());
        }
        self.lds_barrier(w, inst, site)
    }
}
