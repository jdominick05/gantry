//! Mesh type/global declarations (MeshTypes, emit_decls), helper functions (emit_helpers), and guards.
use super::*;

/// The mesh module's types, output variables and helper functions. The caller
/// has already declared the scalar types, `uvec3` and the constants.
pub(in crate::spirv::emit_stage) struct MeshTypes<'a> {
    pub(in crate::spirv::emit_stage) void: u32,
    pub(in crate::spirv::emit_stage) u32_type: u32,
    pub(in crate::spirv::emit_stage) f32_type: u32,
    pub(in crate::spirv::emit_stage) bool_type: u32,
    pub(in crate::spirv::emit_stage) vec3_type: u32,
    pub(in crate::spirv::emit_stage) v4float: u32,
    pub(in crate::spirv::emit_stage) input_vec3_pointer: u32,
    pub(in crate::spirv::emit_stage) input_u32_pointer: u32,
    pub(in crate::spirv::emit_stage) constants: &'a HashMap<u32, u32>,
    pub(in crate::spirv::emit_stage) zero: u32,
    pub(in crate::spirv::emit_stage) f32_zero: Option<u32>,
    pub(in crate::spirv::emit_stage) true_id: u32,
}

impl MeshEmit {
    /// Types and `Output` variables. Called where the graphics outputs are.
    pub(in crate::spirv::emit_stage) fn emit_decls(&self, w: &mut Writer, t: &MeshTypes<'_>) {
        let ids = &self.ids;
        let s = self.plan.shape;
        let len = |n: u32| t.constants[&n];
        if ids.clip_array != 0 {
            w.op(
                OP_TYPE_ARRAY,
                &[
                    ids.clip_array,
                    t.f32_type,
                    len(self.plan.pos_summary.clip_distance_len),
                ],
            );
        }
        if ids.cull_array != 0 && ids.cull_array != ids.clip_array {
            w.op(
                OP_TYPE_ARRAY,
                &[
                    ids.cull_array,
                    t.f32_type,
                    len(self.plan.pos_summary.cull_distance_len),
                ],
            );
        }
        let mut struct_ops = vec![ids.position_block, t.v4float];
        if self.plan.pos_summary.uses_point_size {
            struct_ops.push(t.f32_type);
        }
        if ids.clip_array != 0 {
            struct_ops.push(ids.clip_array);
        }
        if ids.cull_array != 0 {
            struct_ops.push(ids.cull_array);
        }
        w.op(OP_TYPE_STRUCT, &struct_ops);
        let arrays = [
            (ids.position_array, ids.position_block, s.max_vertices),
            (ids.param_array, t.v4float, s.max_vertices),
            (ids.index_array, t.vec3_type, s.max_primitives),
        ];
        for (array, element, count) in arrays {
            w.op(OP_TYPE_ARRAY, &[array, element, len(count)]);
        }
        let out = |w: &mut Writer, ptr: u32, ty: u32| {
            w.op(OP_TYPE_POINTER, &[ptr, STORAGE_OUTPUT, ty]);
        };
        out(w, ids.uvec3_out, t.vec3_type);
        out(w, ids.f32_out, t.f32_type);
        out(w, ids.v4float_out, t.v4float);
        out(w, ids.position_ptr, ids.position_array);
        out(w, ids.param_ptr, ids.param_array);
        out(w, ids.index_ptr, ids.index_array);
        w.op(
            OP_VARIABLE,
            &[ids.position_ptr, ids.position, STORAGE_OUTPUT],
        );
        for &(_, var) in &ids.params {
            w.op(OP_VARIABLE, &[ids.param_ptr, var, STORAGE_OUTPUT]);
        }
        w.op(OP_VARIABLE, &[ids.index_ptr, ids.indices, STORAGE_OUTPUT]);
        for var in [ids.workgroup_id, ids.num_workgroups].into_iter().flatten() {
            w.op(OP_VARIABLE, &[t.input_vec3_pointer, var, 1]);
        }
        if let Some(var) = ids.subgroup_id {
            w.op(OP_VARIABLE, &[t.input_u32_pointer, var, 1]);
        }
        let (u, b, f) = (t.u32_type, t.bool_type, t.f32_type);
        let function = |w: &mut Writer, id: u32, params: &[u32]| {
            w.op(OP_TYPE_FUNCTION, &[&[id, t.void], params].concat());
        };
        if self.plan.has_pos_aux_init {
            function(w, ids.init_ty, &[u, u, u]); // (primitives, vertices, thread)
        } else {
            function(w, ids.init_ty, &[u, u]); // (primitives, thread)
        }
        function(w, ids.prim_ty, &[b, u, u, u, u]); // (allowed, slot, i0, i1, i2)
        function(w, ids.store_ty, &[b, u, f, f, f, f]); // (allowed, slot, x, y, z, w)
        if self.plan.join.is_some() {
            w.op(OP_TYPE_POINTER, &[ids.shared_ptr, STORAGE_WORKGROUP, u]);
            w.op(
                OP_VARIABLE,
                &[ids.shared_ptr, ids.shared, STORAGE_WORKGROUP],
            );
            function(w, ids.publish_ty, &[b, u]); // (allowed, m0)
        }
        if ids.arm_shared != 0 {
            w.op(OP_TYPE_POINTER, &[ids.arm_shared_ptr, STORAGE_WORKGROUP, u]);
            w.op(
                OP_VARIABLE,
                &[ids.arm_shared_ptr, ids.arm_shared, STORAGE_WORKGROUP],
            );
            // The arm publisher's `(allowed, prim word)` signature is the
            // counts publisher's `publish_ty`; no second type is declared.
            if ids.valid != 0 {
                // #378 section 3.4: the one new `Workgroup` word, sharing
                // the snapshot word's pointer type; no initializer. The
                // host's `Workgroup` scan counts it through `interface()`.
                w.op(
                    OP_VARIABLE,
                    &[ids.arm_shared_ptr, ids.valid, STORAGE_WORKGROUP],
                );
                w.op(OP_TYPE_POINTER, &[ids.arm_load_ptr, STORAGE_FUNCTION, u]);
                w.op(
                    OP_TYPE_FUNCTION,
                    &[ids.arm_load_ty, t.u32_type, t.bool_type],
                );
            }
        }
    }

    /// The helper functions (section 5.4's initialisation loop and the guarded
    /// stores of 5.5 and 5.6), emitted before the entry function.
    pub(in crate::spirv::emit_stage) fn emit_helpers(&self, w: &mut Writer, t: &MeshTypes<'_>) {
        let ids = &self.ids;
        let g = t.constants[&self.plan.shape.group_size];
        let c = |n: u32| t.constants[&n];
        // for (i = thread; i < primitives; i += g) { indices[i] = (0, 0, 0) }
        w.op(
            OP_FUNCTION,
            &[t.void, ids.init_fn, FN_CONTROL_DONT_INLINE, ids.init_ty],
        );
        let primitives = w.id();
        w.op(OP_FUNCTION_PARAMETER, &[t.u32_type, primitives]);
        let vertices = if self.plan.has_pos_aux_init {
            let v = w.id();
            w.op(OP_FUNCTION_PARAMETER, &[t.u32_type, v]);
            Some(v)
        } else {
            None
        };
        let thread = w.id();
        w.op(OP_FUNCTION_PARAMETER, &[t.u32_type, thread]);
        let (entry, header, body, cont, merge) = (w.id(), w.id(), w.id(), w.id(), w.id());
        let (slot, next, more) = (w.id(), w.id(), w.id());
        w.op(OP_LABEL, &[entry]);
        w.op(OP_BRANCH, &[header]);
        w.op(OP_LABEL, &[header]);
        w.op(OP_PHI, &[t.u32_type, slot, thread, entry, next, cont]);
        w.op(OP_U_LESS_THAN, &[t.bool_type, more, slot, primitives]);
        w.op(OP_LOOP_MERGE, &[merge, cont, 0]);
        w.op(OP_BRANCH_CONDITIONAL, &[more, body, merge]);
        w.op(OP_LABEL, &[body]);
        let (tri_ptr, zeros) = (w.id(), w.id());
        w.op(
            OP_ACCESS_CHAIN,
            &[ids.uvec3_out, tri_ptr, ids.indices, slot],
        );
        w.op(
            OP_COMPOSITE_CONSTRUCT,
            &[t.vec3_type, zeros, t.zero, t.zero, t.zero],
        );
        w.op(OP_STORE, &[tri_ptr, zeros]);
        w.op(OP_BRANCH, &[cont]);
        w.op(OP_LABEL, &[cont]);
        w.op(OP_IADD, &[t.u32_type, next, slot, g]);
        w.op(OP_BRANCH, &[header]);
        w.op(OP_LABEL, &[merge]);
        if let Some(vertices) = vertices {
            let layout = self.plan.pos_block_layout();
            let pos = self
                .plan
                .widths
                .position_outputs()
                .expect("pos_outputs for aux init");
            let f0 = t.f32_zero.expect("f32 zero");
            let (v_header, v_body, v_cont, v_merge) = (w.id(), w.id(), w.id(), w.id());
            let (v_slot, v_next, v_more) = (w.id(), w.id(), w.id());
            w.op(OP_BRANCH, &[v_header]);
            w.op(OP_LABEL, &[v_header]);
            w.op(OP_PHI, &[t.u32_type, v_slot, thread, merge, v_next, v_cont]);
            w.op(OP_U_LESS_THAN, &[t.bool_type, v_more, v_slot, vertices]);
            w.op(OP_LOOP_MERGE, &[v_merge, v_cont, 0]);
            w.op(OP_BRANCH_CONDITIONAL, &[v_more, v_body, v_merge]);
            w.op(OP_LABEL, &[v_body]);
            let _ = pos.try_for_each_entry_init_channel(
                self.plan.pos_slot_writes,
                self.plan.pos_summary,
                |ch| -> Result<(), ()> {
                    emit_pos_channel_store(w, ids, layout, &c, v_slot, ch, f0);
                    Ok(())
                },
            );
            w.op(OP_BRANCH, &[v_cont]);
            w.op(OP_LABEL, &[v_cont]);
            w.op(OP_IADD, &[t.u32_type, v_next, v_slot, g]);
            w.op(OP_BRANCH, &[v_header]);
            w.op(OP_LABEL, &[v_merge]);
        }
        w.op(OP_RETURN, &[]);
        w.op(OP_FUNCTION_END, &[]);

        // The primitive store: the indices of one slot.
        w.op(
            OP_FUNCTION,
            &[t.void, ids.prim_fn, FN_CONTROL_DONT_INLINE, ids.prim_ty],
        );
        let allowed = w.id();
        w.op(OP_FUNCTION_PARAMETER, &[t.bool_type, allowed]);
        let (slot, i0, i1, i2) = (w.id(), w.id(), w.id(), w.id());
        for (ty, id) in [
            (t.u32_type, slot),
            (t.u32_type, i0),
            (t.u32_type, i1),
            (t.u32_type, i2),
        ] {
            w.op(OP_FUNCTION_PARAMETER, &[ty, id]);
        }
        let merge = guard_open(w, allowed);
        let (tri_ptr, tri) = (w.id(), w.id());
        w.op(
            OP_ACCESS_CHAIN,
            &[ids.uvec3_out, tri_ptr, ids.indices, slot],
        );
        w.op(OP_COMPOSITE_CONSTRUCT, &[t.vec3_type, tri, i0, i1, i2]);
        w.op(OP_STORE, &[tri_ptr, tri]);
        guard_close(w, merge);

        // The join form's publisher: the sending wave's lane 0 stores `M0`.
        if self.plan.join.is_some() {
            w.op(
                OP_FUNCTION,
                &[
                    t.void,
                    ids.publish_fn,
                    FN_CONTROL_DONT_INLINE,
                    ids.publish_ty,
                ],
            );
            let (allowed, m0) = (w.id(), w.id());
            w.op(OP_FUNCTION_PARAMETER, &[t.bool_type, allowed]);
            w.op(OP_FUNCTION_PARAMETER, &[t.u32_type, m0]);
            let merge = guard_open(w, allowed);
            w.op(OP_STORE, &[ids.shared, m0]);
            guard_close(w, merge);
        }

        // The late form's arm primitive publisher (#362): the elected lane
        // stores its primitive word; the join replays it after the counts
        // are set, so no `Output` write precedes `OpSetMeshOutputsEXT`.
        // #378's B form stores `valid = 1` after the word, in that order.
        if ids.arm_shared != 0 {
            w.op(
                OP_FUNCTION,
                &[
                    t.void,
                    ids.arm_publish_fn,
                    FN_CONTROL_DONT_INLINE,
                    ids.publish_ty,
                ],
            );
            let (allowed, word) = (w.id(), w.id());
            w.op(OP_FUNCTION_PARAMETER, &[t.bool_type, allowed]);
            w.op(OP_FUNCTION_PARAMETER, &[t.u32_type, word]);
            let merge = guard_open(w, allowed);
            w.op(OP_STORE, &[ids.arm_shared, word]);
            if ids.valid != 0 {
                w.op(OP_STORE, &[ids.valid, c(1)]);
            }
            guard_close(w, merge);
        }

        // #378 section 3.4: `S`'s initial stores and the join's guarded
        // load, both under an explicit `thread == c` guard passed by the
        // caller. The loader keeps the `value` load inside its branch, so
        // the join block is never split.
        if ids.arm_init_fn != 0 {
            w.op(
                OP_FUNCTION,
                &[
                    t.void,
                    ids.arm_init_fn,
                    FN_CONTROL_DONT_INLINE,
                    ids.publish_ty,
                ],
            );
            let (allowed, _word) = (w.id(), w.id());
            w.op(OP_FUNCTION_PARAMETER, &[t.bool_type, allowed]);
            w.op(OP_FUNCTION_PARAMETER, &[t.u32_type, _word]);
            let merge = guard_open(w, allowed);
            w.op(OP_STORE, &[ids.arm_shared, t.zero]);
            w.op(OP_STORE, &[ids.valid, t.zero]);
            guard_close(w, merge);
        }
        if ids.arm_load_fn != 0 {
            w.op(
                OP_FUNCTION,
                &[
                    t.u32_type,
                    ids.arm_load_fn,
                    FN_CONTROL_DONT_INLINE,
                    ids.arm_load_ty,
                ],
            );
            let allowed = w.id();
            w.op(OP_FUNCTION_PARAMETER, &[t.bool_type, allowed]);
            let entry = w.id();
            w.op(OP_LABEL, &[entry]);
            let result = w.id();
            w.op(
                OP_VARIABLE,
                &[ids.arm_load_ptr, result, STORAGE_FUNCTION, t.zero],
            );
            let (store_label, merge) = (w.id(), w.id());
            w.op(OP_SELECTION_MERGE, &[merge, 0]);
            w.op(OP_BRANCH_CONDITIONAL, &[allowed, store_label, merge]);
            w.op(OP_LABEL, &[store_label]);
            let word = w.id();
            w.op(OP_LOAD, &[t.u32_type, word, ids.arm_shared]);
            w.op(OP_STORE, &[result, word]);
            w.op(OP_BRANCH, &[merge]);
            w.op(OP_LABEL, &[merge]);
            let out = w.id();
            w.op(OP_LOAD, &[t.u32_type, out, result]);
            w.op(OP_RETURN_VALUE, &[out]);
            w.op(OP_FUNCTION_END, &[]);
        }

        // One vertex store per (array, enabled channels): only the enabled
        // channels are written (section 5.5).
        let layout = self.plan.pos_block_layout();
        for &((out, en), function) in &ids.stores {
            w.op(
                OP_FUNCTION,
                &[t.void, function, FN_CONTROL_DONT_INLINE, ids.store_ty],
            );
            let allowed = w.id();
            w.op(OP_FUNCTION_PARAMETER, &[t.bool_type, allowed]);
            let slot = w.id();
            w.op(OP_FUNCTION_PARAMETER, &[t.u32_type, slot]);
            let values: [u32; 4] = std::array::from_fn(|_| w.id());
            for v in values {
                w.op(OP_FUNCTION_PARAMETER, &[t.f32_type, v]);
            }
            let merge = guard_open(w, allowed);
            match out {
                VertexOut::Position | VertexOut::Param(_) => {
                    let var = match out {
                        VertexOut::Position => ids.position,
                        VertexOut::Param(k) => {
                            ids.params.iter().find(|p| p.0 == k).expect("param").1
                        }
                        VertexOut::PosAux(_) => unreachable!(),
                    };
                    let single_store = self
                        .plan
                        .stores
                        .iter()
                        .filter(|&&(o, _)| o == out)
                        .count()
                        == 1;
                    if en == 0xF || (single_store && en != 0) {
                        let fill = if en == 0xF {
                            t.zero
                        } else if let Some(z) = t.f32_zero {
                            z
                        } else {
                            let z = w.id();
                            w.op(OP_BITCAST, &[t.f32_type, z, t.zero]);
                            z
                        };
                        let parts: [u32; 4] = std::array::from_fn(|i| {
                            if (en >> i) & 1 != 0 {
                                values[i]
                            } else {
                                fill
                            }
                        });
                        let vec_id = w.id();
                        w.op(
                            OP_COMPOSITE_CONSTRUCT,
                            &[t.v4float, vec_id, parts[0], parts[1], parts[2], parts[3]],
                        );
                        let ptr = w.id();
                        match out {
                            VertexOut::Position => w.op(
                                OP_ACCESS_CHAIN,
                                &[ids.v4float_out, ptr, var, slot, t.zero],
                            ),
                            VertexOut::Param(_) => {
                                w.op(OP_ACCESS_CHAIN, &[ids.v4float_out, ptr, var, slot])
                            }
                            VertexOut::PosAux(_) => unreachable!(),
                        }
                        w.op(OP_STORE, &[ptr, vec_id]);
                    } else {
                        for (i, &value) in values.iter().enumerate() {
                            if en >> i & 1 == 0 {
                                continue;
                            }
                            let ptr = w.id();
                            let channel = c(i as u32);
                            match out {
                                VertexOut::Position => w.op(
                                    OP_ACCESS_CHAIN,
                                    &[ids.f32_out, ptr, var, slot, t.zero, channel],
                                ),
                                VertexOut::Param(_) => {
                                    w.op(OP_ACCESS_CHAIN, &[ids.f32_out, ptr, var, slot, channel])
                                }
                                VertexOut::PosAux(_) => unreachable!(),
                            }
                            w.op(OP_STORE, &[ptr, value]);
                        }
                    }
                }
                VertexOut::PosAux(pos_slot) => {
                    let channels = self
                        .plan
                        .widths
                        .position_outputs()
                        .and_then(|pos| pos.slot(pos_slot))
                        .expect("validated pos slot");
                    let multi_partial = self.plan.pos_slot_multi_partial(usize::from(pos_slot - 1));
                    let f0 = t.f32_zero.expect("f32 zero");
                    for (i, &value) in values.iter().enumerate() {
                        let enabled = (en >> i) & 1 != 0;
                        if !enabled && multi_partial {
                            continue;
                        }
                        let val = if enabled { value } else { f0 };
                        emit_pos_channel_store(w, ids, layout, &c, slot, channels[i], val);
                    }
                }
            }
            guard_close(w, merge);
        }
    }
}

/// Store one 32-bit float value into the `position_block` auxiliary member(s)
/// mapped by `ch` at vertex `v_slot`.
fn emit_pos_channel_store(
    w: &mut Writer,
    ids: &MeshIds,
    layout: PosBlockLayout,
    c: &dyn Fn(u32) -> u32,
    v_slot: u32,
    ch: PosChannel,
    val: u32,
) {
    let store_member = |w: &mut Writer, member: u32, elem: Option<u32>| {
        let ptr = w.id();
        match elem {
            Some(idx) => w.op(
                OP_ACCESS_CHAIN,
                &[ids.f32_out, ptr, ids.position, v_slot, c(member), c(idx)],
            ),
            None => w.op(
                OP_ACCESS_CHAIN,
                &[ids.f32_out, ptr, ids.position, v_slot, c(member)],
            ),
        }
        w.op(OP_STORE, &[ptr, val]);
    };
    match ch {
        PosChannel::Unused | PosChannel::Scalar(PosSemantic::Unsupported) => {}
        PosChannel::Scalar(PosSemantic::PointSize) => {
            store_member(
                w,
                layout.point_size_member.expect("point size member"),
                None,
            );
        }
        PosChannel::Scalar(PosSemantic::ClipDistance(idx)) => {
            store_member(
                w,
                layout.clip_member.expect("clip member"),
                Some(u32::from(idx)),
            );
        }
        PosChannel::Scalar(PosSemantic::CullDistance(idx)) => {
            store_member(
                w,
                layout.cull_member.expect("cull member"),
                Some(u32::from(idx)),
            );
        }
        PosChannel::ClipAndCull { clip, cull } => {
            store_member(
                w,
                layout.clip_member.expect("clip member"),
                Some(u32::from(clip)),
            );
            store_member(
                w,
                layout.cull_member.expect("cull member"),
                Some(u32::from(cull)),
            );
        }
        PosChannel::Scalar(PosSemantic::Layer | PosSemantic::ViewportIndex)
        | PosChannel::PackedLayerViewport { .. } => {
            unreachable!("validated in MeshPlan::build")
        }
    }
}

/// `entry: if (allowed) { store: ...` of a guarded helper; returns the merge
/// label, which `guard_close` ends. The write sits in its own function so the
/// caller's block is never split (the phi predecessors of its successors).
fn guard_open(w: &mut Writer, allowed: u32) -> u32 {
    let (entry, store, merge) = (w.id(), w.id(), w.id());
    w.op(OP_LABEL, &[entry]);
    w.op(OP_SELECTION_MERGE, &[merge, 0]);
    w.op(OP_BRANCH_CONDITIONAL, &[allowed, store, merge]);
    w.op(OP_LABEL, &[store]);
    merge
}

fn guard_close(w: &mut Writer, merge: u32) {
    w.op(OP_BRANCH, &[merge]);
    w.op(OP_LABEL, &[merge]);
    w.op(OP_RETURN, &[]);
    w.op(OP_FUNCTION_END, &[]);
}
