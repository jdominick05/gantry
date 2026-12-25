//! Mesh SPIR-V id reservation (MeshIds, MeshEmit), entry interface, execution modes, and decorations.
use super::*;

/// The ids a mesh module reserves before the header is written.
pub(in crate::spirv::emit_stage) struct MeshIds {
    pub(in crate::spirv::emit_stage) workgroup_id: Option<u32>,
    pub(in crate::spirv::emit_stage) num_workgroups: Option<u32>,
    /// `SubgroupId`, in a wave-state module.
    pub(super) subgroup_id: Option<u32>,
    pub(super) position: u32,
    pub(super) position_block: u32,
    pub(super) params: Vec<(u8, u32)>,
    pub(super) indices: u32,
    pub(super) position_array: u32,
    pub(super) param_array: u32,
    pub(super) index_array: u32,
    pub(super) uvec3_out: u32,
    pub(super) f32_out: u32,
    pub(super) v4float_out: u32,
    pub(super) position_ptr: u32,
    pub(super) param_ptr: u32,
    pub(super) index_ptr: u32,
    pub(super) init_fn: u32,
    pub(super) init_ty: u32,
    pub(super) prim_fn: u32,
    pub(super) prim_ty: u32,
    pub(super) store_ty: u32,
    pub(super) stores: Vec<((VertexOut, u8), u32)>,
    /// The join form's one `Workgroup` word and the helper that publishes `M0`
    /// into it (section 5.4); ids are 0 in a group of one wave.
    pub(super) shared: u32,
    pub(super) shared_ptr: u32,
    pub(super) publish_fn: u32,
    pub(super) publish_ty: u32,
    /// The late form's arm primitive snapshot (#362): a second `Workgroup`
    /// word and its guarded publisher, reserved only when the arm holds a
    /// primitive export, so every other form keeps its ids.
    pub(super) arm_shared: u32,
    pub(super) arm_shared_ptr: u32,
    pub(super) arm_publish_fn: u32,
    /// The B form's valid flag (#378): one more `Workgroup` word, declared
    /// only for that form. `S` stores 0 into it (and into `arm_shared`),
    /// `B` stores the primitive word then 1, and the join replays only
    /// under `valid && thread == c && c < P'`. Ids are 0 outside the B form.
    pub(super) valid: u32,
    /// The B form's arm initialiser and guarded loader helpers (#378):
    /// the initialiser stores `value = valid = 0`, the loader loads
    /// `value` inside its guard. Ids are 0 outside the B form.
    pub(super) arm_init_fn: u32,
    pub(super) arm_load_fn: u32,
    pub(super) arm_load_ty: u32,
    pub(super) arm_load_ptr: u32,
    /// Optional `position_block` auxiliary built-in array types (`0` when unused).
    pub(super) clip_array: u32,
    pub(super) cull_array: u32,
}

/// The plan, its ids and the pointer type the body needs, together.
pub(in crate::spirv::emit_stage) struct MeshEmit {
    pub(in crate::spirv::emit_stage) plan: MeshPlan,
    pub(in crate::spirv::emit_stage) ids: MeshIds,
}

impl MeshEmit {
    pub(in crate::spirv::emit_stage) fn reserve(plan: MeshPlan, w: &mut Writer) -> Self {
        let multi = plan.join.is_some();
        // The B form's snapshot words and helpers exist only when the
        // arm holds a primitive to snapshot (#378 section 3.4).
        let b_prim = plan.late_arm_block.is_some() && plan.late_arm_prim.is_some();
        let mut id = || w.id();
        let clip_len = plan.pos_summary.clip_distance_len;
        let cull_len = plan.pos_summary.cull_distance_len;
        let clip_array = if clip_len > 0 { id() } else { 0 };
        let cull_array = if cull_len > 0 {
            if cull_len == clip_len {
                clip_array
            } else {
                id()
            }
        } else {
            0
        };
        let ids = MeshIds {
            workgroup_id: plan.uses_group().then(&mut id),
            num_workgroups: plan.uses_group().then(&mut id),
            subgroup_id: plan.wave_state.then(&mut id),
            position: id(),
            position_block: id(),
            params: plan.params.iter().map(|&k| (k, id())).collect(),
            indices: id(),
            position_array: id(),
            param_array: id(),
            index_array: id(),
            uvec3_out: id(),
            f32_out: id(),
            v4float_out: id(),
            position_ptr: id(),
            param_ptr: id(),
            index_ptr: id(),
            init_fn: id(),
            init_ty: id(),
            prim_fn: id(),
            prim_ty: id(),
            store_ty: id(),
            stores: plan.stores.iter().map(|&key| (key, id())).collect(),
            shared: if multi { id() } else { 0 },
            shared_ptr: if multi { id() } else { 0 },
            publish_fn: if multi { id() } else { 0 },
            publish_ty: if multi { id() } else { 0 },
            arm_shared: if plan.late_arm_prim.is_some() {
                id()
            } else {
                0
            },
            arm_shared_ptr: if plan.late_arm_prim.is_some() {
                id()
            } else {
                0
            },
            arm_publish_fn: if plan.late_arm_prim.is_some() {
                id()
            } else {
                0
            },
            valid: if b_prim { id() } else { 0 },
            arm_init_fn: if b_prim { id() } else { 0 },
            arm_load_fn: if b_prim { id() } else { 0 },
            arm_load_ty: if b_prim { id() } else { 0 },
            arm_load_ptr: if b_prim { id() } else { 0 },
            clip_array,
            cull_array,
        };
        Self { plan, ids }
    }

    pub(in crate::spirv::emit_stage) fn shape(&self) -> MeshShape {
        self.plan.shape
    }

    /// Every `Input` and `Output` global the entry point lists (SPIR-V 1.6).
    pub(in crate::spirv::emit_stage) fn interface(&self) -> Vec<u32> {
        let ids = &self.ids;
        let mut list = vec![ids.position, ids.indices];
        list.extend(ids.params.iter().map(|&(_, var)| var));
        list.extend(ids.workgroup_id);
        list.extend(ids.num_workgroups);
        list.extend(ids.subgroup_id);
        if self.plan.join.is_some() {
            list.push(ids.shared);
        }
        if ids.arm_shared != 0 {
            list.push(ids.arm_shared);
        }
        if ids.valid != 0 {
            list.push(ids.valid);
        }
        list
    }

    pub(in crate::spirv::emit_stage) fn execution_modes(&self, w: &mut Writer, main: u32) {
        let s = self.plan.shape;
        w.op(
            OP_EXECUTION_MODE,
            &[main, EXECUTION_MODE_LOCAL_SIZE, s.group_size, 1, 1],
        );
        w.op(
            OP_EXECUTION_MODE,
            &[main, EXECUTION_MODE_OUTPUT_VERTICES, s.max_vertices],
        );
        w.op(
            OP_EXECUTION_MODE,
            &[main, EXECUTION_MODE_OUTPUT_PRIMITIVES, s.max_primitives],
        );
        w.op(OP_EXECUTION_MODE, &[main, EXECUTION_MODE_OUTPUT_TRIANGLES]);
    }

    pub(in crate::spirv::emit_stage) fn decorate(&self, w: &mut Writer) {
        let ids = &self.ids;
        let builtin = |w: &mut Writer, var: u32, which: u32| {
            w.op(OP_DECORATE, &[var, 11, which]);
        };
        w.op(OP_DECORATE, &[ids.position_block, 2]);
        w.op(
            OP_MEMBER_DECORATE,
            &[ids.position_block, 0, 11, BUILTIN_POSITION],
        );
        let layout = self.plan.pos_block_layout();
        if let Some(m) = layout.point_size_member {
            w.op(
                OP_MEMBER_DECORATE,
                &[ids.position_block, m, 11, BUILTIN_POINT_SIZE],
            );
        }
        if let Some(m) = layout.clip_member {
            w.op(
                OP_MEMBER_DECORATE,
                &[ids.position_block, m, 11, BUILTIN_CLIP_DISTANCE],
            );
        }
        if let Some(m) = layout.cull_member {
            w.op(
                OP_MEMBER_DECORATE,
                &[ids.position_block, m, 11, BUILTIN_CULL_DISTANCE],
            );
        }
        builtin(w, ids.indices, BUILTIN_PRIMITIVE_TRIANGLE_INDICES);
        for &(k, var) in &ids.params {
            w.op(OP_DECORATE, &[var, DECORATION_LOCATION, u32::from(k)]);
        }
        if let Some(var) = ids.workgroup_id {
            builtin(w, var, BUILTIN_WORKGROUP_ID);
        }
        if let Some(var) = ids.num_workgroups {
            builtin(w, var, BUILTIN_NUM_WORKGROUPS);
        }
        if let Some(var) = ids.subgroup_id {
            builtin(w, var, BUILTIN_SUBGROUP_ID);
        }
    }
}
