//! `exp` export parsing/recording, `OpDemoteToHelperInvocation` helper,
//! `StageEmit::exp_inst`, and auxiliary position output stores.
use super::plan::VarKey;
use super::*;

fn exp_var_key(stage: Stage, target: u8, off: usize) -> Result<VarKey, ShaderError> {
    match (stage, target) {
        (Stage::Vertex, 12) => Ok(VarKey::Builtin(0)),
        (Stage::Vertex, 32..=63) => Ok(VarKey::OutLoc(target - 32)),
        (Stage::Vertex, _) => err(off, "vertex export target"),
        (Stage::Fragment, 0..=7) => Ok(VarKey::OutLoc(target)),
        (Stage::Fragment, 8) => Ok(VarKey::Builtin(22)),
        _ => err(off, "fragment export target"),
    }
}

fn parse_exp(inst: &Inst) -> Result<(u8, [Option<Operand>; 4], bool, bool), ShaderError> {
    let Fields::Exp {
        target,
        src,
        compr,
        done,
        ..
    } = inst.fields
    else {
        return err(inst.machine.offset, inst.name());
    };
    Ok((target, src, compr, done))
}

impl GraphicsPlan {
    pub(super) fn record_exp(
        &mut self,
        inst: &Inst,
        stage: Stage,
        wqm: &WqmState,
        uses_exec: bool,
    ) -> Result<(), ShaderError> {
        let off = inst.machine.offset;
        let (target, src, compr, done) = parse_exp(inst)?;
        need(stage != Stage::Compute, off, "exp in compute stage")?;
        let ex = inst.read(Reg::S(crate::ir::EXEC));
        let narrow = uses_exec && ex.is_some_and(|v| !wqm.all_active.contains(&v));
        if stage == Stage::Fragment && done && narrow {
            self.uses_demote = true;
            self.demote_helper.get_or_insert(0);
        }
        if stage == Stage::Fragment && target == 9 {
            return Ok(());
        }
        if stage == Stage::Vertex
            && (13..=15).contains(&target)
            && self
                .widths
                .position_outputs()
                .and_then(|pos| pos.slot(target - 12))
                .is_some()
        {
            need(!compr, off, "compressed export")?;
            let comp_mask = (0..4).fold(0u8, |m, c| m | (u8::from(src[c].is_some()) << c));
            let entry = &mut self.pos_slot_writes[usize::from(target - 13)];
            entry.0 += 1;
            entry.1 |= comp_mask != 0xF;
            return Ok(());
        }
        if stage == Stage::Vertex && (32..=63).contains(&target) {
            let row = target - 32;
            let plan = plan_param_export(
                &self.widths,
                &mut self.loc_owner,
                &mut self.split_written,
                row,
                &src,
                compr,
                "16-bit export on a 32-bit row",
                off,
            )?;
            self.uses_half_export |= plan.uses_half;
            self.ensure(VarKey::OutLoc(plan.loc0), 3);
            if plan.write_slot0 {
                self.record_out_loc_write(plan.loc0, plan.en0);
            }
            if let Some(loc1) = plan.loc1 {
                self.ensure(VarKey::OutLoc(loc1), 3);
                self.record_out_loc_write(loc1, plan.en1);
            }
            return Ok(());
        }
        let key = exp_var_key(stage, target, off)?;
        let depth = stage == Stage::Fragment && target == 8;
        if compr && (stage != Stage::Fragment || depth) {
            return err(
                off,
                if depth {
                    "compressed depth export"
                } else {
                    "compressed export"
                },
            );
        }
        if depth {
            let hi_none = src[1..].iter().all(Option::is_none);
            need(hi_none, off, "stencil/coverage export")?;
            need(src[0].is_some(), off, "empty depth export")?;
            self.depth_out.get_or_insert(0);
            self.ensure(key, 4);
        } else if stage == Stage::Fragment && target < 8 {
            let out_kind = self.color_output_kinds[usize::from(target)];
            match out_kind {
                crate::ColorOutputKind::Float => {
                    self.uses_unpack_half |= compr && src.iter().any(Option::is_some);
                    self.ensure(key, 3);
                }
                crate::ColorOutputKind::Uint => {
                    self.uses_uvec4_output = true;
                    if compr && src.iter().any(Option::is_some) {
                        self.extra_u32_consts.push(0xFFFF);
                        self.extra_u32_consts.push(16);
                    }
                    self.ensure(key, 10);
                }
                crate::ColorOutputKind::Sint => {
                    self.uses_uvec4_output = true;
                    self.uses_ivec4_output = true;
                    self.uses_i32_output = true;
                    if compr && src.iter().any(Option::is_some) {
                        self.extra_u32_consts.push(16);
                    }
                    self.ensure(key, 11);
                }
            }
        } else {
            if stage == Stage::Fragment {
                self.uses_unpack_half |= compr && src.iter().any(Option::is_some);
            }
            self.ensure(key, 3);
        }
        Ok(())
    }
}

pub(in crate::spirv::emit_stage) fn emit_demote_helper(
    w: &mut Writer,
    f: u32,
    fty: u32,
    fn_control: u32,
    void: u32,
    bool_ty: u32,
) {
    let (k, e, d, m) = (w.id(), w.id(), w.id(), w.id());
    w.op(OP_FUNCTION, &[void, f, fn_control, fty]);
    w.op(OP_FUNCTION_PARAMETER, &[bool_ty, k]);
    w.op(OP_LABEL, &[e]);
    w.op(OP_SELECTION_MERGE, &[m, 0]);
    w.op(OP_BRANCH_CONDITIONAL, &[k, m, d]);
    w.op(OP_LABEL, &[d]);
    w.op(5380, &[]);
    w.op(OP_BRANCH, &[m]);
    w.op(OP_LABEL, &[m]);
    w.op(OP_RETURN, &[]);
    w.op(OP_FUNCTION_END, &[]);
}

impl StageEmit<'_> {
    /// Widens/places each enabled dword of `exp param<row>` into `slots[0]`
    /// (primary `Location`) and `slots[1]` (secondary `Location`), returning
    /// `(slots, en, loc1, write_slot0)`. Every 16-bit dword is widened via
    /// `half_to_f32` (never `UnpackHalf2x16`); every 32-bit dword is read as
    /// `Ty::F32`.
    pub(in crate::spirv::emit_stage) fn widen_row_slots(
        &self,
        w: &mut Writer,
        def: &HashSet<Value>,
        inst: &Inst,
        row: u8,
        src: &[Option<Operand>; 4],
        compr: bool,
        widths: &ParamWidths,
    ) -> Result<([[u32; 4]; 2], [u8; 2], Option<u8>, bool), ShaderError> {
        let off = inst.machine.offset;
        let f0 = self.constant(Ty::F32, 0, off)?;
        let mut slots = [[f0; 4]; 2];
        let mut en = [0u8; 2];
        let half_mask = widths.half_mask(row);
        let layout = row_channel_layout(half_mask);
        if compr {
            for d in 0..2usize {
                let Some(op) = src[2 * d].or(src[2 * d + 1]) else {
                    continue;
                };
                let (slot, base) = layout[d];
                debug_assert_eq!(slot, 0);
                let packed = self.operand(w, def, op, Ty::U32, inst)?;
                for half in 0..2usize {
                    slots[0][usize::from(base) + half] =
                        self.half_to_f32(w, packed, half == 1, off)?;
                }
                en[0] |= 0b11 << base;
            }
            return Ok((slots, en, None, true));
        }
        let mut loc1 = None;
        for (c, &op_opt) in src.iter().enumerate() {
            let Some(op) = op_opt else {
                continue;
            };
            let (slot, base) = layout[c];
            let s = usize::from(slot);
            let b = usize::from(base);
            if slot == 1 && loc1.is_none() {
                loc1 = Some(widths.split_location(row).expect("validated split"));
            }
            if (half_mask >> c) & 1 != 0 {
                let packed = self.operand(w, def, op, Ty::U32, inst)?;
                for half in 0..2usize {
                    slots[s][b + half] = self.half_to_f32(w, packed, half == 1, off)?;
                }
                en[s] |= 0b11 << base;
            } else {
                slots[s][b] = self.operand(w, def, op, Ty::F32, inst)?;
                en[s] |= 0b01 << base;
            }
        }
        let write_slot0 = loc1.is_none() || en[0] != 0;
        Ok((slots, en, loc1, write_slot0))
    }

    pub(in crate::spirv::emit_stage) fn exp_inst(
        &self,
        w: &mut Writer,
        def: &HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let off = inst.machine.offset;
        let (target, src, compr, done) = parse_exp(inst)?;
        let ex = inst.read(Reg::S(crate::ir::EXEC));
        if self.stage == Stage::Fragment
            && done
            && self.uses_exec
            && ex.is_some_and(|v| !self.wqm.all_active.contains(&v))
        {
            let (h, call) = (self.graphics.demote_helper.expect("demote"), w.id());
            let exec_val = ex.expect("exec");
            if !def.contains(&exec_val) {
                return Err(ShaderError::Unsupported {
                    offset: off,
                    what: "exec mask is not defined",
                });
            }
            let ex_id = self.fragment_side_effect_guard_id(w, def, exec_val, false, off)?;
            w.op(OP_FUNCTION_CALL, &[self.void_type, call, h, ex_id]);
        }
        if self.stage == Stage::Fragment && target == 9 {
            return Ok(());
        }
        if self.stage == Stage::Vertex && (13..=15).contains(&target) {
            return self.emit_pos_aux_exp(w, def, inst, target, &src, compr);
        }
        let store_out_loc = |w: &mut Writer,
                             loc: u8,
                             var: u32,
                             comp_mask: u8,
                             vals: [u32; 4]|
         -> Result<(), ShaderError> {
            if self.graphics.multi_partial(loc) {
                let ptr_ty = self.graphics.out_f32_ptr.expect("out f32 ptr");
                for (comp, &val) in vals.iter().enumerate() {
                    if (comp_mask >> comp) & 1 != 0 {
                        let idx = self.constant(Ty::U32, comp as u32, off)?;
                        let ptr = w.id();
                        w.op(OP_ACCESS_CHAIN, &[ptr_ty, ptr, var, idx]);
                        w.op(OP_STORE, &[ptr, val]);
                    }
                }
            } else {
                let v4f = self.v4float_type.expect("v4 out");
                let out = w.id();
                w.op(
                    OP_COMPOSITE_CONSTRUCT,
                    &[v4f, out, vals[0], vals[1], vals[2], vals[3]],
                );
                w.op(OP_STORE, &[var, out]);
            }
            Ok(())
        };
        if self.stage == Stage::Vertex && (32..=63).contains(&target) {
            let row = target - 32;
            let (slots, en, loc1, write_slot0) =
                self.widen_row_slots(w, def, inst, row, &src, compr, &self.graphics.widths)?;
            if write_slot0 {
                let loc0 = self.graphics.widths.primary_location(row);
                let var0 = self.graphics.vars[&VarKey::OutLoc(loc0)].id;
                store_out_loc(w, loc0, var0, en[0], slots[0])?;
            }
            if let Some(loc1) = loc1 {
                let var1 = self.graphics.vars[&VarKey::OutLoc(loc1)].id;
                store_out_loc(w, loc1, var1, en[1], slots[1])?;
            }
            return Ok(());
        }
        let key = exp_var_key(self.stage, target, off)?;
        if self.stage == Stage::Fragment && target < 8 {
            let out_kind = self.graphics.color_output_kinds[usize::from(target)];
            if out_kind != crate::ColorOutputKind::Float {
                let mut cu = [self.zero; 4];
                if compr {
                    let c16 = self.constant(Ty::U32, 16, off)?;
                    let cmask = if out_kind == crate::ColorOutputKind::Uint {
                        Some(self.constant(Ty::U32, 0xFFFF, off)?)
                    } else {
                        None
                    };
                    for (p, pair) in src.chunks_exact(2).enumerate() {
                        if let Some(op) = pair[0].or(pair[1]) {
                            let pk = self.operand(w, def, op, Ty::U32, inst)?;
                            if pair[0].is_some() {
                                let lo = if let Some(mask) = cmask {
                                    let id = w.id();
                                    w.op(OP_BITWISE_AND, &[self.u32_type, id, pk, mask]);
                                    id
                                } else {
                                    let shl = w.id();
                                    w.op(OP_SHIFT_LEFT_LOGICAL, &[self.u32_type, shl, pk, c16]);
                                    let sar = w.id();
                                    w.op(
                                        OP_SHIFT_RIGHT_ARITHMETIC,
                                        &[self.u32_type, sar, shl, c16],
                                    );
                                    sar
                                };
                                cu[p * 2] = lo;
                            }
                            if pair[1].is_some() {
                                let hi = w.id();
                                let op_sh = if cmask.is_some() {
                                    OP_SHIFT_RIGHT_LOGICAL
                                } else {
                                    OP_SHIFT_RIGHT_ARITHMETIC
                                };
                                w.op(op_sh, &[self.u32_type, hi, pk, c16]);
                                cu[p * 2 + 1] = hi;
                            }
                        }
                    }
                } else {
                    for (ch, op) in cu.iter_mut().zip(src.iter()) {
                        if let Some(op) = *op {
                            *ch = self.operand(w, def, op, Ty::U32, inst)?;
                        }
                    }
                }
                let var = self.graphics.vars[&key].id;
                let u4 = self.uvec4_type.expect("uvec4 out");
                let out_u4 = w.id();
                w.op(
                    OP_COMPOSITE_CONSTRUCT,
                    &[u4, out_u4, cu[0], cu[1], cu[2], cu[3]],
                );
                let store_val = if out_kind == crate::ColorOutputKind::Sint {
                    let i4 = self.ivec4_type.expect("ivec4 out");
                    let out_i4 = w.id();
                    w.op(OP_BITCAST, &[i4, out_i4, out_u4]);
                    out_i4
                } else {
                    out_u4
                };
                w.op(OP_STORE, &[var, store_val]);
                return Ok(());
            }
        }
        let mut c = [self.constant(Ty::F32, 0, off)?; 4];
        if compr {
            for (p, pair) in src.chunks_exact(2).enumerate() {
                if let Some(op) = pair[0].or(pair[1]) {
                    let v2f = self.v2float_type.expect("v2float");
                    let (u, pk) = (w.id(), self.operand(w, def, op, Ty::U32, inst)?);
                    w.op(OP_EXT_INST, &[v2f, u, self.glsl, 62, pk]);
                    for (s, pres) in pair.iter().enumerate() {
                        if pres.is_some() {
                            let e = w.id();
                            w.op(OP_COMPOSITE_EXTRACT, &[self.f32_type, e, u, s as u32]);
                            c[p * 2 + s] = e;
                        }
                    }
                }
            }
        } else {
            for (ch, op) in c.iter_mut().zip(src.iter()) {
                if let Some(op) = *op {
                    *ch = self.operand(w, def, op, Ty::F32, inst)?;
                }
            }
        }
        if self.stage == Stage::Vertex && target == 12 && self.flip_y {
            let neg = w.id();
            w.op(127, &[self.f32_type, neg, c[1]]);
            c[1] = neg;
        }
        let var = self.graphics.vars[&key].id;
        if self.stage == Stage::Fragment && target == 8 {
            w.op(OP_STORE, &[var, c[0]]);
            return Ok(());
        }
        let v4f = self.v4float_type.expect("v4 out");
        let out = w.id();
        w.op(OP_COMPOSITE_CONSTRUCT, &[v4f, out, c[0], c[1], c[2], c[3]]);
        w.op(OP_STORE, &[var, out]);
        Ok(())
    }

    fn store_distance(
        &self,
        w: &mut Writer,
        key: VarKey,
        index: u8,
        val_f32: u32,
        off: usize,
    ) -> Result<(), ShaderError> {
        let var = self.graphics.vars[&key].id;
        let ptr_ty = self.graphics.out_f32_ptr.expect("out f32 ptr");
        let idx = self.constant(Ty::U32, u32::from(index), off)?;
        let ptr = w.id();
        w.op(OP_ACCESS_CHAIN, &[ptr_ty, ptr, var, idx]);
        w.op(OP_STORE, &[ptr, val_f32]);
        Ok(())
    }

    pub(super) fn store_pos_channel_zero(
        &self,
        w: &mut Writer,
        ch: PosChannel,
        f0: u32,
    ) -> Result<(), ShaderError> {
        match ch {
            PosChannel::Unused | PosChannel::Scalar(PosSemantic::Unsupported) => {}
            PosChannel::Scalar(PosSemantic::PointSize) => {
                w.op(OP_STORE, &[self.graphics.vars[&VarKey::Builtin(1)].id, f0]);
            }
            PosChannel::Scalar(PosSemantic::ClipDistance(idx)) => {
                self.store_distance(w, VarKey::Builtin(3), idx, f0, 0)?;
            }
            PosChannel::Scalar(PosSemantic::CullDistance(idx)) => {
                self.store_distance(w, VarKey::Builtin(4), idx, f0, 0)?;
            }
            PosChannel::ClipAndCull { clip, cull } => {
                self.store_distance(w, VarKey::Builtin(3), clip, f0, 0)?;
                self.store_distance(w, VarKey::Builtin(4), cull, f0, 0)?;
            }
            PosChannel::Scalar(PosSemantic::Layer) => {
                let i0 = self.i32_constants[&0];
                w.op(OP_STORE, &[self.graphics.vars[&VarKey::Builtin(9)].id, i0]);
            }
            PosChannel::Scalar(PosSemantic::ViewportIndex) => {
                let i0 = self.i32_constants[&0];
                w.op(OP_STORE, &[self.graphics.vars[&VarKey::Builtin(10)].id, i0]);
            }
            PosChannel::PackedLayerViewport { layer, viewport } => {
                if !layer && !viewport {
                    return Ok(());
                }
                let i0 = self.i32_constants[&0];
                if layer {
                    w.op(OP_STORE, &[self.graphics.vars[&VarKey::Builtin(9)].id, i0]);
                }
                if viewport {
                    w.op(OP_STORE, &[self.graphics.vars[&VarKey::Builtin(10)].id, i0]);
                }
            }
        }
        Ok(())
    }

    fn emit_pos_aux_exp(
        &self,
        w: &mut Writer,
        def: &HashSet<Value>,
        inst: &Inst,
        target: u8,
        src: &[Option<Operand>; 4],
        compr: bool,
    ) -> Result<(), ShaderError> {
        let off = inst.machine.offset;
        let Some(channels) = self
            .graphics
            .widths
            .position_outputs()
            .and_then(|pos| pos.slot(target - 12))
        else {
            return err(off, "vertex export target");
        };
        need(!compr, off, "compressed export")?;
        let multi_partial = self
            .graphics
            .pos_slot_multi_partial(usize::from(target - 13));
        for (ch_idx, &ch) in channels.iter().enumerate() {
            let op_opt = src[ch_idx];
            if op_opt.is_none() {
                if !multi_partial {
                    let f0 = self.constant(Ty::F32, 0, off)?;
                    self.store_pos_channel_zero(w, ch, f0)?;
                }
                continue;
            }
            let op = op_opt.expect("checked");
            match ch {
                PosChannel::Unused | PosChannel::Scalar(PosSemantic::Unsupported) => {}
                PosChannel::Scalar(PosSemantic::PointSize) => {
                    let val = self.operand(w, def, op, Ty::F32, inst)?;
                    w.op(OP_STORE, &[self.graphics.vars[&VarKey::Builtin(1)].id, val]);
                }
                PosChannel::Scalar(PosSemantic::ClipDistance(idx)) => {
                    let val = self.operand(w, def, op, Ty::F32, inst)?;
                    self.store_distance(w, VarKey::Builtin(3), idx, val, off)?;
                }
                PosChannel::Scalar(PosSemantic::CullDistance(idx)) => {
                    let val = self.operand(w, def, op, Ty::F32, inst)?;
                    self.store_distance(w, VarKey::Builtin(4), idx, val, off)?;
                }
                PosChannel::ClipAndCull { clip, cull } => {
                    let val = self.operand(w, def, op, Ty::F32, inst)?;
                    self.store_distance(w, VarKey::Builtin(3), clip, val, off)?;
                    self.store_distance(w, VarKey::Builtin(4), cull, val, off)?;
                }
                PosChannel::Scalar(PosSemantic::Layer) => {
                    let raw = self.operand(w, def, op, Ty::U32, inst)?;
                    let i32_ty = self.i32_type.expect("i32 out");
                    let val = w.id();
                    w.op(OP_BITCAST, &[i32_ty, val, raw]);
                    w.op(OP_STORE, &[self.graphics.vars[&VarKey::Builtin(9)].id, val]);
                }
                PosChannel::Scalar(PosSemantic::ViewportIndex) => {
                    let raw = self.operand(w, def, op, Ty::U32, inst)?;
                    let i32_ty = self.i32_type.expect("i32 out");
                    let val = w.id();
                    w.op(OP_BITCAST, &[i32_ty, val, raw]);
                    w.op(
                        OP_STORE,
                        &[self.graphics.vars[&VarKey::Builtin(10)].id, val],
                    );
                }
                PosChannel::PackedLayerViewport { layer, viewport } => {
                    if !layer && !viewport {
                        continue;
                    }
                    let raw = self.operand(w, def, op, Ty::U32, inst)?;
                    let i32_ty = self.i32_type.expect("i32 out");
                    if layer {
                        let mask = self.constant(Ty::U32, 0x7FF, off)?;
                        let masked = w.id();
                        w.op(OP_BITWISE_AND, &[self.u32_type, masked, raw, mask]);
                        let val = w.id();
                        w.op(OP_BITCAST, &[i32_ty, val, masked]);
                        w.op(OP_STORE, &[self.graphics.vars[&VarKey::Builtin(9)].id, val]);
                    }
                    if viewport {
                        let shift = self.constant(Ty::U32, 16, off)?;
                        let shifted = w.id();
                        w.op(
                            OP_SHIFT_RIGHT_LOGICAL,
                            &[self.u32_type, shifted, raw, shift],
                        );
                        let mask = self.constant(Ty::U32, 0xF, off)?;
                        let masked = w.id();
                        w.op(OP_BITWISE_AND, &[self.u32_type, masked, shifted, mask]);
                        let val = w.id();
                        w.op(OP_BITCAST, &[i32_ty, val, masked]);
                        w.op(
                            OP_STORE,
                            &[self.graphics.vars[&VarKey::Builtin(10)].id, val],
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
