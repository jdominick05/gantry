//! `v_permlane16_b32` / `v_permlanex16_b32` lowering and permlane classification helpers.
use super::*;

impl StageEmit<'_> {
    pub(in crate::spirv::emit_stage) fn fragment_exec_class_at(&self, site: (usize, usize)) -> ExecClass {
        self.fragment_exec_classes
            .map_or(ExecClass::Unsafe, |classes| {
                classes.exec_class_at(self.program, site)
            })
    }

    /// Quad-local `v_permlane16_b32` lowering via `OpGroupNonUniformQuadBroadcast`.
    #[allow(clippy::too_many_arguments)]
    fn quad_permlane_read(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        src0_val: u32,
        quad: PermlaneQuadLocal,
        fi: bool,
        offset: usize,
    ) -> Result<(u32, Option<u32>), ShaderError> {
        let scope = self.subgroup_scope(offset)?;
        let exec_lane = if !fi {
            Some(self.dpp_exec_lane(writer, defined, inst)?)
        } else {
            None
        };
        let count = if quad.quad_uniform { 4 } else { 16 };
        let mut bcast_val = [None; 4];
        let mut bcast_exec = [None; 4];
        for place in 0..count {
            let q = quad.lane_in_quad(place) as usize;
            if bcast_val[q].is_none() {
                let index = self.constant(Ty::U32, q as u32, offset)?;
                let id = writer.id();
                writer.op(
                    OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
                    &[self.u32_type, id, scope, src0_val, index],
                );
                bcast_val[q] = Some(id);
                if let Some(exec) = exec_lane {
                    let eid = writer.id();
                    writer.op(
                        OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
                        &[self.bool_type, eid, scope, exec, index],
                    );
                    bcast_exec[q] = Some(eid);
                }
            }
        }
        if quad.quad_uniform {
            let q3 = quad.lane_in_quad(3) as usize;
            let mut val = bcast_val[q3].expect("broadcast above");
            let mut valid = bcast_exec[q3];
            if (0..3).all(|place| quad.lane_in_quad(place) as usize == q3) {
                return Ok((val, valid));
            }
            let lane = self.subgroup_lane_id(writer, offset)?;
            let three = self.constant(Ty::U32, 3, offset)?;
            let place = self.binary(writer, OP_BITWISE_AND, lane, three);
            for at in (0..3u32).rev() {
                let q = quad.lane_in_quad(at) as usize;
                let at_const = self.constant(Ty::U32, at, offset)?;
                let here = self.compare(writer, OP_I_EQUAL, place, at_const);
                val = self.select(
                    writer,
                    self.u32_type,
                    here,
                    bcast_val[q].expect("broadcast above"),
                    val,
                );
                if let Some(v_cur) = valid {
                    let v_at = bcast_exec[q].expect("exec broadcast above");
                    valid = Some(self.select(writer, self.bool_type, here, v_at, v_cur));
                }
            }
            return Ok((val, valid));
        }

        let lane = self.subgroup_lane_id(writer, offset)?;
        let two = self.constant(Ty::U32, 2, offset)?;
        let three = self.constant(Ty::U32, 3, offset)?;
        let seven = self.constant(Ty::U32, 7, offset)?;
        let eight = self.constant(Ty::U32, 8, offset)?;
        let fifteen = self.constant(Ty::U32, 15, offset)?;
        let s1_val = self.constant(Ty::U32, quad.s1, offset)?;
        let s2_val = self.constant(Ty::U32, quad.s2, offset)?;
        let lane_in_row = self.binary(writer, OP_BITWISE_AND, lane, fifteen);
        let hi_bit = self.binary(writer, OP_BITWISE_AND, lane_in_row, eight);
        let hi_half = self.compare(writer, OP_I_NOT_EQUAL, hi_bit, self.zero);
        let sel_word = self.select(writer, self.u32_type, hi_half, s2_val, s1_val);
        let nibble_idx = self.binary(writer, OP_BITWISE_AND, lane_in_row, seven);
        let shift = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, nibble_idx, two);
        let shifted = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, sel_word, shift);
        let sel = self.binary(writer, OP_BITWISE_AND, shifted, three);

        let mut present = [0usize; 4];
        let mut count_present = 0;
        for q in 0..4 {
            if bcast_val[q].is_some() {
                present[count_present] = q;
                count_present += 1;
            }
        }
        let last_q = present[count_present - 1];
        let mut val = bcast_val[last_q].expect("broadcast above");
        let mut valid = bcast_exec[last_q];
        for &q in present[..count_present - 1].iter().rev() {
            let q_const = self.constant(Ty::U32, q as u32, offset)?;
            let here = self.compare(writer, OP_I_EQUAL, sel, q_const);
            val = self.select(
                writer,
                self.u32_type,
                here,
                bcast_val[q].expect("broadcast above"),
                val,
            );
            if let Some(v_cur) = valid {
                let v_q = bcast_exec[q].expect("exec broadcast above");
                valid = Some(self.select(writer, self.bool_type, here, v_q, v_cur));
            }
        }
        Ok((val, valid))
    }

    /// Lower `v_permlane16_b32` and `v_permlanex16_b32` (RDNA 2 ISA §12.12).
    pub(in crate::spirv::emit_stage) fn permlane_inst(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let Fields::Valu(v) = &inst.fields else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let Some(Operand::Vector {
            reg: dst_reg,
            dwords: 1,
        }) = v.dst
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if v.src.len() != 3 {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let Some(&(_, dst_value)) = inst.writes.iter().find(|(reg, _)| *reg == Reg::V(dst_reg))
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };

        let fi = (v.opsel & 1) != 0;
        let bound_ctrl = (v.opsel & 2) != 0;
        let quad_local = (self.stage == Stage::Fragment)
            .then(|| permlane_quad_local(inst, self.const_u32))
            .flatten();
        let mut partial_exists = false;
        let mut uniform_fallback: Option<HelperUniform> = None;

        if self.stage == Stage::Fragment {
            if quad_local.is_some() {
                if self.helper_lane_policy == HelperLanePolicy::Strict
                    && !fi
                    && self.exec_may_enable_unlaunched_at(inst, site)
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "permlane unlaunched lane",
                    });
                }
            } else if fi {
                if self.helper_lane_policy == HelperLanePolicy::Strict
                    && self.unlaunched_masks.partial_active.is_some()
                    && self
                        .unlaunched_masks
                        .exec_may_enable_unlaunched_outside_fills_with(
                            self.program,
                            &self.wave_reduce.exempt_exec_values,
                        )
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "permlane unlaunched lane",
                    });
                }
            } else {
                if self.helper_lane_policy == HelperLanePolicy::Strict
                    && self.exec_may_enable_unlaunched_at(inst, site)
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "permlane unlaunched lane",
                    });
                }
                if self.helper_lane_policy == HelperLanePolicy::Strict
                    && self.fragment_exec_class_at(site) != ExecClass::HelperOff
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "permlane helper lane",
                    });
                }
            }
        } else {
            if fi && self.unlaunched_masks.partial_active.is_some() {
                if self.helper_lane_policy == HelperLanePolicy::Strict
                    && self.exec_may_enable_unlaunched_at(inst, site)
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "permlane unlaunched lane",
                    });
                }
                partial_exists = true;
            }
            if self.helper_lane_policy == HelperLanePolicy::Strict
                && !fi
                && self.exec_may_enable_unlaunched_at(inst, site)
            {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "permlane unlaunched lane",
                });
            }
        }

        let Operand::Vector {
            reg: src0_reg,
            dwords: 1,
        } = v.src[0]
        else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "permlane operand",
            });
        };
        let src0_ir = inst
            .read(Reg::V(src0_reg))
            .ok_or(ShaderError::Unsupported {
                offset,
                what: "permlane operand",
            })?;

        if self.stage == Stage::Fragment {
            if quad_local.is_some() {
                let exec_class = self.fragment_exec_class_at(site);
                let exec_faithful = exec_class != ExecClass::Unsafe
                    || inst
                        .read(Reg::S(crate::ir::EXEC))
                        .is_some_and(|v| self.helper_faithful.is_mask(v));
                if self.helper_lane_policy == HelperLanePolicy::Strict {
                    if fi {
                        if !self.helper_faithful.is_full_at(src0_ir, site.0) {
                            return Err(ShaderError::Unsupported {
                                offset,
                                what: "permlane helper lane",
                            });
                        }
                    } else if exec_class != ExecClass::HelperOff
                        && !(exec_faithful && self.helper_faithful.is_full_at(src0_ir, site.0))
                    {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "permlane helper lane",
                        });
                    }
                }
            } else if fi {
                let uniform = self
                    .fragment_exec_classes
                    .and_then(|c| c.helper_uniform(src0_ir))
                    .filter(|k| match k {
                        HelperUniform::Const(_) => true,
                        HelperUniform::Value(val) => defined.contains(val),
                    });
                if let Some(k) = uniform {
                    let unlaunched_matches = match self.unlaunched_masks.unlaunched_state(src0_ir) {
                        UnlaunchedUniformState::Top | UnlaunchedUniformState::Unwritten => true,
                        UnlaunchedUniformState::Uniform(uk) if uk == k => true,
                        UnlaunchedUniformState::Uniform(_) | UnlaunchedUniformState::Conflict => {
                            if self.helper_lane_policy == HelperLanePolicy::Strict {
                                return Err(ShaderError::Unsupported {
                                    offset,
                                    what: "permlane unlaunched lane",
                                });
                            }
                            false
                        }
                    };
                    partial_exists = self.unlaunched_masks.partial_active.is_some();
                    if unlaunched_matches {
                        uniform_fallback = Some(k);
                    }
                } else if self.helper_lane_policy == HelperLanePolicy::Strict {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "permlane helper lane",
                    });
                } else {
                    partial_exists = self.unlaunched_masks.partial_active.is_some();
                }
            }
        } else if fi && partial_exists {
            match self.unlaunched_masks.unlaunched_state(src0_ir) {
                UnlaunchedUniformState::Uniform(k) => {
                    let dom_ok = match k {
                        HelperUniform::Const(_) => true,
                        HelperUniform::Value(val) => defined.contains(&val),
                    };
                    if dom_ok {
                        uniform_fallback = Some(k);
                    } else if self.helper_lane_policy == HelperLanePolicy::Strict {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "permlane unlaunched lane",
                        });
                    }
                }
                UnlaunchedUniformState::Unwritten | UnlaunchedUniformState::Top => {}
                UnlaunchedUniformState::Conflict => {
                    if self.helper_lane_policy == HelperLanePolicy::Strict {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "permlane unlaunched lane",
                        });
                    }
                }
            }
        }

        if !defined.contains(&src0_ir) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "shuffle source is not defined",
            });
        }
        if self.ty(src0_ir) == Ty::Bool {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask read",
            });
        }
        let src0_id = self.slot(src0_ir, offset)?;
        let src0_val = self.coerce(writer, src0_id, self.ty(src0_ir), Ty::U32);

        let result = if let Some(quad) = quad_local {
            let (shuffled, quad_valid) =
                self.quad_permlane_read(writer, defined, inst, src0_val, quad, fi, offset)?;
            if fi {
                shuffled
            } else {
                let valid = quad_valid.expect("fi=0 quad broadcast exec");
                let fallback = if bound_ctrl {
                    self.zero
                } else {
                    self.permlane_old_dst_fallback(writer, defined, inst, dst_reg)?
                };
                self.select(writer, self.u32_type, valid, shuffled, fallback)
            }
        } else {
            let mut read_selector = |s: Operand| -> Result<u32, ShaderError> {
                if matches!(s, Operand::Vector { .. }) {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "permlane selector",
                    });
                }
                if matches!(s, Operand::Scalar { code, .. } if code == crate::gfx10::NULL) {
                    return Ok(self.zero);
                }
                self.operand(writer, defined, s, Ty::U32, inst)
            };
            let s1_val = read_selector(v.src[1])?;
            let s2_val = read_selector(v.src[2])?;

            let scope = self.subgroup_scope(offset)?;
            let lane = self.subgroup_lane_id(writer, offset)?;
            let two = self.constant(Ty::U32, 2, offset)?;
            let seven = self.constant(Ty::U32, 7, offset)?;
            let eight = self.constant(Ty::U32, 8, offset)?;
            let fifteen = self.constant(Ty::U32, 15, offset)?;
            let row_mask = self.constant(Ty::U32, 0xFFFF_FFF0, offset)?;

            let lane_in_row = self.binary(writer, OP_BITWISE_AND, lane, fifteen);
            let row_base = self.binary(writer, OP_BITWISE_AND, lane, row_mask);
            let src_row_base = if name == "v_permlanex16_b32" {
                let sixteen = self.constant(Ty::U32, 16, offset)?;
                self.binary(writer, OP_BITWISE_XOR, row_base, sixteen)
            } else {
                row_base
            };
            let hi_bit = self.binary(writer, OP_BITWISE_AND, lane_in_row, eight);
            let hi_half = self.compare(writer, OP_I_NOT_EQUAL, hi_bit, self.zero);
            let sel_word = self.select(writer, self.u32_type, hi_half, s2_val, s1_val);
            let nibble_idx = self.binary(writer, OP_BITWISE_AND, lane_in_row, seven);
            let shift = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, nibble_idx, two);
            let shifted = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, sel_word, shift);
            let sel = self.binary(writer, OP_BITWISE_AND, shifted, fifteen);
            let src_lane = self.binary(writer, OP_BITWISE_OR, src_row_base, sel);

            let shuffled = writer.id();
            writer.op(
                OP_GROUP_NON_UNIFORM_SHUFFLE,
                &[self.u32_type, shuffled, scope, src0_val, src_lane],
            );

            if fi {
                if partial_exists {
                    let exists_mask = self.ballot(writer, self.true_id, offset)?;
                    let exists = writer.id();
                    writer.op(
                        OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT,
                        &[self.bool_type, exists, scope, exists_mask, src_lane],
                    );
                    let fallback = match uniform_fallback {
                        None => self.zero,
                        Some(HelperUniform::Const(bits)) => self.constant(Ty::U32, bits, offset)?,
                        Some(HelperUniform::Value(val)) => {
                            let id = self.slot(val, offset)?;
                            self.coerce(writer, id, self.ty(val), Ty::U32)
                        }
                    };
                    self.select(writer, self.u32_type, exists, shuffled, fallback)
                } else {
                    shuffled
                }
            } else {
                let exec_lane = self.dpp_exec_lane(writer, defined, inst)?;
                let mask = self.ballot(writer, exec_lane, offset)?;
                let valid = writer.id();
                writer.op(
                    OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT,
                    &[self.bool_type, valid, scope, mask, src_lane],
                );
                let fallback = if bound_ctrl {
                    self.zero
                } else {
                    self.permlane_old_dst_fallback(writer, defined, inst, dst_reg)?
                };
                self.select(writer, self.u32_type, valid, shuffled, fallback)
            }
        };

        let dst_ty = self.ty(dst_value);
        let dst = self.slot(dst_value, offset)?;
        if !self.uses_exec {
            self.put(writer, dst, result, Ty::U32, dst_ty);
        }
        let coerced = if self.uses_exec {
            self.coerce(writer, result, Ty::U32, dst_ty)
        } else {
            dst
        };
        self.finish_vector(writer, defined, inst, dst_value, coerced, dst_ty)
    }

    fn is_unwritten_entry_vgpr(&self, value: Value) -> bool {
        self.program
            .inputs
            .iter()
            .any(|(reg, v)| *v == value && matches!(reg, Reg::V(_)))
            && !self.thread_ids.iter().any(|(id, _)| *id == value)
            && !self.group_ids.iter().any(|(id, _)| *id == value)
            && !self.graphics.defined_vgprs.contains(&value)
    }

    fn permlane_old_dst_fallback(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        dst_reg: u8,
    ) -> Result<u32, ShaderError> {
        if self.helper_lane_policy == HelperLanePolicy::Approximate
            && self.keeps_old
            && inst
                .read(Reg::V(dst_reg))
                .is_some_and(|old| self.is_unwritten_entry_vgpr(old))
        {
            return Ok(self.zero);
        }
        self.old_dst(writer, defined, inst, dst_reg)
    }
}

pub(in crate::spirv) fn is_permlane(name: &str) -> bool {
    matches!(name, "v_permlane16_b32" | "v_permlanex16_b32")
}

pub(in crate::spirv) fn permlane_keeps_old(inst: &Inst) -> bool {
    is_permlane(inst.name()) && matches!(&inst.fields, Fields::Valu(v) if (v.opsel & 3) == 0)
}
