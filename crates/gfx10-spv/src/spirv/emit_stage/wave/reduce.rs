//! Absorbed wave-reduction region lowering (`wave_reduce_step`).
use super::*;

impl StageEmit<'_> {
    pub(in crate::spirv::emit_stage) fn wave_reduce_step(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
    ) -> Result<bool, ShaderError> {
        let Some(region) = self.wave_reduce.region_at(site.0, site.1) else {
            return Ok(false);
        };
        if !self.wave_reduce.is_emit_site(region, site.0, site.1) {
            return Ok(true);
        }
        let offset = inst.machine.offset;

        let pair_to_bool =
            |writer: &mut Writer, lo: Value, hi: Option<Value>| -> Result<u32, ShaderError> {
                if !defined.contains(&lo) || self.ty(lo) != Ty::Bool || self.mask_high.contains(&lo)
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "wave reduce mask",
                    });
                }
                let lo_id = self.coerce(writer, self.slot(lo, offset)?, Ty::Bool, Ty::Bool);
                if !self.program.wave64 {
                    if hi.is_some() {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "wave reduce mask",
                        });
                    }
                    return Ok(lo_id);
                }
                let Some(hi_val) = hi else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "wave reduce mask",
                    });
                };
                if !defined.contains(&hi_val)
                    || self.ty(hi_val) != Ty::Bool
                    || self.wqm.pair_hi.get(&lo) != Some(&hi_val)
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "wave reduce mask",
                    });
                }
                if !self.split_wave64_exec {
                    return Ok(lo_id);
                }
                let hi_id = self.coerce(writer, self.slot(hi_val, offset)?, Ty::Bool, Ty::Bool);
                if hi_id == lo_id {
                    return Ok(lo_id);
                }
                let lane = self.subgroup_lane_id(writer, offset)?;
                let thirty_two = self.constant(Ty::U32, 32, offset)?;
                let is_hi = writer.id();
                writer.op(
                    OP_U_GREATER_THAN_EQUAL,
                    &[self.bool_type, is_hi, lane, thirty_two],
                );
                Ok(self.select(writer, self.bool_type, is_hi, hi_id, lo_id))
            };

        let emit_scalar_op =
            |writer: &mut Writer, op: crate::spirv::wave_reduce::ReduceOp, a: u32, b: u32| -> u32 {
                use crate::spirv::wave_reduce::ReduceOp;
                match op {
                    ReduceOp::BitwiseOr => self.binary(writer, OP_BITWISE_OR, a, b),
                    ReduceOp::BitwiseAnd => self.binary(writer, OP_BITWISE_AND, a, b),
                    ReduceOp::UMin | ReduceOp::SMin | ReduceOp::UMax | ReduceOp::SMax => {
                        let glsl_op = match op {
                            ReduceOp::UMin => GLSL_U_MIN,
                            ReduceOp::SMin => 39,
                            ReduceOp::UMax => 41,
                            ReduceOp::SMax => 42,
                            _ => unreachable!(),
                        };
                        let dst = writer.id();
                        writer.op(OP_EXT_INST, &[self.u32_type, dst, self.glsl, glsl_op, a, b]);
                        dst
                    }
                }
            };

        let quad_swap_reduce = |writer: &mut Writer,
                                op: crate::spirv::wave_reduce::ReduceOp,
                                x: u32,
                                scope: u32,
                                zero: u32,
                                one: u32|
         -> u32 {
            let x_h = writer.id();
            writer.op(
                OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                &[self.u32_type, x_h, scope, x, zero],
            );
            let x_q0 = emit_scalar_op(writer, op, x, x_h);
            let x_v = writer.id();
            writer.op(
                OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                &[self.u32_type, x_v, scope, x_q0, one],
            );
            emit_scalar_op(writer, op, x_q0, x_v)
        };

        let mut active_bool = pair_to_bool(writer, region.active_mask_lo, region.active_mask_hi)?;
        if let Some((and_lo, and_hi)) = region.active_mask_and {
            let and_bool = pair_to_bool(writer, and_lo, and_hi)?;
            if and_bool != active_bool {
                let combined = writer.id();
                writer.op(
                    OP_LOGICAL_AND,
                    &[self.bool_type, combined, active_bool, and_bool],
                );
                active_bool = combined;
            }
        }
        let vx_u32 = match region.input {
            crate::spirv::wave_reduce::ReduceInput::Const(c) => {
                self.constant(Ty::U32, c, offset)?
            }
            crate::spirv::wave_reduce::ReduceInput::Vgpr(v)
            | crate::spirv::wave_reduce::ReduceInput::Sgpr(v) => {
                let in_ty = self.ty(v);
                if !defined.contains(&v)
                    || in_ty == Ty::Bool
                    || self.mask_high.contains(&v)
                    || self.root_ptrs.contains_key(&v)
                    || self.vgpr_lane_ptrs.contains_key(&v)
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "wave reduce input",
                    });
                }
                let id = self.slot(v, offset)?;
                self.coerce(writer, id, in_ty, Ty::U32)
            }
        };
        let id_u32 = self.constant(Ty::U32, region.op.identity(), offset)?;
        let val = self.select(writer, self.u32_type, active_bool, vx_u32, id_u32);
        let scope = self.constant(Ty::U32, SCOPE_SUBGROUP, offset)?;
        let zero = self.constant(Ty::U32, 0, offset)?;
        let one = self.constant(Ty::U32, 1, offset)?;

        const MEMORY_OPERAND_VOLATILE: u32 = 0x0001;
        let helper_var = self.helper_invocation.ok_or(ShaderError::Unsupported {
            offset,
            what: "wave reduce helper invocation",
        })?;
        let is_helper = writer.id();
        writer.op(
            OP_LOAD,
            &[
                self.bool_type,
                is_helper,
                helper_var,
                MEMORY_OPERAND_VOLATILE,
            ],
        );

        let r = match region.case {
            crate::spirv::wave_reduce::ReductionCase::CoveredOnlyA1 => {
                let r = writer.id();
                writer.op(
                    region.op.spirv_opcode(),
                    &[self.u32_type, r, scope, GROUP_OP_REDUCE, val],
                );
                r
            }
            crate::spirv::wave_reduce::ReductionCase::QuadPreReduceA2 => {
                let qall = quad_swap_reduce(writer, region.op, val, scope, zero, one);
                // Mask helper invocations back to the op's neutral identity after
                // quad pre-reduction so all-helper dummy quads launched on multi-quad
                // subgroups (e.g. 4x2 raster blocks) contribute zero noise.
                let qall_covered = self.select(writer, self.u32_type, is_helper, id_u32, qall);
                let r = writer.id();
                writer.op(
                    region.op.spirv_opcode(),
                    &[self.u32_type, r, scope, GROUP_OP_REDUCE, qall_covered],
                );
                r
            }
        };
        let r_safe = self.select(writer, self.u32_type, is_helper, id_u32, r);
        let r_all = quad_swap_reduce(writer, region.op, r_safe, scope, zero, one);

        for &v_out in region.live_out_vgprs.iter().chain(&region.live_out_sgprs) {
            let dst_ty = self.ty(v_out);
            if dst_ty == Ty::Bool
                || self.mask_high.contains(&v_out)
                || self.root_ptrs.contains_key(&v_out)
                || self.vgpr_lane_ptrs.contains_key(&v_out)
            {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "wave reduce live out",
                });
            }
            let coerced = self.coerce(writer, r_all, Ty::U32, dst_ty);
            let dst = self.slot(v_out, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.type_id(dst_ty), dst, coerced]);
            defined.insert(v_out);
        }

        for &v_dead in &region.dead_temp_vgprs {
            let dst_ty = self.ty(v_dead);
            if dst_ty == Ty::Bool
                || self.mask_high.contains(&v_dead)
                || self.root_ptrs.contains_key(&v_dead)
                || self.vgpr_lane_ptrs.contains_key(&v_dead)
            {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "wave reduce dead temp",
                });
            }
            let dummy_id = self.coerce(writer, zero, Ty::U32, dst_ty);
            let dst = self.slot(v_dead, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.type_id(dst_ty), dst, dummy_id]);
            defined.insert(v_dead);
        }

        if !defined.contains(&region.active_exec_lo)
            || self.ty(region.active_exec_lo) != Ty::Bool
            || self.mask_high.contains(&region.active_exec_lo)
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "wave reduce exec mask",
            });
        }
        let exec_lo_id = self.coerce(
            writer,
            self.slot(region.active_exec_lo, offset)?,
            Ty::Bool,
            Ty::Bool,
        );
        let exec_hi_id = if self.program.wave64 {
            let Some(hi) = region.active_exec_hi else {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "wave reduce exec mask",
                });
            };
            if !defined.contains(&hi)
                || self.ty(hi) != Ty::Bool
                || self.wqm.pair_hi.get(&region.active_exec_lo) != Some(&hi)
            {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "wave reduce exec mask",
                });
            }
            if self.split_wave64_exec {
                self.coerce(writer, self.slot(hi, offset)?, Ty::Bool, Ty::Bool)
            } else {
                exec_lo_id
            }
        } else {
            if region.active_exec_hi.is_some() {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "wave reduce exec mask",
                });
            }
            exec_lo_id
        };
        for &(is_hi, dst_val) in region
            .exit_exec_writes
            .iter()
            .chain(&region.saved_live_out_writes)
        {
            if self.ty(dst_val) != Ty::Bool || (!is_hi && self.mask_high.contains(&dst_val)) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "wave reduce exec write",
                });
            }
            let src_id = if self.split_wave64_exec && is_hi {
                exec_hi_id
            } else {
                exec_lo_id
            };
            let dst = self.slot(dst_val, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, src_id]);
            defined.insert(dst_val);
        }

        Ok(true)
    }
}
