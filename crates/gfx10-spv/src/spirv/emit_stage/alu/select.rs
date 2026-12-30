//! Conditional mask/select (`v_cndmask_b32`, `s_cselect_*`) and SCC helpers.
use super::*;

impl StageEmit<'_> {
    /// Read the lane mask operand (`vcc`, `exec`, or an aligned mask SGPR pair
    /// `s[d:d+1]`) for `v_cndmask_b32` as a per-lane `bool`.
    pub(in crate::spirv::emit_stage) fn cndmask_condition(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        mask_operand: Operand,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        if matches!(
            mask_operand,
            Operand::Scalar {
                code: crate::gfx10::NULL,
                ..
            }
        ) {
            return Ok(self.false_id);
        }
        let expected_dwords = if self.program.wave64 { 2 } else { 1 };
        let Operand::Scalar { code, dwords } = mask_operand else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "cndmask mask",
            });
        };
        let valid_code = if self.program.wave64 {
            (code <= crate::ir::VCC && code % 2 == 0) || code == crate::ir::EXEC
        } else {
            code <= crate::ir::VCC || code == crate::ir::EXEC
        };
        if dwords != expected_dwords || !valid_code {
            return Err(ShaderError::Unsupported {
                offset,
                what: "cndmask mask",
            });
        }
        if code == crate::ir::EXEC && !self.uses_exec {
            return Ok(self.true_id);
        }
        let mask = inst.read(Reg::S(code)).ok_or(ShaderError::Unsupported {
            offset,
            what: "cndmask mask",
        })?;
        if self.program.wave64
            && code == crate::ir::VCC
            && let Some(high) = inst.read(Reg::S(code + 1))
            && (self.ty(mask) == Ty::Bool) != (self.ty(high) == Ty::Bool)
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        if !defined.contains(&mask) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "cndmask mask is not defined",
            });
        }
        if self.ty(mask) == Ty::Bool {
            if self.mask_high.contains(&mask) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "cndmask mask",
                });
            }
            if self.program.wave64 && code <= crate::ir::VCC {
                let high = inst
                    .read(Reg::S(code + 1))
                    .ok_or(ShaderError::Unsupported {
                        offset,
                        what: "cndmask mask",
                    })?;
                if self.ty(high) != Ty::Bool {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: if code == crate::ir::VCC {
                            "raw mask write"
                        } else {
                            "cndmask mask"
                        },
                    });
                }
                if !defined.contains(&high) {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "cndmask mask is not defined",
                    });
                }
            }
            if code == crate::ir::EXEC {
                return self.exec_lane_bool(writer, defined, inst);
            }
            return Ok(self.coerce(writer, self.slot(mask, offset)?, self.ty(mask), Ty::Bool));
        }
        if self.program.wave64 {
            if code == crate::ir::VCC {
                let high = inst
                    .read(Reg::S(code + 1))
                    .ok_or(ShaderError::Unsupported {
                        offset,
                        what: "cndmask mask",
                    })?;
                if self.ty(high) == Ty::Bool {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "raw mask write",
                    });
                }
            }
            self.int_pair_mask_bool(writer, defined, inst, &mask_operand, "cndmask mask")
        } else {
            self.int_dword_mask_bool(writer, defined, inst, &mask_operand, "cndmask mask")
        }
    }

    pub(in crate::spirv::emit_stage) fn alu_cndmask(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let sources = operands(inst);
        if sources.len() < 3 {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let condition = self.cndmask_condition(writer, defined, inst, sources[2])?;
        let left_raw = self.operand(writer, defined, sources[0], Ty::U32, inst)?;
        let right_raw = self.operand(writer, defined, sources[1], Ty::U32, inst)?;
        let left = self.apply_valu_src_mods(writer, left_raw, 0, Ty::U32, true, inst)?;
        let right = self.apply_valu_src_mods(writer, right_raw, 1, Ty::U32, true, inst)?;
        let old_u32 = self.read_old_dst_u32(writer, defined, inst, offset)?;
        let Some(&(_, value)) = inst.writes.first() else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let dst = self.slot(value, offset)?;
        let target = if self.uses_exec { writer.id() } else { dst };
        let Fields::Valu(valu) = &inst.fields else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let has_post = valu.sdwa.is_some_and(|sdwa| sdwa.dst_sel != 6);
        let op_target = if has_post { writer.id() } else { target };
        // V_CNDMASK_B32 is `VCC ? S1 : S0`; OpSelect takes the true
        // object first.
        writer.op(
            OP_SELECT,
            &[self.u32_type, op_target, condition, right, left],
        );
        self.apply_valu_post(writer, op_target, Ty::U32, valu, old_u32, target, offset)?;
        self.finish_vector_pc_safe(writer, defined, inst, value, target, Ty::U32)?;
        Ok(())
    }

    /// The SCC an instruction reads, as a boolean. SCC is one wave-wide bit:
    /// scalar operands are the same in every invocation, so the boolean is
    /// too.
    pub(in crate::spirv::emit_stage) fn scc_in(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let value = inst.read(Reg::Scc).ok_or(ShaderError::Unsupported {
            offset,
            what: "scc operand",
        })?;
        if !defined.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "scc operand is not defined",
            });
        }
        let id = self.slot(value, offset)?;
        Ok(self.coerce(writer, id, self.ty(value), Ty::Bool))
    }

    /// Write the SCC a scalar opcode leaves into `flag`, by the GFX10 rule
    /// for that opcode. `args` are the operands, `result` the 32-bit result
    /// and `carry` the incoming SCC as 0/1 for `s_addc_u32`/`s_subb_u32`.
    pub(in crate::spirv::emit_stage) fn scc_out(
        &self,
        writer: &mut Writer,
        rule: SccRule,
        args: &[u32],
        result: u32,
        carry: Option<u32>,
        flag: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        match (rule, carry) {
            // `S0 + S1` wraps exactly when the sum is below an operand.
            (SccRule::Carry, None) => {
                writer.op(OP_U_LESS_THAN, &[self.bool_type, flag, result, args[0]]);
            }
            // `S0 + S1 + C`: a carry out of the first add, or out of adding
            // the carry (only when `S0 + S1` is 0xFFFFFFFF and C is 1).
            (SccRule::Carry, Some(_)) => {
                let partial = writer.id();
                writer.op(OP_IADD, &[self.u32_type, partial, args[0], args[1]]);
                let first = writer.id();
                writer.op(OP_U_LESS_THAN, &[self.bool_type, first, partial, args[0]]);
                let second = writer.id();
                writer.op(OP_U_LESS_THAN, &[self.bool_type, second, result, partial]);
                writer.op(OP_LOGICAL_OR, &[self.bool_type, flag, first, second]);
            }
            // `S1 > S0`.
            (SccRule::Borrow, None) => {
                writer.op(OP_U_LESS_THAN, &[self.bool_type, flag, args[0], args[1]]);
            }
            // `S1 + C > S0`: `S1 > S0`, or `S0 - S1` is below the borrow
            // (0 with C = 1).
            (SccRule::Borrow, Some(carry)) => {
                let first = writer.id();
                writer.op(OP_U_LESS_THAN, &[self.bool_type, first, args[0], args[1]]);
                let partial = writer.id();
                writer.op(OP_I_SUB, &[self.u32_type, partial, args[0], args[1]]);
                let second = writer.id();
                writer.op(OP_U_LESS_THAN, &[self.bool_type, second, partial, carry]);
                writer.op(OP_LOGICAL_OR, &[self.bool_type, flag, first, second]);
            }
            // Both operands of one sign and the result of the other: the
            // sign bit of `(S0 ^ D) & (S1 ^ D)`.
            (SccRule::AddOverflow, _) => {
                let left = writer.id();
                writer.op(OP_BITWISE_XOR, &[self.u32_type, left, args[0], result]);
                let right = writer.id();
                writer.op(OP_BITWISE_XOR, &[self.u32_type, right, args[1], result]);
                let both = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, both, left, right]);
                writer.op(OP_S_LESS_THAN, &[self.bool_type, flag, both, self.zero]);
            }
            // Operands of different signs and the result's sign not S0's:
            // the sign bit of `(S0 ^ S1) & (S0 ^ D)`.
            (SccRule::SubOverflow, _) => {
                let operands = writer.id();
                writer.op(OP_BITWISE_XOR, &[self.u32_type, operands, args[0], args[1]]);
                let changed = writer.id();
                writer.op(OP_BITWISE_XOR, &[self.u32_type, changed, args[0], result]);
                let both = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, both, operands, changed]);
                writer.op(OP_S_LESS_THAN, &[self.bool_type, flag, both, self.zero]);
            }
            (SccRule::Nonzero, _) => {
                writer.op(OP_I_NOT_EQUAL, &[self.bool_type, flag, result, self.zero]);
            }
            (SccRule::MinU, _) => {
                writer.op(OP_U_LESS_THAN, &[self.bool_type, flag, args[0], args[1]]);
            }
            (SccRule::MaxU, _) => {
                writer.op(OP_U_GREATER_THAN, &[self.bool_type, flag, args[0], args[1]]);
            }
            (SccRule::LshlAddOverflow(k), _) => {
                let hi_shift = self.constant(Ty::U32, 32 - k, offset)?;
                let hi = writer.id();
                writer.op(
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[self.u32_type, hi, args[0], hi_shift],
                );
                let shift_over = writer.id();
                writer.op(OP_I_NOT_EQUAL, &[self.bool_type, shift_over, hi, self.zero]);
                let add_over = writer.id();
                writer.op(OP_U_LESS_THAN, &[self.bool_type, add_over, result, args[1]]);
                writer.op(OP_LOGICAL_OR, &[self.bool_type, flag, shift_over, add_over]);
            }
        }
        Ok(())
    }

    /// `s_cselect_b32` (`D = SCC ? S0 : S1`) and `s_cmov_b32`
    /// (`D = SCC ? S0 : old_D`).
    pub(in crate::spirv::emit_stage) fn alu_cselect(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let sources: [Operand; 2] = if name == "s_cmov_b32" {
            let Fields::Sop {
                dst: Some(dst_op),
                src,
                ..
            } = &inst.fields
            else {
                return Err(ShaderError::Unsupported { offset, what: name });
            };
            let Some(&s0) = src.first() else {
                return Err(ShaderError::Unsupported { offset, what: name });
            };
            [s0, *dst_op]
        } else {
            let ops = operands(inst);
            if ops.len() < 2 {
                return Err(ShaderError::Unsupported { offset, what: name });
            }
            [ops[0], ops[1]]
        };
        let Some(&(reg, result)) = inst.writes.first() else {
            if is_null_dst(inst) {
                let _ = self.operand_int_or_mask_dword(writer, defined, inst, &sources[0])?;
                let _ = self.operand_int_or_mask_dword(writer, defined, inst, &sources[1])?;
                let _ = self.scc_in(writer, defined, inst)?;
                return Ok(());
            }
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        // Wave32 EXEC_LO or wave64 non-Fragment EXEC_LO/EXEC_HI destination: convert both operands per lane.
        if is_exec_reg(reg) {
            let what = "write to exec";
            if !self.allows_exec_b32_dst(reg) {
                return Err(ShaderError::Unsupported { offset, what });
            }
            let is_hi = reg == Reg::S(crate::ir::EXEC + 1);
            let left =
                self.int_dword_mask_bool_for_half(writer, defined, inst, &sources[0], is_hi, what)?;
            let right =
                self.int_dword_mask_bool_for_half(writer, defined, inst, &sources[1], is_hi, what)?;
            let condition = self.scc_in(writer, defined, inst)?;
            let selected = writer.id();
            writer.op(
                OP_SELECT,
                &[self.bool_type, selected, condition, left, right],
            );
            self.copy_value(writer, result, selected, Ty::Bool, offset)?;
            defined.insert(result);
            return Ok(());
        }
        // Wave32 `Ty::Bool` destination (VCC_LO or graphics ordinary SGPR): pure bool select.
        if !self.program.wave64 && self.ty(result) == Ty::Bool {
            let what = if reg == Reg::S(crate::ir::VCC) {
                "raw mask write"
            } else {
                name
            };
            let left = self.int_dword_mask_bool(writer, defined, inst, &sources[0], what)?;
            let right = self.int_dword_mask_bool(writer, defined, inst, &sources[1], what)?;
            let condition = self.scc_in(writer, defined, inst)?;
            let selected = writer.id();
            writer.op(
                OP_SELECT,
                &[self.bool_type, selected, condition, left, right],
            );
            self.copy_value(writer, result, selected, Ty::Bool, offset)?;
            defined.insert(result);
            return Ok(());
        }
        // Wave32 Compute/Mesh ordinary `Ty::U32` destination with a mask dword
        // and inline 0/-1: materialise the mask dword by ballot against 0/-1.
        if !self.program.wave64 {
            let mask_form = match (
                self.operand_is_mask_dword(inst, &sources[0]),
                self.operand_is_mask_dword(inst, &sources[1]),
            ) {
                (true, false) => Some(0usize),
                (false, true) => Some(1usize),
                _ => None,
            };
            if let Some(mask_index) = mask_form {
                let other_op = &sources[1 - mask_index];
                let const_bits = inline_bits(other_op).or_else(|| match *other_op {
                    Operand::Literal(bits) => Some(bits),
                    Operand::Scalar { code: 125, .. } => Some(0),
                    Operand::Scalar { code, .. }
                        if !is_exec_reg(Reg::S(code))
                            && !is_vcc_reg(Reg::S(code))
                            && code != crate::ir::M0 =>
                    {
                        inst.read(Reg::S(code))
                            .filter(|v| defined.contains(v))
                            .and_then(|v| self.const_u32.get(&v).copied())
                    }
                    _ => None,
                });
                let formed = matches!(const_bits, Some(0) | Some(u32::MAX));
                if formed {
                    let bits = const_bits.expect("checked");
                    let Operand::Scalar { code, .. } = sources[mask_index] else {
                        unreachable!("a mask dword source is scalar");
                    };
                    let mask_value = inst.read(Reg::S(code)).expect("the mask dword reads");
                    if defined.contains(&mask_value) && !self.mask_high.contains(&mask_value) {
                        let condition = self.scc_in(writer, defined, inst)?;
                        self.check_partial_unlaunched(mask_value, offset)?;
                        let mask_bool = self.slot(mask_value, offset)?;
                        let ballot = self.ballot_data_mask(writer, mask_bool, offset)?;
                        let packed = self.ballot_half(writer, ballot, 0);
                        let const_dword = self.constant(Ty::U32, bits, offset)?;
                        let (src0_dword, src1_dword) = if mask_index == 0 {
                            (packed, const_dword)
                        } else {
                            (const_dword, packed)
                        };
                        let dst = self.slot(result, offset)?;
                        writer.op(
                            OP_SELECT,
                            &[self.u32_type, dst, condition, src0_dword, src1_dword],
                        );
                        defined.insert(result);
                        return Ok(());
                    }
                }
            }
        }
        let left = self.operand_int_or_mask_dword(writer, defined, inst, &sources[0])?;
        let right = self.operand_int_or_mask_dword(writer, defined, inst, &sources[1])?;
        let condition = self.scc_in(writer, defined, inst)?;
        let dst = self.slot(result, offset)?;
        writer.op(OP_SELECT, &[self.u32_type, dst, condition, left, right]);
        defined.insert(result);
        Ok(())
    }

    /// `s_cselect_b64`: `D.u64 = SCC ? S0.u64 : S1.u64`, SCC unchanged.
    ///
    /// Termination and forms: with both sources wave-mask pairs (VCC, EXEC
    /// or a saved pair) the result is the selected per-invocation boolean,
    /// written to every destination dword (EXEC/VCC or a saved pair); with
    /// neither source a mask pair the result is an ordinary integer pair,
    /// selected dword by dword, and a VCC/EXEC destination is a raw mask
    /// write. One mask source with the inline constant `0` or `-1` selects
    /// between the mask and the constant boolean (#379 scope addition):
    /// an ordinary destination materialises the result by ballot, with the
    /// unlaunched-bits check of the mixed logic ops. Any other mask/integer
    /// mix is refused by name. Inline integer constants act as the
    /// sign-extended 64-bit operands `wide_pair` reads; a 32-bit literal
    /// or a float/inline-flag source is refused there or by name below.
    pub(in crate::spirv::emit_stage) fn alu_cselect_b64(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let sources: [Operand; 2] = if name == "s_cmov_b64" {
            let Fields::Sop {
                dst: Some(dst_op),
                src,
                ..
            } = &inst.fields
            else {
                return Err(ShaderError::Unsupported { offset, what: name });
            };
            let Some(&s0) = src.first() else {
                return Err(ShaderError::Unsupported { offset, what: name });
            };
            [s0, *dst_op]
        } else {
            let ops = operands(inst);
            if ops.len() < 2 {
                return Err(ShaderError::Unsupported { offset, what: name });
            }
            [ops[0], ops[1]]
        };
        let sources = &sources[..];
        for source in &sources[..2] {
            if mask_flag(source) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "mask flag operand",
                });
            }
            if mask_operand(source).is_some() {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "raw mask read",
                });
            }
        }
        let left_mask = self.operand_is_mask_pair(inst, &sources[0]);
        let right_mask = self.operand_is_mask_pair(inst, &sources[1]);
        let data: Vec<(Reg, Value)> = inst
            .writes
            .iter()
            .filter(|(reg, _)| *reg != Reg::Scc)
            .copied()
            .collect();
        if data.is_empty() {
            if is_null_dst(inst) {
                let _ = self.scc_in(writer, defined, inst)?;
                if left_mask {
                    let _ = self.mask_pair_ids(writer, inst, &sources[0], 2, defined, name)?;
                } else {
                    let _ = self.wide_pair(writer, defined, inst, sources[0])?;
                }
                if right_mask {
                    let _ = self.mask_pair_ids(writer, inst, &sources[1], 2, defined, name)?;
                } else {
                    let _ = self.wide_pair(writer, defined, inst, sources[1])?;
                }
                return Ok(());
            }
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let bool_dst = data
            .iter()
            .any(|&(reg, val)| is_exec_reg(reg) || self.ty(val) == Ty::Bool);
        let emit_select_mask = |writer: &mut Writer,
                                defined: &mut std::collections::HashSet<Value>|
         -> Result<(), ShaderError> {
            let condition = self.scc_in(writer, defined, inst)?;
            let left = self.int_pair_mask_bool(writer, defined, inst, &sources[0], name)?;
            let right = self.int_pair_mask_bool(writer, defined, inst, &sources[1], name)?;
            let result = writer.id();
            writer.op(OP_SELECT, &[self.bool_type, result, condition, left, right]);
            self.write_cselect_b64_bool_data(
                writer, defined, inst, sources, &data, condition, result, name, offset,
            )
        };
        if left_mask ^ right_mask {
            // Mask pair with a constant 0 or -1 (inline or SGPR-held, #379):
            // the constant is the all-false / all-true mask for every launched
            // lane, so the result is the SCC select of the mask boolean and
            // the constant boolean. An ordinary destination holds the
            // result's per-lane bits by ballot, refusing unprovable
            // unlaunched bits as the mixed logic ops do.
            let const_of = |operand: &Operand| -> Option<bool> {
                if matches!(operand, Operand::Literal(_)) {
                    return None;
                }
                self.sgpr_const_64_bits(defined, inst, operand)
                    .and_then(|(lo, hi)| {
                        if self.program.wave64 {
                            match (lo, hi) {
                                (0, 0) => Some(false),
                                (u32::MAX, u32::MAX) => Some(true),
                                _ => None,
                            }
                        } else {
                            match lo {
                                0 => Some(false),
                                u32::MAX => Some(true),
                                _ => None,
                            }
                        }
                    })
            };
            let form = if left_mask {
                const_of(&sources[1]).map(|value| (true, value))
            } else {
                const_of(&sources[0]).map(|value| (false, value))
            };
            let Some((mask_is_left, const_val)) = form else {
                if bool_dst {
                    return emit_select_mask(writer, defined);
                }
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "mask operand mix",
                });
            };
            let mask_op = if left_mask { &sources[0] } else { &sources[1] };
            let const_op = if left_mask { &sources[1] } else { &sources[0] };
            let condition = self.scc_in(writer, defined, inst)?;
            if self.ty(data[0].1) == Ty::Bool {
                // Mask destination: the SCC select between the mask
                // boolean and the constant boolean.
                let mask_bool = self.int_pair_mask_bool(writer, defined, inst, mask_op, name)?;
                let const_id = if const_val {
                    self.true_id
                } else {
                    self.false_id
                };
                let (src0_bool, src1_bool) = if mask_is_left {
                    (mask_bool, const_id)
                } else {
                    (const_id, mask_bool)
                };
                let result = writer.id();
                writer.op(
                    OP_SELECT,
                    &[self.bool_type, result, condition, src0_bool, src1_bool],
                );
                return self.write_cselect_b64_bool_data(
                    writer, defined, inst, sources, &data, condition, result, name, offset,
                );
            }
            if data.len() != 2
                || data
                    .iter()
                    .any(|(reg, _)| is_exec_reg(*reg) || !matches!(reg, Reg::S(_)))
            {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "raw mask write",
                });
            }
            // Ordinary destination (#379 round 2): check the mask source's
            // unlaunched bits, materialise the mask pair by ballot (its
            // packed lane bits; wave32 high dword from the tracked upper
            // bits), then select dwords against the constant pair. The
            // result is the integer pair the hardware writes, unlaunched
            // bits included exactly when the source proves them.
            let Operand::Scalar { code, .. } = *mask_op else {
                return Err(ShaderError::Unsupported { offset, what: name });
            };
            let mask_lo = inst
                .read(Reg::S(code))
                .ok_or(ShaderError::Unsupported { offset, what: name })?;
            self.check_partial_unlaunched(mask_lo, offset)?;
            if self.program.wave64 {
                let mask_hi = inst
                    .read(Reg::S(code + 1))
                    .ok_or(ShaderError::Unsupported { offset, what: name })?;
                self.check_partial_unlaunched(mask_hi, offset)?;
            }
            let (mlo, mhi) = self.pair_int_ids(writer, defined, inst, mask_op, name, name)?;
            let (clo, chi) = self.wide_pair(writer, defined, inst, *const_op)?;
            let (src0_lo, src1_lo) = if mask_is_left { (mlo, clo) } else { (clo, mlo) };
            let (src0_hi, src1_hi) = if mask_is_left { (mhi, chi) } else { (chi, mhi) };
            let sel_lo = writer.id();
            writer.op(
                OP_SELECT,
                &[self.u32_type, sel_lo, condition, src0_lo, src1_lo],
            );
            let sel_hi = writer.id();
            writer.op(
                OP_SELECT,
                &[self.u32_type, sel_hi, condition, src0_hi, src1_hi],
            );
            for (&(_, value), id) in data.iter().zip([sel_lo, sel_hi]) {
                self.copy_value(writer, value, id, Ty::U32, offset)?;
                defined.insert(value);
            }
            return Ok(());
        }
        if left_mask {
            let left = self.mask_pair_ids(writer, inst, &sources[0], 2, defined, name)?;
            let right = self.mask_pair_ids(writer, inst, &sources[1], 2, defined, name)?;
            let condition = self.scc_in(writer, defined, inst)?;
            let result = writer.id();
            writer.op(
                OP_SELECT,
                &[self.bool_type, result, condition, left[0], right[0]],
            );
            return self.write_cselect_b64_bool_data(
                writer, defined, inst, sources, &data, condition, result, name, offset,
            );
        }
        if bool_dst {
            if data.len() != 2 || data.iter().any(|(reg, _)| !matches!(reg, Reg::S(_))) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "raw mask write",
                });
            }
            return emit_select_mask(writer, defined);
        }
        if data.len() != 2
            || data
                .iter()
                .any(|(reg, _)| is_exec_reg(*reg) || !matches!(reg, Reg::S(_)))
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        let (alo, ahi) = self.wide_pair(writer, defined, inst, sources[0])?;
        let (blo, bhi) = self.wide_pair(writer, defined, inst, sources[1])?;
        let condition = self.scc_in(writer, defined, inst)?;
        for (&(_, value), (a, b)) in data.iter().zip([(alo, blo), (ahi, bhi)]) {
            let dst = self.slot(value, offset)?;
            writer.op(OP_SELECT, &[self.u32_type, dst, condition, a, b]);
            defined.insert(value);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn write_cselect_b64_bool_data(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        sources: &[Operand],
        data: &[(Reg, Value)],
        condition: u32,
        result: u32,
        name: &'static str,
        offset: usize,
    ) -> Result<(), ShaderError> {
        for (idx, &(_, value)) in data.iter().enumerate() {
            if idx == 1 && !self.program.wave64 && self.ty(value) != Ty::Bool {
                if !self.live.contains(&value) {
                    continue;
                }
                let mut hi_for_op = |op: &Operand| -> Result<u32, ShaderError> {
                    if self.operand_is_mask_pair(inst, op) {
                        let Operand::Scalar { code, dwords: 2 } = *op else {
                            return Err(ShaderError::Unsupported { offset, what: name });
                        };
                        if is_exec_reg(Reg::S(code)) {
                            return self.wave32_exec_hi_bits(offset);
                        }
                        let hi_src = code
                            .checked_add(1)
                            .and_then(|c| inst.read(Reg::S(c)))
                            .ok_or(ShaderError::Unsupported { offset, what: name })?;
                        if self.ty(hi_src) == Ty::Bool || self.mask_high.contains(&hi_src) {
                            self.wave32_upper_bits(writer, hi_src, offset)
                        } else {
                            Ok(self.coerce(
                                writer,
                                self.slot(hi_src, offset)?,
                                self.ty(hi_src),
                                Ty::U32,
                            ))
                        }
                    } else {
                        let (_, hi_id) = self.wide_pair(writer, defined, inst, *op)?;
                        Ok(hi_id)
                    }
                };
                let hi0 = hi_for_op(&sources[0])?;
                let hi1 = hi_for_op(&sources[1])?;
                let sel_hi = writer.id();
                writer.op(OP_SELECT, &[self.u32_type, sel_hi, condition, hi0, hi1]);
                self.copy_value(writer, value, sel_hi, Ty::U32, offset)?;
                defined.insert(value);
            } else {
                self.copy_value(writer, value, result, Ty::Bool, offset)?;
                defined.insert(value);
            }
        }
        Ok(())
    }
}
