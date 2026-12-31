//! Core ALU instruction dispatch (`alu_sopk`, `alu_bitset`, `alu_inst`, `emit_alu_op_core`).
use super::*;

impl StageEmit<'_> {
    /// SOPK 16-bit sign-extended immediate scalar arithmetic (`s_movk_i32`,
    /// `s_cmovk_i32`, `s_addk_i32`, `s_mulk_i32`).
    pub(in crate::spirv::emit_stage) fn alu_sopk(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let Fields::Sop {
            dst: Some(dst_op),
            imm: Some(imm),
            ..
        } = &inst.fields
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let imm_bits = i32::from(*imm as i16) as u32;
        let imm_id = self.constant(Ty::U32, imm_bits, offset)?;
        let Some(&(reg, result)) = inst.writes.iter().find(|(reg, _)| *reg != Reg::Scc) else {
            if !is_null_dst(inst) {
                return Err(ShaderError::Unsupported { offset, what: name });
            }
            match name {
                "s_movk_i32" | "s_mulk_i32" => {}
                "s_cmovk_i32" => {
                    let _ = self.scc_in(writer, defined, inst)?;
                }
                "s_addk_i32" => {
                    if let Some(&(_, scc)) = inst.writes.iter().find(|(reg, _)| *reg == Reg::Scc)
                        && self.live.contains(&scc)
                    {
                        let tmp = writer.id();
                        writer.op(OP_IADD, &[self.u32_type, tmp, self.zero, imm_id]);
                        let flag = self.slot(scc, offset)?;
                        self.scc_out(
                            writer,
                            SccRule::AddOverflow,
                            &[self.zero, imm_id],
                            tmp,
                            None,
                            flag,
                            offset,
                        )?;
                        defined.insert(scc);
                    }
                }
                _ => return Err(ShaderError::Unsupported { offset, what: name }),
            }
            return Ok(());
        };
        if is_exec_reg(reg) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        let dst = self.slot(result, offset)?;
        match name {
            "s_movk_i32" => {
                self.copy_value(writer, result, imm_id, Ty::U32, offset)?;
            }
            "s_cmovk_i32" => {
                let old_id = self.operand(writer, defined, *dst_op, Ty::U32, inst)?;
                let cond = self.scc_in(writer, defined, inst)?;
                writer.op(OP_SELECT, &[self.u32_type, dst, cond, imm_id, old_id]);
            }
            "s_addk_i32" | "s_mulk_i32" => {
                let old_id = self.operand(writer, defined, *dst_op, Ty::U32, inst)?;
                let op = if name == "s_addk_i32" {
                    OP_IADD
                } else {
                    OP_I_MUL
                };
                writer.op(op, &[self.u32_type, dst, old_id, imm_id]);
                if name == "s_addk_i32"
                    && let Some(&(_, scc)) = inst.writes.iter().find(|(reg, _)| *reg == Reg::Scc)
                    && self.live.contains(&scc)
                {
                    let flag = self.slot(scc, offset)?;
                    self.scc_out(
                        writer,
                        SccRule::AddOverflow,
                        &[old_id, imm_id],
                        dst,
                        None,
                        flag,
                        offset,
                    )?;
                    defined.insert(scc);
                }
            }
            _ => return Err(ShaderError::Unsupported { offset, what: name }),
        }
        defined.insert(result);
        Ok(())
    }

    /// `s_bitset0_b32` / `s_bitset1_b32` / `s_bitset0_b64` / `s_bitset1_b64`:
    /// clear or set bit `S0[4:0]` (`b32`) or `S0[5:0]` (`b64`) of `dst`.
    pub(in crate::spirv::emit_stage) fn alu_bitset(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let Fields::Sop {
            dst: Some(dst_op), ..
        } = &inst.fields
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let Some(src_op) = operands(inst).first().copied() else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let data: Vec<(Reg, Value)> = inst
            .writes
            .iter()
            .filter(|(reg, _)| *reg != Reg::Scc)
            .copied()
            .collect();
        if data.is_empty() {
            if is_null_dst(inst) {
                let _ = self.operand(writer, defined, src_op, Ty::U32, inst)?;
                return Ok(());
            }
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let is_b64 = name.ends_with("_b64");
        let is_set1 = name.starts_with("s_bitset1");
        let is_exec_dst = data.iter().any(|&(reg, _)| is_exec_reg(reg));
        if is_exec_dst {
            let valid_exec = if is_b64 {
                data.len() == 2
                    && data[0].0 == Reg::S(crate::ir::EXEC)
                    && data.iter().all(|&(reg, _)| is_exec_reg(reg))
            } else {
                data.len() == 1 && self.allows_exec_b32_dst(data[0].0)
            };
            if !valid_exec {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "write to exec",
                });
            }
            let is_hi = !is_b64 && data[0].0 == Reg::S(crate::ir::EXEC + 1);
            let bit_idx = self.operand(writer, defined, src_op, Ty::U32, inst)?;
            let old_bool = if is_b64 {
                self.int_pair_mask_bool(writer, defined, inst, dst_op, "write to exec")?
            } else {
                self.int_dword_mask_bool_for_half(
                    writer,
                    defined,
                    inst,
                    dst_op,
                    is_hi,
                    "write to exec",
                )?
            };
            let mask_bits = if is_b64 { 63 } else { SHIFT_MASK };
            let shift_mask = self.constant(Ty::U32, mask_bits, offset)?;
            let target_bit = writer.id();
            writer.op(
                OP_BITWISE_AND,
                &[self.u32_type, target_bit, bit_idx, shift_mask],
            );
            let raw_lane = self.subgroup_lane_id(writer, offset)?;
            let lane = if !is_b64 && self.program.wave64 {
                let half_mask = self.constant(Ty::U32, SHIFT_MASK, offset)?;
                let masked = writer.id();
                writer.op(
                    OP_BITWISE_AND,
                    &[self.u32_type, masked, raw_lane, half_mask],
                );
                masked
            } else {
                raw_lane
            };
            let is_target = writer.id();
            writer.op(OP_I_EQUAL, &[self.bool_type, is_target, lane, target_bit]);
            let bit_val = if is_set1 { self.true_id } else { self.false_id };
            let new_bool = writer.id();
            writer.op(
                OP_SELECT,
                &[self.bool_type, new_bool, is_target, bit_val, old_bool],
            );
            for &(_, value) in &data {
                self.copy_value(writer, value, new_bool, Ty::Bool, offset)?;
                defined.insert(value);
            }
            return Ok(());
        }
        let bit_idx = self.operand(writer, defined, src_op, Ty::U32, inst)?;
        let shift_mask = self.constant(Ty::U32, SHIFT_MASK, offset)?;
        let shift = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, shift, bit_idx, shift_mask]);
        let one = self.constant(Ty::U32, 1, offset)?;
        let mask = writer.id();
        writer.op(OP_SHIFT_LEFT_LOGICAL, &[self.u32_type, mask, one, shift]);
        let update_dword = |writer: &mut Writer, old: u32| -> u32 {
            let out = writer.id();
            if is_set1 {
                writer.op(OP_BITWISE_OR, &[self.u32_type, out, old, mask]);
            } else {
                let inv = writer.id();
                writer.op(OP_NOT, &[self.u32_type, inv, mask]);
                writer.op(OP_BITWISE_AND, &[self.u32_type, out, old, inv]);
            }
            out
        };
        if is_b64 {
            if data.len() != 2 || data.iter().any(|(reg, _)| !matches!(reg, Reg::S(_))) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "raw mask write",
                });
            }
            let (old_lo, old_hi) = self.wide_pair(writer, defined, inst, *dst_op)?;
            let hi_flag = self.constant(Ty::U32, 32, offset)?;
            let in_hi_bits = writer.id();
            writer.op(
                OP_BITWISE_AND,
                &[self.u32_type, in_hi_bits, bit_idx, hi_flag],
            );
            let in_hi = writer.id();
            writer.op(
                OP_I_NOT_EQUAL,
                &[self.bool_type, in_hi, in_hi_bits, self.zero],
            );
            let lo_new = update_dword(writer, old_lo);
            let hi_new = update_dword(writer, old_hi);
            let lo_out = writer.id();
            writer.op(OP_SELECT, &[self.u32_type, lo_out, in_hi, old_lo, lo_new]);
            let hi_out = writer.id();
            writer.op(OP_SELECT, &[self.u32_type, hi_out, in_hi, hi_new, old_hi]);
            for (&(_, value), id) in data.iter().zip([lo_out, hi_out]) {
                self.copy_value(writer, value, id, Ty::U32, offset)?;
                defined.insert(value);
            }
            return Ok(());
        }
        let Some(&(reg, result)) = data.first() else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if !matches!(reg, Reg::S(_)) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        let old = self.operand(writer, defined, *dst_op, Ty::U32, inst)?;
        let out = update_dword(writer, old);
        self.copy_value(writer, result, out, Ty::U32, offset)?;
        defined.insert(result);
        Ok(())
    }

    fn emit_bfm_u32(
        &self,
        writer: &mut Writer,
        raw_width: u32,
        raw_shift: u32,
        target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let mask = self.constant(Ty::U32, SHIFT_MASK, offset)?;
        let width = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, width, raw_width, mask]);
        let shift = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, shift, raw_shift, mask]);
        let one_shifted = writer.id();
        writer.op(
            OP_SHIFT_LEFT_LOGICAL,
            &[self.u32_type, one_shifted, self.one, width],
        );
        let field = writer.id();
        writer.op(OP_I_SUB, &[self.u32_type, field, one_shifted, self.one]);
        writer.op(
            OP_SHIFT_LEFT_LOGICAL,
            &[self.u32_type, target, field, shift],
        );
        Ok(())
    }

    pub(in crate::spirv::emit_stage) fn alu_inst(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let spec = alu_spec(name).expect("checked");
        let sources = operands(inst);
        if sources.len() < spec.args.len() {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let non_scc_write = inst
            .writes
            .iter()
            .find(|(reg, _)| *reg != Reg::Scc)
            .copied();
        let null_dst = non_scc_write.is_none() && is_null_dst(inst);
        if non_scc_write.is_none() && !null_dst {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        if let Some((reg, result)) = non_scc_write {
            let is_mask_dst = is_exec_reg(reg);
            let err_label = if is_exec_reg(reg) {
                "write to exec"
            } else if reg == Reg::S(crate::ir::VCC) {
                "raw mask write"
            } else {
                name
            };
            let mask_b32_dst_ok = if is_mask_dst {
                self.allows_exec_b32_dst(reg)
            } else {
                !self.program.wave64 && self.ty(result) == Ty::Bool
            };
            if mask_b32_dst_ok
                && matches!(
                    name,
                    "s_not_b32"
                        | "s_and_b32"
                        | "s_or_b32"
                        | "s_xor_b32"
                        | "s_andn2_b32"
                        | "s_orn2_b32"
                        | "s_nand_b32"
                        | "s_nor_b32"
                        | "s_xnor_b32"
                )
            {
                let is_hi = is_mask_dst && reg == Reg::S(crate::ir::EXEC + 1);
                let left = self.int_dword_mask_bool_for_half(
                    writer,
                    defined,
                    inst,
                    &sources[0],
                    is_hi,
                    err_label,
                )?;
                let bool_res = if name == "s_not_b32" {
                    let res = writer.id();
                    writer.op(OP_LOGICAL_NOT, &[self.bool_type, res, left]);
                    res
                } else {
                    let right = self.int_dword_mask_bool_for_half(
                        writer,
                        defined,
                        inst,
                        &sources[1],
                        is_hi,
                        err_label,
                    )?;
                    self.emit_bool_logic(writer, name, left, right)
                };
                if self.program.wave64 && is_mask_dst {
                    self.write_half_mask_scc(
                        writer, defined, inst, result, bool_res, is_hi, offset,
                    )?;
                } else {
                    self.write_mask_scc(writer, defined, inst, bool_res, offset)?;
                }
                self.copy_value(writer, result, bool_res, Ty::Bool, offset)?;
                defined.insert(result);
                return Ok(());
            }
            if mask_b32_dst_ok
                && matches!(
                    name,
                    "s_bfm_b32" | "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" | "s_quadmask_b32"
                )
            {
                let a = self.operand_int_or_mask_dword(writer, defined, inst, &sources[0])?;
                let dword = match spec.op {
                    AluOp::Bfm => {
                        let b =
                            self.operand_int_or_mask_dword(writer, defined, inst, &sources[1])?;
                        let id = writer.id();
                        self.emit_bfm_u32(writer, a, b, id, offset)?;
                        id
                    }
                    AluOp::Shift(code) => {
                        let b =
                            self.operand_int_or_mask_dword(writer, defined, inst, &sources[1])?;
                        let mask = self.constant(Ty::U32, SHIFT_MASK, offset)?;
                        let amount = writer.id();
                        writer.op(OP_BITWISE_AND, &[self.u32_type, amount, b, mask]);
                        let id = writer.id();
                        writer.op(code, &[self.u32_type, id, a, amount]);
                        id
                    }
                    AluOp::QuadMask32 => self.emit_quadmask_u32(writer, a, offset)?,
                    _ => return Err(ShaderError::Unsupported { offset, what: name }),
                };
                let bool_res = if self.program.wave64 {
                    self.int_half_bit(writer, dword, offset)?
                } else {
                    self.int_pair_bit(writer, dword, dword, offset)?
                };
                if (self.program.wave64 && is_mask_dst) || matches!(spec.op, AluOp::QuadMask32) {
                    if let Some(&(_, scc)) = inst.writes.iter().find(|(reg, _)| *reg == Reg::Scc)
                        && self.live.contains(&scc)
                    {
                        let flag = self.slot(scc, offset)?;
                        writer.op(OP_I_NOT_EQUAL, &[self.bool_type, flag, dword, self.zero]);
                        defined.insert(scc);
                    }
                } else {
                    self.write_mask_scc(writer, defined, inst, bool_res, offset)?;
                }
                self.copy_value(writer, result, bool_res, Ty::Bool, offset)?;
                defined.insert(result);
                return Ok(());
            }
            if is_mask_dst {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: err_label,
                });
            }
        }
        let mut args = Vec::with_capacity(spec.args.len());
        let mask_dword_reader = matches!(
            name,
            "s_and_b32"
                | "s_or_b32"
                | "s_xor_b32"
                | "s_andn2_b32"
                | "s_orn2_b32"
                | "s_nand_b32"
                | "s_nor_b32"
                | "s_xnor_b32"
                | "s_not_b32"
                | "s_ff0_i32_b32"
                | "s_ff1_i32_b32"
                | "s_bcnt0_i32_b32"
                | "s_bcnt1_i32_b32"
                | "s_flbit_i32_b32"
                | "s_flbit_i32"
                | "s_quadmask_b32"
        ) || (valu_plain_no_mods(inst)
            && matches!(
                name,
                "v_or3_b32"
                    | "v_xor3_b32"
                    | "v_and_or_b32"
                    | "v_and_b32"
                    | "v_or_b32"
                    | "v_xor_b32"
            ));
        for (i, (source, want)) in sources.iter().zip(spec.args).enumerate() {
            let arg = if mask_dword_reader {
                self.operand_int_or_mask_dword(writer, defined, inst, source)?
            } else {
                self.valu_operand(writer, defined, i, *source, *want, inst)?
            };
            args.push(arg);
        }
        if spec.reverse {
            args.swap(0, 1);
        }
        // SCC is computed only for the opcodes with a rule; every other
        // scalar writer is supported only while its flag is dead.
        let scc = match inst.writes.iter().find(|(reg, _)| *reg == Reg::Scc) {
            Some(&(_, scc)) if self.live.contains(&scc) => match scc_rule(name) {
                Some(rule) => Some((scc, rule)),
                None => {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "scc after arithmetic",
                    });
                }
            },
            _ => None,
        };
        // `s_addc_u32`/`s_subb_u32` read the incoming SCC as a 0/1 dword.
        let carry_in = match spec.op {
            AluOp::WithCarry(_) => {
                let carry = self.scc_in(writer, defined, inst)?;
                Some(self.coerce(writer, carry, Ty::Bool, Ty::U32))
            }
            _ => None,
        };
        let Some((reg, result)) = non_scc_write else {
            // `NULL` destination: discard the data value while still computing
            // a live `SCC` update.
            if let Some((scc, rule)) = scc {
                let target = writer.id();
                self.emit_alu_op_core(
                    writer,
                    defined,
                    inst,
                    site,
                    name,
                    spec,
                    None,
                    &args,
                    None,
                    carry_in,
                    Reg::S(crate::gfx10::NULL),
                    scc,
                    target,
                    offset,
                )?;
                let flag = self.slot(scc, offset)?;
                self.scc_out(writer, rule, &args, target, carry_in, flag, offset)?;
                defined.insert(scc);
            }
            return Ok(());
        };
        let old_u32 = self.read_old_dst_u32(writer, defined, inst, offset)?;
        let dst = self.slot(result, offset)?;
        let target = if matches!(reg, Reg::V(_))
            && self.uses_exec
            && !self.can_elide_exec_select_value(inst, result)
        {
            writer.id()
        } else {
            dst
        };
        let valu = match &inst.fields {
            Fields::Valu(v) => Some(v),
            _ => None,
        };
        let has_post = valu.is_some_and(|v| {
            (spec.result == Ty::F32 && (v.omod != 0 || v.clamp))
                || v.sdwa.is_some_and(|sdwa| sdwa.dst_sel != 6)
        });
        let op_target = if has_post { writer.id() } else { target };
        self.emit_alu_op_core(
            writer, defined, inst, site, name, spec, valu, &args, None, carry_in, reg, result,
            op_target, offset,
        )?;
        if let Some(value) = valu {
            self.apply_valu_post(
                writer,
                op_target,
                spec.result,
                value,
                old_u32,
                target,
                offset,
            )?;
        }
        if let Some((scc, rule)) = scc {
            let flag = self.slot(scc, offset)?;
            self.scc_out(writer, rule, &args, target, carry_in, flag, offset)?;
            defined.insert(scc);
        }
        if matches!(reg, Reg::V(_)) {
            self.finish_vector_pc_safe(writer, defined, inst, result, target, spec.result)?;
        } else {
            defined.insert(result);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::spirv::emit_stage) fn emit_alu_op_core(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
        name: &'static str,
        spec: AluSpec,
        valu: Option<&crate::gfx10::Valu>,
        args: &[u32],
        dpp_old: Option<u32>,
        carry_in: Option<u32>,
        reg: Reg,
        result: Value,
        op_target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let result_type = self.type_id(spec.result);
        match spec.op {
            AluOp::Core(code) => {
                if valu.is_some_and(|v| v.clamp)
                    && matches!(
                        name,
                        "v_add_nc_u32"
                            | "v_sub_nc_u32"
                            | "v_subrev_nc_u32"
                            | "v_add_nc_i32"
                            | "v_sub_nc_i32"
                    )
                {
                    self.emit_int_clamp(writer, name, args, op_target, offset)?;
                } else {
                    let mut ops = vec![result_type, op_target];
                    ops.extend(args);
                    writer.op(code, &ops);
                }
            }
            AluOp::Ext(code @ (30..=32)) => {
                self.emit_f32_transcendental(writer, inst, code, args[0], op_target, offset)?;
            }
            AluOp::Ext(code) => {
                let mut ops = vec![result_type, op_target, self.glsl, code];
                ops.extend(args);
                writer.op(OP_EXT_INST, &ops);
            }
            AluOp::Recip => {
                // The ISA flushes denormals: a denormal operand reads as
                // signed zero (so `rcp(denormal)` is a signed infinity,
                // like `rcp(±0)`) and a denormal quotient (from a huge
                // finite operand such as FLT_MAX) flushes to signed zero.
                // Infinities, NaNs and zeros pass the flush unchanged.
                let one =
                    *self
                        .f32_constants
                        .get(&1.0f32.to_bits())
                        .ok_or(ShaderError::Unsupported {
                            offset,
                            what: "one",
                        })?;
                if self.hw_ftz32 {
                    writer.op(136, &[self.f32_type, op_target, one, args[0]]);
                } else {
                    let src = self.flush_denormal(writer, args[0], offset)?;
                    let quotient = writer.id();
                    writer.op(136, &[self.f32_type, quotient, one, src]);
                    self.flush_denormal_to(writer, quotient, op_target, offset)?;
                }
            }
            AluOp::LegacyMul => {
                let (left, right, out) = (args[0], args[1], Some(op_target));
                if self
                    .emit_known_legacy_mul(writer, inst, site, left, right, out)?
                    .is_none()
                {
                    self.emit_legacy_mul(writer, left, right, out, offset)?;
                }
            }
            AluOp::LegacyFma => {
                self.emit_legacy_fma(writer, args[0], args[1], args[2], op_target, offset)?;
            }
            AluOp::UnfusedMad => {
                let Some(&(Some(product), sum)) = self.legacy_mads.get(&site) else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "legacy mad ids",
                    });
                };
                self.legacy_mad(
                    writer, args[0], args[1], args[2], product, sum, op_target, offset,
                )?;
            }
            AluOp::Shift(code) => {
                // After the swap the amount is always the second
                // operand: `s_lshl_b32` is `S0 << S1[4:0]` and
                // `v_lshlrev_b32` is `S1 << S0[4:0]`.
                let mask = self.constant(Ty::U32, SHIFT_MASK, offset)?;
                let amount = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, amount, args[1], mask]);
                writer.op(code, &[result_type, op_target, args[0], amount]);
            }
            AluOp::Revolutions(code) => {
                self.revolution(writer, args[0], code, op_target, offset)?;
            }
            AluOp::Saturate(bounds) => {
                self.emit_saturate(writer, result_type, args[0], bounds, op_target, offset)?;
            }
            AluOp::Byte(shift) => {
                // Byte 0 needs no shift and byte 3 no mask: after a
                // shift by 24 the dword already holds 8 bits.
                let mut byte = args[0];
                if shift != 0 {
                    let amount = self.constant(Ty::U32, shift, offset)?;
                    let shifted = writer.id();
                    writer.op(
                        OP_SHIFT_RIGHT_LOGICAL,
                        &[self.u32_type, shifted, byte, amount],
                    );
                    byte = shifted;
                }
                if shift != 24 {
                    let mask = self.constant(Ty::U32, 0xFF, offset)?;
                    let masked = writer.id();
                    writer.op(OP_BITWISE_AND, &[self.u32_type, masked, byte, mask]);
                    byte = masked;
                }
                // OpConvertUToF: unsigned, so 0xFF becomes 255.0.
                writer.op(112, &[self.f32_type, op_target, byte]);
            }
            AluOp::BitField { signed, scalar } => {
                self.emit_bitfield(writer, args, signed, scalar, op_target, offset)?;
            }
            AluOp::MulMad24 { signed, mad } => {
                if valu.is_some_and(|v| v.clamp) {
                    self.emit_mul_mad24_clamp(writer, args, signed, mad, op_target, offset)?;
                } else {
                    self.emit_mul_mad24(writer, args, signed, mad, op_target, offset)?;
                }
            }
            AluOp::MulHi24 { signed } => {
                self.emit_mul_hi24(writer, args[0], args[1], signed, op_target, offset)?;
            }
            AluOp::Sad(kind) => {
                self.emit_sad(
                    writer,
                    kind,
                    args,
                    valu.is_some_and(|v| v.clamp),
                    op_target,
                    offset,
                )?;
            }
            AluOp::LerpU8 => {
                self.emit_lerp_u8(writer, args[0], args[1], args[2], op_target, offset)?;
            }
            AluOp::SatPkU8I16 => {
                self.emit_sat_pk_u8_i16(writer, args[0], op_target, offset)?;
            }
            AluOp::LshlAdd => {
                let mask = self.constant(Ty::U32, SHIFT_MASK, offset)?;
                let amount = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, amount, args[1], mask]);
                let shifted = writer.id();
                writer.op(
                    OP_SHIFT_LEFT_LOGICAL,
                    &[self.u32_type, shifted, args[0], amount],
                );
                writer.op(OP_IADD, &[self.u32_type, op_target, shifted, args[2]]);
            }
            AluOp::AddLshl => {
                // `(args[0] + args[1]) << (args[2] & 31)`: the sum wraps in
                // 32 bits first, as the ISA reads it.
                let mask = self.constant(Ty::U32, SHIFT_MASK, offset)?;
                let amount = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, amount, args[2], mask]);
                let sum = writer.id();
                writer.op(OP_IADD, &[self.u32_type, sum, args[0], args[1]]);
                writer.op(
                    OP_SHIFT_LEFT_LOGICAL,
                    &[self.u32_type, op_target, sum, amount],
                );
            }
            AluOp::Med3 => {
                self.med3_f32(writer, args[0], args[1], args[2], op_target, offset)?;
            }
            AluOp::ExtPair(code) => {
                let first = writer.id();
                writer.op(
                    OP_EXT_INST,
                    &[result_type, first, self.glsl, code, args[0], args[1]],
                );
                writer.op(
                    OP_EXT_INST,
                    &[result_type, op_target, self.glsl, code, first, args[2]],
                );
            }
            AluOp::Med3Int { signed } => {
                self.emit_med3_int(writer, args[0], args[1], args[2], signed, op_target);
            }
            AluOp::Add3 => {
                let sum0 = writer.id();
                writer.op(OP_IADD, &[self.u32_type, sum0, args[0], args[1]]);
                writer.op(OP_IADD, &[self.u32_type, op_target, sum0, args[2]]);
            }
            AluOp::Logic3(kind) => {
                self.emit_logic3(writer, kind, args, op_target, offset)?;
            }
            AluOp::LogicNeg(kind) => {
                self.emit_logic_neg(writer, kind, args[0], args[1], op_target);
            }
            AluOp::MulHi { signed } => {
                self.emit_mul_hi(writer, args[0], args[1], signed, op_target, offset)?;
            }
            AluOp::Bfi => {
                let lhs = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, lhs, args[0], args[1]]);
                let not_a = writer.id();
                writer.op(OP_NOT, &[self.u32_type, not_a, args[0]]);
                let rhs = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, rhs, not_a, args[2]]);
                writer.op(OP_BITWISE_OR, &[self.u32_type, op_target, lhs, rhs]);
            }
            AluOp::Bfm => {
                self.emit_bfm_u32(writer, args[0], args[1], op_target, offset)?;
            }
            AluOp::BcntAdd => {
                let count = writer.id();
                writer.op(OP_BIT_COUNT, &[self.u32_type, count, args[0]]);
                writer.op(OP_IADD, &[self.u32_type, op_target, count, args[1]]);
            }
            AluOp::FindBitMsb { signed } => {
                self.emit_find_bit_msb(writer, args[0], signed, op_target, offset)?;
            }
            AluOp::Perm => {
                self.emit_perm_b32(writer, args[0], args[1], args[2], op_target, offset)?;
            }
            AluOp::Align64 { byte } => {
                self.emit_align64(writer, args[0], args[1], args[2], byte, op_target, offset)?;
            }
            AluOp::F16ToF32 => {
                let raw = if dpp_old.is_some() {
                    args[0]
                } else {
                    let high = valu.is_some_and(|v| v.opsel & 1 != 0);
                    if high || matches!(operands(inst).first(), Some(Operand::Const(240..=248))) {
                        self.src_half(writer, defined, inst, 0, high)?
                    } else {
                        args[0]
                    }
                };
                let src = match valu {
                    Some(v) => {
                        self.apply_f16_abs_neg(writer, raw, v.abs & 1 != 0, v.neg & 1 != 0, offset)?
                    }
                    None => raw,
                };
                let converted = self.half_to_f32(writer, src, false, offset)?;
                writer.op(OP_COPY_OBJECT, &[self.f32_type, op_target, converted]);
            }
            AluOp::F32ToF16 { rtz, pack } => {
                let clamp_pack = pack && valu.is_some_and(|v| v.clamp);
                let src0 = if (!rtz && !pack && valu.is_some_and(|v| v.omod != 0 || v.clamp))
                    || clamp_pack
                {
                    let v = valu.expect("checked");
                    self.apply_f32_output_mods(writer, args[0], v, None, offset)?
                } else {
                    args[0]
                };
                let lo = self.f32_to_f16_bits(writer, src0, rtz, offset)?;
                if pack {
                    let src1 = if clamp_pack {
                        let v = valu.expect("checked");
                        self.apply_f32_output_mods(writer, args[1], v, None, offset)?
                    } else {
                        args[1]
                    };
                    let hi = self.f32_to_f16_bits(writer, src1, rtz, offset)?;
                    let shift = self.constant(Ty::U32, 16, offset)?;
                    let hi_shifted = writer.id();
                    writer.op(
                        OP_SHIFT_LEFT_LOGICAL,
                        &[self.u32_type, hi_shifted, hi, shift],
                    );
                    writer.op(OP_BITWISE_OR, &[self.u32_type, op_target, lo, hi_shifted]);
                } else if let Some(old) = dpp_old {
                    let merged = self.insert_half(writer, old, lo, false, offset)?;
                    writer.op(OP_COPY_OBJECT, &[self.u32_type, op_target, merged]);
                } else if valu.is_none_or(|v| v.sdwa.is_none()) {
                    let Reg::V(dst_reg) = reg else {
                        return Err(ShaderError::Unsupported { offset, what: name });
                    };
                    let high = valu.is_some_and(|v| v.opsel & 8 != 0);
                    let old =
                        self.old_dst_for_half(writer, defined, inst, dst_reg, result, high)?;
                    let merged = self.insert_half(writer, old, lo, high, offset)?;
                    writer.op(OP_COPY_OBJECT, &[self.u32_type, op_target, merged]);
                } else {
                    writer.op(OP_COPY_OBJECT, &[self.u32_type, op_target, lo]);
                }
            }
            AluOp::CvtPkU8F32 => {
                self.emit_cvt_pk_u8_f32(writer, args[0], args[1], args[2], op_target, offset)?;
            }
            AluOp::PackF16 => {
                let sources = operands(inst);
                let (mut s0, mut s1) = if valu.is_some_and(|v| v.opsel & 3 != 0)
                    || sources[..2]
                        .iter()
                        .any(|s| matches!(s, Operand::Const(240..=248)))
                {
                    let opsel = valu.map_or(0, |v| v.opsel);
                    (
                        self.src_half(writer, defined, inst, 0, opsel & 1 != 0)?,
                        self.src_half(writer, defined, inst, 1, opsel >> 1 & 1 != 0)?,
                    )
                } else {
                    (args[0], args[1])
                };
                if let Some(v) = valu {
                    s0 =
                        self.apply_f16_abs_neg(writer, s0, v.abs & 1 != 0, v.neg & 1 != 0, offset)?;
                    s1 = self.apply_f16_abs_neg(
                        writer,
                        s1,
                        (v.abs >> 1) & 1 != 0,
                        (v.neg >> 1) & 1 != 0,
                        offset,
                    )?;
                }
                let mask16 = self.constant(Ty::U32, 0xFFFF, offset)?;
                let shift = self.constant(Ty::U32, 16, offset)?;
                let lo = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, lo, s0, mask16]);
                let hi_masked = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, hi_masked, s1, mask16]);
                let hi = writer.id();
                writer.op(
                    OP_SHIFT_LEFT_LOGICAL,
                    &[self.u32_type, hi, hi_masked, shift],
                );
                writer.op(OP_BITWISE_OR, &[self.u32_type, op_target, lo, hi]);
            }
            AluOp::Ldexp => {
                self.emit_ldexp_f32(writer, args[0], args[1], op_target, offset)?;
            }
            AluOp::Cube(kind) => {
                self.emit_cube(writer, kind, args[0], args[1], args[2], op_target, offset)?;
            }
            AluOp::Frexp { exp } => {
                let (mant, exp_id) = self.frexp_parts(writer, args[0], offset)?;
                let chosen = if exp { exp_id } else { mant };
                writer.op(OP_COPY_OBJECT, &[result_type, op_target, chosen]);
            }
            AluOp::CvtRoundI32 { half_up } => {
                let floored = writer.id();
                writer.op(
                    OP_EXT_INST,
                    &[self.f32_type, floored, self.glsl, 8, args[0]],
                );
                let adjusted = if half_up {
                    let half = self.constant(Ty::F32, 0.5f32.to_bits(), offset)?;
                    let one = self.constant(Ty::F32, 1.0f32.to_bits(), offset)?;
                    let frac = writer.id();
                    writer.op(OP_FSUB, &[self.f32_type, frac, args[0], floored]);
                    let ge_half = writer.id();
                    writer.op(
                        OP_F_ORD_GREATER_THAN_EQUAL,
                        &[self.bool_type, ge_half, frac, half],
                    );
                    let next = writer.id();
                    writer.op(OP_FADD, &[self.f32_type, next, floored, one]);
                    let picked = writer.id();
                    writer.op(OP_SELECT, &[self.f32_type, picked, ge_half, next, floored]);
                    picked
                } else {
                    floored
                };
                self.emit_saturate(writer, result_type, adjusted, TO_I32, op_target, offset)?;
            }
            AluOp::LshlConstAdd(k) => {
                let shift = self.constant(Ty::U32, k, offset)?;
                let shifted = writer.id();
                writer.op(
                    OP_SHIFT_LEFT_LOGICAL,
                    &[self.u32_type, shifted, args[0], shift],
                );
                writer.op(OP_IADD, &[self.u32_type, op_target, shifted, args[1]]);
            }
            AluOp::WithCarry(code) => {
                let carry = carry_in.expect("read above");
                let partial = writer.id();
                writer.op(code, &[self.u32_type, partial, args[0], args[1]]);
                writer.op(code, &[self.u32_type, op_target, partial, carry]);
            }
            AluOp::PackB16(kind) => {
                self.emit_pack_b16(writer, kind, args[0], args[1], op_target, offset)?;
            }
            AluOp::Sext(shift) => {
                self.emit_sext(writer, shift, args[0], op_target, offset)?;
            }
            AluOp::AbsDiffI32 => {
                self.emit_absdiff_i32(writer, args[0], args[1], op_target);
            }
            AluOp::Bcnt0 => {
                self.emit_bcnt0_b32(writer, args[0], op_target);
            }
            AluOp::Ff0 => {
                self.emit_ff0_b32(writer, args[0], op_target);
            }
            AluOp::QuadMask32 => {
                let q = self.emit_quadmask_u32(writer, args[0], offset)?;
                writer.op(OP_COPY_OBJECT, &[self.u32_type, op_target, q]);
            }
        }
        Ok(())
    }
}
