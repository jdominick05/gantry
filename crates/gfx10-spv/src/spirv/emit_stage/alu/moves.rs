//! ALU register moves, indexed `movrel` moves, and register swaps.
use super::*;

impl StageEmit<'_> {
    pub(super) fn allows_exec_b32_dst(&self, reg: Reg) -> bool {
        if self.program.wave64 {
            self.stage != Stage::Fragment && is_exec_reg(reg)
        } else {
            reg == Reg::S(crate::ir::EXEC)
        }
    }

    pub(in crate::spirv::emit_stage) fn alu_move(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let Some(source) = operands(inst).first().copied() else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if mask_flag(&source) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "mask flag operand",
            });
        }
        if name == "s_mov_b32" {
            for &(reg, value) in &inst.writes {
                if let Operand::Scalar { code, .. } = source
                    && let Some(src_val) = inst.read(Reg::S(code))
                    && let Some(class) = self.root_ptrs.get(&src_val)
                {
                    if !defined.contains(&src_val) {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "move source is not defined",
                        });
                    }
                    if !is_vcc_reg(reg) && !is_exec_reg(reg) && reg != Reg::S(crate::ir::M0) {
                        defined.insert(value);
                        return Ok(());
                    }
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: class.read_as_data(),
                    });
                }
                if is_exec_reg(reg) {
                    let what = "write to exec";
                    if !self.allows_exec_b32_dst(reg) {
                        return Err(ShaderError::Unsupported { offset, what });
                    }
                    let is_hi = reg == Reg::S(crate::ir::EXEC + 1);
                    let bool_id = if let Some(src_val) = self.zero_pc_hi_move_src(inst) {
                        if !defined.contains(&src_val) {
                            return Err(ShaderError::Unsupported {
                                offset,
                                what: "move source is not defined",
                            });
                        }
                        self.false_id
                    } else {
                        self.int_dword_mask_bool_for_half(
                            writer, defined, inst, &source, is_hi, what,
                        )?
                    };
                    self.copy_value(writer, value, bool_id, Ty::Bool, offset)?;
                    defined.insert(value);
                    return Ok(());
                }
                if is_vcc_reg(reg) && mask_operand(&source) == Some(Reg::Scc) {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "raw mask write",
                    });
                }
                if is_vcc_reg(reg)
                    && let Operand::Scalar { code, .. } = source
                    && is_vcc_reg(Reg::S(code))
                    && Reg::S(code) != reg
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "raw mask write",
                    });
                }
                let want = self.ty(value);
                if want == Ty::Bool {
                    if matches!(
                        source,
                        Operand::Scalar {
                            code: crate::gfx10::NULL,
                            ..
                        }
                    ) {
                        self.copy_value(writer, value, self.false_id, Ty::Bool, offset)?;
                        defined.insert(value);
                        return Ok(());
                    }
                    if let Some(src_val) = self.zero_pc_hi_move_src(inst) {
                        if !defined.contains(&src_val) {
                            return Err(ShaderError::Unsupported {
                                offset,
                                what: "move source is not defined",
                            });
                        }
                        self.copy_value(writer, value, self.false_id, Ty::Bool, offset)?;
                        defined.insert(value);
                        return Ok(());
                    }
                    let Operand::Scalar { code, .. } = source else {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "move source",
                        });
                    };
                    let src_val = inst.read(Reg::S(code)).ok_or(ShaderError::Unsupported {
                        offset,
                        what: "move source",
                    })?;
                    if !defined.contains(&src_val) {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "move source is not defined",
                        });
                    }
                    let src_id = self.slot(src_val, offset)?;
                    self.copy_value(writer, value, src_id, Ty::Bool, offset)?;
                    defined.insert(value);
                    return Ok(());
                }
                if let Operand::Scalar { code, .. } = source
                    && (is_exec_reg(Reg::S(code))
                        || inst
                            .read(Reg::S(code))
                            .is_some_and(|v| self.ty(v) == Ty::Bool))
                {
                    let u32_id = self.operand_int_or_mask_dword(writer, defined, inst, &source)?;
                    let converted = self.coerce(writer, u32_id, Ty::U32, want);
                    self.copy_value(writer, value, converted, want, offset)?;
                    defined.insert(value);
                    return Ok(());
                }
            }
        }
        let vmov_mask_dword = name == "v_mov_b32"
            && valu_plain_no_mods(inst)
            && matches!(source, Operand::Scalar { code, dwords: 1 }
                if is_exec_reg(Reg::S(code))
                    || inst
                        .read(Reg::S(code))
                        .is_some_and(|v| self.ty(v) == Ty::Bool));
        // EXEC as a dword is the whole wave's bits, not this
        // invocation's boolean.
        if !vmov_mask_dword
            && let Operand::Scalar { code, .. } = source
            && is_exec_reg(Reg::S(code))
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask read",
            });
        }
        let mut source_reg = None;
        let (source_id, source_ty) = if vmov_mask_dword {
            let u32_id = self.operand_int_or_mask_dword(writer, defined, inst, &source)?;
            (u32_id, Ty::U32)
        } else if let Some(reg) = mask_operand(&source) {
            let value = inst.read(reg).ok_or(ShaderError::Unsupported {
                offset,
                what: "move source",
            })?;
            if !defined.contains(&value) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "move source is not defined",
                });
            }
            source_reg = Some(reg);
            (self.slot(value, offset)?, Ty::Bool)
        } else if let Some(bits) = inline_bits(&source) {
            let id = *self
                .u32_constants
                .get(&bits)
                .ok_or(ShaderError::Unsupported {
                    offset,
                    what: "move literal",
                })?;
            (id, Ty::U32)
        } else {
            let reg = match source {
                Operand::Vector { reg, .. } => Reg::V(reg),
                Operand::Scalar { code, .. } => Reg::S(code),
                _ => {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "move source",
                    });
                }
            };
            let value = inst.read(reg).ok_or(ShaderError::Unsupported {
                offset,
                what: "move source",
            })?;
            if !defined.contains(&value) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "move source is not defined",
                });
            }
            if let Some(class) = self.root_ptrs.get(&value) {
                if name == "s_mov_b32"
                    && let [(Reg::S(dst), dst_val)] = inst.writes.as_slice()
                    && !is_vcc_reg(Reg::S(*dst))
                    && !is_exec_reg(Reg::S(*dst))
                    && *dst != crate::ir::M0
                {
                    defined.insert(*dst_val);
                    return Ok(());
                }
                return Err(ShaderError::Unsupported {
                    offset,
                    what: class.read_as_data(),
                });
            }
            source_reg = Some(reg);
            (self.slot(value, offset)?, self.ty(value))
        };
        for &(reg, value) in &inst.writes {
            if is_exec_reg(reg) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "write to exec",
                });
            }
            // A dword of a saved mask pair or VCC mask is a wave-wide bit
            // pattern on the hardware; the model has one boolean per
            // invocation, so it cannot be an ordinary dword. Only
            // `s_mov_b64` moves mask pairs, and only SCC is a 0/1 bit.
            if source_ty == Ty::Bool && source_reg.is_some_and(|src| src != Reg::Scc) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: if is_exec_reg(reg) || is_vcc_reg(reg) {
                        "raw mask write"
                    } else {
                        "raw mask read"
                    },
                });
            }
            let want = if is_exec_reg(reg) {
                Ty::Bool
            } else if source_ty == Ty::Bool {
                Ty::U32
            } else if let Fields::Valu(v) = &inst.fields {
                if v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0 {
                    Ty::F32
                } else if let Some(sdwa) = v.sdwa
                    && (sdwa.sext != 0 || sdwa.src_sel[0] != 6 || sdwa.dst_sel != 6)
                {
                    Ty::U32
                } else {
                    source_ty
                }
            } else {
                source_ty
            };
            let dst = self.slot(value, offset)?;
            if let Fields::Valu(v) = &inst.fields
                && (v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0 || v.sdwa.is_some())
            {
                let has_float = v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0;
                let old_u32 = self.read_old_dst_u32(writer, defined, inst, offset)?;
                let u32_src = self.coerce(writer, source_id, source_ty, Ty::U32);
                let mod_u32 =
                    self.apply_valu_src_mods(writer, u32_src, 0, Ty::U32, has_float, inst)?;
                let val = self.coerce(writer, mod_u32, Ty::U32, want);
                let target = if matches!(reg, Reg::V(_)) && self.uses_exec {
                    writer.id()
                } else {
                    dst
                };
                let has_post = (want == Ty::F32 && (v.omod != 0 || v.clamp))
                    || v.sdwa.is_some_and(|s| s.dst_sel != 6);
                if has_post {
                    self.apply_valu_post(writer, val, want, v, old_u32, target, offset)?;
                } else {
                    writer.op(OP_COPY_OBJECT, &[self.type_id(want), target, val]);
                }
                self.finish_vector_pc_safe(writer, defined, inst, value, target, want)?;
                continue;
            }
            let converted = self.coerce(writer, source_id, source_ty, want);
            if matches!(reg, Reg::V(_)) && self.uses_exec {
                self.select_write_pc_safe(writer, defined, inst, reg, value, converted, want)?;
                defined.insert(value);
            } else {
                self.copy_value(writer, value, converted, want, offset)?;
                defined.insert(value);
            }
        }
        Ok(())
    }

    /// The M0 index of a relative VGPR move: its id as `Ty::U32`, with the
    /// constant it provably holds when the root analysis found one.
    ///
    /// M0 is one register per wavefront (RDNA2 ISA section 3.7), so a
    /// lane-varying M0 has no single index to select with and is refused.
    ///
    /// The constant half is currently never taken: the root analysis skips
    /// M0 destinations when it records constants, so no M0 value is ever in
    /// the map and the select chain always runs. The result is exact either
    /// way; a constant-index shortcut would need the analysis to record M0.
    fn movrel_m0(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(u32, Option<u32>), ShaderError> {
        let offset = inst.machine.offset;
        let value = inst
            .read(Reg::S(crate::ir::M0))
            .ok_or(ShaderError::Unsupported {
                offset,
                what: "movrel m0",
            })?;
        if !defined.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "movrel m0 is not defined",
            });
        }
        if self.lane_varying.contains(&value) || self.ty(value) == Ty::Bool {
            return Err(ShaderError::Unsupported {
                offset,
                what: "movrel m0 non-uniform",
            });
        }
        let id = self.coerce(writer, self.slot(value, offset)?, self.ty(value), Ty::U32);
        Ok((id, self.const_u32.get(&value).copied()))
    }

    /// The size of the window a relative move may touch: `vgprs - base`, the
    /// range the IR names for the instruction. It is bounded by the declared
    /// VGPR count (at most 256 registers); anything else is refused.
    fn movrel_window(&self, inst: &Inst, base: u8) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let vgprs = u32::from(self.program.vgprs);
        if self.program.vgprs == 0 || self.program.vgprs > 256 || u32::from(base) >= vgprs {
            return Err(ShaderError::Unsupported {
                offset,
                what: "movrel window",
            });
        }
        Ok(vgprs - u32::from(base))
    }

    /// Define one VGPR write of a relative move or swap from its `Ty::U32`
    /// bits, keeping the old value on lanes EXEC switched off (ISA section
    /// 6.2.2: a thread only writes a result if its EXEC bit is set).
    fn movrel_define(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        reg: Reg,
        value: Value,
        new_u32: u32,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let want = self.ty(value);
        let converted = self.coerce(writer, new_u32, Ty::U32, want);
        if matches!(reg, Reg::V(_)) && self.uses_exec {
            self.select_write(writer, defined, inst, reg, value, converted, want)?;
        } else {
            self.copy_value(writer, value, converted, want, offset)?;
        }
        defined.insert(value);
        Ok(())
    }

    /// `v_movrels_b32 vD, vS`: `vD = VGPR[S + M0]` (ISA sections 6.6 and
    /// 12.8), under EXEC for the write. An index past the program's VGPRs
    /// reads VGPR0 (sections 3.6.1 and 6.2.6), so the select chain over the
    /// whole window `S .. vgprs` falls back to VGPR0: exact for every M0.
    pub(in crate::spirv::emit_stage) fn movrel_src(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        if !valu_plain_no_mods(inst) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "valu modifier",
            });
        }
        let Fields::Valu(v) = &inst.fields else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let Some(Operand::Vector { reg: base, .. }) = v.src.first() else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "movrel source",
            });
        };
        let Some(Operand::Vector { reg: dst, .. }) = &v.dst else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "movrel destination",
            });
        };
        let (base, dst) = (*base, *dst);
        let window = self.movrel_window(inst, base)?;
        let (m0_id, m0_const) = self.movrel_m0(writer, defined, inst)?;
        let var = self.movrel_var.expect("movrel var");
        let elem_ptr = self.movrel_elem_ptr.expect("movrel element ptr");
        let idx = match m0_const {
            Some(k) => {
                let target = if k < window { u32::from(base) + k } else { 0 };
                self.constant(Ty::U32, target, offset)?
            }
            None => {
                let base_id = self.constant(Ty::U32, u32::from(base), offset)?;
                let win_id = self.constant(Ty::U32, window, offset)?;
                let in_range = writer.id();
                writer.op(OP_U_LESS_THAN, &[self.bool_type, in_range, m0_id, win_id]);
                let target = writer.id();
                writer.op(OP_IADD, &[self.u32_type, target, base_id, m0_id]);
                let sel = writer.id();
                writer.op(
                    OP_SELECT,
                    &[self.u32_type, sel, in_range, target, self.zero],
                );
                sel
            }
        };
        let ptr = writer.id();
        writer.op(OP_ACCESS_CHAIN, &[elem_ptr, ptr, var, idx]);
        let picked = writer.id();
        writer.op(OP_LOAD, &[self.u32_type, picked, ptr]);
        let Some(&(_, value)) = inst.writes.iter().find(|&&(reg, _)| reg == Reg::V(dst)) else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "movrel destination",
            });
        };
        self.movrel_define(writer, defined, inst, Reg::V(dst), value, picked)
    }

    /// `v_movreld_b32 vD, vS`: `VGPR[D + M0] = vS` (ISA sections 6.6 and
    /// 12.8), under EXEC for the write. An index past the program's VGPRs
    /// writes nothing (sections 3.6.1 and 6.2.6), so an out-of-range write or
    /// inactive EXEC lane preserves the existing slot in `movrel_var`.
    pub(in crate::spirv::emit_stage) fn movrel_dst(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        if !valu_plain_no_mods(inst) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "valu modifier",
            });
        }
        let Fields::Valu(v) = &inst.fields else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let Some(Operand::Vector { reg: base, .. }) = &v.dst else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "movrel destination",
            });
        };
        let Some(source) = v.src.first().copied() else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let base = *base;
        let window = self.movrel_window(inst, base)?;
        let (m0_id, m0_const) = self.movrel_m0(writer, defined, inst)?;
        let source_id = self.operand(writer, defined, source, Ty::U32, inst)?;
        let var = self.movrel_var.expect("movrel var");
        let elem_ptr = self.movrel_elem_ptr.expect("movrel element ptr");
        let exec = if self.uses_exec {
            self.exec_mask(writer, defined, inst)?
        } else {
            None
        };
        match m0_const {
            Some(k) if k >= window => {}
            Some(k) => {
                let idx = self.constant(Ty::U32, u32::from(base) + k, offset)?;
                let ptr = writer.id();
                writer.op(OP_ACCESS_CHAIN, &[elem_ptr, ptr, var, idx]);
                let store_val = if let Some(exec_id) = exec {
                    let old = writer.id();
                    writer.op(OP_LOAD, &[self.u32_type, old, ptr]);
                    let sel = writer.id();
                    writer.op(OP_SELECT, &[self.u32_type, sel, exec_id, source_id, old]);
                    sel
                } else {
                    source_id
                };
                writer.op(OP_STORE, &[ptr, store_val]);
            }
            None => {
                let win_id = self.constant(Ty::U32, window, offset)?;
                let in_range = writer.id();
                writer.op(OP_U_LESS_THAN, &[self.bool_type, in_range, m0_id, win_id]);
                let cond = if let Some(exec_id) = exec {
                    let c = writer.id();
                    writer.op(OP_LOGICAL_AND, &[self.bool_type, c, exec_id, in_range]);
                    c
                } else {
                    in_range
                };
                let base_id = self.constant(Ty::U32, u32::from(base), offset)?;
                let target = writer.id();
                writer.op(OP_IADD, &[self.u32_type, target, base_id, m0_id]);
                let safe_idx = writer.id();
                writer.op(
                    OP_SELECT,
                    &[self.u32_type, safe_idx, cond, target, self.zero],
                );
                let ptr = writer.id();
                writer.op(OP_ACCESS_CHAIN, &[elem_ptr, ptr, var, safe_idx]);
                let old = writer.id();
                writer.op(OP_LOAD, &[self.u32_type, old, ptr]);
                let new_val = writer.id();
                writer.op(OP_SELECT, &[self.u32_type, new_val, cond, source_id, old]);
                writer.op(OP_STORE, &[ptr, new_val]);
            }
        }
        for r in u32::from(base)..u32::from(base) + window {
            let reg = Reg::V(r as u8);
            let Some(&(_, value)) = inst.writes.iter().find(|&&(w, _)| w == reg) else {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "movrel destination",
                });
            };
            if !self.live.contains(&value) {
                continue;
            }
            let idx = self.constant(Ty::U32, r, offset)?;
            let ptr = writer.id();
            writer.op(OP_ACCESS_CHAIN, &[elem_ptr, ptr, var, idx]);
            let want = self.ty(value);
            let dst = self.slot(value, offset)?;
            if want == Ty::U32 {
                writer.op(OP_LOAD, &[self.u32_type, dst, ptr]);
            } else {
                let raw = writer.id();
                writer.op(OP_LOAD, &[self.u32_type, raw, ptr]);
                let converted = self.coerce(writer, raw, Ty::U32, want);
                writer.op(OP_COPY_OBJECT, &[self.type_id(want), dst, converted]);
            }
            defined.insert(value);
        }
        Ok(())
    }

    /// `v_swap_b32 vD, vS` (ISA section 12.8): exchange the two VGPRs per
    /// lane, `tmp = D; D = S; S = tmp`, each write under EXEC so a lane
    /// switched off keeps both registers.
    pub(in crate::spirv::emit_stage) fn swap_regs(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        if !valu_plain_no_mods(inst) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "valu modifier",
            });
        }
        let Fields::Valu(v) = &inst.fields else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let Some(Operand::Vector { reg: src, .. }) = v.src.first() else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "swap operand",
            });
        };
        let Some(Operand::Vector { reg: dst, .. }) = &v.dst else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "swap operand",
            });
        };
        let (src, dst) = (*src, *dst);
        let mut operand = |reg: u8| -> Result<u32, ShaderError> {
            let old = inst.read(Reg::V(reg)).ok_or(ShaderError::Unsupported {
                offset,
                what: "swap operand",
            })?;
            if !defined.contains(&old) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "swap operand is not defined",
                });
            }
            Ok(self.coerce(writer, self.slot(old, offset)?, self.ty(old), Ty::U32))
        };
        let write_of = |reg: u8, skip_first: bool| -> Result<Value, ShaderError> {
            let mut found = inst.writes.iter().filter(|&&(w, _)| w == Reg::V(reg));
            let entry = if skip_first {
                found.nth(1)
            } else {
                found.next()
            };
            entry
                .map(|&(_, value)| value)
                .ok_or(ShaderError::Unsupported {
                    offset,
                    what: "swap operand",
                })
        };
        let dst_old_id = operand(dst)?;
        let src_old_id = operand(src)?;
        let dst_value = write_of(dst, false)?;
        let src_value = write_of(src, dst == src)?;
        self.movrel_define(writer, defined, inst, Reg::V(dst), dst_value, src_old_id)?;
        self.movrel_define(writer, defined, inst, Reg::V(src), src_value, dst_old_id)
    }
}
