//! Scratch memory instruction lowering (scratch_*).
use super::*;

impl StageEmit<'_> {
    pub(in crate::spirv::emit_stage) fn scratch_inst(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let op = parse_scratch(name).ok_or(ShaderError::Unsupported { offset, what: name })?;
        let Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            offset: imm,
            lds,
            cache,
        } = &inst.fields
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if *lds {
            return Err(ShaderError::Unsupported {
                offset,
                what: "scratch lds",
            });
        }
        if cache.slc {
            return Err(ShaderError::Unsupported {
                offset,
                what: "scratch slc",
            });
        }
        let scratch_var = self.scratch_var.ok_or(ShaderError::Unsupported {
            offset,
            what: "scratch allocation",
        })?;
        let base = match saddr {
            Some(Operand::Scalar { code, .. }) if *code != crate::gfx10::NULL => self
                .read_scalar_u32(
                    defined,
                    inst,
                    *code,
                    offset,
                    "scratch saddr",
                    "scratch saddr is not defined",
                )?,
            _ => match addr {
                Some(Operand::Vector { reg, .. }) => self.read_vdata_u32(
                    writer,
                    defined,
                    inst,
                    *reg,
                    false,
                    "scratch offset",
                    offset,
                )?,
                _ => self.zero,
            },
        };
        let byte_off = if *imm != 0 {
            let imm_u32 = i32::from(*imm) as u32;
            let imm_c = self.constant(Ty::U32, imm_u32, offset)?;
            let sum = writer.id();
            writer.op(OP_IADD, &[self.u32_type, sum, base, imm_c]);
            sum
        } else {
            base
        };
        let guard = self.memory_guard(writer, defined, inst)?;
        match op {
            ScratchOp::LoadDwords(dwords) | ScratchOp::StoreDwords(dwords) => {
                let two = self.constant(Ty::U32, 2, offset)?;
                let word_idx = writer.id();
                writer.op(
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[self.u32_type, word_idx, byte_off, two],
                );
                let limit =
                    self.scratch_dwords
                        .checked_sub(dwords)
                        .ok_or(ShaderError::Unsupported {
                            offset,
                            what: "scratch allocation",
                        })?;
                let limit_c = self.constant(Ty::U32, limit, offset)?;
                let in_bounds = writer.id();
                writer.op(
                    OP_U_LESS_THAN_EQUAL,
                    &[self.bool_type, in_bounds, word_idx, limit_c],
                );
                let allowed = match guard {
                    Some(g) => {
                        let a = writer.id();
                        writer.op(OP_LOGICAL_AND, &[self.bool_type, a, in_bounds, g]);
                        a
                    }
                    None => in_bounds,
                };
                if matches!(op, ScratchOp::LoadDwords(_)) {
                    let function = self.scratch_load.ok_or(ShaderError::Unsupported {
                        offset,
                        what: "scratch load helper",
                    })?;
                    let Some(Operand::Vector { reg, .. }) = dst else {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "load destination",
                        });
                    };
                    if inst.writes.len() != dwords as usize {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "scratch write count",
                        });
                    }
                    let mut idx = word_idx;
                    for i in 0..dwords as usize {
                        let dst_reg = reg.checked_add(i as u8).ok_or(ShaderError::Unsupported {
                            offset,
                            what: "load destination",
                        })?;
                        let (_, value) = inst
                            .writes
                            .iter()
                            .find(|(r, _)| *r == Reg::V(dst_reg))
                            .copied()
                            .ok_or(ShaderError::Unsupported {
                                offset,
                                what: "load result",
                            })?;
                        let slot = self.slot(value, offset)?;
                        let target = if self.uses_exec { writer.id() } else { slot };
                        writer.op(
                            OP_FUNCTION_CALL,
                            &[self.u32_type, target, function, scratch_var, idx, allowed],
                        );
                        self.finish_vector_pc_safe(writer, defined, inst, value, target, Ty::U32)?;
                        if i + 1 < dwords as usize {
                            let next = writer.id();
                            writer.op(OP_IADD, &[self.u32_type, next, idx, self.one]);
                            idx = next;
                        }
                    }
                } else {
                    let function = self.scratch_store.ok_or(ShaderError::Unsupported {
                        offset,
                        what: "scratch store helper",
                    })?;
                    let Some(Operand::Vector { reg, .. }) = data else {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "store data",
                        });
                    };
                    let mut idx = word_idx;
                    for i in 0..dwords as usize {
                        let data_reg = reg.checked_add(i as u8).ok_or(ShaderError::Unsupported {
                            offset,
                            what: "store data",
                        })?;
                        let stored = self.read_vdata_u32(
                            writer,
                            defined,
                            inst,
                            data_reg,
                            false,
                            "store value",
                            offset,
                        )?;
                        let out = writer.id();
                        writer.op(
                            OP_FUNCTION_CALL,
                            &[
                                self.void_type,
                                out,
                                function,
                                scratch_var,
                                idx,
                                stored,
                                allowed,
                            ],
                        );
                        if i + 1 < dwords as usize {
                            let next = writer.id();
                            writer.op(OP_IADD, &[self.u32_type, next, idx, self.one]);
                            idx = next;
                        }
                    }
                }
            }
            ScratchOp::LoadSubword(_) | ScratchOp::StoreSubword { .. } => {
                let scratch_bytes = self.scratch_dwords * 4;
                let limit = scratch_bytes.checked_sub(op.access_bytes()).ok_or(
                    ShaderError::Unsupported {
                        offset,
                        what: "scratch allocation",
                    },
                )?;
                let limit_c = self.constant(Ty::U32, limit, offset)?;
                let in_bounds = writer.id();
                writer.op(
                    OP_U_LESS_THAN_EQUAL,
                    &[self.bool_type, in_bounds, byte_off, limit_c],
                );
                let allowed = match guard {
                    Some(g) => {
                        let a = writer.id();
                        writer.op(OP_LOGICAL_AND, &[self.bool_type, a, in_bounds, g]);
                        a
                    }
                    None => in_bounds,
                };
                let two = self.constant(Ty::U32, 2, offset)?;
                let three = self.constant(Ty::U32, 3, offset)?;
                let word_idx = writer.id();
                writer.op(
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[self.u32_type, word_idx, byte_off, two],
                );
                let byte_in_word = writer.id();
                writer.op(
                    OP_BITWISE_AND,
                    &[self.u32_type, byte_in_word, byte_off, three],
                );
                match op {
                    ScratchOp::LoadSubword(kind) => {
                        let function = self.scratch_subword_loads[kind.index()].ok_or(
                            ShaderError::Unsupported {
                                offset,
                                what: "scratch subword load helper",
                            },
                        )?;
                        let Some(Operand::Vector { reg, .. }) = dst else {
                            return Err(ShaderError::Unsupported {
                                offset,
                                what: "load destination",
                            });
                        };
                        let (_, value) = inst
                            .writes
                            .iter()
                            .find(|(r, _)| *r == Reg::V(*reg))
                            .copied()
                            .ok_or(ShaderError::Unsupported {
                                offset,
                                what: "load result",
                            })?;
                        let slot = self.slot(value, offset)?;
                        let target = if self.uses_exec { writer.id() } else { slot };
                        writer.op(
                            OP_FUNCTION_CALL,
                            &[
                                self.u32_type,
                                target,
                                function,
                                scratch_var,
                                word_idx,
                                byte_in_word,
                                allowed,
                            ],
                        );
                        self.finish_vector_pc_safe(writer, defined, inst, value, target, Ty::U32)?;
                    }
                    ScratchOp::StoreSubword { is_16bit } => {
                        let function = self.scratch_subword_stores[usize::from(is_16bit)].ok_or(
                            ShaderError::Unsupported {
                                offset,
                                what: "scratch subword store helper",
                            },
                        )?;
                        let Some(Operand::Vector { reg, .. }) = data else {
                            return Err(ShaderError::Unsupported {
                                offset,
                                what: "store data",
                            });
                        };
                        let stored = self.read_vdata_u32(
                            writer,
                            defined,
                            inst,
                            *reg,
                            false,
                            "store value",
                            offset,
                        )?;
                        let out = writer.id();
                        writer.op(
                            OP_FUNCTION_CALL,
                            &[
                                self.void_type,
                                out,
                                function,
                                scratch_var,
                                word_idx,
                                byte_in_word,
                                stored,
                                allowed,
                            ],
                        );
                    }
                    _ => unreachable!(),
                }
            }
        }
        Ok(())
    }
}
