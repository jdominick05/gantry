//! Global/flat instruction lowering (global_*).
use super::*;

impl StageEmit<'_> {
    pub(in crate::spirv::emit_stage) fn global_inst(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let op = parse_global(name).ok_or(ShaderError::Unsupported { offset, what: name })?;
        let Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            offset: global,
            lds,
            cache,
        } = &inst.fields
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if *lds {
            return Err(ShaderError::Unsupported {
                offset,
                what: "global lds",
            });
        }
        if cache.slc {
            return Err(ShaderError::Unsupported {
                offset,
                what: "global slc",
            });
        }
        let Some(Operand::Scalar { code: saddr, .. }) = saddr else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "global access without an sgpr base",
            });
        };
        let (address, base) = self.global_address(
            writer,
            defined,
            inst,
            *saddr,
            addr.as_ref(),
            i64::from(*global),
            offset,
            None,
            None,
        )?;
        // #391: stores and atomics take the exact guard under WQM; loads
        // keep the widened one.
        let guard = if matches!(
            op,
            GlobalOp::StoreDwords(_) | GlobalOp::StoreSubword { .. } | GlobalOp::Atomic(_)
        ) {
            self.side_effect_guard(writer, defined, inst)?
        } else {
            self.memory_guard(writer, defined, inst)?
        };
        if self.pc_rel.is_pc_global_addr(inst, *saddr, addr.as_ref()) {
            return self
                .global_pc_rel_load(writer, defined, inst, *dst, op, address, guard, offset);
        }
        // A base of 0 names nothing, so no lane accesses through it. The EXEC
        // guard alone still says which lanes take a returned value.
        let allowed = match (guard, base) {
            (guard, None) => guard,
            (None, Some(base)) => Some(self.bound_base(writer, base)?),
            (Some(guard), Some(base)) => {
                let bound = self.bound_base(writer, base)?;
                let allowed = writer.id();
                writer.op(OP_LOGICAL_AND, &[self.bool_type, allowed, guard, bound]);
                Some(allowed)
            }
        };
        let find_dst_reg = |dst_reg: u8| -> Result<Value, ShaderError> {
            inst.writes
                .iter()
                .find(|(reg2, _)| *reg2 == Reg::V(dst_reg))
                .map(|(_, value)| *value)
                .ok_or(ShaderError::Unsupported {
                    offset,
                    what: "load result",
                })
        };
        let find_dst = || -> Result<Value, ShaderError> {
            let Some(Operand::Vector { reg, .. }) = dst else {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "load destination",
                });
            };
            find_dst_reg(*reg)
        };
        let make_four64 = |writer: &mut Writer, dwords: u32| -> Result<Option<u32>, ShaderError> {
            if dwords > 1 {
                let four = self.constant(Ty::U32, 4, offset)?;
                let id = writer.id();
                writer.op(OP_U_CONVERT, &[self.u64_type, id, four]);
                Ok(Some(id))
            } else {
                Ok(None)
            }
        };
        let wait_load = self.is_wait_load();
        match op {
            GlobalOp::LoadDwords(dwords) => {
                let Some(Operand::Vector { reg, .. }) = dst else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "load destination",
                    });
                };
                if inst.writes.len() != dwords as usize {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "load result",
                    });
                }
                if (2..=4).contains(&dwords) && (wait_load || allowed.is_some()) {
                    let w_idx = (dwords - 2) as usize;
                    let (function, vec_ty) = if wait_load {
                        let func = self.global_atomic_load_x[w_idx].ok_or(
                            ShaderError::Unsupported {
                                offset,
                                what: "global atomic load helper",
                            },
                        )?;
                        let vty = self.guarded_vec_type(dwords, offset)?;
                        (func, vty)
                    } else {
                        let func =
                            self.guarded_load_x[w_idx].ok_or(ShaderError::Unsupported {
                                offset,
                                what: "guarded load helper",
                            })?;
                        let vty = self.guarded_vec_type(dwords, offset)?;
                        (func, vty)
                    };
                    let allowed_id = allowed.unwrap_or(self.true_id);
                    let loaded = writer.id();
                    writer.op(
                        OP_FUNCTION_CALL,
                        &[vec_ty, loaded, function, address, allowed_id],
                    );
                    for i in 0..dwords as usize {
                        let dst_reg = reg.checked_add(i as u8).ok_or(ShaderError::Unsupported {
                            offset,
                            what: "load destination",
                        })?;
                        let value = find_dst_reg(dst_reg)?;
                        let slot = self.slot(value, offset)?;
                        let target = if self.uses_exec { writer.id() } else { slot };
                        writer.op(
                            OP_COMPOSITE_EXTRACT,
                            &[self.u32_type, target, loaded, i as u32],
                        );
                        self.finish_vector_pc_safe(writer, defined, inst, value, target, Ty::U32)?;
                    }
                } else {
                    let four64 = make_four64(writer, dwords)?;
                    let mut address = address;
                    for i in 0..dwords as usize {
                        let dst_reg = reg.checked_add(i as u8).ok_or(ShaderError::Unsupported {
                            offset,
                            what: "load destination",
                        })?;
                        let value = find_dst_reg(dst_reg)?;
                        let slot = self.slot(value, offset)?;
                        let target = if self.uses_exec { writer.id() } else { slot };
                        if wait_load {
                            let function =
                                self.global_atomic_load.ok_or(ShaderError::Unsupported {
                                    offset,
                                    what: "global atomic load helper",
                                })?;
                            let allowed = allowed.unwrap_or(self.true_id);
                            writer.op(
                                OP_FUNCTION_CALL,
                                &[self.u32_type, target, function, address, allowed],
                            );
                        } else {
                            match allowed {
                                Some(allowed) => {
                                    let function =
                                        self.guarded_load.ok_or(ShaderError::Unsupported {
                                            offset,
                                            what: "guarded load helper",
                                        })?;
                                    writer.op(
                                        OP_FUNCTION_CALL,
                                        &[self.u32_type, target, function, address, allowed],
                                    );
                                }
                                None => {
                                    let pointer = writer.id();
                                    writer.op(
                                        OP_CONVERT_U_TO_PTR,
                                        &[self.value_pointer, pointer, address],
                                    );
                                    writer.op(
                                        OP_LOAD,
                                        &[self.u32_type, target, pointer, MEMORY_ACCESS_ALIGNED, 4],
                                    );
                                }
                            }
                        }
                        self.finish_vector_pc_safe(writer, defined, inst, value, target, Ty::U32)?;
                        if let Some(four64) = four64
                            && i + 1 < dwords as usize
                        {
                            let next = writer.id();
                            writer.op(OP_IADD, &[self.u64_type, next, address, four64]);
                            address = next;
                        }
                    }
                }
            }
            GlobalOp::LoadSubword(kind) => {
                let value = find_dst()?;
                let allowed = allowed.unwrap_or(self.true_id);
                self.emit_phys_subword_load(
                    writer, defined, inst, value, address, kind, allowed, wait_load, offset,
                )?;
            }
            GlobalOp::StoreDwords(dwords) => {
                let Some(Operand::Vector { reg, .. }) = data else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "store data",
                    });
                };
                if (2..=4).contains(&dwords)
                    && let Some(allowed) = allowed
                {
                    let function = self.guarded_store_x[(dwords - 2) as usize].ok_or(
                        ShaderError::Unsupported {
                            offset,
                            what: "guarded store helper",
                        },
                    )?;
                    let out = writer.id();
                    let mut ops = Vec::with_capacity(4 + dwords as usize);
                    ops.extend_from_slice(&[self.void_type, out, function, address]);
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
                            true,
                            "store value",
                            offset,
                        )?;
                        ops.push(stored);
                    }
                    ops.push(allowed);
                    writer.op(OP_FUNCTION_CALL, &ops);
                } else {
                    let four64 = make_four64(writer, dwords)?;
                    let mut address = address;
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
                            true,
                            "store value",
                            offset,
                        )?;
                        match allowed {
                            Some(allowed) => {
                                let function =
                                    self.guarded_store.ok_or(ShaderError::Unsupported {
                                        offset,
                                        what: "guarded store helper",
                                    })?;
                                let out = writer.id();
                                writer.op(
                                    OP_FUNCTION_CALL,
                                    &[self.void_type, out, function, address, stored, allowed],
                                );
                            }
                            None => {
                                let pointer = writer.id();
                                writer.op(
                                    OP_CONVERT_U_TO_PTR,
                                    &[self.value_pointer, pointer, address],
                                );
                                writer.op(OP_STORE, &[pointer, stored, MEMORY_ACCESS_ALIGNED, 4]);
                            }
                        }
                        if let Some(four64) = four64
                            && i + 1 < dwords as usize
                        {
                            let next = writer.id();
                            writer.op(OP_IADD, &[self.u64_type, next, address, four64]);
                            address = next;
                        }
                    }
                }
            }
            GlobalOp::StoreSubword { is_16bit } => {
                let Some(Operand::Vector { reg, .. }) = data else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "store data",
                    });
                };
                let allowed = allowed.unwrap_or(self.true_id);
                self.emit_phys_subword_store(
                    writer, defined, inst, *reg, address, is_16bit, allowed, offset,
                )?;
            }
            GlobalOp::Atomic(spec) => {
                let Some(Operand::Vector { reg, .. }) = data else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "atomic data",
                    });
                };
                let ret_value = if cache.glc { Some(find_dst()?) } else { None };
                let allowed = allowed.unwrap_or(self.true_id);
                self.emit_phys_atomic(
                    writer, defined, inst, spec, address, *reg, ret_value, guard, allowed, offset,
                )?;
            }
        }
        Ok(())
    }
}
