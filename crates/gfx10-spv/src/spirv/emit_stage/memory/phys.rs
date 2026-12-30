//! Physical storage buffer subword and atomic helpers.
use super::*;

impl StageEmit<'_> {
    pub(in crate::spirv::emit_stage) fn read_vdata_u32(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        reg: u8,
        allow_bool: bool,
        what: &'static str,
        at: usize,
    ) -> Result<u32, ShaderError> {
        let value = inst
            .read(Reg::V(reg))
            .ok_or(ShaderError::Unsupported { offset: at, what })?;
        if !defined.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset: at,
                what: match what {
                    "atomic data" => "atomic data is not defined",
                    _ => "store value is not defined",
                },
            });
        }
        let ty = self.ty(value);
        if ty == Ty::Bool && !allow_bool {
            return Err(ShaderError::Unsupported {
                offset: at,
                what: "raw mask read",
            });
        }
        let slot = self.slot(value, at)?;
        Ok(if ty == Ty::F32 {
            self.coerce(writer, slot, Ty::F32, Ty::U32)
        } else if ty == Ty::Bool {
            self.coerce(writer, slot, Ty::Bool, Ty::U32)
        } else {
            slot
        })
    }

    pub(in crate::spirv::emit_stage) fn split_phys_byte_address(
        &self,
        writer: &mut Writer,
        address64: u32,
        at: usize,
    ) -> Result<(u32, u32), ShaderError> {
        let align_mask64 =
            *self
                .u64_constants
                .get(&0xFFFF_FFFF_FFFF_FFFC)
                .ok_or(ShaderError::Unsupported {
                    offset: at,
                    what: "buffer alignment",
                })?;
        let three64 = *self.u64_constants.get(&3).ok_or(ShaderError::Unsupported {
            offset: at,
            what: "buffer alignment",
        })?;
        let word0 = writer.id();
        writer.op(
            OP_BITWISE_AND,
            &[self.u64_type, word0, address64, align_mask64],
        );
        let low64 = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u64_type, low64, address64, three64]);
        let byte_in_word = writer.id();
        writer.op(OP_U_CONVERT, &[self.u32_type, byte_in_word, low64]);
        Ok((word0, byte_in_word))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_phys_subword_load(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        value: Value,
        address64: u32,
        kind: SubwordKind,
        allowed: u32,
        wait_load: bool,
        at: usize,
    ) -> Result<(), ShaderError> {
        let loads = if wait_load {
            &self.phys_wait_subword_loads
        } else {
            &self.phys_subword_loads
        };
        let function = loads[kind.index()].ok_or(ShaderError::Unsupported {
            offset: at,
            what: "subword load helper",
        })?;
        let (word0_addr, byte_in_word) = self.split_phys_byte_address(writer, address64, at)?;
        let dst = self.slot(value, at)?;
        let target = if self.uses_exec { writer.id() } else { dst };
        writer.op(
            OP_FUNCTION_CALL,
            &[
                self.u32_type,
                target,
                function,
                word0_addr,
                byte_in_word,
                allowed,
            ],
        );
        self.finish_vector_pc_safe(writer, defined, inst, value, target, Ty::U32)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_phys_subword_store(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        data_reg: u8,
        address64: u32,
        is_16bit: bool,
        allowed: u32,
        coherent_store: bool,
        at: usize,
    ) -> Result<(), ShaderError> {
        let stores = if coherent_store {
            &self.phys_coherent_subword_stores
        } else {
            &self.phys_subword_stores
        };
        let function = stores[usize::from(is_16bit)].ok_or(ShaderError::Unsupported {
            offset: at,
            what: "subword store helper",
        })?;
        let stored =
            self.read_vdata_u32(writer, defined, inst, data_reg, false, "store value", at)?;
        let (word0_addr, byte_in_word) = self.split_phys_byte_address(writer, address64, at)?;
        let out = writer.id();
        writer.op(
            OP_FUNCTION_CALL,
            &[
                self.void_type,
                out,
                function,
                word0_addr,
                byte_in_word,
                stored,
                allowed,
            ],
        );
        Ok(())
    }

    /// Write a masked vector destination using an explicit `exec_guard` when
    /// provided (for returning atomics under WQM, selecting on `guard = EXEC & exact`
    /// rather than `EXEC` or `allowed` so active-OOB still yields `0` and
    /// exact-off WQM lanes preserve `old_dst`).
    pub(in crate::spirv::emit_stage) fn finish_vector_masked(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        value: Value,
        new_id: u32,
        ty: Ty,
        exec_guard: Option<u32>,
    ) -> Result<(), ShaderError> {
        let Some(mask_id) = exec_guard else {
            return self.finish_vector_pc_safe(writer, defined, inst, value, new_id, ty);
        };
        defined.insert(value);
        if !self.uses_exec {
            return Ok(());
        }
        let offset = inst.machine.offset;
        let Some(&(reg, _)) = inst
            .writes
            .iter()
            .find(|(reg, written)| matches!(reg, Reg::V(_)) && *written == value)
        else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "vector write",
            });
        };
        let dst = self.slot(value, offset)?;
        if mask_id == self.true_id {
            return self.copy_value(writer, value, new_id, ty, offset);
        }
        let old_id = if let Reg::V(r) = reg
            && let Some(repl_opt) = self.pc_rel.dead_pc_old_dst_repl(self.current_site.get(), r)
        {
            match repl_opt {
                Some(repl) => {
                    if !defined.contains(&repl) {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "old value is not defined",
                        });
                    }
                    self.coerce(writer, self.slot(repl, offset)?, self.ty(repl), ty)
                }
                None => self.coerce(writer, self.zero, Ty::U32, ty),
            }
        } else {
            let old = inst.read(reg).ok_or(ShaderError::Unsupported {
                offset,
                what: "old value",
            })?;
            if !defined.contains(&old)
                || (self.helper_lane_policy == HelperLanePolicy::Approximate
                    && self.pc_rel.is_pc(old))
            {
                if self.helper_lane_policy == HelperLanePolicy::Approximate
                    && self.pc_rel.is_pc(old)
                {
                    self.coerce(writer, self.zero, Ty::U32, ty)
                } else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "old value is not defined",
                    });
                }
            } else {
                self.coerce(writer, self.slot(old, offset)?, self.ty(old), ty)
            }
        };
        if new_id == old_id {
            return self.copy_value(writer, value, new_id, ty, offset);
        }
        writer.op(OP_SELECT, &[self.type_id(ty), dst, mask_id, new_id, old_id]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_phys_atomic(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        spec: PhysAtomicSpec,
        address64: u32,
        data_reg: u8,
        ret_value: Option<Value>,
        exec_guard: Option<u32>,
        allowed: u32,
        at: usize,
    ) -> Result<(), ShaderError> {
        let &(function, _) = self
            .phys_atomic_fns
            .get(&spec)
            .ok_or(ShaderError::Unsupported {
                offset: at,
                what: "atomic helper",
            })?;
        let src_val =
            self.read_vdata_u32(writer, defined, inst, data_reg, false, "atomic data", at)?;
        let cmp_val = if spec.compare_exchange {
            let cmp_reg = data_reg.checked_add(1).ok_or(ShaderError::Unsupported {
                offset: at,
                what: "atomic comparator",
            })?;
            Some(self.read_vdata_u32(
                writer,
                defined,
                inst,
                cmp_reg,
                false,
                "atomic comparator",
                at,
            )?)
        } else {
            None
        };
        let target = match ret_value {
            Some(value) if !self.uses_exec => self.slot(value, at)?,
            _ => writer.id(),
        };
        if let Some(cmp) = cmp_val {
            writer.op(
                OP_FUNCTION_CALL,
                &[
                    self.u32_type,
                    target,
                    function,
                    address64,
                    src_val,
                    cmp,
                    allowed,
                ],
            );
        } else {
            writer.op(
                OP_FUNCTION_CALL,
                &[self.u32_type, target, function, address64, src_val, allowed],
            );
        }
        if let Some(value) = ret_value {
            self.finish_vector_masked(writer, defined, inst, value, target, Ty::U32, exec_guard)?;
        }
        Ok(())
    }
}
