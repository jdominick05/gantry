//! Lowering for `s_getpc_b64`, resolved `s_setpc_b64` far jumps, PC-relative
//! `.rodata` loads (`s_load`, `s_buffer_load`, `buffer_load`, `global_load`),
//! and `PcRel` pointer-isolation enforcement.

use super::*;
use crate::spirv::memory_helpers::{
    GlobalOp, MubufOp, SubwordKind, buffer_load_dwords, parse_global, s_buffer_dword_offset,
};
use crate::spirv::pc_rel::{PcVal, SmemPcLoad, smem_load_dwords};
use crate::spirv::typed_buffer::{mubuf_op, typed_access};

fn is_ordinary_scalar(reg: Reg) -> bool {
    matches!(reg, Reg::S(code) if !is_exec_reg(reg) && code != crate::ir::M0)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn rodata_load_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    u32_type: u32,
    u64_type: u32,
    bool_type: u32,
    element_pointer: u32,
    array: u32,
    zero: u32,
    table_base64: u32,
    two64: u32,
) {
    let addr64 = writer.id();
    let ok = writer.id();
    let entry = writer.id();
    let disp = writer.id();
    let idx64 = writer.id();
    let idx32 = writer.id();
    let safe_idx = writer.id();
    let ptr = writer.id();
    let loaded = writer.id();
    let result = writer.id();

    writer.op(
        OP_FUNCTION,
        &[u32_type, function, fn_control, function_type],
    );
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, addr64]);
    writer.op(OP_FUNCTION_PARAMETER, &[bool_type, ok]);
    writer.op(OP_LABEL, &[entry]);
    writer.op(OP_I_SUB, &[u64_type, disp, addr64, table_base64]);
    writer.op(OP_SHIFT_RIGHT_LOGICAL, &[u64_type, idx64, disp, two64]);
    writer.op(OP_U_CONVERT, &[u32_type, idx32, idx64]);
    writer.op(OP_SELECT, &[u32_type, safe_idx, ok, idx32, zero]);
    writer.op(OP_ACCESS_CHAIN, &[element_pointer, ptr, array, safe_idx]);
    writer.op(OP_LOAD, &[u32_type, loaded, ptr]);
    writer.op(OP_SELECT, &[u32_type, result, ok, loaded, zero]);
    writer.op(OP_RETURN_VALUE, &[result]);
    writer.op(OP_FUNCTION_END, &[]);
}

impl StageEmit<'_> {
    pub(super) fn select_write_pc_safe(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        reg: Reg,
        dst: u32,
        new_id: u32,
        ty: Ty,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        if !self.uses_exec {
            return Ok(());
        }
        if self.can_elide_exec_select(inst) {
            self.put(writer, dst, new_id, ty, ty);
            return Ok(());
        }
        let Some(exec) = self.exec_mask(writer, defined, inst)? else {
            return Ok(());
        };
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
                None => match ty {
                    Ty::U32 => self.zero,
                    Ty::F32 => self
                        .f32_constants
                        .get(&0)
                        .copied()
                        .unwrap_or_else(|| self.coerce(writer, self.zero, Ty::U32, Ty::F32)),
                    Ty::Bool => self.coerce(writer, self.zero, Ty::U32, Ty::Bool),
                },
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
            self.put(writer, dst, new_id, ty, ty);
            return Ok(());
        }
        writer.op(OP_SELECT, &[self.type_id(ty), dst, exec, new_id, old_id]);
        Ok(())
    }

    pub(super) fn finish_vector_pc_safe(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        value: Value,
        new_id: u32,
        ty: Ty,
    ) -> Result<(), ShaderError> {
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
        self.select_write_pc_safe(writer, defined, inst, reg, dst, new_id, ty)
    }

    pub(super) fn check_pc_rel_reads(&self, inst: &Inst) -> Result<(), ShaderError> {
        if self.pc_rel.is_empty() {
            return Ok(());
        }
        let offset = inst.machine.offset;
        let name = inst.name();
        let reads_pc = inst.reads.iter().any(|&(_, val)| self.pc_rel.is_pc(val));
        if !reads_pc {
            return Ok(());
        }
        let site = self.current_site.get();
        if self
            .pc_rel
            .all_pc_reads_dead_old_dst(self.program, site, inst)
        {
            return Ok(());
        }
        if self.helper_lane_policy == HelperLanePolicy::Approximate {
            let op_reads = crate::ir::operand_reads(self.program, inst);
            if inst.reads.iter().all(|&(reg, val)| {
                !self.pc_rel.is_pc(val) || (matches!(reg, Reg::V(_)) && !op_reads.contains(&reg))
            }) {
                return Ok(());
            }
        }
        self.check_pc_rel_reads_inner(inst, offset, name)
    }

    pub(in crate::spirv::emit_stage) fn is_pc_zero_hi(&self, value: Value) -> bool {
        matches!(
            self.pc_rel.get(value),
            Some(PcVal::PcHi {
                exact_hi: Some(0),
                vsharp_flags: false,
            })
        )
    }

    pub(in crate::spirv::emit_stage) fn is_non_pc_base_with_pc_zero_hi(
        &self,
        inst: &Inst,
        base: u8,
    ) -> bool {
        let Some(base_hi) = base.checked_add(1) else {
            return false;
        };
        let Some(lo) = inst.read(Reg::S(base)) else {
            return false;
        };
        let Some(hi) = inst.read(Reg::S(base_hi)) else {
            return false;
        };
        !self.pc_rel.is_pc(lo)
            && !self.pc_rel.is_mixed_phi(lo)
            && !matches!(
                self.root_ptrs.get(&lo),
                Some(PtrClass::Heap(_) | PtrClass::HeapHi(_))
            )
            && self.is_pc_zero_hi(hi)
    }

    pub(super) fn zero_pc_hi_move_src(&self, inst: &Inst) -> Option<Value> {
        let &Operand::Scalar { code, dwords: 1 } = operands(inst).first()? else {
            return None;
        };
        if code == crate::gfx10::NULL {
            return None;
        }
        let sv = inst.read(Reg::S(code))?;
        self.is_pc_zero_hi(sv).then_some(sv)
    }

    fn check_pc_rel_reads_inner(
        &self,
        inst: &Inst,
        offset: usize,
        name: &str,
    ) -> Result<(), ShaderError> {
        match name {
            "s_setpc_b64" => return Ok(()),
            "s_swappc_b64" => {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "s_swappc_b64",
                });
            }
            "s_mov_b32" => {
                if let [(reg, val)] = inst.writes.as_slice() {
                    if is_ordinary_scalar(*reg) && self.ty(*val) != Ty::Bool {
                        return Ok(());
                    }
                    if (is_exec_reg(*reg) || is_vcc_reg(*reg) || self.ty(*val) == Ty::Bool)
                        && self.zero_pc_hi_move_src(inst).is_some()
                    {
                        return Ok(());
                    }
                }
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "pc pointer read as data",
                });
            }
            "s_mov_b64" => {
                let data: Vec<(Reg, Value)> = inst
                    .writes
                    .iter()
                    .copied()
                    .filter(|(reg, _)| *reg != Reg::Scc)
                    .collect();
                if data.len() == 2
                    && data
                        .iter()
                        .all(|&(reg, val)| is_ordinary_scalar(reg) && self.ty(val) != Ty::Bool)
                {
                    return Ok(());
                }
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "pc pointer read as data",
                });
            }
            "s_cselect_b32" | "v_readfirstlane_b32" => {
                if (name != "v_readfirstlane_b32" || valu_plain_no_mods(inst))
                    && let Some(&(dst_reg, dst_val)) =
                        inst.writes.iter().find(|(reg, _)| *reg != Reg::Scc)
                    && is_ordinary_scalar(dst_reg)
                    && self.ty(dst_val) != Ty::Bool
                    && self.pc_rel.is_pc(dst_val)
                {
                    return Ok(());
                }
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "pc pointer read as data",
                });
            }
            "s_cselect_b64" => {
                let data: Vec<(Reg, Value)> = inst
                    .writes
                    .iter()
                    .copied()
                    .filter(|(reg, _)| *reg != Reg::Scc)
                    .collect();
                let sources = operands(inst);
                let ok_dst = data.len() == 2
                    && data
                        .iter()
                        .all(|&(reg, val)| is_ordinary_scalar(reg) && self.ty(val) != Ty::Bool);
                let ok_arms = ok_dst
                    && sources.len() >= 2
                    && (0..2).all(|i| {
                        let reads_dword_pc = sources[..2].iter().any(|op| {
                            matches!(*op, Operand::Scalar { code, dwords: 2 }
                                if code != crate::gfx10::NULL
                                    && inst.read(Reg::S(code + i as u8)).is_some_and(|v| self.pc_rel.is_pc(v)))
                        });
                        !reads_dword_pc || self.pc_rel.is_pc(data[i].1)
                    });
                if ok_arms {
                    return Ok(());
                }
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "pc pointer read as data",
                });
            }
            "s_add_u32" | "s_sub_u32" | "s_addc_u32" | "s_subb_u32" | "s_add_i32" | "s_sub_i32"
            | "s_addk_i32" | "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32"
            | "s_lshl4_add_u32" | "s_or_b32" | "s_and_b32" | "s_andn2_b32" | "s_bitset0_b32"
            | "s_bitset1_b32" => {
                let Some(&(dst_reg, dst_val)) =
                    inst.writes.iter().find(|(reg, _)| *reg != Reg::Scc)
                else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "pc pointer arithmetic",
                    });
                };
                if !is_ordinary_scalar(dst_reg) || self.ty(dst_val) == Ty::Bool {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "pc pointer read as data",
                    });
                }
                if !self.pc_rel.is_pc(dst_val) {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "pc pointer arithmetic",
                    });
                }
                return Ok(());
            }
            "v_mov_b32" | "v_cndmask_b32" => {
                if valu_plain_no_mods(inst)
                    && let [(Reg::V(_), dst_val)] = inst.writes.as_slice()
                    && self.ty(*dst_val) != Ty::Bool
                    && self.pc_rel.is_pc(*dst_val)
                    && self.pc_rel.is_used_vgpr_pc(*dst_val)
                {
                    return Ok(());
                }
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "pc pointer read as data",
                });
            }
            "v_add_co_u32" | "v_add_co_ci_u32" | "v_sub_co_u32" | "v_subrev_co_u32"
            | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" | "v_add_nc_u32" | "v_sub_nc_u32"
            | "v_subrev_nc_u32" | "v_lshl_add_u32" => {
                let carry_reads_pc = matches!(
                    name,
                    "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32"
                ) && match operands(inst).get(2).copied() {
                    Some(Operand::Scalar { code, dwords }) if code != crate::gfx10::NULL => {
                        (0..dwords).any(|i| {
                            inst.read(Reg::S(code + i))
                                .is_some_and(|v| self.pc_rel.is_pc(v))
                        })
                    }
                    Some(Operand::Vector { reg, dwords }) => (0..dwords).any(|i| {
                        inst.read(Reg::V(reg + i))
                            .is_some_and(|v| self.pc_rel.is_pc(v))
                    }),
                    Some(Operand::Const(251)) | None => (0..2).any(|i| {
                        inst.read(Reg::S(crate::ir::VCC + i))
                            .is_some_and(|v| self.pc_rel.is_pc(v))
                    }),
                    _ => false,
                };
                if carry_reads_pc {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "pc pointer read as data",
                    });
                }
                let Some(&(_, dst_val)) = inst.writes.iter().find(|(r, _)| matches!(r, Reg::V(_)))
                else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "pc pointer arithmetic",
                    });
                };
                if !valu_plain_no_mods(inst) || self.ty(dst_val) == Ty::Bool {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "pc pointer read as data",
                    });
                }
                if !self.pc_rel.is_pc(dst_val) {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "pc pointer arithmetic",
                    });
                }
                if !self.pc_rel.is_used_vgpr_pc(dst_val) {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "pc pointer read as data",
                    });
                }
                return Ok(());
            }
            _ if smem_load_dwords(name).is_some() => {
                let Fields::Smem { base, soffset, .. } = &inst.fields else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "pc pointer read as data",
                    });
                };
                if let Operand::Scalar { code, .. } = *soffset
                    && code != crate::gfx10::NULL
                    && inst
                        .read(Reg::S(code))
                        .is_some_and(|v| self.pc_rel.is_pc(v))
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "pc pointer arithmetic",
                    });
                }
                if let Operand::Scalar { code, .. } = *base {
                    if self.is_non_pc_base_with_pc_zero_hi(inst, code) {
                        return Ok(());
                    }
                    if !self.pc_rel.is_pc_smem_base(inst, code) {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "pc pointer read as data",
                        });
                    }
                }
                return Ok(());
            }
            _ if buffer_load_dwords(name) != 0 => {
                let Fields::Smem { base, soffset, .. } = &inst.fields else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "pc pointer read as data",
                    });
                };
                if let Operand::Scalar { code, .. } = *soffset
                    && code != crate::gfx10::NULL
                    && inst
                        .read(Reg::S(code))
                        .is_some_and(|v| self.pc_rel.is_pc(v))
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "pc pointer arithmetic",
                    });
                }
                if let Operand::Scalar { code, .. } = *base
                    && self.pc_rel.is_pc_smem_base(inst, code)
                {
                    if (2..4).any(|i| {
                        inst.read(Reg::S(code + i))
                            .is_some_and(|v| self.pc_rel.is_pc(v))
                    }) {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "pc pointer read as data",
                        });
                    }
                    return Ok(());
                }
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "pc pointer read as data",
                });
            }
            _ if matches!(
                mubuf_op(inst),
                Some(
                    MubufOp::LoadDwords(_)
                        | MubufOp::LoadSubword(_)
                        | MubufOp::LoadSubwordD16 { .. }
                )
            ) =>
            {
                if typed_access(inst).is_some() {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "pc pointer read as data",
                    });
                }
                let Fields::Buffer {
                    rsrc,
                    addr,
                    soffset,
                    offen,
                    idxen,
                    ..
                } = &inst.fields
                else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "pc pointer read as data",
                    });
                };
                if let Operand::Scalar { code, .. } = *soffset
                    && code != crate::gfx10::NULL
                    && inst
                        .read(Reg::S(code))
                        .is_some_and(|v| self.pc_rel.is_pc(v))
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "pc pointer arithmetic",
                    });
                }
                if (*offen || *idxen)
                    && let Operand::Vector { reg, dwords } = *addr
                    && (0..dwords).any(|i| {
                        inst.read(Reg::V(reg + i))
                            .is_some_and(|v| self.pc_rel.is_pc(v))
                    })
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "pc pointer arithmetic",
                    });
                }
                if let Operand::Scalar { code, .. } = *rsrc
                    && self.pc_rel.is_pc_smem_base(inst, code)
                {
                    let bad_rsrc = (2..4).any(|i| {
                        inst.read(Reg::S(code + i))
                            .is_some_and(|v| self.pc_rel.is_pc(v))
                    });
                    let site = self.current_site.get();
                    let is_d16 = matches!(mubuf_op(inst), Some(MubufOp::LoadSubwordD16 { .. }));
                    let narrowed_exec = self.uses_exec
                        && (memory_guard_needed(self.program, inst) || self.efem_entry_exec);
                    let bad_old = (narrowed_exec || is_d16)
                        && self.helper_lane_policy != HelperLanePolicy::Approximate
                        && inst.writes.iter().any(|&(reg, _)| {
                            let exempt = !is_d16
                                && matches!(reg, Reg::V(r) if self.pc_rel.is_dead_pc_old_dst(site, r));
                            !exempt && inst.read(reg).is_some_and(|v| self.pc_rel.is_pc(v))
                        });
                    if bad_rsrc || bad_old {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "pc pointer read as data",
                        });
                    }
                    return Ok(());
                }
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "pc pointer read as data",
                });
            }
            _ if matches!(
                parse_global(name),
                Some(GlobalOp::LoadDwords(_) | GlobalOp::LoadSubword(_))
            ) =>
            {
                let Fields::Flat { addr, saddr, .. } = &inst.fields else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "pc pointer read as data",
                    });
                };
                let Some(Operand::Scalar { code: saddr, .. }) = *saddr else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "pc pointer read as data",
                    });
                };
                let site = self.current_site.get();
                let narrowed_exec = self.uses_exec
                    && (memory_guard_needed(self.program, inst) || self.efem_entry_exec);
                let bad_old = narrowed_exec
                    && self.helper_lane_policy != HelperLanePolicy::Approximate
                    && inst.writes.iter().any(|&(reg, _)| {
                        let exempt = matches!(
                            reg,
                            Reg::V(r) if self.pc_rel.is_dead_pc_old_dst(site, r)
                        );
                        !exempt && inst.read(reg).is_some_and(|v| self.pc_rel.is_pc(v))
                    });
                if bad_old {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "pc pointer read as data",
                    });
                }
                if saddr != crate::gfx10::NULL {
                    if let Some(Operand::Vector { reg, dwords }) = *addr
                        && (0..dwords).any(|i| {
                            inst.read(Reg::V(reg + i))
                                .is_some_and(|v| self.pc_rel.is_pc(v))
                        })
                    {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "pc pointer arithmetic",
                        });
                    }
                    if self.pc_rel.is_pc_smem_base(inst, saddr) {
                        return Ok(());
                    }
                } else if self.pc_rel.is_pc_global_addr(inst, saddr, addr.as_ref()) {
                    return Ok(());
                }
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "pc pointer read as data",
                });
            }
            _ => {}
        }

        // Write/store/atomic pointer checks take precedence ("pc pointer write").
        let is_write_target = match &inst.fields {
            Fields::Smem { base, soffset, .. } if name.contains("_store_") => {
                let base_pc = match *base {
                    Operand::Scalar { code, dwords } => (0..dwords).any(|i| {
                        inst.read(Reg::S(code + i))
                            .is_some_and(|v| self.pc_rel.is_pc(v))
                    }),
                    _ => false,
                };
                if base_pc {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "pc pointer write",
                    });
                }
                if let Operand::Scalar { code, .. } = *soffset
                    && code != crate::gfx10::NULL
                    && inst
                        .read(Reg::S(code))
                        .is_some_and(|v| self.pc_rel.is_pc(v))
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "pc pointer arithmetic",
                    });
                }
                false
            }
            Fields::Flat { addr, saddr, .. }
                if name.contains("_store_") || name.contains("_atomic_") =>
            {
                let mut pc_addr = false;
                if let Some(Operand::Scalar { code, dwords }) = *saddr {
                    pc_addr |= (0..dwords).any(|i| {
                        inst.read(Reg::S(code + i))
                            .is_some_and(|v| self.pc_rel.is_pc(v))
                    });
                }
                if let Some(Operand::Vector { reg, dwords }) = *addr {
                    pc_addr |= (0..dwords).any(|i| {
                        inst.read(Reg::V(reg + i))
                            .is_some_and(|v| self.pc_rel.is_pc(v))
                    });
                }
                pc_addr
            }
            Fields::Buffer {
                rsrc,
                addr,
                soffset,
                offen,
                idxen,
                ..
            } if name.contains("_store_") || name.contains("_atomic_") => {
                let rsrc_pc = matches!(*rsrc, Operand::Scalar { code, dwords } if (0..dwords).any(|i| {
                    inst.read(Reg::S(code + i)).is_some_and(|v| self.pc_rel.is_pc(v))
                }));
                let addr_pc = (*offen || *idxen)
                    && matches!(*addr, Operand::Vector { reg, dwords } if (0..dwords).any(|i| {
                        inst.read(Reg::V(reg + i)).is_some_and(|v| self.pc_rel.is_pc(v))
                    }));
                if rsrc_pc || addr_pc {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "pc pointer write",
                    });
                }
                if let Operand::Scalar { code, .. } = *soffset
                    && code != crate::gfx10::NULL
                    && inst
                        .read(Reg::S(code))
                        .is_some_and(|v| self.pc_rel.is_pc(v))
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "pc pointer arithmetic",
                    });
                }
                false
            }
            _ => false,
        };
        if is_write_target {
            return Err(ShaderError::Unsupported {
                offset,
                what: "pc pointer write",
            });
        }

        Err(ShaderError::Unsupported {
            offset,
            what: if is_root_ptr_arithmetic(name) {
                "pc pointer arithmetic"
            } else {
                "pc pointer read as data"
            },
        })
    }

    pub(super) fn emit_getpc(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        if inst.writes.iter().any(|&(reg, _)| is_exec_reg(reg)) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "write to exec",
            });
        }
        if inst.writes.iter().any(|&(reg, _)| is_vcc_reg(reg)) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        let [(Reg::S(_), lo_val), (Reg::S(_), hi_val)] = inst.writes.as_slice() else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "s_getpc_b64",
            });
        };
        let pc4 = u32::try_from(offset + 4).map_err(|_| ShaderError::Isa {
            offset,
            reason: "far jump target outside the code",
        })?;
        let pc4_id = self.constant(Ty::U32, pc4, offset)?;
        let lo_dst = self.slot(*lo_val, offset)?;
        writer.op(OP_COPY_OBJECT, &[self.u32_type, lo_dst, pc4_id]);
        defined.insert(*lo_val);
        let hi_dst = self.slot(*hi_val, offset)?;
        writer.op(OP_COPY_OBJECT, &[self.u32_type, hi_dst, self.zero]);
        defined.insert(*hi_val);
        Ok(())
    }

    pub(super) fn emit_setpc(&self, inst: &Inst, site: (usize, usize)) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let Exit::Jump(target_block) = self.program.blocks[site.0].exit else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "indirect branch",
            });
        };
        let Fields::Sop { src, .. } = &inst.fields else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "indirect branch",
            });
        };
        let Some(&Operand::Scalar { code, dwords: 2 }) = src.first() else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "indirect branch",
            });
        };
        let (Some(lo_val), Some(hi_val)) = (inst.read(Reg::S(code)), inst.read(Reg::S(code + 1)))
        else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "indirect branch",
            });
        };
        let (
            Some(PcVal::PcLo {
                exact_lo: Some(lo), ..
            }),
            Some(PcVal::PcHi {
                exact_hi: Some(hi),
                vsharp_flags: false,
            }),
        ) = (self.pc_rel.get(lo_val), self.pc_rel.get(hi_val))
        else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "indirect branch",
            });
        };
        let target_off = self.program.blocks[target_block].offset;
        if hi != 0 || usize::try_from(lo).ok() != Some(target_off) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "indirect branch",
            });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn smem_pc_rel_load(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        base: u8,
        soffset: &Operand,
        immediate: i32,
        dwords: usize,
        at: usize,
    ) -> Result<(), ShaderError> {
        let lo_val = inst.read(Reg::S(base)).ok_or(ShaderError::Unsupported {
            offset: at,
            what: "address component",
        })?;
        let hi_val = inst
            .read(Reg::S(base + 1))
            .ok_or(ShaderError::Unsupported {
                offset: at,
                what: "address component",
            })?;
        if !defined.contains(&lo_val) || !defined.contains(&hi_val) {
            return Err(ShaderError::Unsupported {
                offset: at,
                what: "address component is not defined",
            });
        }
        let Some(planned) = self.pc_rel.smem_load(self.current_site.get()) else {
            return Err(ShaderError::Unsupported {
                offset: at,
                what: self.pc_rel.smem_error(self.program, inst, base, dwords),
            });
        };
        match *planned {
            SmemPcLoad::Static { addr, dwords: n } => {
                debug_assert_eq!(n, dwords);
                for (i, &(_, value)) in inst.writes.iter().enumerate() {
                    let off = addr + 4 * i;
                    let word = u32::from_le_bytes(
                        self.program.code[off..off + 4]
                            .try_into()
                            .expect("validated rodata dword"),
                    );
                    let id = self.constant(Ty::U32, word, at)?;
                    let dst = self.slot(value, at)?;
                    writer.op(OP_COPY_OBJECT, &[self.u32_type, dst, id]);
                    defined.insert(value);
                }
                Ok(())
            }
            SmemPcLoad::Dynamic {
                island: (ilo, ihi),
                dwords: n,
                imm,
            } => {
                debug_assert_eq!(n, dwords);
                debug_assert_eq!(imm, immediate);
                let Operand::Scalar { code, .. } = soffset else {
                    return Err(ShaderError::Unsupported {
                        offset: at,
                        what: "smem soffset",
                    });
                };
                let soffset_slot = if *code == crate::gfx10::NULL {
                    None
                } else {
                    if is_exec_reg(Reg::S(*code)) {
                        return Err(ShaderError::Unsupported {
                            offset: at,
                            what: "smem soffset",
                        });
                    }
                    let val = inst.read(Reg::S(*code)).ok_or(ShaderError::Unsupported {
                        offset: at,
                        what: "smem soffset",
                    })?;
                    if !defined.contains(&val) {
                        return Err(ShaderError::Unsupported {
                            offset: at,
                            what: "smem soffset is not defined",
                        });
                    }
                    if let Some(class) = self.root_ptrs.get(&val) {
                        return Err(ShaderError::Unsupported {
                            offset: at,
                            what: class.arithmetic(),
                        });
                    }
                    if self.pc_rel.is_pc(val) {
                        return Err(ShaderError::Unsupported {
                            offset: at,
                            what: "pc pointer arithmetic",
                        });
                    }
                    if self.ty(val) == Ty::Bool {
                        return Err(ShaderError::Unsupported {
                            offset: at,
                            what: "raw mask read",
                        });
                    }
                    Some(self.slot(val, at)?)
                };

                let rodata_load_fn = self
                    .rodata_load
                    .ok_or(ShaderError::Malformed("rodata load helper missing"))?;
                let lo_id = self.slot(lo_val, at)?;
                let lo_masked = self.mask_dword(writer, lo_id, 0xFFFF_FFFC, at)?;
                let hi_id = self.slot(hi_val, at)?;
                let mut addr64 = self.pack_u64(writer, lo_masked, hi_id);
                let aligned_imm = imm & !3;
                if aligned_imm != 0 {
                    let imm64 = self.u64_constants[&(i64::from(aligned_imm) as u64)];
                    let sum = writer.id();
                    writer.op(OP_IADD, &[self.u64_type, sum, addr64, imm64]);
                    addr64 = sum;
                }
                if let Some(soff_id) = soffset_slot {
                    let soff_masked = self.mask_dword(writer, soff_id, 0xFFFF_FFFC, at)?;
                    let soff64 = writer.id();
                    writer.op(OP_U_CONVERT, &[self.u64_type, soff64, soff_masked]);
                    let sum = writer.id();
                    writer.op(OP_IADD, &[self.u64_type, sum, addr64, soff64]);
                    addr64 = sum;
                }

                let ilo64 = self.u64_constants[&u64::from(ilo)];
                let ihi64 = self.u64_constants[&u64::from(ihi)];
                let ge_lo = writer.id();
                writer.op(
                    OP_U_GREATER_THAN_EQUAL,
                    &[self.bool_type, ge_lo, addr64, ilo64],
                );
                let lt_hi = writer.id();
                writer.op(OP_U_LESS_THAN, &[self.bool_type, lt_hi, addr64, ihi64]);
                let in_range = writer.id();
                writer.op(OP_LOGICAL_AND, &[self.bool_type, in_range, ge_lo, lt_hi]);
                let avail = writer.id();
                writer.op(OP_I_SUB, &[self.u64_type, avail, ihi64, addr64]);

                for (i, &(_, value)) in inst.writes.iter().enumerate() {
                    let step64 = self.u64_constants[&(4 * i as u64)];
                    let end64 = self.u64_constants[&(4 * i as u64 + 4)];
                    let fits = writer.id();
                    writer.op(
                        OP_U_GREATER_THAN_EQUAL,
                        &[self.bool_type, fits, avail, end64],
                    );
                    let ok = writer.id();
                    writer.op(OP_LOGICAL_AND, &[self.bool_type, ok, in_range, fits]);
                    let target_addr = if i == 0 {
                        addr64
                    } else {
                        let sum = writer.id();
                        writer.op(OP_IADD, &[self.u64_type, sum, addr64, step64]);
                        sum
                    };
                    let loaded = writer.id();
                    writer.op(
                        OP_FUNCTION_CALL,
                        &[self.u32_type, loaded, rodata_load_fn, target_addr, ok],
                    );
                    let dst = self.slot(value, at)?;
                    writer.op(OP_COPY_OBJECT, &[self.u32_type, dst, loaded]);
                    defined.insert(value);
                }
                Ok(())
            }
        }
    }

    fn binary64(&self, writer: &mut Writer, op: u32, left: u32, right: u32) -> u32 {
        let id = writer.id();
        writer.op(op, &[self.u64_type, id, left, right]);
        id
    }

    fn rodata_base_in_range(
        &self,
        writer: &mut Writer,
        addr64: u32,
        ilo: u32,
        ihi: u32,
    ) -> (u32, u32) {
        let ilo64 = self.u64_constants[&u64::from(ilo)];
        let ihi64 = self.u64_constants[&u64::from(ihi)];
        let ge_lo = self.compare(writer, OP_U_GREATER_THAN_EQUAL, addr64, ilo64);
        let lt_hi = self.compare(writer, OP_U_LESS_THAN, addr64, ihi64);
        let in_range = self.logical_and(writer, ge_lo, lt_hi);
        (in_range, ihi64)
    }

    fn rodata_step_ok(
        &self,
        writer: &mut Writer,
        cur_addr: u32,
        base_in_range: u32,
        ihi64: u32,
        four64: u32,
        extra_ok: Option<u32>,
    ) -> u32 {
        let lt_hi = self.compare(writer, OP_U_LESS_THAN, cur_addr, ihi64);
        let in_hi = self.logical_and(writer, base_in_range, lt_hi);
        let avail = self.binary64(writer, OP_I_SUB, ihi64, cur_addr);
        let fits = self.compare(writer, OP_U_GREATER_THAN_EQUAL, avail, four64);
        let island_ok = self.logical_and(writer, in_hi, fits);
        match extra_ok {
            Some(guard) => self.logical_and(writer, island_ok, guard),
            None => island_ok,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rodata_subword_value(
        &self,
        writer: &mut Writer,
        byte_addr64: u32,
        island: (u32, u32),
        kind: SubwordKind,
        allowed: u32,
        at: usize,
    ) -> Result<u32, ShaderError> {
        let rodata_load_fn = self
            .rodata_load
            .ok_or(ShaderError::Malformed("rodata load helper missing"))?;
        let (ilo, ihi) = island;
        let (in_range, ihi64) = self.rodata_base_in_range(writer, byte_addr64, ilo, ihi);
        let need64 = self.u64_constants[&u64::from(kind.bytes())];
        let avail = self.binary64(writer, OP_I_SUB, ihi64, byte_addr64);
        let fits = self.compare(writer, OP_U_GREATER_THAN_EQUAL, avail, need64);
        let in_island = self.logical_and(writer, in_range, fits);
        let ok = self.logical_and(writer, allowed, in_island);

        let (word0_addr, byte_in_word) = self.split_phys_byte_address(writer, byte_addr64, at)?;
        let word0 = writer.id();
        writer.op(
            OP_FUNCTION_CALL,
            &[self.u32_type, word0, rodata_load_fn, word0_addr, ok],
        );
        let three = self.constant(Ty::U32, 3, at)?;
        let shift_bits = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, byte_in_word, three);
        let shifted0 = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, word0, shift_bits);
        let raw = if kind.is_16bit() {
            let cross = self.compare(writer, OP_I_EQUAL, byte_in_word, three);
            let word1_ok = self.logical_and(writer, ok, cross);
            let four64 = self.u64_constants[&4];
            let word1_addr = self.binary64(writer, OP_IADD, word0_addr, four64);
            let word1 = writer.id();
            writer.op(
                OP_FUNCTION_CALL,
                &[self.u32_type, word1, rodata_load_fn, word1_addr, word1_ok],
            );
            let eight = self.constant(Ty::U32, 8, at)?;
            let high_byte = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, word1, eight);
            let merged = self.binary(writer, OP_BITWISE_OR, shifted0, high_byte);
            let raw16 = self.select(writer, self.u32_type, cross, merged, shifted0);
            let mask16 = self.constant(Ty::U32, 0xFFFF, at)?;
            self.binary(writer, OP_BITWISE_AND, raw16, mask16)
        } else {
            let mask8 = self.constant(Ty::U32, 0xFF, at)?;
            self.binary(writer, OP_BITWISE_AND, shifted0, mask8)
        };
        if !kind.is_signed() {
            return Ok(raw);
        }
        let shift = self.constant(Ty::U32, if kind.is_16bit() { 16 } else { 24 }, at)?;
        let shifted = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, raw, shift);
        Ok(self.binary(writer, OP_SHIFT_RIGHT_ARITHMETIC, shifted, shift))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_rodata_subword_load(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        value: Value,
        byte_addr64: u32,
        island: (u32, u32),
        kind: SubwordKind,
        allowed: u32,
        at: usize,
    ) -> Result<(), ShaderError> {
        let loaded = self.rodata_subword_value(writer, byte_addr64, island, kind, allowed, at)?;
        if !self.uses_exec {
            let dst = self.slot(value, at)?;
            writer.op(OP_COPY_OBJECT, &[self.u32_type, dst, loaded]);
        }
        self.finish_vector_pc_safe(writer, defined, inst, value, loaded, Ty::U32)
    }

    /// Lower a PC-relative `.rodata` `s_buffer_load_dword*` by intersecting the
    /// V# bounds (`NUM_RECORDS`/`STRIDE`/`at < byte_limit`) with the `.rodata`
    /// island `[ilo, ihi)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn smem_pc_rel_buffer_load(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        base: u8,
        smem: i32,
        soffset64: Option<u32>,
        address: u32,
        base_address: u32,
        byte_limit: u32,
        dwords: u32,
        at: usize,
    ) -> Result<(), ShaderError> {
        let Some((ilo, ihi)) = self.pc_rel.sbuf_island(self.current_site.get()) else {
            return Err(ShaderError::Unsupported {
                offset: at,
                what: self.pc_rel.vsharp_error(inst, base, smem),
            });
        };
        let rodata_load_fn = self
            .rodata_load
            .ok_or(ShaderError::Malformed("rodata load helper missing"))?;
        let four64 = self.u64_constants[&4];
        let (base_in_range, ihi64) = self.rodata_base_in_range(writer, address, ilo, ihi);
        let mut cur_addr = address;
        for i in 0..dwords {
            let dw_off = s_buffer_dword_offset(smem, i);
            let dw_off = *self
                .u64_constants
                .get(&dw_off)
                .ok_or(ShaderError::Unsupported {
                    offset: at,
                    what: "buffer offset",
                })?;
            let off_checked = match soffset64 {
                Some(wide) if smem >= 0 => self.binary64(writer, OP_IADD, dw_off, wide),
                _ => dw_off,
            };
            let vsharp_ok = self.compare(writer, OP_U_LESS_THAN, off_checked, byte_limit);
            let no_wrap = self.compare(writer, OP_U_GREATER_THAN_EQUAL, cur_addr, base_address);
            let buf_ok = self.logical_and(writer, vsharp_ok, no_wrap);
            let ok =
                self.rodata_step_ok(writer, cur_addr, base_in_range, ihi64, four64, Some(buf_ok));
            let loaded = writer.id();
            writer.op(
                OP_FUNCTION_CALL,
                &[self.u32_type, loaded, rodata_load_fn, cur_addr, ok],
            );
            let (_, value) = inst.writes[i as usize];
            let dst = self.slot(value, at)?;
            writer.op(OP_COPY_OBJECT, &[self.u32_type, dst, loaded]);
            defined.insert(value);
            if i + 1 < dwords {
                cur_addr = self.binary64(writer, OP_IADD, cur_addr, four64);
            }
        }
        Ok(())
    }

    /// Lower a PC-relative `.rodata` `buffer_load_*` by intersecting the V#
    /// `mubuf_bounds` + `exec_guard` (`allowed`) with the `.rodata` island.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mubuf_pc_rel_load(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        rsrc: u8,
        immediate: u16,
        data: Option<Operand>,
        op: MubufOp,
        address: u32,
        allowed: u32,
        at: usize,
    ) -> Result<(), ShaderError> {
        let Some(island) = self.pc_rel.mubuf_island(self.current_site.get()) else {
            return Err(ShaderError::Unsupported {
                offset: at,
                what: self.pc_rel.vsharp_error(inst, rsrc, i32::from(immediate)),
            });
        };
        let rodata_load_fn = self
            .rodata_load
            .ok_or(ShaderError::Malformed("rodata load helper missing"))?;
        match op {
            MubufOp::LoadDwords(dwords) => {
                let four64 = self.u64_constants[&4];
                let (base_in_range, ihi64) =
                    self.rodata_base_in_range(writer, address, island.0, island.1);
                let mut cur_addr = address;
                for i in 0..dwords as usize {
                    let ok = self.rodata_step_ok(
                        writer,
                        cur_addr,
                        base_in_range,
                        ihi64,
                        four64,
                        Some(allowed),
                    );
                    let (_, value) = inst.writes[i];
                    let dst = self.slot(value, at)?;
                    let target = if self.uses_exec { writer.id() } else { dst };
                    writer.op(
                        OP_FUNCTION_CALL,
                        &[self.u32_type, target, rodata_load_fn, cur_addr, ok],
                    );
                    self.finish_vector_pc_safe(writer, defined, inst, value, target, Ty::U32)?;
                    if i + 1 < dwords as usize {
                        cur_addr = self.binary64(writer, OP_IADD, cur_addr, four64);
                    }
                }
                Ok(())
            }
            MubufOp::LoadSubword(kind) => {
                let (_, value) = inst.writes[0];
                self.emit_rodata_subword_load(
                    writer, defined, inst, value, address, island, kind, allowed, at,
                )
            }
            MubufOp::LoadSubwordD16 { kind, high } => {
                let Some(Operand::Vector { reg: data_reg, .. }) = data else {
                    return Err(ShaderError::Unsupported {
                        offset: at,
                        what: "load destination",
                    });
                };
                let value_word =
                    self.rodata_subword_value(writer, address, island, kind, allowed, at)?;
                let (_, value) = inst.writes[0];
                let old = self.old_dst_for_half(writer, defined, inst, data_reg, value, high)?;
                let half = self.mask16(writer, value_word, at)?;
                let combined = self.insert_half(writer, old, half, high, at)?;
                if !self.uses_exec {
                    let dst = self.slot(value, at)?;
                    writer.op(OP_COPY_OBJECT, &[self.u32_type, dst, combined]);
                }
                self.finish_vector_pc_safe(writer, defined, inst, value, combined, Ty::U32)
            }
            _ => Err(ShaderError::Unsupported {
                offset: at,
                what: "pc pointer write",
            }),
        }
    }

    /// Lower a PC-relative `.rodata` `global_load_*` (using either a scalar PC
    /// `saddr` + per-lane VGPR offset or a per-lane 64-bit VGPR PC pointer).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn global_pc_rel_load(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        dst: Option<Operand>,
        op: GlobalOp,
        address: u32,
        guard: Option<u32>,
        at: usize,
    ) -> Result<(), ShaderError> {
        let Some(island) = self.pc_rel.global_island(self.current_site.get()) else {
            return Err(ShaderError::Unsupported {
                offset: at,
                what: self.pc_rel.global_error(inst, self.uses_exec),
            });
        };
        let rodata_load_fn = self
            .rodata_load
            .ok_or(ShaderError::Malformed("rodata load helper missing"))?;
        match op {
            GlobalOp::LoadDwords(dwords) => {
                let Some(Operand::Vector { reg, .. }) = dst else {
                    return Err(ShaderError::Unsupported {
                        offset: at,
                        what: "load destination",
                    });
                };
                if inst.writes.len() != dwords as usize {
                    return Err(ShaderError::Unsupported {
                        offset: at,
                        what: "load result",
                    });
                }
                let four64 = self.u64_constants[&4];
                let (base_in_range, ihi64) =
                    self.rodata_base_in_range(writer, address, island.0, island.1);
                let mut cur_addr = address;
                for i in 0..dwords as usize {
                    let dst_reg = reg.checked_add(i as u8).ok_or(ShaderError::Unsupported {
                        offset: at,
                        what: "load destination",
                    })?;
                    let value = inst
                        .writes
                        .iter()
                        .find(|(reg2, _)| *reg2 == Reg::V(dst_reg))
                        .map(|(_, v)| *v)
                        .ok_or(ShaderError::Unsupported {
                            offset: at,
                            what: "load result",
                        })?;
                    let ok =
                        self.rodata_step_ok(writer, cur_addr, base_in_range, ihi64, four64, guard);
                    let slot = self.slot(value, at)?;
                    let target = if self.uses_exec { writer.id() } else { slot };
                    writer.op(
                        OP_FUNCTION_CALL,
                        &[self.u32_type, target, rodata_load_fn, cur_addr, ok],
                    );
                    self.finish_vector_pc_safe(writer, defined, inst, value, target, Ty::U32)?;
                    if i + 1 < dwords as usize {
                        cur_addr = self.binary64(writer, OP_IADD, cur_addr, four64);
                    }
                }
                Ok(())
            }
            GlobalOp::LoadSubword(kind) => {
                let Some(Operand::Vector { reg, .. }) = dst else {
                    return Err(ShaderError::Unsupported {
                        offset: at,
                        what: "load destination",
                    });
                };
                let value = inst
                    .writes
                    .iter()
                    .find(|(reg2, _)| *reg2 == Reg::V(reg))
                    .map(|(_, v)| *v)
                    .ok_or(ShaderError::Unsupported {
                        offset: at,
                        what: "load result",
                    })?;
                let allowed = guard.unwrap_or(self.true_id);
                self.emit_rodata_subword_load(
                    writer, defined, inst, value, address, island, kind, allowed, at,
                )
            }
            _ => Err(ShaderError::Unsupported {
                offset: at,
                what: "pc pointer write",
            }),
        }
    }
}
