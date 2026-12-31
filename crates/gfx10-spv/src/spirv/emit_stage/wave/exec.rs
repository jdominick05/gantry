//! EXEC mask queries, saveexec/wrexec instructions, mask SCC updates, and exec-class helpers.
use super::*;

impl StageEmit<'_> {
    /// Whether the EXEC in force at `inst` (the value it reads, else the
    /// last EXEC write before it in its block, its block's EXEC phi, or
    /// block 0's entry EXEC) may have a bit set for a lane the subgroup
    /// does not hold, in a partial wave (#379 review). False in a provably
    /// whole wave, when the analysis proves the value's unlaunched bits
    /// zero, and when no EXEC value reaches the instruction.
    pub(in crate::spirv::emit_stage) fn exec_may_enable_unlaunched_at(
        &self,
        inst: &Inst,
        site: (usize, usize),
    ) -> bool {
        let Some(partial) = &self.unlaunched_masks.partial_active else {
            return false;
        };
        let block = &self.program.blocks[site.0];
        let exec_at = |reg: Reg| {
            inst.read(reg).or_else(|| {
                block.insts[..site.1]
                    .iter()
                    .rev()
                    .find_map(|prev| prev.write(reg))
                    .or_else(|| {
                        block
                            .phis
                            .iter()
                            .find(|phi| phi.reg == reg)
                            .map(|phi| phi.value)
                    })
                    .or_else(|| {
                        (site.0 == 0)
                            .then(|| {
                                self.program
                                    .inputs
                                    .iter()
                                    .find(|(r, _)| *r == reg)
                                    .map(|&(_, value)| value)
                            })
                            .flatten()
                    })
            })
        };
        let lo_unsafe = exec_at(Reg::S(crate::ir::EXEC))
            .is_some_and(|value| partial.get(&value) != Some(&UnlaunchedBits::Zero));
        let hi_unsafe = self.program.wave64
            && exec_at(Reg::S(crate::ir::EXEC + 1))
                .is_some_and(|value| partial.get(&value) != Some(&UnlaunchedBits::Zero));
        lo_unsafe || hi_unsafe
    }

    /// Per-invocation `EXEC` boolean at `inst`.
    /// When `!self.split_wave64_exec`, returns `slot(EXEC)` directly (zero overhead).
    /// When `self.split_wave64_exec`, selects `slot(EXEC_HI)` for lanes `>= 32` and
    /// `slot(EXEC_LO)` for lanes `< 32` (short-circuiting if both slots are identical).
    pub(in crate::spirv::emit_stage) fn exec_lane_bool(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let lo = inst
            .read(Reg::S(crate::ir::EXEC))
            .ok_or(ShaderError::Unsupported {
                offset,
                what: "exec mask",
            })?;
        if !defined.contains(&lo) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "exec mask is not defined",
            });
        }
        let lo_id = self.coerce(writer, self.slot(lo, offset)?, self.ty(lo), Ty::Bool);
        if !self.split_wave64_exec {
            return Ok(lo_id);
        }
        let hi = inst
            .read(Reg::S(crate::ir::EXEC + 1))
            .ok_or(ShaderError::Unsupported {
                offset,
                what: "exec mask",
            })?;
        if !defined.contains(&hi) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "exec mask is not defined",
            });
        }
        self.exec_lane_bool_values(writer, lo, Some(hi), offset)
    }

    pub(in crate::spirv::emit_stage) fn exec_lane_bool_values(
        &self,
        writer: &mut Writer,
        lo: Value,
        hi: Option<Value>,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let lo_id = self.coerce(writer, self.slot(lo, offset)?, self.ty(lo), Ty::Bool);
        if !self.split_wave64_exec {
            return Ok(lo_id);
        }
        let hi = hi.ok_or(ShaderError::Unsupported {
            offset,
            what: "exec mask",
        })?;
        let hi_id = self.coerce(writer, self.slot(hi, offset)?, self.ty(hi), Ty::Bool);
        if lo_id == hi_id {
            return Ok(lo_id);
        }
        let lane = self.subgroup_lane_id(writer, offset)?;
        let thirty_two = self.constant(Ty::U32, 32, offset)?;
        let is_hi = writer.id();
        writer.op(
            OP_U_GREATER_THAN_EQUAL,
            &[self.bool_type, is_hi, lane, thirty_two],
        );
        let combined = writer.id();
        writer.op(OP_SELECT, &[self.bool_type, combined, is_hi, hi_id, lo_id]);
        Ok(combined)
    }

    /// Whether `inst` executes with every relevant lane active (`!uses_exec && !efem_entry_exec`,
    /// or `exec_is_all_active`, requiring exact WQM under EFEM).
    pub(in crate::spirv::emit_stage) fn exec_is_all_active_at(&self, inst: &Inst) -> bool {
        if !self.uses_exec && !self.efem_entry_exec {
            return true;
        }
        if self.efem_entry_exec {
            return self.uses_exec
                && inst
                    .read(Reg::S(crate::ir::EXEC))
                    .is_some_and(|v| self.wqm.exact.contains(&v))
                && exec_is_all_active(
                    self.program,
                    inst,
                    self.uses_exec,
                    self.all_active,
                    self.hi_all_active,
                );
        }
        exec_is_all_active(
            self.program,
            inst,
            self.uses_exec,
            self.all_active,
            self.hi_all_active,
        )
    }

    /// The EXEC boolean in force at `inst`. The IR records it as an implicit
    /// read; `None` when the program never changes or tests EXEC, in which
    /// case entry's `true` is its only value.
    pub(in crate::spirv::emit_stage) fn exec_mask(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<Option<u32>, ShaderError> {
        if !self.uses_exec {
            return Ok(None);
        }
        Ok(Some(self.exec_lane_bool(writer, defined, inst)?))
    }

    /// Write SCC for a mask operation (`SCC = (mask != 0)` across the
    /// wave) when SCC is live.
    pub(in crate::spirv::emit_stage) fn write_mask_scc(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        lane_mask: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let Some(&(_, scc)) = inst.writes.iter().find(|(reg, _)| *reg == Reg::Scc) else {
            return Ok(());
        };
        if !self.live.contains(&scc) {
            return Ok(());
        }
        // Every unlaunched bit in the 64-bit hardware mask (`32..64` in wave32,
        // and `t..wave_width` when the workgroup is a partial wave) must be
        // provably zero for `ballot_zero_test` of the launched lanes to equal SCC.
        let is_saveexec = is_exec_write_form(inst.name());
        let is_b32_mask = is_exec_write_b32(inst.name())
            || (!self.program.wave64
                && (inst.name().ends_with("_b32") || inst.name() == "s_ashr_i32"));
        // A `NULL` destination has no written value to prove the bits of; the
        // analysis keeps them by instruction instead.
        let null_dst = !is_b32_mask && inst.writes.iter().all(|&(reg, _)| reg == Reg::Scc);
        let site = self.current_site.get();
        if null_dst {
            if !self.program.wave64 && self.unlaunched_masks.null_upper_all_ones(site) {
                self.copy_value(writer, scc, self.true_id, Ty::Bool, offset)?;
                defined.insert(scc);
                return Ok(());
            }
            if !self
                .unlaunched_masks
                .mask_write_unlaunched_zero(self.program, inst, site)
            {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "scc after arithmetic",
                });
            }
        }
        if !null_dst && !self.program.wave64 && !is_b32_mask {
            let result_hi = if is_saveexec {
                inst.writes
                    .iter()
                    .filter(|(reg, _)| is_exec_reg(*reg))
                    .map(|(_, val)| *val)
                    .last()
            } else {
                inst.writes
                    .iter()
                    .filter(|(reg, _)| *reg != Reg::Scc)
                    .map(|(_, val)| *val)
                    .last()
            };
            let upper_zero = result_hi.is_some_and(|val| {
                self.unlaunched_masks.wave32_upper.get(&val) == Some(&UnlaunchedBits::Zero)
            });
            if !upper_zero {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "scc after arithmetic",
                });
            }
        }
        let needed = if self.program.wave64 && !is_b32_mask {
            2
        } else {
            1
        };
        if !null_dst && let Some(partial) = &self.unlaunched_masks.partial_active {
            let mut active_writes = inst
                .writes
                .iter()
                .filter(|(reg, _)| *reg != Reg::Scc && (!is_saveexec || is_exec_reg(*reg)))
                .map(|(_, val)| *val);
            let checked: Vec<Value> = active_writes.by_ref().take(needed).collect();
            let all_zero = checked.len() == needed
                && checked
                    .iter()
                    .all(|val| partial.get(val) == Some(&UnlaunchedBits::Zero));
            if !all_zero {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "scc after arithmetic",
                });
            }
        }
        if self.stage == Stage::Fragment
            && let Some(classes) = self.fragment_exec_classes
        {
            if crate::spirv::exec::may_have_demote_at(
                self.program,
                self.uses_exec,
                self.wqm,
                self.current_site.get(),
            ) {
                if self.helper_lane_policy == HelperLanePolicy::Strict {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "helper lane mask ballot",
                    });
                }
                let nz = self.ballot_data_zero_test(writer, lane_mask, offset)?;
                let flag = self.slot(scc, offset)?;
                writer.op(OP_COPY_OBJECT, &[self.bool_type, flag, nz]);
                defined.insert(scc);
                return Ok(());
            }
            let exec_class = mask_scc_exec_class(inst, self.program.wave64, classes);
            let nz = self.ballot_zero_test_with_class(writer, exec_class, lane_mask, offset)?;
            let flag = self.slot(scc, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.bool_type, flag, nz]);
            defined.insert(scc);
            return Ok(());
        }
        let nz = self.ballot_data_zero_test(writer, lane_mask, offset)?;
        let flag = self.slot(scc, offset)?;
        writer.op(OP_COPY_OBJECT, &[self.bool_type, flag, nz]);
        defined.insert(scc);
        Ok(())
    }

    /// Write SCC for a wave64 32-bit `EXEC_LO` / `EXEC_HI` mask write when
    /// live, inspecting strictly the written 32-lane half (`ballot.x` or
    /// `ballot.y`) so opposite-half don't-care bits cannot corrupt `SCC`.
    pub(in crate::spirv::emit_stage) fn write_half_mask_scc(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        result: Value,
        lane_mask: u32,
        is_hi: bool,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let Some(&(_, scc)) = inst.writes.iter().find(|(reg, _)| *reg == Reg::Scc) else {
            return Ok(());
        };
        if !self.live.contains(&scc) {
            return Ok(());
        }
        if let Some(partial) = &self.unlaunched_masks.partial_active
            && partial.get(&result) != Some(&UnlaunchedBits::Zero)
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "scc after arithmetic",
            });
        }
        let mask = self.ballot_data_mask(writer, lane_mask, offset)?;
        let half = self.ballot_half(writer, mask, u32::from(is_hi));
        let nz = writer.id();
        writer.op(OP_I_NOT_EQUAL, &[self.bool_type, nz, half, self.zero]);
        let flag = self.slot(scc, offset)?;
        writer.op(OP_COPY_OBJECT, &[self.bool_type, flag, nz]);
        defined.insert(scc);
        Ok(())
    }

    pub(in crate::spirv::emit_stage) fn emit_saveexec_bool(
        &self,
        writer: &mut Writer,
        op: SaveExecOp,
        left: u32,
        right: u32,
    ) -> u32 {
        let result = writer.id();
        match op {
            SaveExecOp::And => {
                writer.op(OP_LOGICAL_AND, &[self.bool_type, result, left, right]);
            }
            SaveExecOp::Or => {
                writer.op(OP_LOGICAL_OR, &[self.bool_type, result, left, right]);
            }
            SaveExecOp::Xor => {
                writer.op(OP_LOGICAL_NOT_EQUAL, &[self.bool_type, result, left, right]);
            }
            SaveExecOp::Xnor => {
                writer.op(OP_LOGICAL_EQUAL, &[self.bool_type, result, left, right]);
            }
            SaveExecOp::AndN2 | SaveExecOp::OrN2 => {
                let not_rhs = writer.id();
                writer.op(OP_LOGICAL_NOT, &[self.bool_type, not_rhs, right]);
                let opcode = if op == SaveExecOp::AndN2 {
                    OP_LOGICAL_AND
                } else {
                    OP_LOGICAL_OR
                };
                writer.op(opcode, &[self.bool_type, result, left, not_rhs]);
            }
            SaveExecOp::Nand | SaveExecOp::Nor => {
                let inner = writer.id();
                let opcode = if op == SaveExecOp::Nand {
                    OP_LOGICAL_AND
                } else {
                    OP_LOGICAL_OR
                };
                writer.op(opcode, &[self.bool_type, inner, left, right]);
                writer.op(OP_LOGICAL_NOT, &[self.bool_type, result, inner]);
            }
            SaveExecOp::AndN1 | SaveExecOp::OrN1 => {
                let not_lhs = writer.id();
                writer.op(OP_LOGICAL_NOT, &[self.bool_type, not_lhs, left]);
                let opcode = if op == SaveExecOp::AndN1 {
                    OP_LOGICAL_AND
                } else {
                    OP_LOGICAL_OR
                };
                writer.op(opcode, &[self.bool_type, result, not_lhs, right]);
            }
        }
        result
    }

    pub(in crate::spirv::emit_stage) fn wave_saveexec(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let Some((op, is_b32)) = saveexec_op(name) else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        // The b32 form writes EXEC_LO only; a wave64 program keeps
        // lanes 32-63, which one boolean per invocation cannot hold.
        if is_b32 && self.program.wave64 {
            return Err(ShaderError::Unsupported {
                offset,
                what: "wave64 saveexec b32",
            });
        }
        // saved = old EXEC ; EXEC = F(S0, old EXEC). The saved pair
        // is only meaningful when it is later restored, which this
        // boolean pair carries.
        let dwords = if is_b32 { 1 } else { 2 };
        let sources = operands(inst);
        let Some(source) = sources.first() else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if mask_flag(source) || mask_operand(source).is_some() {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        // The source as a per-lane bool (#379): a mask pair (or the wave32
        // b32 form's lone mask dword) as before, an integer pair as bit
        // `lane` of the pair, and the b32 form's lone integer dword as bit
        // `lane` of that dword.
        let source_bool = if dwords == 1 {
            self.int_dword_mask_bool(writer, defined, inst, source, "saveexec source")?
        } else {
            self.int_pair_mask_bool(writer, defined, inst, source, "saveexec source")?
        };
        let old_id = self.exec_lane_bool(writer, defined, inst)?;
        let next = self.emit_saveexec_bool(writer, op, source_bool, old_id);
        self.write_mask_scc(writer, defined, inst, next, offset)?;
        for &(reg, value) in &inst.writes {
            if reg == Reg::Scc {
                continue;
            }
            let id = if is_exec_reg(reg) { next } else { old_id };
            self.copy_value(writer, value, id, Ty::Bool, offset)?;
            defined.insert(value);
        }
        Ok(())
    }

    /// `s_andn{1,2}_wrexec_b{32,64}` (RDNA 2 ISA, SOP1 opcodes 57, 58, 70 and
    /// 71): `EXEC = ~S0 & EXEC` (andn1) or `S0 & ~EXEC` (andn2), the same
    /// result into the destination, `SCC = (EXEC != 0)`. Unlike the saveexec
    /// series the destination does not keep the old EXEC: it is the new mask,
    /// which is what makes the form the retire step of a waterfall loop.
    pub(in crate::spirv::emit_stage) fn wave_wrexec(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        if name.ends_with("b32") && self.program.wave64 {
            return Err(ShaderError::Unsupported {
                offset,
                what: "wave64 wrexec b32",
            });
        }
        let dwords = if name.ends_with("b32") { 1 } else { 2 };
        let sources = operands(inst);
        let Some(source) = sources.first() else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if mask_flag(source) || mask_operand(source).is_some() {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        let source = if dwords == 1 {
            self.int_dword_mask_bool(writer, defined, inst, source, "wrexec source")?
        } else {
            self.int_pair_mask_bool(writer, defined, inst, source, "wrexec source")?
        };
        let old_id = self.exec_lane_bool(writer, defined, inst)?;
        let op = if name.starts_with("s_andn1_") {
            SaveExecOp::AndN1
        } else {
            SaveExecOp::AndN2
        };
        let next = self.emit_saveexec_bool(writer, op, source, old_id);
        self.write_mask_scc(writer, defined, inst, next, offset)?;
        for &(reg, value) in &inst.writes {
            if reg == Reg::Scc {
                continue;
            }
            self.copy_value(writer, value, next, Ty::Bool, offset)?;
            defined.insert(value);
        }
        Ok(())
    }
}

pub(in crate::spirv::emit_stage) fn combine_exec_classes(a: ExecClass, b: ExecClass) -> ExecClass {
    match (a, b) {
        (ExecClass::HelperOff, ExecClass::HelperOff) => ExecClass::HelperOff,
        (ExecClass::WqmWide, ExecClass::WqmWide) => ExecClass::WqmWide,
        _ => ExecClass::Unsafe,
    }
}

pub(in crate::spirv::emit_stage) fn mask_scc_exec_class(
    inst: &Inst,
    wave64: bool,
    classes: &FragmentExecClasses,
) -> ExecClass {
    if matches!(inst.name(), "s_wqm_b32" | "s_wqm_b64") {
        let sources = operands(inst);
        return match sources.first().copied() {
            Some(Operand::Const(128)) => ExecClass::HelperOff,
            Some(Operand::Scalar { code, dwords }) => {
                let Some(lo) = inst.read(Reg::S(code)) else {
                    return ExecClass::Unsafe;
                };
                let lo_class = classes.class_of(lo);
                if wave64 && dwords == 2 {
                    let Some(hi) = code.checked_add(1).and_then(|c| inst.read(Reg::S(c))) else {
                        return ExecClass::Unsafe;
                    };
                    combine_exec_classes(lo_class, classes.class_of(hi))
                } else {
                    lo_class
                }
            }
            _ => ExecClass::Unsafe,
        };
    }
    let is_saveexec = is_exec_write_form(inst.name());
    let is_b32_mask = is_exec_write_b32(inst.name())
        || (!wave64 && (inst.name().ends_with("_b32") || inst.name() == "s_ashr_i32"));
    let needed = if wave64 && !is_b32_mask { 2 } else { 1 };
    let mut acc: Option<ExecClass> = None;
    for &(_, val) in inst
        .writes
        .iter()
        .filter(|(reg, _)| *reg != Reg::Scc && (!is_saveexec || is_exec_reg(*reg)))
        .take(needed)
    {
        let cls = classes.class_of(val);
        acc = Some(match acc {
            None => cls,
            Some(prev) => combine_exec_classes(prev, cls),
        });
    }
    acc.unwrap_or(ExecClass::Unsafe)
}
