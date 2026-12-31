//! Mask/integer dword and pair operand classification, bit extraction, and phi arms.
use super::*;

impl StageEmit<'_> {
    /// Whether `operand` is a two-dword scalar pair whose low dword the
    /// type table has as a per-invocation boolean: VCC, EXEC, or a saved
    /// mask pair. This is the classification the 64-bit select and xor use
    /// to tell a wave-mask pair from an ordinary integer pair (the same
    /// test `bool_pair` applies in the type pass); a pair starting at a
    /// mask's high dword also classifies here and is then refused by
    /// [`Self::mask_pair_ids`].
    /// Whether `operand` is a one-dword scalar whose value the type table
    /// has as a per-invocation boolean (the wave32 `s_cselect_b32` mask
    /// dword of #379's scope addition).
    pub(in crate::spirv::emit_stage) fn operand_is_mask_dword(
        &self,
        inst: &Inst,
        operand: &Operand,
    ) -> bool {
        let Operand::Scalar { code, .. } = *operand else {
            return false;
        };
        if code == crate::ir::EXEC + 1 || code == crate::ir::VCC + 1 {
            return false;
        }
        inst.read(Reg::S(code))
            .is_some_and(|value| self.ty(value) == Ty::Bool && !self.mask_high.contains(&value))
    }

    /// Read a 32-bit scalar/VALU ALU operand as `u32`: an ordinary integer or
    /// float coerces to `u32`, while a mask dword (`EXEC_LO/HI`, `VCC_LO/HI`,
    /// or `Ty::Bool` SGPR) materialises its wave bits (`wave32_upper_bits`
    /// for a wave32 high half, otherwise `OpGroupNonUniformBallot` +
    /// `ballot_half`).
    pub(in crate::spirv::emit_stage) fn operand_int_or_mask_dword(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        op: &Operand,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        if mask_flag(op) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "mask flag operand",
            });
        }
        if inline_bits(op).is_some() || mask_operand(op).is_some() {
            return self.operand(writer, defined, *op, Ty::U32, inst);
        }
        let Operand::Scalar { code, .. } = *op else {
            return self.operand(writer, defined, *op, Ty::U32, inst);
        };
        if is_exec_reg(Reg::S(code)) && !self.uses_exec {
            let is_hi = code == crate::ir::EXEC + 1;
            if !self.program.wave64 && is_hi {
                return Ok(self.zero);
            }
            let mask = self.ballot_data_mask(writer, self.true_id, offset)?;
            return Ok(self.ballot_half(writer, mask, u32::from(is_hi)));
        }
        let value = inst.read(Reg::S(code)).ok_or(ShaderError::Unsupported {
            offset,
            what: "operand value",
        })?;
        if !defined.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "operand is not defined",
            });
        }
        if let Some(class) = self.root_ptrs.get(&value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: class.read_as_data(),
            });
        }
        if is_exec_reg(Reg::S(code)) || self.ty(value) == Ty::Bool {
            // A mask written to `vcc_hi` on its own is its own lanes, not the upper ones.
            let is_hi = code == crate::ir::EXEC + 1
                || code == crate::ir::VCC + 1 && !self.is_lone_vcc_hi(value)
                || self.mask_high.contains(&value);
            if !self.program.wave64 && is_hi {
                if code == crate::ir::EXEC + 1 {
                    return self.wave32_exec_hi_bits(offset);
                }
                return self.wave32_upper_bits(writer, value, offset);
            }
            self.check_partial_unlaunched(value, offset)?;
            let lane = self.coerce(writer, self.slot(value, offset)?, self.ty(value), Ty::Bool);
            let mask = self.ballot_data_mask(writer, lane, offset)?;
            return Ok(self.ballot_half(writer, mask, u32::from(is_hi)));
        }
        Ok(self.coerce(writer, self.slot(value, offset)?, self.ty(value), Ty::U32))
    }

    /// If `dword` is `expected_half` of an `OpGroupNonUniformBallot` result
    /// (directly or through `OpCopyObject` copies), return the exact per-lane
    /// predicate `bool` id passed to that ballot (already `!HelperInvocation`-
    /// masked for Fragment data ballots).
    pub(in crate::spirv::emit_stage) fn ballot_half_pred(
        &self,
        dword: u32,
        expected_half: u32,
    ) -> Option<u32> {
        let &(mask, half) = self.ballot_halves.borrow().get(&dword)?;
        if half != expected_half {
            return None;
        }
        self.ballot_preds.borrow().get(&mask).copied()
    }

    /// Fold `bit_of_ballot((lo, hi))` directly to the ballot's exact predicate
    /// `bool` id when `lo` comes from half 0 and (in wave64) `hi` comes from
    /// half 1 of a ballot with the exact same predicate id.
    fn fold_ballot_pair_bit(&self, lo: u32, hi: u32) -> Option<u32> {
        let lo_pred = self.ballot_half_pred(lo, 0)?;
        if self.program.wave64 {
            let hi_pred = self.ballot_half_pred(hi, 1)?;
            if lo_pred != hi_pred {
                return None;
            }
        }
        Some(lo_pred)
    }

    /// Extract bit `lane & 31` of a 32-bit half-mask dword:
    /// `((dword >> (lane & 31)) & 1) != 0`.
    pub(in crate::spirv::emit_stage) fn int_half_bit(
        &self,
        writer: &mut Writer,
        dword: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        if !self.program.wave64
            && let Some(pred) = self.ballot_half_pred(dword, 0)
        {
            return Ok(pred);
        }
        let lane = self.subgroup_lane_id(writer, offset)?;
        let thirty_one = self.constant(Ty::U32, SHIFT_MASK, offset)?;
        let lane_low = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, lane_low, lane, thirty_one]);
        let shifted = writer.id();
        writer.op(
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.u32_type, shifted, dword, lane_low],
        );
        let bit = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, bit, shifted, self.one]);
        let result = writer.id();
        writer.op(OP_I_NOT_EQUAL, &[self.bool_type, result, bit, self.zero]);
        Ok(result)
    }

    /// Conversion of a 32-bit operand to a per-lane boolean for wave32 (`target_is_hi = false`)
    /// or a wave64 `EXEC_LO` / `EXEC_HI` half: inline `0`/`-1` fold to constant bools, a
    /// same-half `Ty::Bool` mask dword reads its slot directly, a cross-half `Ty::Bool`
    /// mask dword ballots and extracts bit `lane & 31`, and an ordinary `u32` scalar or
    /// constant extracts bit `lane` (wave32) or `lane & 31` (wave64).
    pub(in crate::spirv::emit_stage) fn int_dword_mask_bool_for_half(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        op: &Operand,
        target_is_hi: bool,
        what: &'static str,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        if mask_flag(op) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "mask flag operand",
            });
        }
        if mask_operand(op).is_some() {
            return Err(ShaderError::Unsupported { offset, what });
        }
        if matches!(
            *op,
            Operand::Const(128)
                | Operand::Literal(0)
                | Operand::Scalar {
                    code: crate::gfx10::NULL,
                    ..
                }
        ) {
            return Ok(self.false_id);
        }
        if matches!(*op, Operand::Const(193)) || matches!(*op, Operand::Literal(u32::MAX)) {
            return Ok(self.true_id);
        }
        if let Some(bits) = inline_bits(op) {
            let val = self.constant(Ty::U32, bits, offset)?;
            return if self.program.wave64 {
                self.int_half_bit(writer, val, offset)
            } else {
                self.int_pair_bit(writer, val, val, offset)
            };
        }
        let Operand::Scalar { code, .. } = *op else {
            return Err(ShaderError::Unsupported { offset, what });
        };
        if code == 125 {
            return Ok(self.false_id);
        }
        if !self.program.wave64 {
            if code == crate::ir::EXEC + 1 {
                return Err(ShaderError::Unsupported { offset, what });
            }
            if code == crate::ir::EXEC && !self.uses_exec {
                return Ok(self.true_id);
            }
            let value = inst
                .read(Reg::S(code))
                .ok_or(ShaderError::Unsupported { offset, what })?;
            if !defined.contains(&value) {
                return Err(ShaderError::Unsupported { offset, what });
            }
            if let Some(class) = self.root_ptrs.get(&value) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: class.read_as_data(),
                });
            }
            if self.ty(value) == Ty::Bool {
                if self.mask_high.contains(&value) || code == crate::ir::VCC + 1 {
                    return Err(ShaderError::Unsupported { offset, what });
                }
                return self.slot(value, offset);
            }
            if let Some(&bits) = self.const_u32.get(&value) {
                if bits == 0 {
                    return Ok(self.false_id);
                }
                if bits == u32::MAX {
                    return Ok(self.true_id);
                }
            }
            let dword = self.coerce(writer, self.slot(value, offset)?, self.ty(value), Ty::U32);
            return self.int_pair_bit(writer, dword, dword, offset);
        }
        if is_exec_reg(Reg::S(code)) && !self.uses_exec {
            return Ok(self.true_id);
        }
        let value = inst
            .read(Reg::S(code))
            .ok_or(ShaderError::Unsupported { offset, what })?;
        if !defined.contains(&value) {
            return Err(ShaderError::Unsupported { offset, what });
        }
        if let Some(class) = self.root_ptrs.get(&value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: class.read_as_data(),
            });
        }
        if self.ty(value) == Ty::Bool {
            let src_is_hi = code == crate::ir::EXEC + 1
                || code == crate::ir::VCC + 1
                || self.mask_high.contains(&value);
            if src_is_hi == target_is_hi {
                return self.slot(value, offset);
            }
            let dword = self.operand_int_or_mask_dword(writer, defined, inst, op)?;
            return self.int_half_bit(writer, dword, offset);
        }
        if let Some(&bits) = self.const_u32.get(&value) {
            if bits == 0 {
                return Ok(self.false_id);
            }
            if bits == u32::MAX {
                return Ok(self.true_id);
            }
        }
        let dword = self.coerce(writer, self.slot(value, offset)?, self.ty(value), Ty::U32);
        self.int_half_bit(writer, dword, offset)
    }

    /// Wave32 conversion of a 32-bit operand to a per-lane boolean:
    /// inline `0`/`-1` fold to constant bools, a wave32 low mask dword
    /// (`EXEC_LO`, `VCC_LO`, or `Ty::Bool && !mask_high`) reads its bool
    /// directly, and an ordinary `u32` scalar or constant extracts bit `lane`.
    pub(in crate::spirv::emit_stage) fn int_dword_mask_bool(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        op: &Operand,
        what: &'static str,
    ) -> Result<u32, ShaderError> {
        self.int_dword_mask_bool_for_half(writer, defined, inst, op, false, what)
    }

    pub(in crate::spirv::emit_stage) fn operand_is_mask_pair(
        &self,
        inst: &Inst,
        operand: &Operand,
    ) -> bool {
        let Operand::Scalar { code, dwords: 2 } = *operand else {
            return false;
        };
        inst.read(Reg::S(code))
            .is_some_and(|value| self.ty(value) == Ty::Bool)
    }

    /// Whether `operand` is an integer pair source for a mask conversion: an
    /// inline integer constant, or a register pair whose low dword the type
    /// table does not have as a boolean (the complement of
    /// [`Self::operand_is_mask_pair`]).
    pub(in crate::spirv::emit_stage) fn operand_is_int_pair(
        &self,
        inst: &Inst,
        operand: &Operand,
    ) -> bool {
        if crate::spirv::wide::inline_int64(operand).is_some() {
            return true;
        }
        let Operand::Scalar { code, dwords: 2 } = *operand else {
            return false;
        };
        inst.read(Reg::S(code))
            .is_some_and(|value| self.ty(value) != Ty::Bool)
    }

    /// One dword of an integer pair as a `u32` id (#379): an integer dword
    /// coerces (bitcast for `F32`), and a boolean dword materialises as its
    /// packed lane bits — one ballot's half in wave64, the tracked wave32
    /// upper bits in wave32 — refusing unlaunched partial-wave bits that are
    /// not provably zero, as the bit scans do. `what` names a missing or
    /// undefined dword; `undefined_what` names an undefined one where the
    /// caller distinguishes them (`v_cndmask_b32`).
    pub(in crate::spirv::emit_stage) fn pair_dword_int(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        code: u8,
        half: u32,
        what: &'static str,
        undefined_what: &'static str,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let register = code
            .checked_add(half as u8)
            .ok_or(ShaderError::Unsupported { offset, what })?;
        let value = inst
            .read(Reg::S(register))
            .ok_or(ShaderError::Unsupported { offset, what })?;
        if !defined.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: undefined_what,
            });
        }
        if !self.program.wave64 && register == crate::ir::EXEC + 1 {
            return self.wave32_exec_hi_bits(offset);
        }
        if self.ty(value) == Ty::Bool {
            if !self.program.wave64 && half == 1 {
                return self.wave32_upper_bits(writer, value, offset);
            }
            self.check_partial_unlaunched(value, offset)?;
            let lane = self.slot(value, offset)?;
            let mask = self.ballot_data_mask(writer, lane, offset)?;
            return Ok(self.ballot_half(writer, mask, half));
        }
        Ok(self.coerce(writer, self.slot(value, offset)?, self.ty(value), Ty::U32))
    }

    /// The high dword of a 64-bit compare's operand. A mask a 32-bit write
    /// left in an odd register is that register's own lane bits, not the upper
    /// lanes of a pair. Other readers of the pair still refuse it: their result
    /// takes its upper dword from the analysis, which does not follow it.
    pub(in crate::spirv::emit_stage) fn compare_high_dword(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        code: u8,
        what: &'static str,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        if let Some(register) = code.checked_add(1)
            && register != crate::ir::EXEC + 1
            && let Some(value) = inst.read(Reg::S(register))
            && defined.contains(&value)
            && self.ty(value) == Ty::Bool
            && !self.mask_high.contains(&value)
            && (register != crate::ir::VCC + 1 || self.is_lone_vcc_hi(value))
        {
            self.check_partial_unlaunched(value, offset)?;
            let lane = self.slot(value, offset)?;
            let mask = self.ballot_data_mask(writer, lane, offset)?;
            return Ok(self.ballot_half(writer, mask, 0));
        }
        self.pair_dword_int(writer, defined, inst, code, 1, what, what)
    }

    /// A 64-bit integer operand as its `(lo, hi)` `u32` ids, for the
    /// integer-to-mask conversion: an inline integer constant is the
    /// sign-extended pair, and a register pair must start at an even code
    /// (a pair starting at a high mask dword is refused by `what`, as are
    /// flags and literals, which have no 64-bit integer meaning here).
    pub(in crate::spirv::emit_stage) fn pair_int_ids(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        operand: &Operand,
        what: &'static str,
        undefined_what: &'static str,
    ) -> Result<(u32, u32), ShaderError> {
        let offset = inst.machine.offset;
        if crate::spirv::wide::inline_int64(operand).is_some() {
            return self.wide_pair(writer, defined, inst, *operand);
        }
        let Operand::Scalar { code, dwords: 2 } = *operand else {
            return Err(ShaderError::Unsupported { offset, what });
        };
        if code % 2 != 0 {
            return Err(ShaderError::Unsupported { offset, what });
        }
        let lo = self.pair_dword_int(writer, defined, inst, code, 0, what, undefined_what)?;
        let hi = self.pair_dword_int(writer, defined, inst, code, 1, what, undefined_what)?;
        Ok((lo, hi))
    }

    /// The per-invocation bool of bit `lane` of the integer pair `(lo, hi)`
    /// (#379's rule): `((pair >> lane) & 1) != 0`, the high dword supplying
    /// lanes 32-63 in wave64 and ignored in wave32.
    pub(in crate::spirv::emit_stage) fn int_pair_bit(
        &self,
        writer: &mut Writer,
        lo: u32,
        hi: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        if let Some(pred) = self.fold_ballot_pair_bit(lo, hi) {
            return Ok(pred);
        }
        let lane = self.subgroup_lane_id(writer, offset)?;
        let shifted = if self.program.wave64 {
            let thirty_two = self.constant(Ty::U32, 32, offset)?;
            let is_hi = writer.id();
            writer.op(
                OP_U_GREATER_THAN_EQUAL,
                &[self.bool_type, is_hi, lane, thirty_two],
            );
            let thirty_one = self.constant(Ty::U32, 31, offset)?;
            let lane_low = writer.id();
            writer.op(OP_BITWISE_AND, &[self.u32_type, lane_low, lane, thirty_one]);
            let word = writer.id();
            writer.op(OP_SELECT, &[self.u32_type, word, is_hi, hi, lo]);
            let shifted = writer.id();
            writer.op(
                OP_SHIFT_RIGHT_LOGICAL,
                &[self.u32_type, shifted, word, lane_low],
            );
            shifted
        } else {
            let shifted = writer.id();
            writer.op(OP_SHIFT_RIGHT_LOGICAL, &[self.u32_type, shifted, lo, lane]);
            shifted
        };
        let bit = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, bit, shifted, self.one]);
        let result = writer.id();
        writer.op(OP_I_NOT_EQUAL, &[self.bool_type, result, bit, self.zero]);
        Ok(result)
    }

    /// Lower an incoming `Ty::U32` arm `(arm_lo, arm_hi)` of a promoted
    /// `Ty::Bool` ordinary-SGPR phi into `dst`. Known `0` / `-1` constants fold
    /// directly to `false_id` / `true_id` (zero subgroup reads); arbitrary
    /// integer arms extract bit `SubgroupLocalInvocationId` via `int_pair_bit`
    /// without any ballot.
    pub(in crate::spirv::emit_stage) fn put_int_to_mask_phi_arm(
        &self,
        writer: &mut Writer,
        dst: u32,
        arm_lo: Value,
        arm_hi: Option<Value>,
        offset: usize,
    ) -> Result<(), ShaderError> {
        if let Some(class) = self
            .root_ptrs
            .get(&arm_lo)
            .or_else(|| arm_hi.and_then(|hi| self.root_ptrs.get(&hi)))
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: class.read_as_data(),
            });
        }
        if self.pc_rel.is_pc(arm_lo) || arm_hi.is_some_and(|hi| self.pc_rel.is_pc(hi)) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "pc pointer read as data",
            });
        }
        let resolve_u32 = |val: Value| -> Result<u32, ShaderError> {
            if self.is_uninit_entry_ordinary_sgpr(val) {
                Ok(self.zero)
            } else {
                self.slot(val, offset)
            }
        };
        let lo_is_bool = self.ty(arm_lo) == Ty::Bool;
        let hi_is_bool = arm_hi.is_some_and(|hi| self.ty(hi) == Ty::Bool);
        if self.program.wave64 && (lo_is_bool || hi_is_bool) {
            let hi = arm_hi.ok_or(ShaderError::Unsupported {
                offset,
                what: "phi mask",
            })?;
            let lane = self.subgroup_lane_id(writer, offset)?;
            let thirty_two = self.constant(Ty::U32, 32, offset)?;
            let is_hi = writer.id();
            writer.op(
                OP_U_GREATER_THAN_EQUAL,
                &[self.bool_type, is_hi, lane, thirty_two],
            );
            let thirty_one = self.constant(Ty::U32, 31, offset)?;
            let lane_low = writer.id();
            writer.op(OP_BITWISE_AND, &[self.u32_type, lane_low, lane, thirty_one]);
            let half_bit = |writer: &mut Writer, val: Value| -> Result<u32, ShaderError> {
                if self.ty(val) == Ty::Bool {
                    return self.slot(val, offset);
                }
                if let Some(&bits) = self.const_u32.get(&val) {
                    if bits == 0 {
                        return Ok(self.false_id);
                    }
                    if bits == u32::MAX {
                        return Ok(self.true_id);
                    }
                }
                let word = resolve_u32(val)?;
                let shifted = writer.id();
                writer.op(
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[self.u32_type, shifted, word, lane_low],
                );
                let bit = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, bit, shifted, self.one]);
                let out = writer.id();
                writer.op(OP_I_NOT_EQUAL, &[self.bool_type, out, bit, self.zero]);
                Ok(out)
            };
            let lo_bool = half_bit(writer, arm_lo)?;
            let hi_bool = half_bit(writer, hi)?;
            let selected = self.select(writer, self.bool_type, is_hi, hi_bool, lo_bool);
            writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, selected]);
            return Ok(());
        }
        let lo_const = self.const_u32.get(&arm_lo).copied();
        let hi_const = arm_hi.and_then(|hi| self.const_u32.get(&hi).copied());
        let folded = if self.program.wave64 {
            match (lo_const, hi_const) {
                (Some(0), Some(0)) => Some(self.false_id),
                (Some(u32::MAX), Some(u32::MAX)) => Some(self.true_id),
                _ => None,
            }
        } else {
            match lo_const {
                Some(0) => Some(self.false_id),
                Some(u32::MAX) => Some(self.true_id),
                _ => None,
            }
        };
        if let Some(id) = folded {
            writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, id]);
            return Ok(());
        }
        let lo_id = resolve_u32(arm_lo)?;
        let hi_id = if self.program.wave64 {
            let hi = arm_hi.ok_or(ShaderError::Unsupported {
                offset,
                what: "phi mask",
            })?;
            resolve_u32(hi)?
        } else {
            lo_id
        };
        let bit = self.int_pair_bit(writer, lo_id, hi_id, offset)?;
        writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, bit]);
        Ok(())
    }

    /// The per-invocation bool a 64-bit operand has as a wave mask (#379):
    /// a mask pair's own lane bit, or bit `lane` of an integer pair (an
    /// inline constant that is all zero / all one in the wave's lanes folds
    /// to the constant bool). Anything else is refused by `what`.
    pub(in crate::spirv::emit_stage) fn int_pair_mask_bool(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        operand: &Operand,
        what: &'static str,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        if self.program.wave64
            && let Operand::Scalar {
                code: crate::ir::VCC,
                dwords: 2,
            } = *operand
            && let (Some(lo), Some(hi)) = (
                inst.read(Reg::S(crate::ir::VCC)),
                inst.read(Reg::S(crate::ir::VCC + 1)),
            )
            && (self.ty(lo) == Ty::Bool) != (self.ty(hi) == Ty::Bool)
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        if self.operand_is_mask_pair(inst, operand) {
            let ids = self.mask_pair_ids(writer, inst, operand, 2, defined, what)?;
            return Ok(ids[0]);
        }
        if let Some((lo, hi)) = crate::spirv::wide::inline_int64(operand) {
            if self.program.wave64 {
                if lo == 0 && hi == 0 {
                    return Ok(self.false_id);
                }
                if lo == u32::MAX && hi == u32::MAX {
                    return Ok(self.true_id);
                }
            } else {
                if lo == 0 {
                    return Ok(self.false_id);
                }
                if lo == u32::MAX {
                    return Ok(self.true_id);
                }
            }
        }
        if let Some(folded) = self.sgpr_fold_const_bool(defined, inst, operand) {
            return Ok(folded);
        }
        let (lo, hi) = self.pair_int_ids(writer, defined, inst, operand, what, what)?;
        self.int_pair_bit(writer, lo, hi, offset)
    }

    /// The ids of a mask-pair source (VCC, EXEC or a saved pair) when every
    /// dword is a per-invocation boolean. `dwords` is 1 for a b32 form.
    pub(in crate::spirv::emit_stage) fn mask_pair_ids(
        &self,
        writer: &mut Writer,
        inst: &Inst,
        operand: &Operand,
        dwords: u8,
        defined: &std::collections::HashSet<Value>,
        what: &'static str,
    ) -> Result<Vec<u32>, ShaderError> {
        let offset = inst.machine.offset;
        let code = match *operand {
            Operand::Scalar { code, dwords: n } if n == dwords => code,
            _ => return Err(ShaderError::Unsupported { offset, what }),
        };
        if code == crate::ir::EXEC && dwords == 2 && self.split_wave64_exec {
            let combined = self.exec_lane_bool(writer, defined, inst)?;
            return Ok(vec![combined, combined]);
        }
        // A mask pair starts at its low dword; the high dword is the other
        // lane half (wave64) or zero (wave32), not a whole mask.
        if code == crate::ir::VCC + 1 || code == crate::ir::EXEC + 1 {
            return Err(ShaderError::Unsupported { offset, what });
        }
        let mut ids = Vec::with_capacity(usize::from(dwords));
        // A wave32 program has one mask dword; the b64 operand's high dword
        // names a lane half that does not exist.
        let needed = if self.program.wave64 {
            dwords
        } else {
            dwords.min(1)
        };
        for i in 0..needed {
            let Some(register) = code.checked_add(i) else {
                return Err(ShaderError::Unsupported { offset, what });
            };
            let value = inst
                .read(Reg::S(register))
                .ok_or(ShaderError::Unsupported { offset, what })?;
            if self.ty(value) != Ty::Bool || !defined.contains(&value) {
                return Err(ShaderError::Unsupported { offset, what });
            }
            // The high dword of a saved pair is not a whole mask (zero in
            // wave32; the other lane half in wave64).
            if i == 0 && self.mask_high.contains(&value) {
                return Err(ShaderError::Unsupported { offset, what });
            }
            ids.push(self.slot(value, offset)?);
        }
        Ok(ids)
    }

    pub(in crate::spirv::emit_stage) fn sgpr_const_64_bits(
        &self,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        operand: &Operand,
    ) -> Option<(u32, u32)> {
        crate::spirv::wide::inline_int64(operand).or_else(|| match *operand {
            Operand::Literal(bits) => Some((bits, 0)),
            Operand::Scalar { code: 125, .. } => Some((0, 0)),
            Operand::Scalar { code, dwords: 2 }
                if code % 2 == 0 && !is_exec_reg(Reg::S(code)) && !is_vcc_reg(Reg::S(code)) =>
            {
                let lo_val = inst.read(Reg::S(code)).filter(|v| defined.contains(v))?;
                let hi_val = code
                    .checked_add(1)
                    .and_then(|c| inst.read(Reg::S(c)))
                    .filter(|v| defined.contains(v))?;
                let lo = self.const_u32.get(&lo_val).copied()?;
                let hi = self.const_u32.get(&hi_val).copied()?;
                Some((lo, hi))
            }
            _ => None,
        })
    }

    fn sgpr_fold_const_bool(
        &self,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        operand: &Operand,
    ) -> Option<u32> {
        let Operand::Scalar { code, dwords: 2 } = *operand else {
            return None;
        };
        if code == 125 {
            return Some(self.false_id);
        }
        let (lo, hi) = self.sgpr_const_64_bits(defined, inst, operand)?;
        if self.program.wave64 {
            match (lo, hi) {
                (0, 0) => Some(self.false_id),
                (u32::MAX, u32::MAX) => Some(self.true_id),
                _ => None,
            }
        } else {
            match lo {
                0 => Some(self.false_id),
                u32::MAX => Some(self.true_id),
                _ => None,
            }
        }
    }
}
