//! Scalar and vector compare instructions (`alu_compare`, 64-bit, and class compares).
use super::*;

impl StageEmit<'_> {
    pub(in crate::spirv::emit_stage) fn alu_compare(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let spec = compare_spec(name).expect("checked");
        let is_cmpk = name.starts_with("s_cmpk_");
        let sources = operands(inst);
        let min_sources = if is_cmpk { 1 } else { 2 };
        if sources.len() < min_sources {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        // VOP3 compares can name any valid aligned SGPR pair `s[d:d+1]`
        // (including VCC). `v_cmpx_*` writes EXEC instead, and `s_cmp_*` /
        // `s_cmpk_*` / `s_bitcmp*` write SCC. Unaligned, odd, or special SGPR
        // destinations are refused.
        let valid_dst = if name.starts_with("v_cmpx_") {
            !inst.writes.is_empty() && inst.writes.iter().all(|(reg, _)| is_exec_reg(*reg))
        } else if name.starts_with("s_cmp_") || is_cmpk || name.starts_with("s_bitcmp") {
            matches!(inst.writes.as_slice(), [(Reg::Scc, _)])
        } else if inst.writes.is_empty() && is_null_dst(inst) {
            true
        } else {
            let expected_len = if self.program.wave64 { 2 } else { 1 };
            inst.writes.len() == expected_len
                && matches!(
                    inst.writes.first(),
                    Some((Reg::S(base), _))
                        if *base <= crate::ir::VCC
                            && (!self.program.wave64 || *base % 2 == 0)
                            && inst.writes.iter().enumerate().all(|(i, (reg, _))| {
                                *reg == Reg::S(*base + i as u8)
                            })
                )
        };
        if !valid_dst {
            return Err(ShaderError::Unsupported {
                offset,
                what: "compare destination",
            });
        }
        let (left, right) = if spec.f64_cmp {
            let left = self.read_f64_src(writer, defined, inst, 0)?;
            let right = if matches!(spec.kind, CompareKind::ClassF64) {
                self.operand(writer, defined, sources[1], Ty::U32, inst)?
            } else {
                self.read_f64_src(writer, defined, inst, 1)?
            };
            (left, right)
        } else {
            match spec.half {
                Some(HalfCmp::F16) => {
                    let Fields::Valu(valu) = &inst.fields else {
                        return Err(ShaderError::Unsupported { offset, what: name });
                    };
                    let h0 = self.src_half(writer, defined, inst, 0, valu.opsel & 1 != 0)?;
                    let h0 = self.apply_f16_abs_neg(
                        writer,
                        h0,
                        valu.abs & 1 != 0,
                        valu.neg & 1 != 0,
                        offset,
                    )?;
                    let left = if matches!(spec.kind, CompareKind::ClassF16) {
                        self.mask16(writer, h0, offset)?
                    } else {
                        self.half_to_f32(writer, h0, false, offset)?
                    };
                    let right = if matches!(spec.kind, CompareKind::ClassF16) {
                        self.valu_operand(writer, defined, 1, sources[1], Ty::U32, inst)?
                    } else {
                        let h1 =
                            self.src_half(writer, defined, inst, 1, (valu.opsel >> 1) & 1 != 0)?;
                        let h1 = self.apply_f16_abs_neg(
                            writer,
                            h1,
                            valu.abs >> 1 & 1 != 0,
                            valu.neg >> 1 & 1 != 0,
                            offset,
                        )?;
                        self.half_to_f32(writer, h1, false, offset)?
                    };
                    (left, right)
                }
                Some(half @ (HalfCmp::I16 | HalfCmp::U16)) => {
                    let Fields::Valu(valu) = &inst.fields else {
                        return Err(ShaderError::Unsupported { offset, what: name });
                    };
                    let signed = half == HalfCmp::I16;
                    let h0 = self.src_half(writer, defined, inst, 0, valu.opsel & 1 != 0)?;
                    let h1 = self.src_half(writer, defined, inst, 1, (valu.opsel >> 1) & 1 != 0)?;
                    let left = self.extend16(writer, h0, signed, offset)?;
                    let right = self.extend16(writer, h1, signed, offset)?;
                    (left, right)
                }
                None => {
                    let left =
                        self.valu_operand(writer, defined, 0, sources[0], spec.args[0], inst)?;
                    let right = if is_cmpk {
                        let Fields::Sop { imm: Some(imm), .. } = &inst.fields else {
                            return Err(ShaderError::Unsupported { offset, what: name });
                        };
                        let bits = if spec.signed_imm {
                            i32::from(*imm as i16) as u32
                        } else {
                            u32::from(*imm)
                        };
                        self.constant(Ty::U32, bits, offset)?
                    } else {
                        self.valu_operand(writer, defined, 1, sources[1], spec.args[1], inst)?
                    };
                    (left, right)
                }
            }
        };
        let mut writes = inst.writes.iter();
        let Some(&(_, low)) = writes.next() else {
            if is_null_dst(inst) {
                return Ok(());
            }
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let low_id = self.slot(low, offset)?;
        let compare = match spec.kind {
            CompareKind::Op(opcode) => {
                let id = writer.id();
                writer.op(opcode, &[self.bool_type, id, left, right]);
                id
            }
            CompareKind::Const(val) => {
                if val {
                    self.true_id
                } else {
                    self.false_id
                }
            }
            CompareKind::Ordered { unordered } => {
                let nx = writer.id();
                writer.op(OP_IS_NAN, &[self.bool_type, nx, left]);
                let ny = writer.id();
                writer.op(OP_IS_NAN, &[self.bool_type, ny, right]);
                let any_nan = writer.id();
                writer.op(OP_LOGICAL_OR, &[self.bool_type, any_nan, nx, ny]);
                if unordered {
                    any_nan
                } else {
                    let ordered = writer.id();
                    writer.op(OP_LOGICAL_NOT, &[self.bool_type, ordered, any_nan]);
                    ordered
                }
            }
            CompareKind::ClassF32 => self.cmp_class_f32(writer, left, right, offset)?,
            CompareKind::ClassF16 => self.cmp_class_f16(writer, left, right, offset)?,
            CompareKind::ClassF64 => self.cmp_class_f64(writer, left, right, offset)?,
            CompareKind::BitCmp { zero } => self.cmp_bit(writer, left, right, zero, offset)?,
        };
        if name.starts_with("v_cmpx_") || (name.starts_with("v_cmp_") && self.uses_exec) {
            // Per RDNA2 ISA, both `v_cmpx_*` and `v_cmp_*` force inactive
            // EXEC lanes to 0: DST[i] = EXEC[i] & cmp(S0[i], S1[i]).
            let exec_id = self.exec_lane_bool(writer, defined, inst)?;
            writer.op(OP_LOGICAL_AND, &[self.bool_type, low_id, exec_id, compare]);
        } else {
            writer.op(OP_COPY_OBJECT, &[self.bool_type, low_id, compare]);
        }
        defined.insert(low);
        for &(_, high) in writes {
            self.copy_value(writer, high, low_id, Ty::Bool, offset)?;
            defined.insert(high);
        }
        Ok(())
    }

    /// `s_bitcmp0_b64` / `s_bitcmp1_b64` (SOPC 0x00e / 0x00f, AMD RDNA 2 §12.4):
    /// `SCC = (S0.u64[S1.u[5:0]] == 0)` or `== 1`.
    pub(in crate::spirv::emit_stage) fn alu_bitcmp64(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let sources = operands(inst);
        if sources.len() < 2 {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let [(Reg::Scc, scc)] = inst.writes.as_slice() else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "compare destination",
            });
        };
        let (lo, hi) = if let Operand::Literal(bits) = sources[0] {
            (self.constant(Ty::U32, bits, offset)?, self.zero)
        } else {
            self.wide_scan_source(writer, defined, inst, sources[0])?
        };
        let bit_idx = self.operand(writer, defined, sources[1], Ty::U32, inst)?;
        let c32 = self.constant(Ty::U32, 32, offset)?;
        let hi_bit = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, hi_bit, bit_idx, c32]);
        let use_hi = writer.id();
        writer.op(OP_I_NOT_EQUAL, &[self.bool_type, use_hi, hi_bit, self.zero]);
        let word = writer.id();
        writer.op(OP_SELECT, &[self.u32_type, word, use_hi, hi, lo]);
        let res = self.cmp_bit(writer, word, bit_idx, name == "s_bitcmp0_b64", offset)?;
        self.copy_value(writer, *scc, res, Ty::Bool, offset)?;
        defined.insert(*scc);
        Ok(())
    }

    /// `s_cmp_eq_u64` / `s_cmp_lg_u64`: 64-bit unsigned scalar compare
    /// writing `Reg::Scc`, allowed in all stages for integer operands.
    /// Per RDNA2 §6.2, a 32-bit literal zero-extends to `(lit, 0)` while
    /// inline integer constants sign-extend via `inline_int64`.
    pub(in crate::spirv::emit_stage) fn alu_cmp_u64(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let sources = operands(inst);
        if sources.len() < 2 {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let [(Reg::Scc, scc)] = inst.writes.as_slice() else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "compare destination",
            });
        };
        if let Some(result) =
            self.try_mask_cmp_u64(writer, defined, inst, name, &sources, offset)?
        {
            self.copy_value(writer, *scc, result, Ty::Bool, offset)?;
            defined.insert(*scc);
            return Ok(());
        }
        let (alo, ahi) = self.cmp_u64_pair(writer, defined, inst, sources[0])?;
        let (blo, bhi) = self.cmp_u64_pair(writer, defined, inst, sources[1])?;
        let lo_eq = writer.id();
        writer.op(OP_I_EQUAL, &[self.bool_type, lo_eq, alo, blo]);
        let hi_eq = writer.id();
        writer.op(OP_I_EQUAL, &[self.bool_type, hi_eq, ahi, bhi]);
        let eq = writer.id();
        writer.op(OP_LOGICAL_AND, &[self.bool_type, eq, lo_eq, hi_eq]);
        let result = if name == "s_cmp_lg_u64" {
            let ne = writer.id();
            writer.op(OP_LOGICAL_NOT, &[self.bool_type, ne, eq]);
            ne
        } else {
            eq
        };
        self.copy_value(writer, *scc, result, Ty::Bool, offset)?;
        defined.insert(*scc);
        Ok(())
    }

    fn try_mask_cmp_u64(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        name: &'static str,
        sources: &[Operand],
        offset: usize,
    ) -> Result<Option<u32>, ShaderError> {
        enum HiCheck {
            StaticEq(bool),
            Dynamic(u32),
        }
        let mut found = None;
        for idx in 0..2 {
            let Operand::Scalar { code, dwords: 2 } = sources[idx] else {
                continue;
            };
            if code % 2 != 0 || code == crate::ir::EXEC + 1 || code == crate::ir::VCC + 1 {
                continue;
            }
            let Some(lo_val) = inst.read(Reg::S(code)) else {
                continue;
            };
            let Some(hi_val) = code.checked_add(1).and_then(|c| inst.read(Reg::S(c))) else {
                continue;
            };
            if !defined.contains(&lo_val) || !defined.contains(&hi_val) {
                continue;
            }
            if self.mask_high.contains(&lo_val) {
                continue;
            }
            let is_mask = self.ty(lo_val) == Ty::Bool
                || is_exec_reg(Reg::S(code))
                || (self.program.wave64 && self.ty(hi_val) == Ty::Bool);
            if !is_mask {
                continue;
            }
            // A mask on its own in the high register is compared as its lane bits.
            if !is_exec_reg(Reg::S(code))
                && self.ty(hi_val) == Ty::Bool
                && self.may_be_lone_mask(hi_val)
            {
                continue;
            }
            if self.program.wave64 && (self.ty(lo_val) == Ty::Bool) != (self.ty(hi_val) == Ty::Bool)
            {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "raw mask read",
                });
            }
            let Some((c_lo, c_hi)) = self.sgpr_const_64_bits(defined, inst, &sources[1 - idx])
            else {
                continue;
            };
            if (c_lo == 0 && c_hi == 0) || (c_lo == u32::MAX && c_hi == u32::MAX) {
                found = Some((code, lo_val, hi_val, c_lo == u32::MAX, c_hi));
                break;
            }
        }
        let Some((code, lo_val, hi_val, cmp_ones, c_hi)) = found else {
            return Ok(None);
        };
        let demote_hazard = self.stage == Stage::Fragment
            && self.fragment_exec_classes.is_some()
            && crate::spirv::exec::may_have_demote_at(
                self.program,
                self.uses_exec,
                self.wqm,
                self.current_site.get(),
            );
        if demote_hazard && self.helper_lane_policy == HelperLanePolicy::Strict {
            return Err(ShaderError::Unsupported {
                offset,
                what: "helper lane mask ballot",
            });
        }
        let mut partial_zero = false;
        if let Some(partial) = &self.unlaunched_masks.partial_active {
            let checked = if self.program.wave64 {
                vec![lo_val, hi_val]
            } else {
                vec![lo_val]
            };
            if cmp_ones {
                for v in checked {
                    match partial.get(&v) {
                        Some(UnlaunchedBits::Zero) => partial_zero = true,
                        Some(UnlaunchedBits::AllOnes) => {}
                        None | Some(UnlaunchedBits::Unknown)
                            if self.helper_lane_policy == HelperLanePolicy::Approximate =>
                        {
                            partial_zero = true;
                        }
                        None | Some(UnlaunchedBits::Unknown) => {
                            return Err(ShaderError::Unsupported {
                                offset,
                                what: "unlaunched mask bits",
                            });
                        }
                    }
                }
            } else if self.helper_lane_policy == HelperLanePolicy::Strict
                && !checked
                    .iter()
                    .all(|v| partial.get(v) == Some(&UnlaunchedBits::Zero))
            {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "unlaunched mask bits",
                });
            }
        }
        let hi_check = if self.program.wave64 {
            HiCheck::StaticEq(true)
        } else if is_exec_reg(Reg::S(code)) {
            match self
                .unlaunched_masks
                .wave32_exec_hi_at
                .get(&self.current_site.get())
            {
                Some(UnlaunchedBits::Zero) => HiCheck::StaticEq(!cmp_ones),
                Some(UnlaunchedBits::AllOnes) => HiCheck::StaticEq(cmp_ones),
                None | Some(UnlaunchedBits::Unknown)
                    if self.helper_lane_policy == HelperLanePolicy::Approximate =>
                {
                    HiCheck::StaticEq(!cmp_ones)
                }
                None | Some(UnlaunchedBits::Unknown) => {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "unlaunched mask bits",
                    });
                }
            }
        } else if self.ty(hi_val) == Ty::Bool || self.mask_high.contains(&hi_val) {
            match self.unlaunched_masks.wave32_upper.get(&hi_val) {
                Some(UnlaunchedBits::Zero) => HiCheck::StaticEq(!cmp_ones),
                Some(UnlaunchedBits::AllOnes) => HiCheck::StaticEq(cmp_ones),
                None | Some(UnlaunchedBits::Unknown)
                    if self.helper_lane_policy == HelperLanePolicy::Approximate =>
                {
                    HiCheck::StaticEq(!cmp_ones)
                }
                None | Some(UnlaunchedBits::Unknown) => {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "unlaunched mask bits",
                    });
                }
            }
        } else if let Some(&bits) = self.const_u32.get(&hi_val) {
            HiCheck::StaticEq(bits == c_hi)
        } else {
            let hi_u32 = self.coerce(writer, self.slot(hi_val, offset)?, self.ty(hi_val), Ty::U32);
            HiCheck::Dynamic(hi_u32)
        };
        let is_lg = name == "s_cmp_lg_u64";
        if partial_zero || matches!(hi_check, HiCheck::StaticEq(false)) {
            return Ok(Some(if is_lg { self.true_id } else { self.false_id }));
        }
        let mask_bool = if is_exec_reg(Reg::S(code)) {
            if !self.uses_exec {
                self.true_id
            } else {
                self.exec_lane_bool(writer, defined, inst)?
            }
        } else {
            self.slot(lo_val, offset)?
        };
        let lo_eq = if cmp_ones {
            let not_lo = writer.id();
            writer.op(OP_LOGICAL_NOT, &[self.bool_type, not_lo, mask_bool]);
            let nz = if demote_hazard {
                self.ballot_data_zero_test(writer, not_lo, offset)?
            } else {
                self.ballot_zero_test_with_class(writer, ExecClass::Unsafe, not_lo, offset)?
            };
            let eq = writer.id();
            writer.op(OP_LOGICAL_NOT, &[self.bool_type, eq, nz]);
            eq
        } else {
            let nz = if demote_hazard {
                self.ballot_data_zero_test(writer, mask_bool, offset)?
            } else {
                let lo_cls = self
                    .fragment_exec_classes
                    .map_or(ExecClass::Unsafe, |classes| {
                        if self.program.wave64 {
                            super::wave::combine_exec_classes(
                                classes.class_of(lo_val),
                                classes.class_of(hi_val),
                            )
                        } else {
                            classes.class_of(lo_val)
                        }
                    });
                self.ballot_zero_test_with_class(writer, lo_cls, mask_bool, offset)?
            };
            let eq = writer.id();
            writer.op(OP_LOGICAL_NOT, &[self.bool_type, eq, nz]);
            eq
        };
        let eq = match hi_check {
            HiCheck::StaticEq(true) => lo_eq,
            HiCheck::StaticEq(false) => unreachable!("checked above"),
            HiCheck::Dynamic(hi_u32) => {
                let hi_eq = writer.id();
                if cmp_ones {
                    let not_hi = writer.id();
                    writer.op(OP_NOT, &[self.u32_type, not_hi, hi_u32]);
                    writer.op(OP_I_EQUAL, &[self.bool_type, hi_eq, not_hi, self.zero]);
                } else {
                    writer.op(OP_I_EQUAL, &[self.bool_type, hi_eq, hi_u32, self.zero]);
                }
                let both = writer.id();
                writer.op(OP_LOGICAL_AND, &[self.bool_type, both, lo_eq, hi_eq]);
                both
            }
        };
        let result = if is_lg {
            let ne = writer.id();
            writer.op(OP_LOGICAL_NOT, &[self.bool_type, ne, eq]);
            ne
        } else {
            eq
        };
        Ok(Some(result))
    }

    fn cmp_u64_pair(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        operand: Operand,
    ) -> Result<(u32, u32), ShaderError> {
        let offset = inst.machine.offset;
        if let Operand::Literal(bits) = operand {
            return Ok((self.constant(Ty::U32, bits, offset)?, self.zero));
        }
        if crate::spirv::wide::inline_int64(&operand).is_some() {
            return self.wide_pair(writer, defined, inst, operand);
        }
        let Operand::Scalar { code, dwords: 2 } = operand else {
            return self.wide_pair(writer, defined, inst, operand);
        };
        if code == crate::ir::EXEC + 1 || code == crate::ir::VCC + 1 {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask read",
            });
        }
        let low = inst.read(Reg::S(code)).ok_or(ShaderError::Unsupported {
            offset,
            what: "operand value",
        })?;
        if !defined.contains(&low) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "operand is not defined",
            });
        }
        if self.mask_high.contains(&low) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask read",
            });
        }
        let high_code = code.checked_add(1).ok_or(ShaderError::Unsupported {
            offset,
            what: "64-bit operand",
        })?;
        let high = inst
            .read(Reg::S(high_code))
            .ok_or(ShaderError::Unsupported {
                offset,
                what: "operand value",
            })?;
        if !defined.contains(&high) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "operand is not defined",
            });
        }
        if self.ty(low) == Ty::Bool || self.ty(high) == Ty::Bool {
            let lo = self.pair_dword_int(
                writer,
                defined,
                inst,
                code,
                0,
                "operand value",
                "operand is not defined",
            )?;
            let hi = self.compare_high_dword(writer, defined, inst, code, "operand value")?;
            return Ok((lo, hi));
        }
        self.wide_pair(writer, defined, inst, operand)
    }

    fn cmp_class_f32(
        &self,
        writer: &mut Writer,
        float_id: u32,
        mask_id: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let bits = writer.id();
        writer.op(OP_BITCAST, &[self.u32_type, bits, float_id]);
        let neg = writer.id();
        writer.op(OP_S_LESS_THAN, &[self.bool_type, neg, bits, self.zero]);
        let abs = writer.id();
        let abs_mask = self.constant(Ty::U32, ABS_MASK, offset)?;
        writer.op(OP_BITWISE_AND, &[self.u32_type, abs, bits, abs_mask]);
        let eq_zero = writer.id();
        writer.op(OP_I_EQUAL, &[self.bool_type, eq_zero, abs, self.zero]);
        let min_norm = self.constant(Ty::U32, 0x0080_0000, offset)?;
        let lt_min_norm = writer.id();
        writer.op(
            OP_U_LESS_THAN,
            &[self.bool_type, lt_min_norm, abs, min_norm],
        );
        let inf_bits = self.constant(Ty::U32, INF_BITS, offset)?;
        let gt_inf = writer.id();
        writer.op(OP_U_GREATER_THAN, &[self.bool_type, gt_inf, abs, inf_bits]);
        let ge_inf = writer.id();
        writer.op(
            OP_U_GREATER_THAN_EQUAL,
            &[self.bool_type, ge_inf, abs, inf_bits],
        );
        let qnan_mask = self.constant(Ty::U32, 0x0040_0000, offset)?;
        let qnan_bit = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, qnan_bit, bits, qnan_mask]);
        let is_qnan = writer.id();
        writer.op(
            OP_I_NOT_EQUAL,
            &[self.bool_type, is_qnan, qnan_bit, self.zero],
        );

        let select = |writer: &mut Writer, cond: u32, t: u32, f: u32| {
            let id = writer.id();
            writer.op(OP_SELECT, &[self.u32_type, id, cond, t, f]);
            id
        };
        let c = |n: u32| self.constant(Ty::U32, n, offset);
        let bit_norm = select(writer, neg, c(3)?, c(8)?);
        let bit_sub = select(writer, neg, c(4)?, c(7)?);
        let bit_zero = select(writer, neg, c(5)?, c(6)?);
        let bit_inf = select(writer, neg, c(2)?, c(9)?);
        let bit_nan = select(writer, is_qnan, c(1)?, self.zero);

        let small = select(writer, eq_zero, bit_zero, bit_sub);
        let finite = select(writer, lt_min_norm, small, bit_norm);
        let non_finite = select(writer, gt_inf, bit_nan, bit_inf);
        let class_bit = select(writer, ge_inf, non_finite, finite);

        let shifted = writer.id();
        writer.op(
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.u32_type, shifted, mask_id, class_bit],
        );
        let masked = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, masked, shifted, c(1)?]);
        let res = writer.id();
        writer.op(OP_I_NOT_EQUAL, &[self.bool_type, res, masked, self.zero]);
        Ok(res)
    }

    fn cmp_class_f16(
        &self,
        writer: &mut Writer,
        h16: u32,
        mask_id: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let sign_mask = self.constant(Ty::U32, 0x8000, offset)?;
        let mag_mask = self.constant(Ty::U32, 0x7FFF, offset)?;
        let min_norm = self.constant(Ty::U32, 0x0400, offset)?;
        let inf16 = self.constant(Ty::U32, 0x7C00, offset)?;
        let qnan_mask = self.constant(Ty::U32, 0x0200, offset)?;

        let sign_bit = self.binary(writer, OP_BITWISE_AND, h16, sign_mask);
        let neg = self.compare(writer, OP_I_NOT_EQUAL, sign_bit, self.zero);
        let mag = self.binary(writer, OP_BITWISE_AND, h16, mag_mask);
        let eq_zero = self.compare(writer, OP_I_EQUAL, mag, self.zero);
        let lt_min_norm = self.compare(writer, OP_U_LESS_THAN, mag, min_norm);
        let gt_inf = self.compare(writer, OP_U_GREATER_THAN, mag, inf16);
        let ge_inf = self.compare(writer, OP_U_GREATER_THAN_EQUAL, mag, inf16);
        let qnan_bit = self.binary(writer, OP_BITWISE_AND, h16, qnan_mask);
        let is_qnan = self.compare(writer, OP_I_NOT_EQUAL, qnan_bit, self.zero);

        let c = |n: u32| self.constant(Ty::U32, n, offset);
        let bit_norm = self.select(writer, self.u32_type, neg, c(3)?, c(8)?);
        let bit_sub = self.select(writer, self.u32_type, neg, c(4)?, c(7)?);
        let bit_zero = self.select(writer, self.u32_type, neg, c(5)?, c(6)?);
        let bit_inf = self.select(writer, self.u32_type, neg, c(2)?, c(9)?);
        let bit_nan = self.select(writer, self.u32_type, is_qnan, c(1)?, self.zero);

        let small = self.select(writer, self.u32_type, eq_zero, bit_zero, bit_sub);
        let finite = self.select(writer, self.u32_type, lt_min_norm, small, bit_norm);
        let non_finite = self.select(writer, self.u32_type, gt_inf, bit_nan, bit_inf);
        let class_bit = self.select(writer, self.u32_type, ge_inf, non_finite, finite);

        let shifted = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, mask_id, class_bit);
        let masked = self.binary(writer, OP_BITWISE_AND, shifted, c(1)?);
        Ok(self.compare(writer, OP_I_NOT_EQUAL, masked, self.zero))
    }

    fn cmp_bit(
        &self,
        writer: &mut Writer,
        src0: u32,
        src1: u32,
        zero: bool,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let mask = self.constant(Ty::U32, SHIFT_MASK, offset)?;
        let bit = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, bit, src1, mask]);
        let shifted = writer.id();
        writer.op(OP_SHIFT_RIGHT_LOGICAL, &[self.u32_type, shifted, src0, bit]);
        let one = self.constant(Ty::U32, 1, offset)?;
        let masked = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, masked, shifted, one]);
        let res = writer.id();
        let op = if zero { OP_I_EQUAL } else { OP_I_NOT_EQUAL };
        writer.op(op, &[self.bool_type, res, masked, self.zero]);
        Ok(res)
    }
}
