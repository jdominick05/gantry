//! The carry / 64-bit arms (see `spirv/wide.rs`): vector add/sub with a
//! per-lane carry mask, 64-bit integer compares over `(hi, lo)` dword pairs,
//! and the 64-bit scalar shifts, `s_bfm_b64` and bit scans.
use super::*;
use crate::spirv::wide::{CarryOp, Cmp64, Scalar64, WideOp, inline_int64, wide_op};

/// GLSL.std.450 `FindILsb` and `FindUMsb`.
const GLSL_FIND_I_LSB: u32 = 73;
const GLSL_FIND_U_MSB: u32 = 75;

impl StageEmit<'_> {
    pub(super) fn wide_inst(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        match wide_op(inst.name()).expect("checked") {
            WideOp::Carry { op, carry_in } => self.wide_carry(writer, defined, inst, op, carry_in),
            WideOp::Cmp64 { pred, signed, exec } => {
                self.wide_cmp64(writer, defined, inst, pred, signed, exec)
            }
            WideOp::Scalar(op) => self.wide_scalar(writer, defined, inst, op),
            WideOp::VecShift64(op) => self.wide_vec_shift64(writer, defined, inst, op),
        }
    }

    /// A `u64` constant the pre-pass registered.
    fn wide_u64(&self, bits: u64) -> Result<u32, ShaderError> {
        self.u64_constants
            .get(&bits)
            .copied()
            .ok_or(ShaderError::Malformed("literal missing from the pre-pass"))
    }

    /// One binary `u32` operation.
    fn wide_u32(&self, writer: &mut Writer, op: u32, left: u32, right: u32) -> u32 {
        let id = writer.id();
        writer.op(op, &[self.u32_type, id, left, right]);
        id
    }

    /// One binary operation with a `bool` result.
    fn wide_bool(&self, writer: &mut Writer, op: u32, left: u32, right: u32) -> u32 {
        let id = writer.id();
        writer.op(op, &[self.bool_type, id, left, right]);
        id
    }

    fn wide_select(&self, writer: &mut Writer, condition: u32, yes: u32, no: u32) -> u32 {
        let id = writer.id();
        writer.op(OP_SELECT, &[self.u32_type, id, condition, yes, no]);
        id
    }

    /// A per-lane mask operand (`vcc`, `exec`, an SGPR mask, or an integer
    /// scalar/inline mask in compute/mesh) read as this invocation's boolean,
    /// for the carry-in of `v_*_co_ci_u32`.
    fn wide_lane_mask(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        operand: Operand,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let refuse = || ShaderError::Unsupported {
            offset,
            what: "carry mask",
        };
        if inline_int64(&operand).is_some() {
            return if self.program.wave64 {
                self.int_pair_mask_bool(writer, defined, inst, &operand, "carry mask")
            } else {
                self.int_dword_mask_bool(writer, defined, inst, &operand, "carry mask")
            };
        }
        let lanes = if self.program.wave64 { 2 } else { 1 };
        let Operand::Scalar { code, dwords } = operand else {
            return Err(refuse());
        };
        let valid_code = if self.program.wave64 {
            (code <= crate::ir::VCC && code % 2 == 0) || code == crate::ir::EXEC
        } else {
            code <= crate::ir::VCC || code == crate::ir::EXEC
        };
        if dwords != lanes || !valid_code {
            return Err(refuse());
        }
        if code == crate::ir::EXEC && !self.uses_exec {
            return Ok(self.true_id);
        }
        if self.program.wave64
            && code == crate::ir::VCC
            && let (Some(lo), Some(hi)) = (inst.read(Reg::S(code)), inst.read(Reg::S(code + 1)))
            && (self.ty(lo) == Ty::Bool) != (self.ty(hi) == Ty::Bool)
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        for i in 0..lanes {
            let value = inst.read(Reg::S(code + i)).ok_or_else(refuse)?;
            if !defined.contains(&value) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "carry mask is not defined",
                });
            }
        }
        let low = inst.read(Reg::S(code)).ok_or_else(refuse)?;
        if self.ty(low) == Ty::Bool {
            if self.mask_high.contains(&low) {
                return Err(refuse());
            }
            if self.program.wave64 {
                let high = inst.read(Reg::S(code + 1)).ok_or_else(refuse)?;
                if self.ty(high) != Ty::Bool {
                    if code == crate::ir::VCC {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "raw mask write",
                        });
                    }
                    return Err(refuse());
                }
            }
            if code == crate::ir::EXEC {
                return self.exec_lane_bool(writer, defined, inst);
            }
            return Ok(self.slot(low, offset)?);
        }
        if self.program.wave64 {
            self.int_pair_mask_bool(writer, defined, inst, &operand, "carry mask")
        } else {
            self.int_dword_mask_bool(writer, defined, inst, &operand, "carry mask")
        }
    }

    /// Write a per-lane boolean into a lane-mask destination (VCC, an
    /// aligned SGPR pair, or EXEC for `v_cmpx_*`). Inactive lanes write 0,
    /// as the ISA defines for compares and carry-outs; `v_cmpx_*` therefore
    /// writes `EXEC & value`. The high dword of a wave64 pair is the same
    /// boolean.
    fn wide_write_mask(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        writes: &[(Reg, Value)],
        value: u32,
        always_mask: bool,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let Some(&(_, low)) = writes.first() else {
            return Ok(());
        };
        let low_id = self.slot(low, offset)?;
        let exec = if always_mask || self.uses_exec {
            self.exec_mask(writer, defined, inst)?
        } else {
            None
        };
        match exec {
            Some(exec) => writer.op(OP_LOGICAL_AND, &[self.bool_type, low_id, exec, value]),
            None => writer.op(OP_COPY_OBJECT, &[self.bool_type, low_id, value]),
        }
        defined.insert(low);
        for &(_, high) in &writes[1..] {
            let high_id = self.slot(high, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.bool_type, high_id, low_id]);
            defined.insert(high);
        }
        Ok(())
    }

    /// Whether `writes` is a valid lane-mask destination: `lanes` dwords of
    /// VCC or an SGPR mask (aligned pair in wave64; any SGPR 0..=105 or
    /// VCC_LO in wave32; EXEC, VCC_HI, M0 and the rest are refused).
    fn wide_mask_destination(&self, writes: &[(Reg, Value)]) -> bool {
        let lanes = if self.program.wave64 { 2 } else { 1 };
        writes.len() == lanes
            && matches!(
                writes.first(),
                Some((Reg::S(base), _))
                    if *base <= crate::ir::VCC
                        && (!self.program.wave64 || *base % 2 == 0)
                        && writes
                            .iter()
                            .enumerate()
                            .all(|(i, (reg, _))| *reg == Reg::S(*base + i as u8))
            )
    }

    /// `v_add_co_u32`, `v_sub_co_u32`, `v_subrev_co_u32` and their `_ci`
    /// forms: the 32-bit wrapped result in VDST and the unsigned carry (or
    /// borrow) out of the whole `S0 op S1 op cin` in the lane mask.
    fn wide_carry(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        op: CarryOp,
        carry_in: bool,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let sources = operands(inst);
        if sources.len() < 2 + usize::from(carry_in) {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let first = self.valu_operand(writer, defined, 0, sources[0], Ty::U32, inst)?;
        let second = self.valu_operand(writer, defined, 1, sources[1], Ty::U32, inst)?;
        let (a, b) = match op {
            CarryOp::SubRev => (second, first),
            CarryOp::Add | CarryOp::Sub => (first, second),
        };
        let cin = if carry_in {
            let lane = self.wide_lane_mask(writer, defined, inst, sources[2])?;
            Some(self.wide_select(writer, lane, self.one, self.zero))
        } else {
            None
        };
        let Some(&(vreg, result)) = inst.writes.iter().find(|(reg, _)| matches!(reg, Reg::V(_)))
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let mask_writes: Vec<(Reg, Value)> = inst
            .writes
            .iter()
            .filter(|(reg, _)| !matches!(reg, Reg::V(_)))
            .copied()
            .collect();
        // A null SDST records no write: the carry is discarded.
        if !mask_writes.is_empty() && !self.wide_mask_destination(&mask_writes) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "carry destination",
            });
        }
        let (total, carry) = match op {
            CarryOp::Add => {
                // `a + b` wraps exactly when the sum is below `a`; adding the
                // carry-in wraps only when `a + b` is `u32::MAX` and cin is 1.
                let sum = self.wide_u32(writer, OP_IADD, a, b);
                let first = self.wide_bool(writer, OP_U_LESS_THAN, sum, a);
                match cin {
                    Some(cin) => {
                        let total = self.wide_u32(writer, OP_IADD, sum, cin);
                        let second = self.wide_bool(writer, OP_U_LESS_THAN, total, sum);
                        (total, self.wide_bool(writer, OP_LOGICAL_OR, first, second))
                    }
                    None => (sum, first),
                }
            }
            CarryOp::Sub | CarryOp::SubRev => {
                // `a - b - bin` borrows when `a < b`, or when `a == b` and
                // the borrow-in is 1 (`a - b` is below `bin`).
                let difference = self.wide_u32(writer, OP_I_SUB, a, b);
                let first = self.wide_bool(writer, OP_U_LESS_THAN, a, b);
                match cin {
                    Some(bin) => {
                        let total = self.wide_u32(writer, OP_I_SUB, difference, bin);
                        let second = self.wide_bool(writer, OP_U_LESS_THAN, difference, bin);
                        (total, self.wide_bool(writer, OP_LOGICAL_OR, first, second))
                    }
                    None => (difference, first),
                }
            }
        };
        let clamped = if matches!(&inst.fields, Fields::Valu(v) if v.clamp) {
            let sat = match op {
                CarryOp::Add => self.constant(Ty::U32, u32::MAX, offset)?,
                CarryOp::Sub | CarryOp::SubRev => self.zero,
            };
            self.wide_select(writer, carry, sat, total)
        } else {
            total
        };
        let _ = vreg;
        let old_u32 = self.read_old_dst_u32(writer, defined, inst, offset)?;
        let dst = self.slot(result, offset)?;
        let target = if self.uses_exec { writer.id() } else { dst };
        let has_sdwa_dst =
            matches!(&inst.fields, Fields::Valu(v) if v.sdwa.is_some_and(|s| s.dst_sel != 6));
        if let Fields::Valu(v) = &inst.fields
            && has_sdwa_dst
        {
            self.apply_valu_post(writer, clamped, Ty::U32, v, old_u32, target, offset)?;
        } else {
            writer.op(OP_COPY_OBJECT, &[self.u32_type, target, clamped]);
        }
        self.finish_vector_pc_safe(writer, defined, inst, result, target, Ty::U32)?;
        self.wide_write_mask(writer, defined, inst, &mask_writes, carry, false)
    }

    /// One 64-bit operand as its `(lo, hi)` dwords, both `u32`. An inline
    /// integer constant is sign-extended; a float constant or a 32-bit
    /// literal has no single 64-bit integer meaning and is refused.
    pub(super) fn wide_pair(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        operand: Operand,
    ) -> Result<(u32, u32), ShaderError> {
        let offset = inst.machine.offset;
        if let Some((lo, hi)) = inline_int64(&operand) {
            return Ok((
                self.constant(Ty::U32, lo, offset)?,
                self.constant(Ty::U32, hi, offset)?,
            ));
        }
        let (low, high) = match operand {
            Operand::Scalar { code, dwords: 2 } => (
                Operand::Scalar { code, dwords: 1 },
                Operand::Scalar {
                    code: code.checked_add(1).ok_or(ShaderError::Unsupported {
                        offset,
                        what: "64-bit operand",
                    })?,
                    dwords: 1,
                },
            ),
            Operand::Vector { reg, dwords: 2 } => (
                Operand::Vector { reg, dwords: 1 },
                Operand::Vector {
                    reg: reg.checked_add(1).ok_or(ShaderError::Unsupported {
                        offset,
                        what: "64-bit operand",
                    })?,
                    dwords: 1,
                },
            ),
            Operand::Literal(_) | Operand::Const(_) => {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "64-bit literal",
                });
            }
            _ => {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "64-bit operand",
                });
            }
        };
        let lo = self.operand(writer, defined, low, Ty::U32, inst)?;
        let hi = self.operand(writer, defined, high, Ty::U32, inst)?;
        Ok((lo, hi))
    }

    /// `v_cmp[x]_*_{i64,u64}`: the lexicographic order of the `(hi, lo)`
    /// pairs, the high dword signed for `i64` and the low dword unsigned.
    fn wide_cmp64(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        pred: Cmp64,
        signed: bool,
        exec: bool,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let sources = operands(inst);
        if sources.len() < 2 {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let valid = if exec {
            !inst.writes.is_empty() && inst.writes.iter().all(|(reg, _)| is_exec_reg(*reg))
        } else {
            self.wide_mask_destination(&inst.writes)
        };
        if !valid {
            return Err(ShaderError::Unsupported {
                offset,
                what: "compare destination",
            });
        }
        let (alo, ahi) = self.wide_pair(writer, defined, inst, sources[0])?;
        let (blo, bhi) = self.wide_pair(writer, defined, inst, sources[1])?;
        let compare = match pred {
            Cmp64::False => self.false_id,
            Cmp64::True => self.true_id,
            Cmp64::Eq | Cmp64::Ne => {
                let lo = self.wide_bool(writer, OP_I_EQUAL, alo, blo);
                let hi = self.wide_bool(writer, OP_I_EQUAL, ahi, bhi);
                let equal = self.wide_bool(writer, OP_LOGICAL_AND, lo, hi);
                if pred == Cmp64::Eq {
                    equal
                } else {
                    let id = writer.id();
                    writer.op(OP_LOGICAL_NOT, &[self.bool_type, id, equal]);
                    id
                }
            }
            Cmp64::Lt | Cmp64::Le | Cmp64::Gt | Cmp64::Ge => {
                let (hi_op, lo_op) = match (pred, signed) {
                    (Cmp64::Lt, false) => (OP_U_LESS_THAN, OP_U_LESS_THAN),
                    (Cmp64::Lt, true) => (OP_S_LESS_THAN, OP_U_LESS_THAN),
                    (Cmp64::Le, false) => (OP_U_LESS_THAN, OP_U_LESS_THAN_EQUAL),
                    (Cmp64::Le, true) => (OP_S_LESS_THAN, OP_U_LESS_THAN_EQUAL),
                    (Cmp64::Gt, false) => (OP_U_GREATER_THAN, OP_U_GREATER_THAN),
                    (Cmp64::Gt, true) => (OP_S_GREATER_THAN, OP_U_GREATER_THAN),
                    (Cmp64::Ge, false) => (OP_U_GREATER_THAN, OP_U_GREATER_THAN_EQUAL),
                    _ => (OP_S_GREATER_THAN, OP_U_GREATER_THAN_EQUAL),
                };
                // Strictly ordered high dwords decide; equal high dwords
                // defer to the unsigned low-dword order.
                let hi_strict = self.wide_bool(writer, hi_op, ahi, bhi);
                let hi_equal = self.wide_bool(writer, OP_I_EQUAL, ahi, bhi);
                let lo_order = self.wide_bool(writer, lo_op, alo, blo);
                let tie = self.wide_bool(writer, OP_LOGICAL_AND, hi_equal, lo_order);
                self.wide_bool(writer, OP_LOGICAL_OR, hi_strict, tie)
            }
        };
        let writes = inst.writes.clone();
        // `v_cmpx_*` always keeps only active lanes (`EXEC & cmp`); `v_cmp_*`
        // zeroes inactive lanes whenever EXEC is modelled.
        self.wide_write_mask(writer, defined, inst, &writes, compare, exec)
    }

    /// Ensure any unlaunched lanes in a balloted mask dword (`t..wave_width`
    /// in a partial workgroup) are provably zero, since `OpGroupNonUniformBallot`
    /// always yields zero for unlaunched lanes.
    pub(super) fn check_partial_unlaunched(
        &self,
        value: Value,
        offset: usize,
    ) -> Result<(), ShaderError> {
        if self.helper_lane_policy == HelperLanePolicy::Strict
            && let Some(partial) = &self.unlaunched_masks.partial_active
            && partial.get(&value) != Some(&UnlaunchedBits::Zero)
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "unlaunched mask bits",
            });
        }
        self.check_fragment_helper_off(value, offset)
    }

    /// Materialise the upper 32 bits (`32..64`) of a wave32 mask register from
    /// `wave32_upper` (`Zero -> 0`, `AllOnes -> 0xFFFF_FFFF`), refusing unknown
    /// upper bits under Strict policy and masking to zero under Approximate.
    pub(super) fn wave32_upper_bits(
        &self,
        writer: &mut Writer,
        value: Value,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let _ = writer;
        match self.unlaunched_masks.wave32_upper.get(&value) {
            Some(UnlaunchedBits::Zero) => Ok(self.zero),
            Some(UnlaunchedBits::AllOnes) => self.constant(Ty::U32, u32::MAX, offset),
            _ if self.helper_lane_policy == HelperLanePolicy::Approximate => Ok(self.zero),
            _ => Err(ShaderError::Unsupported {
                offset,
                what: "unlaunched mask bits",
            }),
        }
    }

    /// Materialise the hardware `EXEC_HI` (`32..64`) bits at the current
    /// instruction site in wave32, using `wave32_exec_hi_at` so `_b64`
    /// `saveexec`/`wrexec` updates that omit `Reg::S(EXEC + 1)` in IR are
    /// never shadowed by an older `S(EXEC + 1)` definition.
    pub(super) fn wave32_exec_hi_bits(&self, offset: usize) -> Result<u32, ShaderError> {
        match self
            .unlaunched_masks
            .wave32_exec_hi_at
            .get(&self.current_site.get())
        {
            Some(UnlaunchedBits::Zero) => Ok(self.zero),
            Some(UnlaunchedBits::AllOnes) => self.constant(Ty::U32, u32::MAX, offset),
            _ if self.helper_lane_policy == HelperLanePolicy::Approximate => Ok(self.zero),
            _ => Err(ShaderError::Unsupported {
                offset,
                what: "unlaunched mask bits",
            }),
        }
    }

    /// The source of a 64-bit bit scan as `(lo, hi)` dwords. Both dwords of
    /// an SGPR pair are inspected: `exec` and `vcc` ballot their lane bit
    /// (with `hi` in wave32 taken from `wave32_upper` when written, or 0 for
    /// a `vcc_lo`-only write), while an ordinary pair `s[d:d+1]` materialises
    /// each dword according to its own type and refuses unlaunched partial-wave
    /// or unknown wave32-upper bits.
    fn wide_scan_source(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        operand: Operand,
    ) -> Result<(u32, u32), ShaderError> {
        let offset = inst.machine.offset;
        let Operand::Scalar { code, dwords: 2 } = operand else {
            return self.wide_pair(writer, defined, inst, operand);
        };
        if code == crate::ir::VCC + 1 || code == crate::ir::EXEC + 1 {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask read",
            });
        }
        if is_exec_reg(Reg::S(code)) {
            let (lane, hi) = if self.uses_exec {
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
                if self.ty(value) != Ty::Bool {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "raw mask read",
                    });
                }
                self.check_partial_unlaunched(value, offset)?;
                let hi = if self.program.wave64 {
                    if let Some(high) = inst.read(Reg::S(code + 1)) {
                        self.check_partial_unlaunched(high, offset)?;
                    }
                    None
                } else {
                    Some(self.wave32_exec_hi_bits(offset)?)
                };
                let lane = self.exec_lane_bool(writer, defined, inst)?;
                (lane, hi)
            } else {
                (self.true_id, (!self.program.wave64).then_some(self.zero))
            };
            let mask = self.ballot_data_mask(writer, lane, offset)?;
            let lo = self.ballot_half(writer, mask, 0);
            let hi = match hi {
                Some(hi) => hi,
                None => self.ballot_half(writer, mask, 1),
            };
            return Ok((lo, hi));
        }
        if is_vcc_reg(Reg::S(code)) {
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
            if self.ty(low) == Ty::Bool {
                self.check_partial_unlaunched(low, offset)?;
                let hi = if self.program.wave64 {
                    let high = inst
                        .read(Reg::S(code + 1))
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
                    if self.ty(high) != Ty::Bool {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "raw mask read",
                        });
                    }
                    self.check_partial_unlaunched(high, offset)?;
                    None
                } else if let Some(high) = inst.read(Reg::S(code + 1))
                    && defined.contains(&high)
                    && !self.program.inputs.iter().any(|&(_, val)| val == high)
                {
                    if self.ty(high) == Ty::Bool {
                        Some(self.wave32_upper_bits(writer, high, offset)?)
                    } else {
                        Some(self.coerce(writer, self.slot(high, offset)?, self.ty(high), Ty::U32))
                    }
                } else {
                    Some(self.zero)
                };
                let mask = self.ballot_data_mask(writer, self.slot(low, offset)?, offset)?;
                let lo = self.ballot_half(writer, mask, 0);
                let hi = match hi {
                    Some(hi) => hi,
                    None => self.ballot_half(writer, mask, 1),
                };
                return Ok((lo, hi));
            }
        }
        let high_code = code.checked_add(1).ok_or(ShaderError::Unsupported {
            offset,
            what: "64-bit operand",
        })?;
        let low = inst.read(Reg::S(code)).ok_or(ShaderError::Unsupported {
            offset,
            what: "operand value",
        })?;
        let high = inst
            .read(Reg::S(high_code))
            .ok_or(ShaderError::Unsupported {
                offset,
                what: "operand value",
            })?;
        if !defined.contains(&low) || !defined.contains(&high) {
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
        match (self.ty(low), self.ty(high)) {
            (Ty::Bool, Ty::Bool) if self.mask_high.contains(&high) => {
                self.check_partial_unlaunched(low, offset)?;
                let hi = if self.program.wave64 {
                    self.check_partial_unlaunched(high, offset)?;
                    None
                } else {
                    Some(self.wave32_upper_bits(writer, high, offset)?)
                };
                let mask = self.ballot_data_mask(writer, self.slot(low, offset)?, offset)?;
                let lo = self.ballot_half(writer, mask, 0);
                let hi = match hi {
                    Some(hi) => hi,
                    None => self.ballot_half(writer, mask, 1),
                };
                Ok((lo, hi))
            }
            (Ty::Bool, Ty::Bool) => {
                self.check_partial_unlaunched(low, offset)?;
                self.check_partial_unlaunched(high, offset)?;
                let lo_mask = self.ballot_data_mask(writer, self.slot(low, offset)?, offset)?;
                let hi_mask = self.ballot_data_mask(writer, self.slot(high, offset)?, offset)?;
                Ok((
                    self.ballot_half(writer, lo_mask, 0),
                    self.ballot_half(writer, hi_mask, 0),
                ))
            }
            (Ty::Bool, high_ty) => {
                self.check_partial_unlaunched(low, offset)?;
                let lo_mask = self.ballot_data_mask(writer, self.slot(low, offset)?, offset)?;
                let lo = self.ballot_half(writer, lo_mask, 0);
                let hi = self.coerce(writer, self.slot(high, offset)?, high_ty, Ty::U32);
                Ok((lo, hi))
            }
            (low_ty, Ty::Bool) => {
                let lo = self.coerce(writer, self.slot(low, offset)?, low_ty, Ty::U32);
                let hi = if self.mask_high.contains(&high) {
                    if self.program.wave64 {
                        self.check_partial_unlaunched(high, offset)?;
                        let hi_mask =
                            self.ballot_data_mask(writer, self.slot(high, offset)?, offset)?;
                        self.ballot_half(writer, hi_mask, 1)
                    } else {
                        self.wave32_upper_bits(writer, high, offset)?
                    }
                } else {
                    self.check_partial_unlaunched(high, offset)?;
                    let hi_mask =
                        self.ballot_data_mask(writer, self.slot(high, offset)?, offset)?;
                    self.ballot_half(writer, hi_mask, 0)
                };
                Ok((lo, hi))
            }
            _ => self.wide_pair(writer, defined, inst, operand),
        }
    }

    /// `FindUMsb`-based leading-zero count of a 64-bit pair, `-1` for zero.
    fn wide_leading_zeros(
        &self,
        writer: &mut Writer,
        lo: u32,
        hi: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let msb = |writer: &mut Writer, value: u32| {
            let id = writer.id();
            writer.op(
                OP_EXT_INST,
                &[self.u32_type, id, self.glsl, GLSL_FIND_U_MSB, value],
            );
            id
        };
        let msb_hi = msb(writer, hi);
        let msb_lo = msb(writer, lo);
        let clz_hi = self.wide_u32(
            writer,
            OP_I_SUB,
            self.constant(Ty::U32, 31, offset)?,
            msb_hi,
        );
        let clz_lo = self.wide_u32(
            writer,
            OP_I_SUB,
            self.constant(Ty::U32, 63, offset)?,
            msb_lo,
        );
        let hi_set = self.wide_bool(writer, OP_I_NOT_EQUAL, hi, self.zero);
        let lo_set = self.wide_bool(writer, OP_I_NOT_EQUAL, lo, self.zero);
        let max = self.constant(Ty::U32, u32::MAX, offset)?;
        let low_or_none = self.wide_select(writer, lo_set, clz_lo, max);
        Ok(self.wide_select(writer, hi_set, clz_hi, low_or_none))
    }

    fn wide_scalar(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        op: Scalar64,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let sources = operands(inst);
        let needed = match op {
            Scalar64::Shift(_) | Scalar64::Bfm => 2,
            _ => 1,
        };
        if sources.len() < needed {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let data: Vec<(Reg, Value)> = inst
            .writes
            .iter()
            .filter(|(reg, _)| *reg != Reg::Scc)
            .copied()
            .collect();
        if data.is_empty() {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let exec_dst = matches!(op, Scalar64::Shift(_) | Scalar64::Bfm)
            && data.len() == 2
            && data.iter().any(|&(reg, _)| is_exec_reg(reg))
            && data.iter().all(|&(reg, _)| is_exec_reg(reg));
        if data
            .iter()
            .any(|&(reg, _)| (!exec_dst && is_exec_reg(reg)) || !matches!(reg, Reg::S(_)))
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        let scc = if exec_dst {
            None
        } else {
            match inst.writes.iter().find(|(reg, _)| *reg == Reg::Scc) {
                Some(&(_, scc)) if self.live.contains(&scc) => match scc_rule(name) {
                    Some(SccRule::Nonzero) => Some(scc),
                    _ => {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "scc after arithmetic",
                        });
                    }
                },
                _ => None,
            }
        };
        let c = |bits: u32| self.constant(Ty::U32, bits, offset);
        // The result dwords: a pair for the shifts and `s_bfm_b64`, one
        // dword for the counts and scans.
        let result: Vec<u32> = match op {
            Scalar64::Shift(code) => {
                let (lo, hi) = if exec_dst {
                    self.wide_scan_source(writer, defined, inst, sources[0])?
                } else {
                    self.wide_pair(writer, defined, inst, sources[0])?
                };
                let amount = if exec_dst {
                    self.operand_int_or_mask_dword(writer, defined, inst, &sources[1])?
                } else {
                    self.operand(writer, defined, sources[1], Ty::U32, inst)?
                };
                let masked = self.wide_u32(writer, OP_BITWISE_AND, amount, c(63)?);
                let value = self.wide_join(writer, lo, hi)?;
                let amount64 = writer.id();
                writer.op(OP_U_CONVERT, &[self.u64_type, amount64, masked]);
                let shifted = writer.id();
                writer.op(code, &[self.u64_type, shifted, value, amount64]);
                let (lo, hi) = self.wide_split(writer, shifted)?;
                vec![lo, hi]
            }
            Scalar64::Bfm => {
                let width = if exec_dst {
                    self.operand_int_or_mask_dword(writer, defined, inst, &sources[0])?
                } else {
                    self.operand(writer, defined, sources[0], Ty::U32, inst)?
                };
                let shift = if exec_dst {
                    self.operand_int_or_mask_dword(writer, defined, inst, &sources[1])?
                } else {
                    self.operand(writer, defined, sources[1], Ty::U32, inst)?
                };
                let width = self.wide_u32(writer, OP_BITWISE_AND, width, c(63)?);
                let shift = self.wide_u32(writer, OP_BITWISE_AND, shift, c(63)?);
                let one64 = self.wide_u64(1)?;
                let width64 = writer.id();
                writer.op(OP_U_CONVERT, &[self.u64_type, width64, width]);
                let shift64 = writer.id();
                writer.op(OP_U_CONVERT, &[self.u64_type, shift64, shift]);
                // Both amounts are below 64, so neither shift is undefined;
                // a width of 0 gives `1 - 1 = 0`.
                let top = writer.id();
                writer.op(OP_SHIFT_LEFT_LOGICAL, &[self.u64_type, top, one64, width64]);
                let field = writer.id();
                writer.op(OP_I_SUB, &[self.u64_type, field, top, one64]);
                let mask = writer.id();
                writer.op(
                    OP_SHIFT_LEFT_LOGICAL,
                    &[self.u64_type, mask, field, shift64],
                );
                let (lo, hi) = self.wide_split(writer, mask)?;
                vec![lo, hi]
            }
            Scalar64::Bcnt1 => {
                let (lo, hi) = self.wide_scan_source(writer, defined, inst, sources[0])?;
                let count = |writer: &mut Writer, value: u32| {
                    let id = writer.id();
                    writer.op(OP_BIT_COUNT, &[self.u32_type, id, value]);
                    id
                };
                let low = count(writer, lo);
                let high = count(writer, hi);
                vec![self.wide_u32(writer, OP_IADD, low, high)]
            }
            Scalar64::Ff1 => {
                let (lo, hi) = self.wide_scan_source(writer, defined, inst, sources[0])?;
                let lsb = |writer: &mut Writer, value: u32| {
                    let id = writer.id();
                    writer.op(
                        OP_EXT_INST,
                        &[self.u32_type, id, self.glsl, GLSL_FIND_I_LSB, value],
                    );
                    id
                };
                let lsb_lo = lsb(writer, lo);
                let lsb_hi = lsb(writer, hi);
                let hi_index = self.wide_u32(writer, OP_IADD, lsb_hi, c(32)?);
                let lo_set = self.wide_bool(writer, OP_I_NOT_EQUAL, lo, self.zero);
                let hi_set = self.wide_bool(writer, OP_I_NOT_EQUAL, hi, self.zero);
                let high_or_none = self.wide_select(writer, hi_set, hi_index, c(u32::MAX)?);
                vec![self.wide_select(writer, lo_set, lsb_lo, high_or_none)]
            }
            Scalar64::Flbit { signed } => {
                let (lo, hi) = self.wide_scan_source(writer, defined, inst, sources[0])?;
                let (lo, hi) = if signed {
                    // Bits equal to the sign: flip a negative value so its
                    // leading sign copies become leading zeros (0 and -1 both
                    // become 0, which scans to -1).
                    let sign = self.wide_u32(writer, OP_SHIFT_RIGHT_ARITHMETIC, hi, c(31)?);
                    (
                        self.wide_u32(writer, OP_BITWISE_XOR, lo, sign),
                        self.wide_u32(writer, OP_BITWISE_XOR, hi, sign),
                    )
                } else {
                    (lo, hi)
                };
                vec![self.wide_leading_zeros(writer, lo, hi, offset)?]
            }
        };
        if exec_dst {
            let [lo, hi] = result.as_slice() else {
                return Err(ShaderError::Unsupported { offset, what: name });
            };
            let bool_res = self.int_pair_bit(writer, *lo, *hi, offset)?;
            self.write_mask_scc(writer, defined, inst, bool_res, offset)?;
            for &(_, value) in &data {
                let dst = self.slot(value, offset)?;
                writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, bool_res]);
                defined.insert(value);
            }
            return Ok(());
        }
        if result.len() != data.len() {
            return Err(ShaderError::Unsupported {
                offset,
                what: "64-bit destination",
            });
        }
        for (&(_, value), &id) in data.iter().zip(&result) {
            let dst = self.slot(value, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.u32_type, dst, id]);
            defined.insert(value);
        }
        if let Some(scc) = scc {
            let any = if result.len() == 2 {
                self.wide_u32(writer, OP_BITWISE_OR, result[0], result[1])
            } else {
                result[0]
            };
            let flag = self.slot(scc, offset)?;
            writer.op(OP_I_NOT_EQUAL, &[self.bool_type, flag, any, self.zero]);
            defined.insert(scc);
        }
        Ok(())
    }

    /// `(u64(hi) << 32) | u64(lo)`.
    fn wide_join(&self, writer: &mut Writer, lo: u32, hi: u32) -> Result<u32, ShaderError> {
        let shift = self.wide_u64(32)?;
        let lo64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, lo64, lo]);
        let hi64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, hi64, hi]);
        let top = writer.id();
        writer.op(OP_SHIFT_LEFT_LOGICAL, &[self.u64_type, top, hi64, shift]);
        let joined = writer.id();
        writer.op(OP_BITWISE_OR, &[self.u64_type, joined, top, lo64]);
        Ok(joined)
    }

    /// `v_lshlrev_b64`: `S1.u64 << (S0.u32 & 63)`, preserving inactive lanes'
    /// old `v[d]` and `v[d + 1]` under EXEC.
    fn wide_vec_shift64(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        op: u32,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let sources = operands(inst);
        if sources.len() < 2 {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let &[(Reg::V(base), lo_val), (reg1, hi_val)] = inst.writes.as_slice() else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if base
            .checked_add(1)
            .is_none_or(|hi_reg| reg1 != Reg::V(hi_reg))
        {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let amount_raw = self.operand(writer, defined, sources[0], Ty::U32, inst)?;
        let (src_lo, src_hi) = self.wide_pair(writer, defined, inst, sources[1])?;
        let mask63 = self.constant(Ty::U32, 63, offset)?;
        let masked = self.wide_u32(writer, OP_BITWISE_AND, amount_raw, mask63);
        let shift64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, shift64, masked]);
        let val64 = self.wide_join(writer, src_lo, src_hi)?;
        let shifted = writer.id();
        writer.op(op, &[self.u64_type, shifted, val64, shift64]);
        let (res_lo, res_hi) = self.wide_split(writer, shifted)?;
        for (val, res) in [(lo_val, res_lo), (hi_val, res_hi)] {
            let target = if self.uses_exec {
                writer.id()
            } else {
                self.slot(val, offset)?
            };
            writer.op(OP_COPY_OBJECT, &[self.u32_type, target, res]);
            self.finish_vector(writer, defined, inst, val, target, Ty::U32)?;
        }
        Ok(())
    }

    /// The `(lo, hi)` dwords of a `u64`.
    fn wide_split(&self, writer: &mut Writer, value: u32) -> Result<(u32, u32), ShaderError> {
        let shift = self.wide_u64(32)?;
        let lo = writer.id();
        writer.op(OP_U_CONVERT, &[self.u32_type, lo, value]);
        let top = writer.id();
        writer.op(OP_SHIFT_RIGHT_LOGICAL, &[self.u64_type, top, value, shift]);
        let hi = writer.id();
        writer.op(OP_U_CONVERT, &[self.u32_type, hi, top]);
        Ok((lo, hi))
    }
}
