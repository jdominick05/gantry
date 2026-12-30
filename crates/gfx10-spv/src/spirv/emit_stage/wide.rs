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
            WideOp::Mad64 { signed } => self.wide_mad64(writer, defined, inst, signed),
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
        } else if inst.writes.is_empty() && is_null_dst(inst) {
            true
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
        // What the analysis says of the upper lanes, and the zero of `Approximate`, are not
        // the bits of a mask that was written on its own.
        let lone = self.may_be_lone_mask(value);
        let approximate = self.helper_lane_policy == HelperLanePolicy::Approximate;
        match self.unlaunched_masks.wave32_upper.get(&value) {
            Some(UnlaunchedBits::Zero) if !lone => Ok(self.zero),
            Some(UnlaunchedBits::AllOnes) if !lone => self.constant(Ty::U32, u32::MAX, offset),
            _ if approximate && !lone => Ok(self.zero),
            Some(UnlaunchedBits::Unknown) | None if !approximate => Err(ShaderError::Unsupported {
                offset,
                what: "unlaunched mask bits",
            }),
            _ => Err(ShaderError::Unsupported {
                offset,
                what: "raw mask read",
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

    /// Whether some way to `value`, and whether every way, is a 32-bit write of its register
    /// alone, so that it is a whole mask and not the high half of a 64-bit write. Phis are
    /// followed. Wave64 tells the halves apart by the register, so this is wave32 only.
    fn lone_mask_ways(&self, value: Value) -> (bool, bool) {
        if self.program.wave64 {
            return (false, false);
        }
        let (mut lone, mut other) = (false, false);
        let mut seen = std::collections::HashSet::new();
        let mut pending = vec![Some(value)];
        while let Some(next) = pending.pop() {
            let Some(value) = next else {
                other = true;
                continue;
            };
            if !seen.insert(value) {
                continue;
            }
            let mut defined_here = false;
            for (bi, block) in self.program.blocks.iter().enumerate() {
                for phi in block.phis.iter().filter(|phi| phi.value == value) {
                    defined_here = true;
                    pending.extend(self.program.phi_sources(bi, phi));
                }
                for inst in &block.insts {
                    let Some(&(Reg::S(register), _)) =
                        inst.writes.iter().find(|&&(_, out)| out == value)
                    else {
                        continue;
                    };
                    defined_here = true;
                    let pair = register % 2 == 1
                        && inst
                            .writes
                            .iter()
                            .any(|&(reg, _)| reg == Reg::S(register - 1));
                    if pair || self.mask_high.contains(&value) {
                        other = true;
                    } else {
                        lone = true;
                    }
                }
            }
            other |= !defined_here;
        }
        (lone, lone && !other)
    }

    /// Whether `value` was written to `vcc_hi` on its own on every way to it.
    pub(in crate::spirv::emit_stage) fn is_lone_vcc_hi(&self, value: Value) -> bool {
        self.lone_mask_ways(value).1
    }

    /// Whether `value`, read as the upper lanes of a pair, may instead be a mask that a
    /// 32-bit write left in the high register on its own.
    pub(in crate::spirv::emit_stage) fn may_be_lone_mask(&self, value: Value) -> bool {
        self.lone_mask_ways(value).0
    }

    /// Whether a mask operation may drop `value`, the upper dword of one of its source
    /// pairs: on every way to it, it is the upper half of a 64-bit mask write, is known to be 0,
    /// or was never written and is not bound by the launch.
    fn high_half_may_be_dropped(&self, value: Value, register: u8) -> bool {
        let mut seen = std::collections::HashSet::new();
        let mut pending = vec![value];
        while let Some(value) = pending.pop() {
            if !seen.insert(value) || self.scalar_const_u32.get(&value) == Some(&0) {
                continue;
            }
            let mut defined_here = false;
            for (bi, block) in self.program.blocks.iter().enumerate() {
                for phi in block.phis.iter().filter(|phi| phi.value == value) {
                    defined_here = true;
                    pending.extend(self.program.phi_sources(bi, phi).flatten());
                }
                for inst in &block.insts {
                    let Some(&(Reg::S(written), _)) =
                        inst.writes.iter().find(|&&(_, out)| out == value)
                    else {
                        continue;
                    };
                    defined_here = true;
                    let pair = written % 2 == 1
                        && inst
                            .writes
                            .iter()
                            .any(|&(reg, _)| reg == Reg::S(written - 1));
                    let mask = self.mask_high.contains(&value) || self.ty(value) == Ty::Bool;
                    if !(pair && mask) {
                        return false;
                    }
                }
            }
            // An input: user data and IDs are values; what the launch left is not.
            if !defined_here
                && register < crate::ir::VCC
                && self.values.contains(&value)
                && !self.scratch_undef_sgprs.contains(&value)
            {
                return false;
            }
        }
        true
    }

    /// Under `Approximate` the upper dword of a wave32 mask reads as zero. That stands for
    /// lanes the wave does not have, not for a value: a 64-bit mask operation is refused
    /// unless the high register of each source pair is one [`Self::high_half_may_be_dropped`]
    /// accepts.
    pub(super) fn check_lone_high_sources(&self, inst: &Inst) -> Result<(), ShaderError> {
        let name = inst.name();
        let mask_op = matches!(
            name,
            "s_mov_b64"
                | "s_cmov_b64"
                | "s_cselect_b64"
                | "s_not_b64"
                | "s_wqm_b64"
                | "s_and_b64"
                | "s_or_b64"
                | "s_xor_b64"
                | "s_andn2_b64"
                | "s_orn2_b64"
                | "s_nand_b64"
                | "s_nor_b64"
                | "s_xnor_b64"
        ) || name.ends_with("_saveexec_b64")
            || name.ends_with("_wrexec_b64");
        if !mask_op
            || self.program.wave64
            || self.helper_lane_policy != HelperLanePolicy::Approximate
        {
            return Ok(());
        }
        // `s_cmov_b64` keeps its destination where `SCC` is 0.
        let kept = match &inst.fields {
            Fields::Sop { dst: Some(dst), .. } if name == "s_cmov_b64" => Some(dst),
            _ => None,
        };
        let pairs = || {
            operands(inst)
                .iter()
                .chain(kept)
                .filter_map(|operand| match *operand {
                    Operand::Scalar { code, dwords: 2 } if code != crate::gfx10::NULL => Some(code),
                    _ => None,
                })
        };
        let is_bool = |code: u8| {
            inst.read(Reg::S(code))
                .is_some_and(|value| self.ty(value) == Ty::Bool)
        };
        // Integer pairs into an integer destination keep both dwords.
        let takes_masks = pairs().any(is_bool)
            || inst
                .writes
                .iter()
                .any(|&(reg, value)| matches!(reg, Reg::S(_)) && self.ty(value) == Ty::Bool);
        if !takes_masks {
            return Ok(());
        }
        for code in pairs().filter(|&code| !is_exec_reg(Reg::S(code))) {
            if let Some(high_code) = code.checked_add(1)
                && let Some(high) = inst.read(Reg::S(high_code))
                && !self.high_half_may_be_dropped(high, high_code)
            {
                return Err(ShaderError::Unsupported {
                    offset: inst.machine.offset,
                    what: "raw mask read",
                });
            }
        }
        Ok(())
    }

    /// The source of a 64-bit bit scan as `(lo, hi)` dwords. Both dwords of
    /// an SGPR pair are inspected: `exec` and `vcc` ballot their lane bit
    /// (with `hi` in wave32 taken from `wave32_upper` when written, or 0 for
    /// a `vcc_lo`-only write), while an ordinary pair `s[d:d+1]` materialises
    /// each dword according to its own type and refuses unlaunched partial-wave
    /// or unknown wave32-upper bits.
    pub(super) fn wide_scan_source(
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
        if code == crate::gfx10::NULL {
            return Ok((self.zero, self.zero));
        }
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
                    if self.ty(high) == Ty::Bool && self.is_lone_vcc_hi(high) {
                        self.check_partial_unlaunched(high, offset)?;
                        let mask =
                            self.ballot_data_mask(writer, self.slot(high, offset)?, offset)?;
                        Some(self.ballot_half(writer, mask, 0))
                    } else if self.ty(high) == Ty::Bool {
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
                let pair_half = self.mask_high.contains(&high)
                    || high_code == crate::ir::VCC + 1 && !self.is_lone_vcc_hi(high);
                let hi = if pair_half {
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
            Scalar64::Shift(_) | Scalar64::Bfm | Scalar64::Bfe { .. } => 2,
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
        let null_dst = data.is_empty() && is_null_dst(inst);
        if data.is_empty() && !null_dst {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let exec_dst = matches!(
            op,
            Scalar64::Shift(_) | Scalar64::Bfm | Scalar64::BitReplicate | Scalar64::QuadMask
        ) && data.len() == 2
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
            Scalar64::Bfe { signed } => {
                let (lo, hi) = self.wide_pair(writer, defined, inst, sources[0])?;
                let spec = self.operand(writer, defined, sources[1], Ty::U32, inst)?;
                let val64 = self.wide_join(writer, lo, hi)?;
                let off = self.wide_u32(writer, OP_BITWISE_AND, spec, c(63)?);
                let width_hi = self.wide_u32(writer, OP_SHIFT_RIGHT_LOGICAL, spec, c(16)?);
                let width = self.wide_u32(writer, OP_BITWISE_AND, width_hi, c(0x7F)?);
                let width_nz = writer.id();
                writer.op(
                    OP_EXT_INST,
                    &[self.u32_type, width_nz, self.glsl, 41, width, self.one],
                );
                let raw_end = self.wide_u32(writer, OP_IADD, off, width_nz);
                let c64 = c(64)?;
                let end = writer.id();
                writer.op(
                    OP_EXT_INST,
                    &[self.u32_type, end, self.glsl, 38, raw_end, c64],
                );
                let left_shift = self.wide_u32(writer, OP_I_SUB, c64, end);
                let eff_width = self.wide_u32(writer, OP_I_SUB, end, off);
                let right_shift = self.wide_u32(writer, OP_I_SUB, c64, eff_width);
                let lsh64 = writer.id();
                writer.op(OP_U_CONVERT, &[self.u64_type, lsh64, left_shift]);
                let rsh64 = writer.id();
                writer.op(OP_U_CONVERT, &[self.u64_type, rsh64, right_shift]);
                let top64 = writer.id();
                writer.op(OP_SHIFT_LEFT_LOGICAL, &[self.u64_type, top64, val64, lsh64]);
                let shr_op = if signed {
                    OP_SHIFT_RIGHT_ARITHMETIC
                } else {
                    OP_SHIFT_RIGHT_LOGICAL
                };
                let ext64 = writer.id();
                writer.op(shr_op, &[self.u64_type, ext64, top64, rsh64]);
                let is_zero = self.wide_bool(writer, OP_I_EQUAL, width, self.zero);
                let zero64 = self.wide_u64(0)?;
                let out64 = writer.id();
                writer.op(OP_SELECT, &[self.u64_type, out64, is_zero, zero64, ext64]);
                let (out_lo, out_hi) = self.wide_split(writer, out64)?;
                vec![out_lo, out_hi]
            }
            Scalar64::Bcnt0 => {
                let (lo, hi) = self.wide_scan_source(writer, defined, inst, sources[0])?;
                let not_lo = writer.id();
                writer.op(OP_NOT, &[self.u32_type, not_lo, lo]);
                let not_hi = writer.id();
                writer.op(OP_NOT, &[self.u32_type, not_hi, hi]);
                let low = writer.id();
                writer.op(OP_BIT_COUNT, &[self.u32_type, low, not_lo]);
                let high = writer.id();
                writer.op(OP_BIT_COUNT, &[self.u32_type, high, not_hi]);
                vec![self.wide_u32(writer, OP_IADD, low, high)]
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
            Scalar64::Ff0 => {
                let (lo, hi) = self.wide_scan_source(writer, defined, inst, sources[0])?;
                let inv_lo = writer.id();
                writer.op(OP_NOT, &[self.u32_type, inv_lo, lo]);
                let inv_hi = writer.id();
                writer.op(OP_NOT, &[self.u32_type, inv_hi, hi]);
                let lsb = |writer: &mut Writer, value: u32| {
                    let id = writer.id();
                    writer.op(
                        OP_EXT_INST,
                        &[self.u32_type, id, self.glsl, GLSL_FIND_I_LSB, value],
                    );
                    id
                };
                let lsb_lo = lsb(writer, inv_lo);
                let lsb_hi = lsb(writer, inv_hi);
                let hi_index = self.wide_u32(writer, OP_IADD, lsb_hi, c(32)?);
                let lo_set = self.wide_bool(writer, OP_I_NOT_EQUAL, inv_lo, self.zero);
                let hi_set = self.wide_bool(writer, OP_I_NOT_EQUAL, inv_hi, self.zero);
                let high_or_none = self.wide_select(writer, hi_set, hi_index, c(u32::MAX)?);
                vec![self.wide_select(writer, lo_set, lsb_lo, high_or_none)]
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
            Scalar64::BitReplicate => {
                let src = self.operand_int_or_mask_dword(writer, defined, inst, &sources[0])?;
                let lo16 = self.wide_u32(writer, OP_BITWISE_AND, src, c(0xFFFF)?);
                let hi16 = self.wide_u32(writer, OP_SHIFT_RIGHT_LOGICAL, src, c(16)?);
                let out_lo = self.emit_bitreplicate_16_to_32(writer, lo16, offset)?;
                let out_hi = self.emit_bitreplicate_16_to_32(writer, hi16, offset)?;
                vec![out_lo, out_hi]
            }
            Scalar64::QuadMask => {
                let (lo, hi) = self.wide_scan_source(writer, defined, inst, sources[0])?;
                let q_lo = self.emit_quadmask_u32(writer, lo, offset)?;
                let q_hi = self.emit_quadmask_u32(writer, hi, offset)?;
                let q_hi_sh = self.wide_u32(writer, OP_SHIFT_LEFT_LOGICAL, q_hi, c(8)?);
                let out_lo = self.wide_u32(writer, OP_BITWISE_OR, q_lo, q_hi_sh);
                vec![out_lo, self.zero]
            }
        };
        if exec_dst {
            let [lo, hi] = result.as_slice() else {
                return Err(ShaderError::Unsupported { offset, what: name });
            };
            let bool_res = self.int_pair_bit(writer, *lo, *hi, offset)?;
            if matches!(op, Scalar64::QuadMask) {
                if let Some(&(_, scc)) = inst.writes.iter().find(|(reg, _)| *reg == Reg::Scc)
                    && self.live.contains(&scc)
                {
                    let flag = self.slot(scc, offset)?;
                    writer.op(OP_I_NOT_EQUAL, &[self.bool_type, flag, *lo, self.zero]);
                    defined.insert(scc);
                }
            } else {
                self.write_mask_scc(writer, defined, inst, bool_res, offset)?;
            }
            for &(_, value) in &data {
                self.copy_value(writer, value, bool_res, Ty::Bool, offset)?;
                defined.insert(value);
            }
            return Ok(());
        }
        if !null_dst {
            if result.len() != data.len() {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "64-bit destination",
                });
            }
            for (&(_, value), &id) in data.iter().zip(&result) {
                self.copy_value(writer, value, id, Ty::U32, offset)?;
                defined.insert(value);
            }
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

    /// `v_lshlrev_b64`, `v_lshrrev_b64`, and `v_ashrrev_i64`: `S1.64` shifted
    /// by `S0.u32 & 63`, preserving inactive lanes' old `v[d]` and `v[d + 1]`
    /// under EXEC.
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
            if self.uses_exec {
                self.finish_vector(writer, defined, inst, val, res, Ty::U32)?;
            } else {
                self.copy_value(writer, val, res, Ty::U32, offset)?;
                defined.insert(val);
            }
        }
        Ok(())
    }

    /// `v_mad_u64_u32` (VOP3B 0x176) and `v_mad_i64_i32` (VOP3B 0x177),
    /// AMD RDNA 2 ISA Reference Guide section 12.12:
    /// `{SDST, D.64} = 64(S0.32) * 64(S1.32) + S2.64`, with optional `clamp`
    /// saturating unsigned (`u64::MAX`) or signed (`[i64::MIN, i64::MAX]`).
    fn wide_mad64(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        signed: bool,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let sources = operands(inst);
        if sources.len() < 3 {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let s0 = self.operand(writer, defined, sources[0], Ty::U32, inst)?;
        let s1 = self.operand(writer, defined, sources[1], Ty::U32, inst)?;
        let (c_lo, c_hi) = self.wide_pair(writer, defined, inst, sources[2])?;

        let vgpr_writes: Vec<(Reg, Value)> = inst
            .writes
            .iter()
            .filter(|(reg, _)| matches!(reg, Reg::V(_)))
            .copied()
            .collect();
        let &[(Reg::V(base), lo_val), (reg1, hi_val)] = vgpr_writes.as_slice() else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if base
            .checked_add(1)
            .is_none_or(|hi_reg| reg1 != Reg::V(hi_reg))
        {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let mask_writes: Vec<(Reg, Value)> = inst
            .writes
            .iter()
            .filter(|(reg, _)| !matches!(reg, Reg::V(_)))
            .copied()
            .collect();
        if !mask_writes.is_empty() && !self.wide_mask_destination(&mask_writes) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "carry destination",
            });
        }

        let conv = if signed { OP_S_CONVERT } else { OP_U_CONVERT };
        let a64 = writer.id();
        writer.op(conv, &[self.u64_type, a64, s0]);
        let b64 = writer.id();
        writer.op(conv, &[self.u64_type, b64, s1]);
        let prod64 = writer.id();
        writer.op(OP_I_MUL, &[self.u64_type, prod64, a64, b64]);
        let c64 = self.wide_join(writer, c_lo, c_hi)?;
        let sum64 = writer.id();
        writer.op(OP_IADD, &[self.u64_type, sum64, prod64, c64]);

        let (result64, carry) = if signed {
            let zero64 = self.wide_u64(0)?;
            let x0 = writer.id();
            writer.op(OP_BITWISE_XOR, &[self.u64_type, x0, prod64, sum64]);
            let x1 = writer.id();
            writer.op(OP_BITWISE_XOR, &[self.u64_type, x1, c64, sum64]);
            let both = writer.id();
            writer.op(OP_BITWISE_AND, &[self.u64_type, both, x0, x1]);
            let ovf = self.wide_bool(writer, OP_S_LESS_THAN, both, zero64);
            let out64 = if matches!(&inst.fields, Fields::Valu(v) if v.clamp) {
                let prod_neg = self.wide_bool(writer, OP_S_LESS_THAN, prod64, zero64);
                let min64 = self.wide_u64(0x8000_0000_0000_0000)?;
                let max64 = self.wide_u64(0x7FFF_FFFF_FFFF_FFFF)?;
                let sat = writer.id();
                writer.op(OP_SELECT, &[self.u64_type, sat, prod_neg, min64, max64]);
                let clamped = writer.id();
                writer.op(OP_SELECT, &[self.u64_type, clamped, ovf, sat, sum64]);
                clamped
            } else {
                sum64
            };
            (out64, ovf)
        } else {
            let carry = self.wide_bool(writer, OP_U_LESS_THAN, sum64, prod64);
            let out64 = if matches!(&inst.fields, Fields::Valu(v) if v.clamp) {
                let max64 = self.wide_u64(u64::MAX)?;
                let clamped = writer.id();
                writer.op(OP_SELECT, &[self.u64_type, clamped, carry, max64, sum64]);
                clamped
            } else {
                sum64
            };
            (out64, carry)
        };

        let (res_lo, res_hi) = self.wide_split(writer, result64)?;
        for (val, res) in [(lo_val, res_lo), (hi_val, res_hi)] {
            if self.uses_exec {
                self.finish_vector(writer, defined, inst, val, res, Ty::U32)?;
            } else {
                self.copy_value(writer, val, res, Ty::U32, offset)?;
                defined.insert(val);
            }
        }
        self.wide_write_mask(writer, defined, inst, &mask_writes, carry, false)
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
