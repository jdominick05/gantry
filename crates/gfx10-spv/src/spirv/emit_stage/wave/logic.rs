//! Wave mask moves, bitwise mask/64-bit logic, and whole-quad-mode (`s_wqm`) lowering.
use super::*;

impl StageEmit<'_> {
    pub(in crate::spirv::emit_stage) fn wave_move_mask(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        // Between masks this is a copy of the per-invocation boolean:
        // `s_mov_b64 exec, vcc` and the save/restore pair of the
        // guard idiom. An arbitrary 64-bit pair (an address, say)
        // needs a pair type this emitter does not have yet.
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
        // Into a mask destination (EXEC/VCC) an integer pair or an inline
        // constant converts per lane (#379): `s_mov_b64 exec, -1` is the
        // restore-full-EXEC idiom, all zero is the empty mask, and any
        // other value means bit `lane` to each invocation. An ordinary
        // destination keeps the mask-pair copy, and an integer source
        // there stays refused by name.
        if inst.writes.iter().any(|&(reg, value)| {
            is_exec_reg(reg) || (is_vcc_reg(reg) && self.ty(value) == Ty::Bool)
        }) {
            let source = self.int_pair_mask_bool(writer, defined, inst, source, name)?;
            for &(reg, value) in &inst.writes {
                if reg == Reg::Scc {
                    continue;
                }
                self.copy_value(writer, value, source, Ty::Bool, offset)?;
                defined.insert(value);
            }
            return Ok(());
        }
        let data: Vec<(Reg, Value)> = inst
            .writes
            .iter()
            .copied()
            .filter(|(reg, _)| *reg != Reg::Scc)
            .collect();
        if data.first().is_some_and(|&(_, v)| self.ty(v) == Ty::Bool) {
            let source = self.mask_pair_ids(writer, inst, source, 2, defined, name)?;
            for &(_, value) in &data {
                self.copy_value(writer, value, source[0], Ty::Bool, offset)?;
                defined.insert(value);
            }
            return Ok(());
        }
        if data.is_empty() && is_null_dst(inst) {
            if self.operand_is_mask_pair(inst, source) {
                let _ = self.mask_pair_ids(writer, inst, source, 2, defined, name)?;
            } else if !matches!(*source, Operand::Literal(_)) {
                let _ = self.wide_pair(writer, defined, inst, *source)?;
            }
            return Ok(());
        }
        if data.len() != 2
            || data
                .iter()
                .any(|(reg, _)| !matches!(reg, Reg::S(_)) || is_exec_reg(*reg))
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        if data.iter().any(|&(_, value)| self.ty(value) == Ty::Bool) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        if let Operand::Scalar { code, dwords: 2 } = *source
            && code != crate::gfx10::NULL
            && !is_exec_reg(Reg::S(code))
            && code != crate::ir::VCC + 1
            && code
                .checked_add(1)
                .is_some_and(|hi| !is_exec_reg(Reg::S(hi)))
        {
            let src_codes = [code, code + 1];
            let has_root_ptr = src_codes.iter().any(|&c| {
                inst.read(Reg::S(c))
                    .is_some_and(|v| self.root_ptrs.contains_key(&v))
            });
            if has_root_ptr {
                let mut copied: [Option<u32>; 2] = [None, None];
                for i in 0..2 {
                    let (dst_reg, dst_val) = data[i];
                    if let Some(src_val) = inst.read(Reg::S(src_codes[i]))
                        && let Some(class) = self.root_ptrs.get(&src_val)
                    {
                        if !defined.contains(&src_val) {
                            return Err(ShaderError::Unsupported {
                                offset,
                                what: "move source is not defined",
                            });
                        }
                        if !is_ordinary_root_ptr_dst(dst_reg, dst_val, self.types) {
                            return Err(ShaderError::Unsupported {
                                offset,
                                what: class.read_as_data(),
                            });
                        }
                    } else {
                        let op = Operand::Scalar {
                            code: src_codes[i],
                            dwords: 1,
                        };
                        copied[i] = Some(self.operand(writer, defined, op, Ty::U32, inst)?);
                    }
                }
                for i in 0..2 {
                    let (_, dst_val) = data[i];
                    if let Some(id) = copied[i] {
                        let dst_ty = self.ty(dst_val);
                        self.put_value(writer, dst_val, id, Ty::U32, dst_ty, offset)?;
                    }
                    defined.insert(dst_val);
                }
                return Ok(());
            }
        }
        let (lo, hi) = match *source {
            Operand::Literal(bits) => (self.constant(Ty::U32, bits, offset)?, self.zero),
            Operand::Scalar { code: 125, .. } => (self.zero, self.zero),
            Operand::Scalar { code, .. }
                if is_exec_reg(Reg::S(code))
                    || code
                        .checked_add(1)
                        .is_some_and(|hi| is_exec_reg(Reg::S(hi)))
                    || code == crate::ir::VCC + 1 =>
            {
                return Err(ShaderError::Unsupported { offset, what: name });
            }
            _ => self.wide_pair(writer, defined, inst, *source)?,
        };
        for (&(_, value), id) in data.iter().zip([lo, hi]) {
            let dst_ty = self.ty(value);
            self.put_value(writer, value, id, Ty::U32, dst_ty, offset)?;
            defined.insert(value);
        }
        Ok(())
    }

    pub(in crate::spirv::emit_stage) fn emit_bool_logic(
        &self,
        writer: &mut Writer,
        name: &str,
        left: u32,
        right: u32,
    ) -> u32 {
        let op = match name {
            "s_and_b32" | "s_and_b64" => SaveExecOp::And,
            "s_or_b32" | "s_or_b64" => SaveExecOp::Or,
            "s_xor_b32" | "s_xor_b64" => SaveExecOp::Xor,
            "s_xnor_b32" | "s_xnor_b64" => SaveExecOp::Xnor,
            "s_andn2_b32" | "s_andn2_b64" => SaveExecOp::AndN2,
            "s_orn2_b32" | "s_orn2_b64" => SaveExecOp::OrN2,
            "s_nand_b32" | "s_nand_b64" => SaveExecOp::Nand,
            "s_nor_b32" | "s_nor_b64" => SaveExecOp::Nor,
            _ => unreachable!("unsupported boolean logic opcode: {name}"),
        };
        self.emit_saveexec_bool(writer, op, left, right)
    }

    pub(in crate::spirv::emit_stage) fn wave_not_mask(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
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
        let data: Vec<(Reg, Value)> = inst
            .writes
            .iter()
            .filter(|(reg, _)| *reg != Reg::Scc)
            .copied()
            .collect();
        if data
            .iter()
            .any(|&(reg, val)| is_exec_reg(reg) || self.ty(val) == Ty::Bool)
        {
            let source = self.int_pair_mask_bool(writer, defined, inst, source, name)?;
            let result = writer.id();
            writer.op(OP_LOGICAL_NOT, &[self.bool_type, result, source]);
            self.write_mask_scc(writer, defined, inst, result, offset)?;
            for &(_, value) in &data {
                self.copy_value(writer, value, result, Ty::Bool, offset)?;
                defined.insert(value);
            }
            return Ok(());
        }
        if data.is_empty() && is_null_dst(inst) {
            if self.operand_is_mask_pair(inst, source) {
                let src = self.int_pair_mask_bool(writer, defined, inst, source, name)?;
                let result = writer.id();
                writer.op(OP_LOGICAL_NOT, &[self.bool_type, result, src]);
                self.write_mask_scc(writer, defined, inst, result, offset)?;
                return Ok(());
            }
        } else if data.len() != 2
            || data
                .iter()
                .any(|(reg, _)| is_exec_reg(*reg) || !matches!(reg, Reg::S(_)))
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        let (lo, hi) = self.wide_pair(writer, defined, inst, *source)?;
        let res_lo = writer.id();
        writer.op(OP_NOT, &[self.u32_type, res_lo, lo]);
        let res_hi = writer.id();
        writer.op(OP_NOT, &[self.u32_type, res_hi, hi]);
        for (&(_, value), &id) in data.iter().zip(&[res_lo, res_hi]) {
            self.copy_value(writer, value, id, Ty::U32, offset)?;
            defined.insert(value);
        }
        if let Some(&(_, scc)) = inst.writes.iter().find(|(reg, _)| *reg == Reg::Scc)
            && self.live.contains(&scc)
        {
            let any = writer.id();
            writer.op(OP_BITWISE_OR, &[self.u32_type, any, res_lo, res_hi]);
            let flag = self.slot(scc, offset)?;
            writer.op(OP_I_NOT_EQUAL, &[self.bool_type, flag, any, self.zero]);
            defined.insert(scc);
        }
        Ok(())
    }

    pub(in crate::spirv::emit_stage) fn wave_logic_mask(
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
        for source in &sources[..2] {
            if mask_flag(source) || mask_operand(source).is_some() {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "raw mask write",
                });
            }
        }
        let data: Vec<(Reg, Value)> = inst
            .writes
            .iter()
            .filter(|(reg, _)| *reg != Reg::Scc)
            .copied()
            .collect();
        let is_bool_dst = data
            .iter()
            .any(|&(reg, val)| is_exec_reg(reg) || self.ty(val) == Ty::Bool);
        if matches!(self.stage, Stage::Vertex | Stage::Fragment)
            && data.len() == 2
            && data
                .iter()
                .all(|(reg, _)| matches!(reg, Reg::S(_)) && !is_exec_reg(*reg) && !is_vcc_reg(*reg))
            && self.ty(data[0].1) == Ty::Bool
        {
            let left_mask = self.operand_is_mask_pair(inst, &sources[0]);
            let right_mask = self.operand_is_mask_pair(inst, &sources[1]);
            let const_bool = |op: &Operand| match op {
                Operand::Const(128) => Some(self.false_id),
                Operand::Const(193) => Some(self.true_id),
                _ => None,
            };
            let fold_ops = if left_mask && let Some(const_id) = const_bool(&sources[1]) {
                Some((&sources[0], true, const_id))
            } else if right_mask && let Some(const_id) = const_bool(&sources[0]) {
                Some((&sources[1], false, const_id))
            } else {
                None
            };
            if let Some((mask_op, mask_is_left, const_id)) = fold_ops {
                let mask_id = self.mask_pair_ids(writer, inst, mask_op, 2, defined, name)?[0];
                let (left_id, right_id) = if mask_is_left {
                    (mask_id, const_id)
                } else {
                    (const_id, mask_id)
                };
                let result = self.emit_bool_logic(writer, name, left_id, right_id);
                self.write_mask_scc(writer, defined, inst, result, offset)?;
                for &(_, value) in &data {
                    self.copy_value(writer, value, result, Ty::Bool, offset)?;
                    defined.insert(value);
                }
                return Ok(());
            }
        }
        // Logic ops over two ordinary integer pairs (#379 clarification:
        // cselect results are integer pairs and feed these, and `s_xor_b64`
        // keeps its `logic_b64_int` literal refusal): dword-wise integer
        // arithmetic with `SCC = (D != 0)`.
        if !is_bool_dst
            && !self.operand_is_mask_pair(inst, &sources[0])
            && !self.operand_is_mask_pair(inst, &sources[1])
            && (name == "s_xor_b64"
                || (self.operand_is_int_pair(inst, &sources[0])
                    && self.operand_is_int_pair(inst, &sources[1])))
        {
            return self.logic_b64_int(writer, defined, inst, &sources[..2]);
        }
        // An integer/mask mix (#379, #416) or two integer pairs into EXEC/VCC
        // (#491): integer sources convert per lane and the logic runs on the
        // two booleans. An ordinary integer destination materialises the
        // result mask as one ballot; a mask destination takes the boolean
        // itself. SCC keeps the mask rule (`write_mask_scc`).
        let left_mask = self.operand_is_mask_pair(inst, &sources[0]);
        let right_mask = self.operand_is_mask_pair(inst, &sources[1]);
        let mixed = (left_mask && self.operand_is_int_pair(inst, &sources[1]))
            || (right_mask && self.operand_is_int_pair(inst, &sources[0]));
        let both_int_to_mask = is_bool_dst
            && !left_mask
            && !right_mask
            && self.operand_is_int_pair(inst, &sources[0])
            && self.operand_is_int_pair(inst, &sources[1]);
        if mixed || both_int_to_mask {
            let left = self.int_pair_mask_bool(writer, defined, inst, &sources[0], name)?;
            let right = self.int_pair_mask_bool(writer, defined, inst, &sources[1], name)?;
            let result = self.emit_bool_logic(writer, name, left, right);
            self.write_mask_scc(writer, defined, inst, result, offset)?;
            let dest_ty = data
                .first()
                .map(|&(_, value)| self.ty(value))
                .unwrap_or(Ty::U32);
            if data.is_empty() && is_null_dst(inst) {
                return Ok(());
            }
            if dest_ty == Ty::Bool {
                for &(_, value) in &data {
                    self.copy_value(writer, value, result, Ty::Bool, offset)?;
                    defined.insert(value);
                }
            } else if dest_ty == Ty::U32 && matches!(data.len(), 1 | 2) {
                let mask_unlaunched = (self.stage == Stage::Compute && name == "s_xor_b64")
                    || self.helper_lane_policy == HelperLanePolicy::Approximate;
                if mask_unlaunched {
                    self.check_fragment_helper_off(data[0].1, offset)?;
                    if self.program.wave64 && data.len() == 2 {
                        self.check_fragment_helper_off(data[1].1, offset)?;
                    }
                } else {
                    // The ballot packs only launched lanes; the console's
                    // destination dword also holds the result's bits for
                    // lanes the wave does not have, so those bits must be
                    // provably zero in the analysis (#379 review).
                    self.check_partial_unlaunched(data[0].1, offset)?;
                    if self.program.wave64 && data.len() == 2 {
                        self.check_partial_unlaunched(data[1].1, offset)?;
                    }
                }
                let mask = self.ballot_data_mask(writer, result, offset)?;
                let lo = self.ballot_half(writer, mask, 0);
                let hi = if data.len() == 2 {
                    if self.program.wave64 {
                        Some(self.ballot_half(writer, mask, 1))
                    } else if mask_unlaunched {
                        if self.unlaunched_masks.partial_active.is_none()
                            && self.unlaunched_masks.wave32_upper.get(&data[1].1)
                                == Some(&UnlaunchedBits::AllOnes)
                        {
                            Some(self.constant(Ty::U32, u32::MAX, offset)?)
                        } else {
                            Some(self.zero)
                        }
                    } else {
                        Some(self.wave32_upper_bits(writer, data[1].1, offset)?)
                    }
                } else {
                    None
                };
                for (index, &(_, value)) in data.iter().enumerate() {
                    let id = if index == 0 {
                        lo
                    } else {
                        hi.expect("two writes")
                    };
                    self.copy_value(writer, value, id, Ty::U32, offset)?;
                    defined.insert(value);
                }
            } else {
                return Err(ShaderError::Unsupported { offset, what: name });
            }
            return Ok(());
        }
        let left = self.mask_pair_ids(writer, inst, &sources[0], 2, defined, name)?;
        let right = self.mask_pair_ids(writer, inst, &sources[1], 2, defined, name)?;
        let result = self.emit_bool_logic(writer, name, left[0], right[0]);
        self.write_mask_scc(writer, defined, inst, result, offset)?;
        for &(reg, value) in &inst.writes {
            if reg == Reg::Scc {
                continue;
            }
            self.copy_value(writer, value, result, Ty::Bool, offset)?;
            defined.insert(value);
        }
        Ok(())
    }

    /// The 64-bit logic ops over ordinary integer pairs: each dword applies
    /// the bitwise operation in 32-bit arithmetic, and a live SCC is
    /// `(D != 0)` over both result dwords (the ISA's rule), computed
    /// directly rather than by ballot. Writing the integer result into
    /// EXEC would spread packed bits across lanes, so that destination
    /// is a raw mask write; a mask source never reaches here (the caller
    /// routes mixes to the per-lane conversion).
    fn logic_b64_int(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        sources: &[Operand],
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let data: Vec<(Reg, Value)> = inst
            .writes
            .iter()
            .filter(|(reg, _)| *reg != Reg::Scc)
            .copied()
            .collect();
        if !(data.is_empty() && is_null_dst(inst))
            && (data.len() != 2
                || data
                    .iter()
                    .any(|(reg, _)| is_exec_reg(*reg) || !matches!(reg, Reg::S(_))))
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        let (alo, ahi) = self.wide_pair(writer, defined, inst, sources[0])?;
        let (blo, bhi) = self.wide_pair(writer, defined, inst, sources[1])?;
        let name = inst.name();
        let mut results = Vec::with_capacity(2);
        for (a, b) in [(alo, blo), (ahi, bhi)] {
            let id = writer.id();
            match name {
                "s_and_b64" => writer.op(OP_BITWISE_AND, &[self.u32_type, id, a, b]),
                "s_or_b64" => writer.op(OP_BITWISE_OR, &[self.u32_type, id, a, b]),
                "s_andn2_b64" | "s_orn2_b64" => {
                    let not_b = writer.id();
                    writer.op(OP_NOT, &[self.u32_type, not_b, b]);
                    let opcode = if name == "s_andn2_b64" {
                        OP_BITWISE_AND
                    } else {
                        OP_BITWISE_OR
                    };
                    writer.op(opcode, &[self.u32_type, id, a, not_b]);
                }
                "s_nand_b64" | "s_nor_b64" | "s_xnor_b64" => {
                    let inner = writer.id();
                    let opcode = match name {
                        "s_nand_b64" => OP_BITWISE_AND,
                        "s_nor_b64" => OP_BITWISE_OR,
                        _ => OP_BITWISE_XOR,
                    };
                    writer.op(opcode, &[self.u32_type, inner, a, b]);
                    writer.op(OP_NOT, &[self.u32_type, id, inner]);
                }
                _ => writer.op(OP_BITWISE_XOR, &[self.u32_type, id, a, b]),
            }
            results.push(id);
        }
        for (&(_, value), &id) in data.iter().zip(&results) {
            self.copy_value(writer, value, id, Ty::U32, offset)?;
            defined.insert(value);
        }
        if let Some(&(_, scc)) = inst.writes.iter().find(|(reg, _)| *reg == Reg::Scc)
            && self.live.contains(&scc)
        {
            let any = writer.id();
            writer.op(OP_BITWISE_OR, &[self.u32_type, any, results[0], results[1]]);
            let flag = self.slot(scc, offset)?;
            writer.op(OP_I_NOT_EQUAL, &[self.bool_type, flag, any, self.zero]);
            defined.insert(scc);
        }
        Ok(())
    }

    /// Exact 4-bit nibble-OR on one 32-bit unsigned word: for each nibble `q`,
    /// sets all 4 bits `[4q..4q+3]` to `0xF` if any bit in `[4q..4q+3]` is `1`,
    /// else `0x0`. Zero cross-nibble bleed and zero 32-bit overflow.
    fn scalar_wqm_u32(&self, w: &mut Writer, val: u32, offset: usize) -> Result<u32, ShaderError> {
        let c1 = self.constant(Ty::U32, 1, offset)?;
        let c2 = self.constant(Ty::U32, 2, offset)?;
        let c15 = self.constant(Ty::U32, 15, offset)?;
        let c_mask = self.constant(Ty::U32, 0x1111_1111, offset)?;
        let s1 = w.id();
        w.op(OP_SHIFT_RIGHT_LOGICAL, &[self.u32_type, s1, val, c1]);
        let t1 = w.id();
        w.op(OP_BITWISE_OR, &[self.u32_type, t1, val, s1]);
        let s2 = w.id();
        w.op(OP_SHIFT_RIGHT_LOGICAL, &[self.u32_type, s2, t1, c2]);
        let t2 = w.id();
        w.op(OP_BITWISE_OR, &[self.u32_type, t2, t1, s2]);
        let nib = w.id();
        w.op(OP_BITWISE_AND, &[self.u32_type, nib, t2, c_mask]);
        let out = w.id();
        w.op(OP_I_MUL, &[self.u32_type, out, nib, c15]);
        Ok(out)
    }

    pub(in crate::spirv::emit_stage) fn wave_wqm(
        &self,
        w: &mut Writer,
        def: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let (off, name) = (inst.machine.offset, inst.name());
        let dwords = if name.ends_with("b32") { 1 } else { 2 };
        let sources = operands(inst);
        let src = sources.first().ok_or(ShaderError::Unsupported {
            offset: off,
            what: name,
        })?;
        if mask_flag(src) || mask_operand(src).is_some() {
            return Err(ShaderError::Unsupported {
                offset: off,
                what: "raw mask write",
            });
        }
        match wqm::wqm_mode(inst, self.program, self.types, self.mask_high) {
            wqm::WqmMode::ScalarInt => {
                let results = if dwords == 1 {
                    let in_u32 = self.operand(w, def, *src, Ty::U32, inst)?;
                    vec![self.scalar_wqm_u32(w, in_u32, off)?]
                } else {
                    let (lo, hi) = self.wide_pair(w, def, inst, *src)?;
                    vec![
                        self.scalar_wqm_u32(w, lo, off)?,
                        self.scalar_wqm_u32(w, hi, off)?,
                    ]
                };
                if let Some(&(_, scc)) = inst.writes.iter().find(|(reg, _)| *reg == Reg::Scc)
                    && self.live.contains(&scc)
                {
                    let any = if results.len() == 2 {
                        let id = w.id();
                        w.op(OP_BITWISE_OR, &[self.u32_type, id, results[0], results[1]]);
                        id
                    } else {
                        results[0]
                    };
                    let flag = self.slot(scc, off)?;
                    w.op(OP_I_NOT_EQUAL, &[self.bool_type, flag, any, self.zero]);
                    def.insert(scc);
                }
                let data: Vec<(Reg, Value)> = inst
                    .writes
                    .iter()
                    .copied()
                    .filter(|(reg, _)| *reg != Reg::Scc)
                    .collect();
                if data.is_empty() && is_null_dst(inst) {
                    return Ok(());
                }
                if data.len() != results.len()
                    || data
                        .iter()
                        .any(|(reg, _)| is_exec_reg(*reg) || !matches!(reg, Reg::S(_)))
                {
                    return Err(ShaderError::Unsupported {
                        offset: off,
                        what: "raw mask write",
                    });
                }
                for (&(_, val), &id) in data.iter().zip(&results) {
                    w.op(OP_COPY_OBJECT, &[self.u32_type, self.slot(val, off)?, id]);
                    def.insert(val);
                }
                Ok(())
            }
            wqm::WqmMode::IntToMask => {
                if name == "s_wqm_b32" && self.program.wave64 {
                    return Err(ShaderError::Unsupported {
                        offset: off,
                        what: "wave64 wqm b32",
                    });
                }
                let folded = if dwords == 1 {
                    match *src {
                        Operand::Const(128) => Some(false),
                        Operand::Const(193) => Some(true),
                        _ => None,
                    }
                } else {
                    crate::spirv::wide::inline_int64(src).and_then(|(lo, hi)| {
                        if self.program.wave64 {
                            if lo == 0 && hi == 0 {
                                Some(false)
                            } else if lo == u32::MAX && hi == u32::MAX {
                                Some(true)
                            } else {
                                None
                            }
                        } else if lo == 0 {
                            Some(false)
                        } else if lo == u32::MAX {
                            Some(true)
                        } else {
                            None
                        }
                    })
                };
                if let Some(is_true) = folded {
                    let bool_id = if is_true { self.true_id } else { self.false_id };
                    if let Some(&(_, scc)) = inst.writes.iter().find(|(reg, _)| *reg == Reg::Scc)
                        && self.live.contains(&scc)
                    {
                        let flag = self.slot(scc, off)?;
                        w.op(OP_COPY_OBJECT, &[self.bool_type, flag, bool_id]);
                        def.insert(scc);
                    }
                    for &(reg, val) in &inst.writes {
                        if reg != Reg::Scc {
                            w.op(
                                OP_COPY_OBJECT,
                                &[self.bool_type, self.slot(val, off)?, bool_id],
                            );
                            def.insert(val);
                        }
                    }
                    return Ok(());
                }
                let (out_lo, out_hi) = if dwords == 1 {
                    let in_u32 = self.operand_int_or_mask_dword(w, def, inst, src)?;
                    let out = self.scalar_wqm_u32(w, in_u32, off)?;
                    (out, out)
                } else {
                    let (lo, hi) = self.pair_int_ids(w, def, inst, src, name, name)?;
                    (
                        self.scalar_wqm_u32(w, lo, off)?,
                        self.scalar_wqm_u32(w, hi, off)?,
                    )
                };
                if let Some(&(_, scc)) = inst.writes.iter().find(|(reg, _)| *reg == Reg::Scc)
                    && self.live.contains(&scc)
                {
                    let any = if dwords == 2 {
                        let id = w.id();
                        w.op(OP_BITWISE_OR, &[self.u32_type, id, out_lo, out_hi]);
                        id
                    } else {
                        out_lo
                    };
                    let flag = self.slot(scc, off)?;
                    w.op(OP_I_NOT_EQUAL, &[self.bool_type, flag, any, self.zero]);
                    def.insert(scc);
                }
                let result = self.int_pair_bit(w, out_lo, out_hi, off)?;
                for &(reg, val) in &inst.writes {
                    if reg != Reg::Scc {
                        w.op(
                            OP_COPY_OBJECT,
                            &[self.bool_type, self.slot(val, off)?, result],
                        );
                        def.insert(val);
                    }
                }
                Ok(())
            }
            wqm::WqmMode::LaneBool => {
                let ids = self.mask_pair_ids(w, inst, src, dwords, def, name)?;
                let src_val = if let Operand::Scalar { code, .. } = *src {
                    inst.read(Reg::S(code))
                } else {
                    None
                };
                let result = if src_val.is_some_and(|v| self.wqm.all_active.contains(&v)) {
                    self.true_id
                } else {
                    self.quad_any(w, ids[0], off)?
                };
                // In Fragment, compute SCC from the helper-masked un-widened source
                // `ids[0]` before quad-swapping so helper-lane bits cannot spread
                // across the quad and flip SCC from 0 to 1.
                let scc_mask = if self.stage == Stage::Fragment {
                    ids[0]
                } else {
                    result
                };
                self.write_mask_scc(w, def, inst, scc_mask, off)?;
                for &(reg, val) in &inst.writes {
                    if reg != Reg::Scc {
                        w.op(
                            OP_COPY_OBJECT,
                            &[self.bool_type, self.slot(val, off)?, result],
                        );
                        def.insert(val);
                    }
                }
                Ok(())
            }
        }
    }
}
