//! Integer, bitwise, clamp, 24-bit multiply, permute, and align ALU helpers.
use super::*;

impl StageEmit<'_> {
    pub(super) fn emit_bitfield(
        &self,
        writer: &mut Writer,
        args: &[u32],
        signed: bool,
        scalar: bool,
        op_target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let field_mask = self.constant(Ty::U32, BFE_FIELD_MASK, offset)?;
        let bit_offset = writer.id();
        writer.op(
            OP_BITWISE_AND,
            &[self.u32_type, bit_offset, args[1], field_mask],
        );
        let width = if scalar {
            let shift16 = self.constant(Ty::U32, 16, offset)?;
            let shifted = writer.id();
            writer.op(
                OP_SHIFT_RIGHT_LOGICAL,
                &[self.u32_type, shifted, args[1], shift16],
            );
            let mask7 = self.constant(Ty::U32, 0x7F, offset)?;
            let id = writer.id();
            writer.op(OP_BITWISE_AND, &[self.u32_type, id, shifted, mask7]);
            id
        } else {
            let id = writer.id();
            writer.op(OP_BITWISE_AND, &[self.u32_type, id, args[2], field_mask]);
            id
        };
        if !signed && !scalar {
            // `v_bfe_u32`: `(src >> offset) & ((1 << width) - 1)` is defined
            // for every 5-bit offset and width, including a field that runs
            // past bit 31; OpBitFieldUExtract is not.
            let shifted = writer.id();
            writer.op(
                OP_SHIFT_RIGHT_LOGICAL,
                &[self.u32_type, shifted, args[0], bit_offset],
            );
            let one_shifted = writer.id();
            writer.op(
                OP_SHIFT_LEFT_LOGICAL,
                &[self.u32_type, one_shifted, self.one, width],
            );
            let mask = writer.id();
            writer.op(OP_I_SUB, &[self.u32_type, mask, one_shifted, self.one]);
            writer.op(OP_BITWISE_AND, &[self.u32_type, op_target, shifted, mask]);
            return Ok(());
        }
        // Signed `v_bfe_i32`/`s_bfe_i32` and 7-bit-width `s_bfe_u32`:
        // when `width == 0`, return 0; otherwise clamp `offset + max(width, 1)`
        // to 32 so both left and right shifts stay strictly in `0..=31`.
        let one = self.constant(Ty::U32, 1, offset)?;
        let c32 = self.constant(Ty::U32, 32, offset)?;
        let width_nz = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.u32_type, width_nz, self.glsl, 41, width, one],
        );
        let raw_end = writer.id();
        writer.op(OP_IADD, &[self.u32_type, raw_end, bit_offset, width_nz]);
        let end = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.u32_type, end, self.glsl, 38, raw_end, c32],
        );
        let left_shift = writer.id();
        writer.op(OP_I_SUB, &[self.u32_type, left_shift, c32, end]);
        let eff_width = writer.id();
        writer.op(OP_I_SUB, &[self.u32_type, eff_width, end, bit_offset]);
        let right_shift = writer.id();
        writer.op(OP_I_SUB, &[self.u32_type, right_shift, c32, eff_width]);
        let top = writer.id();
        writer.op(
            OP_SHIFT_LEFT_LOGICAL,
            &[self.u32_type, top, args[0], left_shift],
        );
        let extracted = writer.id();
        let shr_op = if signed {
            OP_SHIFT_RIGHT_ARITHMETIC
        } else {
            OP_SHIFT_RIGHT_LOGICAL
        };
        writer.op(shr_op, &[self.u32_type, extracted, top, right_shift]);
        let is_zero = writer.id();
        writer.op(OP_I_EQUAL, &[self.bool_type, is_zero, width, self.zero]);
        writer.op(
            OP_SELECT,
            &[self.u32_type, op_target, is_zero, self.zero, extracted],
        );
        Ok(())
    }

    pub(super) fn emit_int_clamp(
        &self,
        writer: &mut Writer,
        name: &'static str,
        args: &[u32],
        op_target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        match name {
            "v_add_nc_u32" => {
                let sum = self.binary(writer, OP_IADD, args[0], args[1]);
                let overflow = self.compare(writer, OP_U_LESS_THAN, sum, args[0]);
                let max = self.constant(Ty::U32, u32::MAX, offset)?;
                writer.op(OP_SELECT, &[self.u32_type, op_target, overflow, max, sum]);
            }
            "v_sub_nc_u32" | "v_subrev_nc_u32" => {
                let diff = self.binary(writer, OP_I_SUB, args[0], args[1]);
                let borrow = self.compare(writer, OP_U_LESS_THAN, args[0], args[1]);
                writer.op(
                    OP_SELECT,
                    &[self.u32_type, op_target, borrow, self.zero, diff],
                );
            }
            "v_add_nc_i32" | "v_sub_nc_i32" => {
                let add = name == "v_add_nc_i32";
                let res = self.binary(
                    writer,
                    if add { OP_IADD } else { OP_I_SUB },
                    args[0],
                    args[1],
                );
                let op_xor = self.binary(writer, OP_BITWISE_XOR, args[0], args[1]);
                let sign_match = if add {
                    self.compare(writer, OP_S_GREATER_THAN_EQUAL, op_xor, self.zero)
                } else {
                    self.compare(writer, OP_S_LESS_THAN, op_xor, self.zero)
                };
                let res_xor = self.binary(writer, OP_BITWISE_XOR, args[0], res);
                let res_diff = self.compare(writer, OP_S_LESS_THAN, res_xor, self.zero);
                let overflow = writer.id();
                writer.op(
                    OP_LOGICAL_AND,
                    &[self.bool_type, overflow, sign_match, res_diff],
                );
                let is_neg = self.compare(writer, OP_S_LESS_THAN, args[0], self.zero);
                let int_min = self.constant(Ty::U32, 0x8000_0000, offset)?;
                let int_max = self.constant(Ty::U32, 0x7FFF_FFFF, offset)?;
                let sat = self.select(writer, self.u32_type, is_neg, int_min, int_max);
                writer.op(OP_SELECT, &[self.u32_type, op_target, overflow, sat, res]);
            }
            _ => unreachable!("checked by caller"),
        }
        Ok(())
    }

    pub(super) fn emit_mul_mad24_clamp(
        &self,
        writer: &mut Writer,
        args: &[u32],
        signed: bool,
        mad: bool,
        op_target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let trunc24 = |writer: &mut Writer, val: u32| -> Result<u32, ShaderError> {
            if signed {
                let c8 = self.constant(Ty::U32, 8, offset)?;
                let up = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, val, c8);
                Ok(self.binary(writer, OP_SHIFT_RIGHT_ARITHMETIC, up, c8))
            } else {
                let mask = self.constant(Ty::U32, MAD24_MASK, offset)?;
                Ok(self.binary(writer, OP_BITWISE_AND, val, mask))
            }
        };
        let left = trunc24(writer, args[0])?;
        let right = trunc24(writer, args[1])?;
        let conv = if signed { OP_S_CONVERT } else { OP_U_CONVERT };
        let l64 = writer.id();
        writer.op(conv, &[self.u64_type, l64, left]);
        let r64 = writer.id();
        writer.op(conv, &[self.u64_type, r64, right]);
        let prod = writer.id();
        writer.op(OP_I_MUL, &[self.u64_type, prod, l64, r64]);
        let sum = if mad {
            let c64 = writer.id();
            writer.op(conv, &[self.u64_type, c64, args[2]]);
            let s = writer.id();
            writer.op(OP_IADD, &[self.u64_type, s, prod, c64]);
            s
        } else {
            prod
        };
        let clamped64 = if signed {
            let min64 = *self.u64_constants.get(&0xFFFF_FFFF_8000_0000).ok_or(
                ShaderError::Unsupported {
                    offset,
                    what: "mad24 clamp",
                },
            )?;
            let max64 = *self.u64_constants.get(&0x0000_0000_7FFF_FFFF).ok_or(
                ShaderError::Unsupported {
                    offset,
                    what: "mad24 clamp",
                },
            )?;
            let lt = self.compare(writer, OP_S_LESS_THAN, sum, min64);
            let lo = self.select(writer, self.u64_type, lt, min64, sum);
            let gt = self.compare(writer, OP_S_GREATER_THAN, lo, max64);
            self.select(writer, self.u64_type, gt, max64, lo)
        } else {
            let max64 = *self.u64_constants.get(&0x0000_0000_FFFF_FFFF).ok_or(
                ShaderError::Unsupported {
                    offset,
                    what: "mad24 clamp",
                },
            )?;
            let gt = self.compare(writer, OP_U_GREATER_THAN, sum, max64);
            self.select(writer, self.u64_type, gt, max64, sum)
        };
        writer.op(OP_U_CONVERT, &[self.u32_type, op_target, clamped64]);
        Ok(())
    }

    pub(super) fn emit_mul_mad24(
        &self,
        writer: &mut Writer,
        args: &[u32],
        signed: bool,
        mad: bool,
        op_target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let trunc24 = |writer: &mut Writer, val: u32| -> Result<u32, ShaderError> {
            if signed {
                let c8 = self.constant(Ty::U32, 8, offset)?;
                let up = writer.id();
                writer.op(OP_SHIFT_LEFT_LOGICAL, &[self.u32_type, up, val, c8]);
                let ext = writer.id();
                writer.op(OP_SHIFT_RIGHT_ARITHMETIC, &[self.u32_type, ext, up, c8]);
                Ok(ext)
            } else {
                let mask = self.constant(Ty::U32, MAD24_MASK, offset)?;
                let masked = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, masked, val, mask]);
                Ok(masked)
            }
        };
        let left = trunc24(writer, args[0])?;
        let right = trunc24(writer, args[1])?;
        if mad {
            let product = writer.id();
            writer.op(OP_I_MUL, &[self.u32_type, product, left, right]);
            writer.op(OP_IADD, &[self.u32_type, op_target, product, args[2]]);
        } else {
            writer.op(OP_I_MUL, &[self.u32_type, op_target, left, right]);
        }
        Ok(())
    }

    pub(in crate::spirv::emit_stage) fn emit_med3_int(
        &self,
        writer: &mut Writer,
        a: u32,
        b: u32,
        c: u32,
        signed: bool,
        op_target: u32,
    ) {
        let (min_op, max_op) = if signed { (39, 42) } else { (38, 41) };
        let lo_ab = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.u32_type, lo_ab, self.glsl, min_op, a, b],
        );
        let hi_ab = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.u32_type, hi_ab, self.glsl, max_op, a, b],
        );
        let min_hic = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.u32_type, min_hic, self.glsl, min_op, hi_ab, c],
        );
        writer.op(
            OP_EXT_INST,
            &[self.u32_type, op_target, self.glsl, max_op, lo_ab, min_hic],
        );
    }

    pub(super) fn emit_logic3(
        &self,
        writer: &mut Writer,
        kind: Logic3Op,
        args: &[u32],
        op_target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let (first_op, first_rhs, second_op) = match kind {
            Logic3Op::AndOr => (OP_BITWISE_AND, args[1], OP_BITWISE_OR),
            Logic3Op::Or3 => (OP_BITWISE_OR, args[1], OP_BITWISE_OR),
            Logic3Op::Xor3 => (OP_BITWISE_XOR, args[1], OP_BITWISE_XOR),
            Logic3Op::LshlOr => {
                let mask = self.constant(Ty::U32, SHIFT_MASK, offset)?;
                let amount = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, amount, args[1], mask]);
                (OP_SHIFT_LEFT_LOGICAL, amount, OP_BITWISE_OR)
            }
            Logic3Op::Xad => (OP_BITWISE_XOR, args[1], OP_IADD),
        };
        let first = writer.id();
        writer.op(first_op, &[self.u32_type, first, args[0], first_rhs]);
        writer.op(second_op, &[self.u32_type, op_target, first, args[2]]);
        Ok(())
    }

    pub(super) fn emit_logic_neg(
        &self,
        writer: &mut Writer,
        kind: LogicNegOp,
        left: u32,
        right: u32,
        op_target: u32,
    ) {
        match kind {
            LogicNegOp::AndN2 | LogicNegOp::OrN2 => {
                let inv = writer.id();
                writer.op(OP_NOT, &[self.u32_type, inv, right]);
                let op = if matches!(kind, LogicNegOp::AndN2) {
                    OP_BITWISE_AND
                } else {
                    OP_BITWISE_OR
                };
                writer.op(op, &[self.u32_type, op_target, left, inv]);
            }
            LogicNegOp::Nand | LogicNegOp::Nor | LogicNegOp::Xnor => {
                let op = match kind {
                    LogicNegOp::Nand => OP_BITWISE_AND,
                    LogicNegOp::Nor => OP_BITWISE_OR,
                    _ => OP_BITWISE_XOR,
                };
                let combined = writer.id();
                writer.op(op, &[self.u32_type, combined, left, right]);
                writer.op(OP_NOT, &[self.u32_type, op_target, combined]);
            }
        }
    }

    pub(super) fn emit_mul_hi24(
        &self,
        writer: &mut Writer,
        left: u32,
        right: u32,
        signed: bool,
        op_target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let trunc24 = |writer: &mut Writer, val: u32| -> Result<u32, ShaderError> {
            if signed {
                let c8 = self.constant(Ty::U32, 8, offset)?;
                let up = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, val, c8);
                Ok(self.binary(writer, OP_SHIFT_RIGHT_ARITHMETIC, up, c8))
            } else {
                let mask = self.constant(Ty::U32, MAD24_MASK, offset)?;
                Ok(self.binary(writer, OP_BITWISE_AND, val, mask))
            }
        };
        let l24 = trunc24(writer, left)?;
        let r24 = trunc24(writer, right)?;
        self.emit_mul_hi(writer, l24, r24, signed, op_target, offset)
    }

    pub(super) fn emit_mul_hi(
        &self,
        writer: &mut Writer,
        left: u32,
        right: u32,
        signed: bool,
        op_target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let conv = if signed { OP_S_CONVERT } else { OP_U_CONVERT };
        let l64 = writer.id();
        writer.op(conv, &[self.u64_type, l64, left]);
        let r64 = writer.id();
        writer.op(conv, &[self.u64_type, r64, right]);
        let prod = writer.id();
        writer.op(OP_IMUL, &[self.u64_type, prod, l64, r64]);
        let shift32 = *self
            .u64_constants
            .get(&32)
            .ok_or(ShaderError::Unsupported {
                offset,
                what: "mul_hi shift",
            })?;
        let hi64 = writer.id();
        writer.op(
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.u64_type, hi64, prod, shift32],
        );
        writer.op(OP_U_CONVERT, &[self.u32_type, op_target, hi64]);
        Ok(())
    }

    pub(in crate::spirv::emit_stage) fn emit_find_bit_msb(
        &self,
        writer: &mut Writer,
        src: u32,
        signed: bool,
        op_target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let ext_op = if signed { 74 } else { 75 };
        let msb = writer.id();
        writer.op(OP_EXT_INST, &[self.u32_type, msb, self.glsl, ext_op, src]);
        let neg_one = self.constant(Ty::U32, u32::MAX, offset)?;
        let c31 = self.constant(Ty::U32, 31, offset)?;
        let is_none = writer.id();
        writer.op(OP_I_EQUAL, &[self.bool_type, is_none, msb, neg_one]);
        let from_top = writer.id();
        writer.op(OP_I_SUB, &[self.u32_type, from_top, c31, msb]);
        writer.op(
            OP_SELECT,
            &[self.u32_type, op_target, is_none, neg_one, from_top],
        );
        Ok(())
    }

    pub(super) fn emit_perm_b32(
        &self,
        writer: &mut Writer,
        s0: u32,
        s1: u32,
        s2: u32,
        op_target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let c = |n: u32| self.constant(Ty::U32, n, offset);
        let c_ff = c(0xFF)?;
        let c_7f = c(0x7F)?;
        let c3 = c(3)?;
        let c4 = c(4)?;
        let c8 = c(8)?;
        let c12 = c(12)?;
        let c13 = c(13)?;
        let c24 = c(24)?;
        let c1 = self.one;
        let c2 = self.constant(Ty::U32, 16, offset)?;
        let c_24_shift = c24;

        let binary = |writer: &mut Writer, op: u32, l: u32, r: u32| {
            let id = writer.id();
            writer.op(op, &[self.u32_type, id, l, r]);
            id
        };
        let select = |writer: &mut Writer, cond: u32, t: u32, f: u32| {
            let id = writer.id();
            writer.op(OP_SELECT, &[self.u32_type, id, cond, t, f]);
            id
        };

        let mut acc = self.zero;
        for byte_idx in 0u32..4 {
            let shifted_sel = if byte_idx == 0 {
                s2
            } else {
                binary(writer, OP_SHIFT_RIGHT_LOGICAL, s2, c(byte_idx * 8)?)
            };
            let sel = binary(writer, OP_BITWISE_AND, shifted_sel, c_ff);

            // 0..7: direct byte from `{s0, s1}` (0..3 in s1, 4..7 in s0).
            let lt_8 = writer.id();
            writer.op(OP_U_LESS_THAN, &[self.bool_type, lt_8, sel, c8]);
            let lt_4 = writer.id();
            writer.op(OP_U_LESS_THAN, &[self.bool_type, lt_4, sel, c4]);
            let pool = select(writer, lt_4, s1, s0);
            let in_dword = binary(writer, OP_BITWISE_AND, sel, c3);
            let byte_shift = binary(writer, OP_SHIFT_LEFT_LOGICAL, in_dword, c3);
            let shifted_pool = binary(writer, OP_SHIFT_RIGHT_LOGICAL, pool, byte_shift);
            let direct_byte = binary(writer, OP_BITWISE_AND, shifted_pool, c_ff);

            // 8..11: sign extension of byte `2 * (sel - 8) + 1`.
            let sign_hi_dword = binary(writer, OP_BITWISE_AND, sel, c(2)?);
            let use_s0 = writer.id();
            writer.op(
                OP_I_NOT_EQUAL,
                &[self.bool_type, use_s0, sign_hi_dword, self.zero],
            );
            let sign_src = select(writer, use_s0, s0, s1);
            let sign_hi_byte = binary(writer, OP_BITWISE_AND, sel, c1);
            let use_byte3 = writer.id();
            writer.op(
                OP_I_NOT_EQUAL,
                &[self.bool_type, use_byte3, sign_hi_byte, self.zero],
            );
            let sign_shift = select(writer, use_byte3, c_24_shift, c8);
            let sign_shifted = binary(writer, OP_SHIFT_RIGHT_LOGICAL, sign_src, sign_shift);
            let sign_byte = binary(writer, OP_BITWISE_AND, sign_shifted, c_ff);
            let is_neg = writer.id();
            writer.op(
                OP_U_GREATER_THAN,
                &[self.bool_type, is_neg, sign_byte, c_7f],
            );
            let ext_byte = select(writer, is_neg, c_ff, self.zero);

            // 12: 0x00, 13..=255: 0xFF.
            let eq_12 = writer.id();
            writer.op(OP_I_EQUAL, &[self.bool_type, eq_12, sel, c12]);
            let lt_12 = writer.id();
            writer.op(OP_U_LESS_THAN, &[self.bool_type, lt_12, sel, c12]);
            let const_byte = select(writer, eq_12, self.zero, c_ff);
            let special_byte = select(writer, lt_12, ext_byte, const_byte);
            let out_byte = select(writer, lt_8, direct_byte, special_byte);

            let placed = if byte_idx == 0 {
                out_byte
            } else {
                binary(writer, OP_SHIFT_LEFT_LOGICAL, out_byte, c(byte_idx * 8)?)
            };
            acc = if byte_idx == 0 {
                placed
            } else {
                binary(writer, OP_BITWISE_OR, acc, placed)
            };
        }
        let _ = (c2, c13);
        writer.op(OP_COPY_OBJECT, &[self.u32_type, op_target, acc]);
        Ok(())
    }

    pub(super) fn emit_align64(
        &self,
        writer: &mut Writer,
        s0: u32,
        s1: u32,
        s2: u32,
        byte: bool,
        op_target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let shift32 = *self
            .u64_constants
            .get(&32)
            .ok_or(ShaderError::Unsupported {
                offset,
                what: "align64 shift",
            })?;
        let s0_64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, s0_64, s0]);
        let hi64 = writer.id();
        writer.op(
            OP_SHIFT_LEFT_LOGICAL,
            &[self.u64_type, hi64, s0_64, shift32],
        );
        let s1_64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, s1_64, s1]);
        let pair = writer.id();
        writer.op(OP_BITWISE_OR, &[self.u64_type, pair, hi64, s1_64]);
        let shift_u32 = if byte {
            let mask3 = self.constant(Ty::U32, 3, offset)?;
            let c8 = self.constant(Ty::U32, 8, offset)?;
            let idx = writer.id();
            writer.op(OP_BITWISE_AND, &[self.u32_type, idx, s2, mask3]);
            let id = writer.id();
            writer.op(OP_I_MUL, &[self.u32_type, id, idx, c8]);
            id
        } else {
            let mask = self.constant(Ty::U32, SHIFT_MASK, offset)?;
            let id = writer.id();
            writer.op(OP_BITWISE_AND, &[self.u32_type, id, s2, mask]);
            id
        };
        let shift64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, shift64, shift_u32]);
        let aligned = writer.id();
        writer.op(
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.u64_type, aligned, pair, shift64],
        );
        writer.op(OP_U_CONVERT, &[self.u32_type, op_target, aligned]);
        Ok(())
    }
}
