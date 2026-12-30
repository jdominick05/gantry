//! `f32` ALU ops: `med3_f32`, revolution trig, `fmac`/`mac`/`fma_mix`, `frexp`, `ldexp`, `cube`.
use super::*;

impl StageEmit<'_> {
    /// `v_med3_f32`: GFX10.3/RDNA2 median of three `f32` values.
    ///
    /// IEEE-754 bits are mapped to an order-preserving `u32` key where
    /// `-0.0 < +0.0` (`neg ? !bits : bits ^ SIGN_BIT`), and NaNs are detected
    /// on the raw bit pattern (`(bits & ABS_MASK) > INF_BITS`) so the ordering
    /// and NaN rule do not depend on `SignedZeroInfNanPreserve` or driver
    /// `FMin`/`FMax` conventions. When any input is NaN, the hardware falls
    /// back to `v_min3_f32` (1 NaN -> min of the two non-NaN inputs, 2 NaNs ->
    /// the non-NaN input, 3 NaNs -> canonical quiet NaN).
    pub(in crate::spirv::emit_stage) fn med3_f32(
        &self,
        writer: &mut Writer,
        a: u32,
        b: u32,
        c: u32,
        target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let abs_mask = self.constant(Ty::U32, ABS_MASK, offset)?;
        let inf_bits = self.constant(Ty::U32, INF_BITS, offset)?;
        let sign_bit = self.constant(Ty::U32, SIGN_BIT, offset)?;
        let qnan_bits = self.constant(Ty::U32, CANONICAL_QNAN, offset)?;

        let unpack = |writer: &mut Writer, val: u32| -> (u32, u32, u32) {
            let bits = writer.id();
            writer.op(OP_BITCAST, &[self.u32_type, bits, val]);
            let abs = writer.id();
            writer.op(OP_BITWISE_AND, &[self.u32_type, abs, bits, abs_mask]);
            let is_nan = writer.id();
            writer.op(OP_U_GREATER_THAN, &[self.bool_type, is_nan, abs, inf_bits]);
            let is_neg = writer.id();
            writer.op(OP_S_LESS_THAN, &[self.bool_type, is_neg, bits, self.zero]);
            let flipped = writer.id();
            writer.op(OP_NOT, &[self.u32_type, flipped, bits]);
            let biased = writer.id();
            writer.op(OP_BITWISE_XOR, &[self.u32_type, biased, bits, sign_bit]);
            let key = writer.id();
            writer.op(OP_SELECT, &[self.u32_type, key, is_neg, flipped, biased]);
            (bits, key, is_nan)
        };

        let select_u32 = |writer: &mut Writer, cond: u32, t: u32, f: u32| {
            let id = writer.id();
            writer.op(OP_SELECT, &[self.u32_type, id, cond, t, f]);
            id
        };

        // Ordered min with NaN-skipping (`nmin(NaN, x) = x`, `-0.0 < +0.0`).
        // The third tuple element tracks whether both inputs were NaN.
        let nmin = |writer: &mut Writer, x: (u32, u32, u32), y: (u32, u32, u32)| {
            let y_lt_x = writer.id();
            writer.op(OP_U_LESS_THAN, &[self.bool_type, y_lt_x, y.1, x.1]);
            let ord_b = select_u32(writer, y_lt_x, y.0, x.0);
            let ord_k = select_u32(writer, y_lt_x, y.1, x.1);
            let b1 = select_u32(writer, y.2, x.0, ord_b);
            let k1 = select_u32(writer, y.2, x.1, ord_k);
            let mb = select_u32(writer, x.2, y.0, b1);
            let mk = select_u32(writer, x.2, y.1, k1);
            let mn = writer.id();
            writer.op(OP_LOGICAL_AND, &[self.bool_type, mn, x.2, y.2]);
            (mb, mk, mn)
        };

        let ua = unpack(writer, a);
        let ub = unpack(writer, b);
        let uc = unpack(writer, c);

        let min_ab_nan = nmin(writer, ua, ub);
        let min3 = nmin(writer, min_ab_nan, uc);
        let nan_result = select_u32(writer, min3.2, qnan_bits, min3.0);

        // Non-NaN median: max(min(a, b), min(max(a, b), c)) under total order.
        let b_lt_a = writer.id();
        writer.op(OP_U_LESS_THAN, &[self.bool_type, b_lt_a, ub.1, ua.1]);
        let lo_ab_b = select_u32(writer, b_lt_a, ub.0, ua.0);
        let lo_ab_k = select_u32(writer, b_lt_a, ub.1, ua.1);
        let hi_ab_b = select_u32(writer, b_lt_a, ua.0, ub.0);
        let hi_ab_k = select_u32(writer, b_lt_a, ua.1, ub.1);

        let c_lt_hi = writer.id();
        writer.op(OP_U_LESS_THAN, &[self.bool_type, c_lt_hi, uc.1, hi_ab_k]);
        let min_hi_c_b = select_u32(writer, c_lt_hi, uc.0, hi_ab_b);
        let min_hi_c_k = select_u32(writer, c_lt_hi, uc.1, hi_ab_k);

        let lo_lt_min = writer.id();
        writer.op(
            OP_U_LESS_THAN,
            &[self.bool_type, lo_lt_min, lo_ab_k, min_hi_c_k],
        );
        let med_b = select_u32(writer, lo_lt_min, min_hi_c_b, lo_ab_b);

        let any_ab = writer.id();
        writer.op(OP_LOGICAL_OR, &[self.bool_type, any_ab, ua.2, ub.2]);
        let any_nan = writer.id();
        writer.op(OP_LOGICAL_OR, &[self.bool_type, any_nan, any_ab, uc.2]);
        let res_bits = select_u32(writer, any_nan, nan_result, med_b);
        writer.op(OP_BITCAST, &[self.f32_type, target, res_bits]);
        Ok(())
    }

    /// `v_sin_f32`/`v_cos_f32`: reduce the revolution count to a quadrant
    /// before scaling it to radians.
    ///
    /// `fract(x)` is exact for a finite f32 (every value at or above 2^23 is
    /// an integer, so a huge operand reduces to zero instead of overflowing
    /// the radians), and `fract(x) * 4` is in `[0, 4)`. Its integer part is
    /// the quadrant and the fraction scales to `[0, pi/2]`, inside Vulkan's
    /// `[-pi, pi]` bound for GLSL `Sin`/`Cos`. The quadrant then selects the
    /// sine or cosine of that angle (negated in the second and third
    /// quadrants), so an exact quarter turn evaluates the function at zero
    /// and produces exactly 0 or 1. A negated zero is rewritten to +0 by its
    /// bit pattern: the ISA gives no sign for an exact half turn, and a
    /// canonical zero keeps the readback device-independent.
    ///
    /// `fract` can round to 1.0 for a tiny negative operand (1 - 2^-26 is not
    /// an f32), which would make the quadrant 4 and fall through the select
    /// to the wrong quadrant's -1 or 0. The quadrant is also taken modulo 4:
    /// a rounded 1.0 becomes quadrant 0 with a zero fraction (0 or 1), and a
    /// value in the last ulp below 1 lands in quadrant 3 with an angle within
    /// an ulp of pi/2. Either way the result is inside the 2^-11 bound.
    pub(in crate::spirv::emit_stage) fn revolution(
        &self,
        writer: &mut Writer,
        id: u32,
        function: u32,
        target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let four = self.constant(Ty::F32, QUADRANTS, offset)?;
        let half_pi = self.constant(Ty::F32, HALF_PI, offset)?;
        let sign_bit = self.constant(Ty::U32, SIGN_BIT, offset)?;
        // GLSL Fract=10 and Floor=8.
        let fraction = writer.id();
        writer.op(OP_EXT_INST, &[self.f32_type, fraction, self.glsl, 10, id]);
        let scaled = writer.id();
        writer.op(OP_FMUL, &[self.f32_type, scaled, fraction, four]);
        let quadrant = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.f32_type, quadrant, self.glsl, 8, scaled],
        );
        // `scaled - floor(scaled)` is in [0, 1) and its radians in [0, pi/2].
        let within = writer.id();
        writer.op(OP_FSUB, &[self.f32_type, within, scaled, quadrant]);
        let angle = writer.id();
        writer.op(OP_FMUL, &[self.f32_type, angle, within, half_pi]);
        // GLSL Sin=13, Cos=14.
        let sin = writer.id();
        writer.op(OP_EXT_INST, &[self.f32_type, sin, self.glsl, 13, angle]);
        let cos = writer.id();
        writer.op(OP_EXT_INST, &[self.f32_type, cos, self.glsl, 14, angle]);
        let neg_sin = writer.id();
        writer.op(127, &[self.f32_type, neg_sin, sin]); // OpFNegate
        let neg_cos = writer.id();
        writer.op(127, &[self.f32_type, neg_cos, cos]);
        // sin(2*pi*r) is s, c, -s, -c in quadrants 0..3; cos is c, -s, -c, s.
        let values = if function == 13 {
            [sin, cos, neg_sin, neg_cos]
        } else {
            [cos, neg_sin, neg_cos, sin]
        };
        let quadrant_index = writer.id();
        writer.op(109, &[self.u32_type, quadrant_index, quadrant]); // OpConvertFToU
        // `fract` may round to 1.0, making the quadrant 4; reduce it modulo 4
        // so the endpoint is quadrant 0 with a zero fraction.
        let three = self.constant(Ty::U32, 3, offset)?;
        let index = writer.id();
        writer.op(
            OP_BITWISE_AND,
            &[self.u32_type, index, quadrant_index, three],
        );
        let mut selected = values[3];
        for (want, value) in [(2u32, values[2]), (1, values[1]), (0, values[0])] {
            let constant = self.constant(Ty::U32, want, offset)?;
            let is = writer.id();
            writer.op(OP_I_EQUAL, &[self.bool_type, is, index, constant]);
            let next = writer.id();
            writer.op(OP_SELECT, &[self.f32_type, next, is, value, selected]);
            selected = next;
        }
        // Canonicalise -0 to +0: an exact half turn negates the sine's zero,
        // and the ISA gives no sign for the result.
        let bits = writer.id();
        writer.op(OP_BITCAST, &[self.u32_type, bits, selected]);
        let neg_zero = writer.id();
        writer.op(OP_I_EQUAL, &[self.bool_type, neg_zero, bits, sign_bit]);
        let canonical = writer.id();
        writer.op(
            OP_SELECT,
            &[self.u32_type, canonical, neg_zero, self.zero, bits],
        );
        writer.op(OP_BITCAST, &[self.f32_type, target, canonical]);
        Ok(())
    }

    pub(in crate::spirv::emit_stage) fn alu_fmac(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        legacy: bool,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let Fields::Valu(value) = &inst.fields else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let Some(Operand::Vector { reg: dst, .. }) = value.dst else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let addend = inst.read(Reg::V(dst)).ok_or(ShaderError::Unsupported {
            offset,
            what: "accumulator",
        })?;
        if !defined.contains(&addend) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "accumulator is not defined",
            });
        }
        let sources = operands(inst);
        if sources.len() < 2 {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let left = self.valu_operand(writer, defined, 0, sources[0], Ty::F32, inst)?;
        let right = self.valu_operand(writer, defined, 1, sources[1], Ty::F32, inst)?;
        let addend_slot = self.slot(addend, offset)?;
        let addend_ty = self.ty(addend);
        let old_u32 = if value
            .sdwa
            .is_some_and(|sdwa| sdwa.dst_sel != 6 && sdwa.dst_unused == 2)
        {
            Some(self.coerce(writer, addend_slot, addend_ty, Ty::U32))
        } else {
            None
        };
        let addend = self.coerce(writer, addend_slot, addend_ty, Ty::F32);
        let Some(&(_, result)) = inst.writes.first() else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let dst = self.slot(result, offset)?;
        let target = if self.uses_exec { writer.id() } else { dst };
        let has_post =
            value.omod != 0 || value.clamp || value.sdwa.is_some_and(|sdwa| sdwa.dst_sel != 6);
        let op_target = if has_post { writer.id() } else { target };
        if legacy {
            self.emit_legacy_fma(writer, left, right, addend, op_target, offset)?;
        } else {
            writer.op(
                OP_EXT_INST,
                &[self.f32_type, op_target, self.glsl, 50, left, right, addend],
            );
        }
        self.apply_valu_post(writer, op_target, Ty::F32, value, old_u32, target, offset)?;
        self.finish_vector(writer, defined, inst, result, target, Ty::F32)?;
        Ok(())
    }

    pub(in crate::spirv::emit_stage) fn alu_mac(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        // The legacy VOP2 multiply-add: denormals flushed and the
        // product rounded before the add, unlike `v_fmac_f32`'s
        // single-rounding GLSL Fma.
        let Fields::Valu(value) = &inst.fields else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let Some(Operand::Vector { reg: dst, .. }) = value.dst else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let addend = inst.read(Reg::V(dst)).ok_or(ShaderError::Unsupported {
            offset,
            what: "accumulator",
        })?;
        if !defined.contains(&addend) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "accumulator is not defined",
            });
        }
        let sources = operands(inst);
        if sources.len() < 2 {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let left = self.valu_operand(writer, defined, 0, sources[0], Ty::F32, inst)?;
        let right = self.valu_operand(writer, defined, 1, sources[1], Ty::F32, inst)?;
        let addend_slot = self.slot(addend, offset)?;
        let addend_ty = self.ty(addend);
        let old_u32 = if value
            .sdwa
            .is_some_and(|sdwa| sdwa.dst_sel != 6 && sdwa.dst_unused == 2)
        {
            Some(self.coerce(writer, addend_slot, addend_ty, Ty::U32))
        } else {
            None
        };
        let addend = self.coerce(writer, addend_slot, addend_ty, Ty::F32);
        let Some(&(_, result)) = inst.writes.first() else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let Some(&(Some(product), sum)) = self.legacy_mads.get(&site) else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "legacy mad ids",
            });
        };
        let dst = self.slot(result, offset)?;
        let target = if self.uses_exec { writer.id() } else { dst };
        let has_post =
            value.omod != 0 || value.clamp || value.sdwa.is_some_and(|sdwa| sdwa.dst_sel != 6);
        let op_target = if has_post { writer.id() } else { target };
        self.legacy_mad(writer, left, right, addend, product, sum, op_target, offset)?;
        self.apply_valu_post(writer, op_target, Ty::F32, value, old_u32, target, offset)?;
        self.finish_vector(writer, defined, inst, result, target, Ty::F32)?;
        Ok(())
    }

    pub(in crate::spirv::emit_stage) fn alu_fma_mix(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        // VOP3P mix: each source is either an f32 value or one 16-bit
        // half of its dword (`opsel_hi` marks the f16 form, `opsel`
        // picks the half). The width model stays local: the source
        // field names a whole dword, and only this arm splits it.
        let Fields::Valu(value) = &inst.fields else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if value.src.len() < 3 {
            return Err(ShaderError::Unsupported {
                offset,
                what: "mix sources",
            });
        }
        let mut args = Vec::with_capacity(3);
        for (i, &source) in value.src.iter().take(3).enumerate() {
            let half = value.opsel_hi >> i & 1 != 0;
            let high = value.opsel >> i & 1 != 0;
            let operand = if half {
                let bits = self.src_half(writer, defined, inst, i, high)?;
                self.half_to_f32(writer, bits, false, offset)?
            } else {
                // For an f32 source the half-select bit is not a
                // defined operand form; refuse it instead of guessing
                // what the hardware does with it.
                if high {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "mix f32 half select",
                    });
                }
                self.operand(writer, defined, source, Ty::F32, inst)?
            };
            // In a mix the ISA's high negate bit is an absolute value
            // and the low one a sign flip: `-abs(x)`.
            let operand = if value.neg_hi >> i & 1 != 0 {
                let abs = writer.id();
                // GLSL FAbs=4.
                writer.op(OP_EXT_INST, &[self.f32_type, abs, self.glsl, 4, operand]);
                abs
            } else {
                operand
            };
            let operand = if value.neg >> i & 1 != 0 {
                let neg = writer.id();
                writer.op(127, &[self.f32_type, neg, operand]);
                neg
            } else {
                operand
            };
            args.push(operand);
        }
        let Some(&(reg, result)) = inst.writes.iter().find(|(reg, _)| *reg != Reg::Scc) else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if is_exec_reg(reg) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        let dst = self.slot(result, offset)?;
        let target = if matches!(reg, Reg::V(_)) && self.uses_exec {
            writer.id()
        } else {
            dst
        };
        let op_target = if value.omod != 0 || value.clamp {
            writer.id()
        } else {
            target
        };
        // The mixing is done; the arithmetic is one fused multiply-add
        // (GLSL Fma=50), as the hardware rounds it.
        writer.op(
            OP_EXT_INST,
            &[
                self.f32_type,
                op_target,
                self.glsl,
                50,
                args[0],
                args[1],
                args[2],
            ],
        );
        self.apply_valu_post(writer, op_target, Ty::F32, value, None, target, offset)?;
        self.finish_vector_pc_safe(writer, defined, inst, result, target, Ty::F32)?;
        Ok(())
    }

    pub(super) fn frexp_parts(
        &self,
        writer: &mut Writer,
        val_f32: u32,
        offset: usize,
    ) -> Result<(u32, u32), ShaderError> {
        let c = |n: u32| self.constant(Ty::U32, n, offset);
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

        let bits = writer.id();
        writer.op(OP_BITCAST, &[self.u32_type, bits, val_f32]);
        let sign = binary(writer, OP_BITWISE_AND, bits, c(SIGN_BIT)?);
        let abs = binary(writer, OP_BITWISE_AND, bits, c(ABS_MASK)?);
        let is_zero = writer.id();
        writer.op(OP_I_EQUAL, &[self.bool_type, is_zero, abs, self.zero]);
        let is_special = writer.id();
        writer.op(
            OP_U_GREATER_THAN_EQUAL,
            &[self.bool_type, is_special, abs, c(INF_BITS)?],
        );
        let keep_orig = writer.id();
        writer.op(
            OP_LOGICAL_OR,
            &[self.bool_type, keep_orig, is_zero, is_special],
        );
        let is_sub = writer.id();
        writer.op(
            OP_U_LESS_THAN,
            &[self.bool_type, is_sub, abs, c(0x0080_0000)?],
        );

        // Normal path.
        let norm_kept = binary(writer, OP_BITWISE_AND, bits, c(0x807F_FFFF)?);
        let norm_mant = binary(writer, OP_BITWISE_OR, norm_kept, c(0x3F00_0000)?);
        let norm_e = binary(writer, OP_SHIFT_RIGHT_LOGICAL, abs, c(23)?);
        let norm_exp = binary(writer, OP_I_SUB, norm_e, c(126)?);

        // Subnormal path: `msb` of `max(abs & 0x7FFFFF, 1)` is always in `0..=22`.
        let sub_low = binary(writer, OP_BITWISE_AND, abs, c(0x007F_FFFF)?);
        let sub_nz = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.u32_type, sub_nz, self.glsl, 41, sub_low, self.one],
        );
        let msb = writer.id();
        writer.op(OP_EXT_INST, &[self.u32_type, msb, self.glsl, 75, sub_nz]);
        let shift = binary(writer, OP_I_SUB, c(23)?, msb);
        let sub_shifted = binary(writer, OP_SHIFT_LEFT_LOGICAL, abs, shift);
        let sub_m23 = binary(writer, OP_BITWISE_AND, sub_shifted, c(0x007F_FFFF)?);
        let sub_with_exp = binary(writer, OP_BITWISE_OR, sub_m23, c(0x3F00_0000)?);
        let sub_mant = binary(writer, OP_BITWISE_OR, sign, sub_with_exp);
        let sub_exp = binary(writer, OP_I_SUB, msb, c(148)?);

        let fin_mant = select(writer, is_sub, sub_mant, norm_mant);
        let fin_exp = select(writer, is_sub, sub_exp, norm_exp);
        let res_mant_bits = select(writer, keep_orig, bits, fin_mant);
        let res_exp = select(writer, keep_orig, self.zero, fin_exp);
        let res_mant = writer.id();
        writer.op(OP_BITCAST, &[self.f32_type, res_mant, res_mant_bits]);
        Ok((res_mant, res_exp))
    }

    pub(super) fn emit_ldexp_f32(
        &self,
        writer: &mut Writer,
        val_f32: u32,
        exp_i32: u32,
        op_target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let c = |n: u32| self.constant(Ty::U32, n, offset);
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

        let bits = writer.id();
        writer.op(OP_BITCAST, &[self.u32_type, bits, val_f32]);
        let sign = binary(writer, OP_BITWISE_AND, bits, c(SIGN_BIT)?);
        let abs = binary(writer, OP_BITWISE_AND, bits, c(ABS_MASK)?);
        let is_zero = writer.id();
        writer.op(OP_I_EQUAL, &[self.bool_type, is_zero, abs, self.zero]);
        let is_special = writer.id();
        writer.op(
            OP_U_GREATER_THAN_EQUAL,
            &[self.bool_type, is_special, abs, c(INF_BITS)?],
        );
        let keep_orig = writer.id();
        writer.op(
            OP_LOGICAL_OR,
            &[self.bool_type, keep_orig, is_zero, is_special],
        );
        let is_sub = writer.id();
        writer.op(
            OP_U_LESS_THAN,
            &[self.bool_type, is_sub, abs, c(0x0080_0000)?],
        );

        // Normal decomposition: `|x| = 1.mant23 * 2^norm_e`.
        let norm_e_n_raw = binary(writer, OP_SHIFT_RIGHT_LOGICAL, abs, c(23)?);
        let norm_e_n = binary(writer, OP_I_SUB, norm_e_n_raw, c(127)?);
        let mant23_n = binary(writer, OP_BITWISE_AND, abs, c(0x007F_FFFF)?);

        // Subnormal decomposition.
        let sub_nz = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.u32_type, sub_nz, self.glsl, 41, mant23_n, c(1)?],
        );
        let msb = writer.id();
        writer.op(OP_EXT_INST, &[self.u32_type, msb, self.glsl, 75, sub_nz]);
        let shift = binary(writer, OP_I_SUB, c(23)?, msb);
        let sub_shifted = binary(writer, OP_SHIFT_LEFT_LOGICAL, abs, shift);
        let mant23_s = binary(writer, OP_BITWISE_AND, sub_shifted, c(0x007F_FFFF)?);
        let norm_e_s = binary(writer, OP_I_SUB, msb, c(149)?);

        let norm_e = select(writer, is_sub, norm_e_s, norm_e_n);
        let mant23 = select(writer, is_sub, mant23_s, mant23_n);

        // Clamp exponent addend to `[-300, 300]` so `new_e` never wraps `i32`.
        let exp_lo = writer.id();
        writer.op(
            OP_EXT_INST,
            &[
                self.u32_type,
                exp_lo,
                self.glsl,
                42,
                exp_i32,
                c((-300i32) as u32)?,
            ],
        );
        let exp_clamped = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.u32_type, exp_clamped, self.glsl, 39, exp_lo, c(300)?],
        );
        let new_e = binary(writer, OP_IADD, norm_e, exp_clamped);

        // Normal output bits.
        let biased_e = binary(writer, OP_IADD, new_e, c(127)?);
        let shifted_e = binary(writer, OP_SHIFT_LEFT_LOGICAL, biased_e, c(23)?);
        let norm_mag = binary(writer, OP_BITWISE_OR, shifted_e, mant23);
        let norm_bits = binary(writer, OP_BITWISE_OR, sign, norm_mag);

        // Subnormal output bits (`-150 <= new_e <= -127` -> `rshift` clamped in `1..=24`).
        let raw_rshift = binary(writer, OP_I_SUB, c((-126i32) as u32)?, new_e);
        let rshift_lo = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.u32_type, rshift_lo, self.glsl, 42, raw_rshift, c(1)?],
        );
        let rshift = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.u32_type, rshift, self.glsl, 39, rshift_lo, c(24)?],
        );
        let mant24 = binary(writer, OP_BITWISE_OR, mant23, c(0x80_0000)?);
        let sub_q = binary(writer, OP_SHIFT_RIGHT_LOGICAL, mant24, rshift);
        let rshift_m1 = binary(writer, OP_I_SUB, rshift, c(1)?);
        let round_bit = binary(writer, OP_SHIFT_LEFT_LOGICAL, c(1)?, rshift_m1);
        let one_sh = binary(writer, OP_SHIFT_LEFT_LOGICAL, c(1)?, rshift);
        let low_mask = binary(writer, OP_I_SUB, one_sh, c(1)?);
        let rem = binary(writer, OP_BITWISE_AND, mant24, low_mask);
        let odd = binary(writer, OP_BITWISE_AND, sub_q, c(1)?);
        let sub_inc = binary(writer, OP_IADD, rem, odd);
        let round_up = writer.id();
        writer.op(
            OP_U_GREATER_THAN,
            &[self.bool_type, round_up, sub_inc, round_bit],
        );
        let sub_p1 = binary(writer, OP_IADD, sub_q, c(1)?);
        let sub_rounded = select(writer, round_up, sub_p1, sub_q);
        let sub_bits = binary(writer, OP_BITWISE_OR, sign, sub_rounded);

        let is_over = writer.id();
        writer.op(
            OP_S_GREATER_THAN_EQUAL,
            &[self.bool_type, is_over, new_e, c(128)?],
        );
        let is_under = writer.id();
        writer.op(
            OP_S_LESS_THAN,
            &[self.bool_type, is_under, new_e, c((-150i32) as u32)?],
        );
        let is_fin_norm = writer.id();
        writer.op(
            OP_S_GREATER_THAN_EQUAL,
            &[self.bool_type, is_fin_norm, new_e, c((-126i32) as u32)?],
        );

        let inf_bits = binary(writer, OP_BITWISE_OR, sign, c(INF_BITS)?);
        let fin = select(writer, is_fin_norm, norm_bits, sub_bits);
        let non_over = select(writer, is_under, sign, fin);
        let scaled_bits = select(writer, is_over, inf_bits, non_over);
        let res_bits = select(writer, keep_orig, bits, scaled_bits);
        writer.op(OP_BITCAST, &[self.f32_type, op_target, res_bits]);
        Ok(())
    }

    pub(super) fn emit_cube(
        &self,
        writer: &mut Writer,
        kind: CubeOp,
        x: u32,
        y: u32,
        z: u32,
        op_target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        const OP_FNEGATE: u32 = 127;
        const GLSL_FABS: u32 = 4;
        let fabs = |writer: &mut Writer, v: u32| {
            let id = writer.id();
            writer.op(OP_EXT_INST, &[self.f32_type, id, self.glsl, GLSL_FABS, v]);
            id
        };
        let ax = fabs(writer, x);
        let ay = fabs(writer, y);
        let az = fabs(writer, z);

        let cmp = |writer: &mut Writer, op: u32, a: u32, b: u32| {
            let id = writer.id();
            writer.op(op, &[self.bool_type, id, a, b]);
            id
        };
        let fneg = |writer: &mut Writer, v: u32| {
            let id = writer.id();
            writer.op(OP_FNEGATE, &[self.f32_type, id, v]);
            id
        };
        let select_f32 = |writer: &mut Writer, cond: u32, t: u32, f: u32| {
            if t == f {
                return t;
            }
            let id = writer.id();
            writer.op(OP_SELECT, &[self.f32_type, id, cond, t, f]);
            id
        };

        let az_ge_ax = cmp(writer, OP_F_ORD_GREATER_THAN_EQUAL, az, ax);
        let az_ge_ay = cmp(writer, OP_F_ORD_GREATER_THAN_EQUAL, az, ay);
        let z_major = cmp(writer, OP_LOGICAL_AND, az_ge_ax, az_ge_ay);
        let y_major = cmp(writer, OP_F_ORD_GREATER_THAN_EQUAL, ay, ax);
        if matches!(kind, CubeOp::Ma) {
            let xy_val = select_f32(writer, y_major, y, x);
            let ma_axis = select_f32(writer, z_major, z, xy_val);
            let two = self.constant(Ty::F32, 2.0f32.to_bits(), offset)?;
            writer.op(OP_FMUL, &[self.f32_type, op_target, two, ma_axis]);
            return Ok(());
        }
        let zero = self.constant(Ty::F32, 0.0f32.to_bits(), offset)?;
        let x_neg = cmp(writer, OP_F_ORD_LESS_THAN, x, zero);
        let y_neg = cmp(writer, OP_F_ORD_LESS_THAN, y, zero);
        let z_neg = cmp(writer, OP_F_ORD_LESS_THAN, z, zero);

        let ((z_lo, z_hi), (y_lo, y_hi), (x_lo, x_hi)) = match kind {
            CubeOp::Id => {
                let c = |v: f32| self.constant(Ty::F32, v.to_bits(), offset);
                ((c(5.0)?, c(4.0)?), (c(3.0)?, c(2.0)?), (c(1.0)?, c(0.0)?))
            }
            CubeOp::Sc => {
                let nx = fneg(writer, x);
                let nz = fneg(writer, z);
                ((nx, x), (x, x), (z, nz))
            }
            CubeOp::Tc => {
                let ny = fneg(writer, y);
                let nz = fneg(writer, z);
                ((ny, ny), (nz, z), (ny, ny))
            }
            CubeOp::Ma => unreachable!(),
        };

        let z_val = select_f32(writer, z_neg, z_lo, z_hi);
        let y_val = select_f32(writer, y_neg, y_lo, y_hi);
        let x_val = select_f32(writer, x_neg, x_lo, x_hi);
        let xy_val = select_f32(writer, y_major, y_val, x_val);
        writer.op(
            OP_SELECT,
            &[self.f32_type, op_target, z_major, z_val, xy_val],
        );
        Ok(())
    }
}
