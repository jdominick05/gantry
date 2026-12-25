//! Float/int saturating and f16/f32/u8 conversion helpers.
use super::*;

impl StageEmit<'_> {
    /// One half of a `v_fma_mix_f32` source, as f32 bits.
    ///
    /// The width model is the ISA's: the VOP3P source field names a whole
    /// dword, and for an f16 operand that dword holds the half `opsel`
    /// selects. SPIR-V's `Float16` capability is not used — it needs the
    /// device's `shaderFloat16` feature, which the host does not enable and
    /// the demos cannot assume — so the 16 bits are converted with integer
    /// operations: the normal path biases the exponent field, a subnormal
    /// mantissa becomes `m * 2^-24`, and infinity/NaN keep the sign. All
    /// 65536 patterns convert exactly; a NaN becomes the canonical quiet NaN.
    pub(in crate::spirv::emit_stage) fn half_to_f32(
        &self,
        writer: &mut Writer,
        source: u32,
        high: bool,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
        const OP_BITWISE_OR: u32 = 197;
        const OP_CONVERT_U_TO_F: u32 = 112;
        let constant = |bits: u32| self.constant(Ty::U32, bits, offset);
        // A binary u32 operation, returning its result id.
        let binary = |writer: &mut Writer, op: u32, left: u32, right: u32| {
            let result = writer.id();
            writer.op(op, &[self.u32_type, result, left, right]);
            result
        };
        let h = if high {
            binary(writer, OP_SHIFT_RIGHT_LOGICAL, source, constant(16)?)
        } else {
            source
        };
        let h = binary(writer, OP_BITWISE_AND, h, constant(0xFFFF)?);
        let sign_field = binary(writer, OP_BITWISE_AND, h, constant(0x8000)?);
        let sign = binary(writer, OP_SHIFT_LEFT_LOGICAL, sign_field, constant(16)?);
        let magnitude = binary(writer, OP_BITWISE_AND, h, constant(0x7FFF)?);
        let mantissa = binary(writer, OP_BITWISE_AND, h, constant(0x3FF)?);
        // The normal path: add the f32/half exponent difference (127 - 15 =
        // 112 = 0x70, so 0x70 << 10 = 0x1C000) to the exponent field and
        // shift the 15-bit magnitude into place.
        let biased = binary(writer, OP_IADD, magnitude, constant(0x1C000)?);
        let shifted = binary(writer, OP_SHIFT_LEFT_LOGICAL, biased, constant(13)?);
        let normal = binary(writer, OP_BITWISE_OR, sign, shifted);
        // The subnormal path: m * 2^-24, exact for every 10-bit mantissa.
        let as_float = writer.id();
        writer.op(OP_CONVERT_U_TO_F, &[self.f32_type, as_float, mantissa]);
        let scale = self.constant(Ty::F32, MIX_SUBNORMAL_SCALE, offset)?;
        let scaled = writer.id();
        writer.op(OP_FMUL, &[self.f32_type, scaled, as_float, scale]);
        let scaled_bits = writer.id();
        writer.op(OP_BITCAST, &[self.u32_type, scaled_bits, scaled]);
        let subnormal = binary(writer, OP_BITWISE_OR, scaled_bits, sign);
        // e == 0 is the zero/subnormal range, e == 31 infinity or NaN.
        let exponent = binary(writer, OP_SHIFT_RIGHT_LOGICAL, magnitude, constant(10)?);
        let zero_exponent = writer.id();
        writer.op(
            OP_I_EQUAL,
            &[self.bool_type, zero_exponent, exponent, self.zero],
        );
        let max_exponent = writer.id();
        writer.op(
            OP_I_EQUAL,
            &[self.bool_type, max_exponent, exponent, constant(31)?],
        );
        let zero_mantissa = writer.id();
        writer.op(
            OP_I_EQUAL,
            &[self.bool_type, zero_mantissa, mantissa, self.zero],
        );
        let infinity = binary(writer, OP_BITWISE_OR, sign, constant(0x7F80_0000)?);
        let nan = binary(writer, OP_BITWISE_OR, sign, constant(0x7FC0_0000)?);
        let special = writer.id();
        writer.op(
            OP_SELECT,
            &[self.u32_type, special, zero_mantissa, infinity, nan],
        );
        let finite = writer.id();
        writer.op(
            OP_SELECT,
            &[self.u32_type, finite, zero_exponent, subnormal, normal],
        );
        let bits = writer.id();
        writer.op(
            OP_SELECT,
            &[self.u32_type, bits, max_exponent, special, finite],
        );
        let result = writer.id();
        writer.op(OP_BITCAST, &[self.f32_type, result, bits]);
        Ok(result)
    }

    pub(super) fn emit_saturate(
        &self,
        writer: &mut Writer,
        result_type: u32,
        input: u32,
        bounds: Saturation,
        op_target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let zero = self.constant(Ty::F32, 0.0f32.to_bits(), offset)?;
        let low = self.constant(Ty::F32, bounds.low.to_bits(), offset)?;
        let high = self.constant(Ty::F32, bounds.high.to_bits(), offset)?;
        let limit = self.constant(Ty::F32, bounds.limit.to_bits(), offset)?;
        let max = self.constant(Ty::U32, bounds.max, offset)?;
        // NaN becomes 0.0 first: GLSL FClamp is undefined for
        // a NaN operand, and the hardware converts NaN to 0.
        let nan = writer.id();
        writer.op(OP_IS_NAN, &[self.bool_type, nan, input]);
        let number = writer.id();
        writer.op(OP_SELECT, &[self.f32_type, number, nan, zero, input]);
        // GLSL FClamp=43, to bounds that convert in range.
        let clamped = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.f32_type, clamped, self.glsl, 43, number, low, high],
        );
        let converted = writer.id();
        writer.op(bounds.convert, &[result_type, converted, clamped]);
        // The top of the range has no f32: from `limit` up the
        // result is `max`, which the conversion cannot produce.
        let over = writer.id();
        writer.op(
            OP_F_ORD_GREATER_THAN_EQUAL,
            &[self.bool_type, over, number, limit],
        );
        writer.op(OP_SELECT, &[result_type, op_target, over, max, converted]);
        Ok(())
    }

    pub(super) fn emit_cvt_pk_u8_f32(
        &self,
        writer: &mut Writer,
        s0: u32,
        s1: u32,
        s2: u32,
        op_target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let f0 = self.constant(Ty::F32, 0.0f32.to_bits(), offset)?;
        let f255 = self.constant(Ty::F32, 255.0f32.to_bits(), offset)?;
        let three = self.constant(Ty::U32, 3, offset)?;
        let u255 = self.constant(Ty::U32, 0xFF, offset)?;
        // NaN becomes 0.0 first: GLSL FClamp is undefined for NaN.
        let is_nan = writer.id();
        writer.op(OP_IS_NAN, &[self.bool_type, is_nan, s0]);
        let num = writer.id();
        writer.op(OP_SELECT, &[self.f32_type, num, is_nan, f0, s0]);
        let clamped = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.f32_type, clamped, self.glsl, 43, num, f0, f255],
        );
        let rounded = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.f32_type, rounded, self.glsl, 2, clamped],
        );
        let byte = writer.id();
        writer.op(TO_U32.convert, &[self.u32_type, byte, rounded]);
        let lane = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, lane, s1, three]);
        let shift = writer.id();
        writer.op(OP_SHIFT_LEFT_LOGICAL, &[self.u32_type, shift, lane, three]);
        let shifted_byte = writer.id();
        writer.op(
            OP_SHIFT_LEFT_LOGICAL,
            &[self.u32_type, shifted_byte, byte, shift],
        );
        let lane_mask = writer.id();
        writer.op(
            OP_SHIFT_LEFT_LOGICAL,
            &[self.u32_type, lane_mask, u255, shift],
        );
        let clear_mask = writer.id();
        writer.op(OP_NOT, &[self.u32_type, clear_mask, lane_mask]);
        let kept = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, kept, s2, clear_mask]);
        writer.op(
            OP_BITWISE_OR,
            &[self.u32_type, op_target, kept, shifted_byte],
        );
        Ok(())
    }

    pub(in crate::spirv::emit_stage) fn apply_f16_abs_neg(
        &self,
        writer: &mut Writer,
        bits: u32,
        abs: bool,
        neg: bool,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        if !abs && !neg {
            return Ok(bits);
        }
        let res = writer.id();
        if abs && neg {
            let sign = self.constant(Ty::U32, 0x8000, offset)?;
            writer.op(OP_BITWISE_OR, &[self.u32_type, res, bits, sign]);
        } else if abs {
            let mask = self.constant(Ty::U32, 0x7FFF, offset)?;
            writer.op(OP_BITWISE_AND, &[self.u32_type, res, bits, mask]);
        } else {
            let sign = self.constant(Ty::U32, 0x8000, offset)?;
            writer.op(OP_BITWISE_XOR, &[self.u32_type, res, bits, sign]);
        }
        Ok(res)
    }

    pub(in crate::spirv::emit_stage) fn f32_to_f16_bits(
        &self,
        writer: &mut Writer,
        val_f32: u32,
        rtz: bool,
        offset: usize,
    ) -> Result<u32, ShaderError> {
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
        let sign_raw = binary(writer, OP_SHIFT_RIGHT_LOGICAL, bits, c(16)?);
        let sign16 = binary(writer, OP_BITWISE_AND, sign_raw, c(0x8000)?);
        let mag = binary(writer, OP_BITWISE_AND, bits, c(ABS_MASK)?);

        // Subnormal path (clamped exponent in `102..=112` keeps `sub_shift` in `14..=24`).
        let exp32 = binary(writer, OP_SHIFT_RIGHT_LOGICAL, mag, c(23)?);
        let exp_lo = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.u32_type, exp_lo, self.glsl, 41, exp32, c(102)?],
        );
        let exp_clamped = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.u32_type, exp_clamped, self.glsl, 38, exp_lo, c(112)?],
        );
        let sub_shift = binary(writer, OP_I_SUB, c(126)?, exp_clamped);
        let mant_raw = binary(writer, OP_BITWISE_AND, mag, c(0x7F_FFFF)?);
        let mant24 = binary(writer, OP_BITWISE_OR, mant_raw, c(0x80_0000)?);
        let sub = binary(writer, OP_SHIFT_RIGHT_LOGICAL, mant24, sub_shift);
        let sub_rounded = if rtz {
            sub
        } else {
            let sub_shift_m1 = binary(writer, OP_I_SUB, sub_shift, self.one);
            let round_bit = binary(writer, OP_SHIFT_LEFT_LOGICAL, self.one, sub_shift_m1);
            let one_sh = binary(writer, OP_SHIFT_LEFT_LOGICAL, self.one, sub_shift);
            let low_mask = binary(writer, OP_I_SUB, one_sh, self.one);
            let rem = binary(writer, OP_BITWISE_AND, mant24, low_mask);
            let odd = binary(writer, OP_BITWISE_AND, sub, self.one);
            let sub_inc = binary(writer, OP_IADD, rem, odd);
            let round_up = writer.id();
            writer.op(
                OP_U_GREATER_THAN,
                &[self.bool_type, round_up, sub_inc, round_bit],
            );
            let sub_p1 = binary(writer, OP_IADD, sub, self.one);
            select(writer, round_up, sub_p1, sub)
        };
        let is_tiny = writer.id();
        writer.op(
            OP_U_LESS_THAN,
            &[self.bool_type, is_tiny, mag, c(0x3300_0000)?],
        );
        let sub_res = select(writer, is_tiny, self.zero, sub_rounded);

        // Normal path (`mag >= 2^-14`).
        let norm_base = binary(writer, OP_I_SUB, mag, c(0x3800_0000)?);
        let norm_res = if rtz {
            binary(writer, OP_SHIFT_RIGHT_LOGICAL, norm_base, c(13)?)
        } else {
            let sh = binary(writer, OP_SHIFT_RIGHT_LOGICAL, mag, c(13)?);
            let odd = binary(writer, OP_BITWISE_AND, sh, self.one);
            let biased = binary(writer, OP_IADD, norm_base, c(0x0FFF)?);
            let rounded = binary(writer, OP_IADD, biased, odd);
            binary(writer, OP_SHIFT_RIGHT_LOGICAL, rounded, c(13)?)
        };
        let is_normal = writer.id();
        writer.op(
            OP_U_GREATER_THAN_EQUAL,
            &[self.bool_type, is_normal, mag, c(0x3880_0000)?],
        );
        let finite_mag = select(writer, is_normal, norm_res, sub_res);

        // Overflow / Inf / NaN (`mag >= 65536.0`).
        let is_nan = writer.id();
        writer.op(
            OP_U_GREATER_THAN,
            &[self.bool_type, is_nan, mag, c(INF_BITS)?],
        );
        let is_inf = writer.id();
        writer.op(OP_I_EQUAL, &[self.bool_type, is_inf, mag, c(INF_BITS)?]);
        let is_overflow = writer.id();
        writer.op(
            OP_U_GREATER_THAN_EQUAL,
            &[self.bool_type, is_overflow, mag, c(0x4780_0000)?],
        );
        let nan_raw = binary(writer, OP_SHIFT_RIGHT_LOGICAL, mag, c(13)?);
        let nan_low = binary(writer, OP_BITWISE_AND, nan_raw, c(0x03FF)?);
        let nan_payload = binary(writer, OP_BITWISE_OR, nan_low, c(0x7E00)?);
        let ov_mag = if rtz { c(0x7BFF)? } else { c(0x7C00)? };
        let non_nan = select(writer, is_inf, c(0x7C00)?, ov_mag);
        let special_mag = select(writer, is_nan, nan_payload, non_nan);
        let mag16 = select(writer, is_overflow, special_mag, finite_mag);

        Ok(binary(writer, OP_BITWISE_OR, sign16, mag16))
    }
}
