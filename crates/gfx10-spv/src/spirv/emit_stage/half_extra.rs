//! Extra 16-bit floating-point lowerings: `v_ldexp_f16`, `v_frexp_mant_f16`,
//! `v_frexp_exp_i16_f16`, and `v_cvt_norm_{i16,u16}_f16`.
//!
//! AMD RDNA 2 ISA Reference Guide sections 12.7, 12.8, and 12.19.

use super::*;

const GLSL_SMIN: u32 = 39;
const GLSL_UMAX: u32 = 41;
const GLSL_SMAX: u32 = 42;
const GLSL_FIND_U_MSB: u32 = 75;

impl StageEmit<'_> {
    /// Exact 16-bit IEEE-754 `ldexp(h16, exp_i32)` with RNE subnormal rounding.
    /// `h16` must be masked to 16 bits (`0xFFFF`).
    pub(super) fn f16_ldexp_exact(
        &self,
        writer: &mut Writer,
        h16: u32,
        exp_i32: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let c = |n: u32| self.constant(Ty::U32, n, offset);
        let sign = self.binary(writer, OP_BITWISE_AND, h16, c(0x8000)?);
        let abs = self.binary(writer, OP_BITWISE_AND, h16, c(0x7FFF)?);
        let inf16 = c(0x7C00)?;
        let min_norm16 = c(0x0400)?;
        let mant_mask16 = c(0x03FF)?;

        let is_zero = self.compare(writer, OP_I_EQUAL, abs, self.zero);
        let is_special = self.compare(writer, OP_U_GREATER_THAN_EQUAL, abs, inf16);
        let keep_orig = writer.id();
        writer.op(
            OP_LOGICAL_OR,
            &[self.bool_type, keep_orig, is_zero, is_special],
        );
        let is_sub = self.compare(writer, OP_U_LESS_THAN, abs, min_norm16);

        // Normal decomposition: `|x| = 1.mant10 * 2^norm_e`.
        let norm_e_raw = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, abs, c(10)?);
        let norm_e_n = self.binary(writer, OP_I_SUB, norm_e_raw, c(15)?);
        let mant10_n = self.binary(writer, OP_BITWISE_AND, abs, mant_mask16);

        // Subnormal decomposition: `msb` in `0..=9`.
        let sub_nz = writer.id();
        writer.op(
            OP_EXT_INST,
            &[
                self.u32_type,
                sub_nz,
                self.glsl,
                GLSL_UMAX,
                mant10_n,
                self.one,
            ],
        );
        let msb = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.u32_type, msb, self.glsl, GLSL_FIND_U_MSB, sub_nz],
        );
        let shift = self.binary(writer, OP_I_SUB, c(10)?, msb);
        let sub_shifted = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, abs, shift);
        let mant10_s = self.binary(writer, OP_BITWISE_AND, sub_shifted, mant_mask16);
        let norm_e_s = self.binary(writer, OP_I_SUB, msb, c(24)?);

        let norm_e = self.select(writer, self.u32_type, is_sub, norm_e_s, norm_e_n);
        let mant10 = self.select(writer, self.u32_type, is_sub, mant10_s, mant10_n);

        // Clamp exponent addend to `[-64, 64]` so `new_e` never wraps `i32`.
        let exp_lo = writer.id();
        writer.op(
            OP_EXT_INST,
            &[
                self.u32_type,
                exp_lo,
                self.glsl,
                GLSL_SMAX,
                exp_i32,
                c((-64i32) as u32)?,
            ],
        );
        let exp_clamped = writer.id();
        writer.op(
            OP_EXT_INST,
            &[
                self.u32_type,
                exp_clamped,
                self.glsl,
                GLSL_SMIN,
                exp_lo,
                c(64)?,
            ],
        );
        let new_e = self.binary(writer, OP_IADD, norm_e, exp_clamped);

        // Normal output bits.
        let biased_e = self.binary(writer, OP_IADD, new_e, c(15)?);
        let shifted_e = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, biased_e, c(10)?);
        let norm_mag = self.binary(writer, OP_BITWISE_OR, shifted_e, mant10);
        let norm_bits = self.binary(writer, OP_BITWISE_OR, sign, norm_mag);

        // Subnormal output bits (`-25 <= new_e <= -15` -> `rshift` in `1..=11`).
        let raw_rshift = self.binary(writer, OP_I_SUB, c((-14i32) as u32)?, new_e);
        let rshift_lo = writer.id();
        writer.op(
            OP_EXT_INST,
            &[
                self.u32_type,
                rshift_lo,
                self.glsl,
                GLSL_SMAX,
                raw_rshift,
                self.one,
            ],
        );
        let rshift = writer.id();
        writer.op(
            OP_EXT_INST,
            &[
                self.u32_type,
                rshift,
                self.glsl,
                GLSL_SMIN,
                rshift_lo,
                c(11)?,
            ],
        );
        let mant11 = self.binary(writer, OP_BITWISE_OR, mant10, min_norm16);
        let sub_q = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, mant11, rshift);
        let rshift_m1 = self.binary(writer, OP_I_SUB, rshift, self.one);
        let round_bit = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, self.one, rshift_m1);
        let one_sh = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, self.one, rshift);
        let low_mask = self.binary(writer, OP_I_SUB, one_sh, self.one);
        let rem = self.binary(writer, OP_BITWISE_AND, mant11, low_mask);
        let odd = self.binary(writer, OP_BITWISE_AND, sub_q, self.one);
        let sub_inc = self.binary(writer, OP_IADD, rem, odd);
        let round_up = self.compare(writer, OP_U_GREATER_THAN, sub_inc, round_bit);
        let sub_p1 = self.binary(writer, OP_IADD, sub_q, self.one);
        let sub_rounded = self.select(writer, self.u32_type, round_up, sub_p1, sub_q);
        let sub_bits = self.binary(writer, OP_BITWISE_OR, sign, sub_rounded);

        let is_over = self.compare(writer, OP_S_GREATER_THAN_EQUAL, new_e, c(16)?);
        let is_under = self.compare(writer, OP_S_LESS_THAN, new_e, c((-25i32) as u32)?);
        let is_fin_norm = self.compare(writer, OP_S_GREATER_THAN_EQUAL, new_e, c((-14i32) as u32)?);

        let signed_inf = self.binary(writer, OP_BITWISE_OR, sign, inf16);
        let fin = self.select(writer, self.u32_type, is_fin_norm, norm_bits, sub_bits);
        let non_over = self.select(writer, self.u32_type, is_under, sign, fin);
        let scaled = self.select(writer, self.u32_type, is_over, signed_inf, non_over);
        Ok(self.select(writer, self.u32_type, keep_orig, h16, scaled))
    }

    /// Exact 16-bit IEEE-754 `frexp(h16)` returning `(mant_f16, exp_i16_masked)`.
    /// `h16` must be masked to 16 bits (`0xFFFF`).
    pub(super) fn frexp_parts_f16(
        &self,
        writer: &mut Writer,
        h16: u32,
        offset: usize,
    ) -> Result<(u32, u32), ShaderError> {
        let c = |n: u32| self.constant(Ty::U32, n, offset);
        let sign = self.binary(writer, OP_BITWISE_AND, h16, c(0x8000)?);
        let abs = self.binary(writer, OP_BITWISE_AND, h16, c(0x7FFF)?);
        let is_zero = self.compare(writer, OP_I_EQUAL, abs, self.zero);
        let is_special = self.compare(writer, OP_U_GREATER_THAN_EQUAL, abs, c(0x7C00)?);
        let keep_orig = writer.id();
        writer.op(
            OP_LOGICAL_OR,
            &[self.bool_type, keep_orig, is_zero, is_special],
        );
        let is_sub = self.compare(writer, OP_U_LESS_THAN, abs, c(0x0400)?);

        // Normal path.
        let norm_kept = self.binary(writer, OP_BITWISE_AND, h16, c(0x83FF)?);
        let norm_mant = self.binary(writer, OP_BITWISE_OR, norm_kept, c(0x3800)?);
        let norm_e = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, abs, c(10)?);
        let norm_exp = self.binary(writer, OP_I_SUB, norm_e, c(14)?);

        // Subnormal path: `msb` in `0..=9`.
        let sub_low = self.binary(writer, OP_BITWISE_AND, abs, c(0x03FF)?);
        let sub_nz = writer.id();
        writer.op(
            OP_EXT_INST,
            &[
                self.u32_type,
                sub_nz,
                self.glsl,
                GLSL_UMAX,
                sub_low,
                self.one,
            ],
        );
        let msb = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.u32_type, msb, self.glsl, GLSL_FIND_U_MSB, sub_nz],
        );
        let shift = self.binary(writer, OP_I_SUB, c(10)?, msb);
        let sub_shifted = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, abs, shift);
        let sub_m10 = self.binary(writer, OP_BITWISE_AND, sub_shifted, c(0x03FF)?);
        let sub_with_exp = self.binary(writer, OP_BITWISE_OR, sub_m10, c(0x3800)?);
        let sub_mant = self.binary(writer, OP_BITWISE_OR, sign, sub_with_exp);
        let sub_exp = self.binary(writer, OP_I_SUB, msb, c(23)?);

        let fin_mant = self.select(writer, self.u32_type, is_sub, sub_mant, norm_mant);
        let fin_exp = self.select(writer, self.u32_type, is_sub, sub_exp, norm_exp);
        let res_mant = self.select(writer, self.u32_type, keep_orig, h16, fin_mant);
        let res_exp_raw = self.select(writer, self.u32_type, keep_orig, self.zero, fin_exp);
        let res_exp = self.mask16(writer, res_exp_raw, offset)?;
        Ok((res_mant, res_exp))
    }
}
