//! 64-bit floating-point class, `frexp`, and `ldexp` lowering.
//!
//! AMD RDNA 2 ISA Reference Guide sections 12.8, 12.9, and 12.12:
//! - `v_cmp[x]_class_f64` (VOPC 0x0a8 / 0x0b8)
//! - `v_frexp_exp_i32_f64` (VOP1 0x03c) and `v_frexp_mant_f64` (VOP1 0x03d)
//! - `v_ldexp_f64` (VOP3 0x168)

use super::*;

const GLSL_SMIN: u32 = 39;
const GLSL_UMAX: u32 = 41;
const GLSL_SMAX: u32 = 42;
const GLSL_FIND_U_MSB: u32 = 75;

pub(super) const F64_CLASS_U32S: [u32; 13] = [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    0x7FF0_0000,
    0x000F_FFFF,
    0x0008_0000,
];

pub(super) const F64_FREXP_U32S: [u32; 5] = [32, 52, 1022, 1073, 0];

pub(super) const F64_FREXP_U64S: [u64; 7] = [
    0,
    32,
    52,
    0x8000_0000_0000_0000,
    0x7FFF_FFFF_FFFF_FFFF,
    0x7FF0_0000_0000_0000,
    0x0010_0000_0000_0000,
];

pub(super) const F64_FREXP_EXTRA_U64S: [u64; 3] = [
    0x800F_FFFF_FFFF_FFFF,
    0x3FE0_0000_0000_0000,
    0x000F_FFFF_FFFF_FFFF,
];

pub(super) const F64_LDEXP_U32S: [u32; 12] = [
    1,
    32,
    52,
    53,
    1023,
    1024,
    1074,
    (-1022i32) as u32,
    (-1075i32) as u32,
    (-2200i32) as u32,
    2200,
    0,
];

pub(super) const F64_LDEXP_U64S: [u64; 9] = [
    0,
    1,
    32,
    52,
    0x8000_0000_0000_0000,
    0x7FFF_FFFF_FFFF_FFFF,
    0x7FF0_0000_0000_0000,
    0x0010_0000_0000_0000,
    0x000F_FFFF_FFFF_FFFF,
];

impl StageEmit<'_> {
    fn f64_u64(&self, bits: u64, offset: usize) -> Result<u32, ShaderError> {
        self.u64_constants
            .get(&bits)
            .copied()
            .ok_or(ShaderError::Unsupported {
                offset,
                what: "f64 constant",
            })
    }

    fn u64_bin(&self, writer: &mut Writer, op: u32, l: u32, r: u32) -> u32 {
        let id = writer.id();
        writer.op(op, &[self.u64_type, id, l, r]);
        id
    }

    fn u64_sel(&self, writer: &mut Writer, cond: u32, t: u32, f: u32) -> u32 {
        let id = writer.id();
        writer.op(OP_SELECT, &[self.u64_type, id, cond, t, f]);
        id
    }

    /// Extract the 64-bit bit pattern of an `f64` SSA value as `(u64_bits, lo_u32, hi_u32)`.
    fn unpack_f64_bits(
        &self,
        writer: &mut Writer,
        val_f64: u32,
        offset: usize,
    ) -> Result<(u32, u32, u32), ShaderError> {
        let uvec2_ty = self.uvec2_type.ok_or(ShaderError::Unsupported {
            offset,
            what: "f64 uvec2",
        })?;
        let vec = writer.id();
        writer.op(OP_BITCAST, &[uvec2_ty, vec, val_f64]);
        let lo = writer.id();
        writer.op(OP_COMPOSITE_EXTRACT, &[self.u32_type, lo, vec, 0]);
        let hi = writer.id();
        writer.op(OP_COMPOSITE_EXTRACT, &[self.u32_type, hi, vec, 1]);
        let shift32 = self.f64_u64(32, offset)?;
        let lo64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, lo64, lo]);
        let hi64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, hi64, hi]);
        let hi_sh = self.u64_bin(writer, OP_SHIFT_LEFT_LOGICAL, hi64, shift32);
        let bits64 = self.u64_bin(writer, OP_BITWISE_OR, hi_sh, lo64);
        Ok((bits64, lo, hi))
    }

    /// Pack a `u64` bit pattern back into `f64` via `uvec2` so the interpreter
    /// and every SPIR-V consumer only see `uvec2 <-> f64` bitcasts.
    fn pack_f64_bits(
        &self,
        writer: &mut Writer,
        bits64: u32,
        f64_ty: u32,
        target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let uvec2_ty = self.uvec2_type.ok_or(ShaderError::Unsupported {
            offset,
            what: "f64 uvec2",
        })?;
        let shift32 = self.f64_u64(32, offset)?;
        let lo = writer.id();
        writer.op(OP_U_CONVERT, &[self.u32_type, lo, bits64]);
        let hi64 = self.u64_bin(writer, OP_SHIFT_RIGHT_LOGICAL, bits64, shift32);
        let hi = writer.id();
        writer.op(OP_U_CONVERT, &[self.u32_type, hi, hi64]);
        let vec = writer.id();
        writer.op(OP_COMPOSITE_CONSTRUCT, &[uvec2_ty, vec, lo, hi]);
        writer.op(OP_BITCAST, &[f64_ty, target, vec]);
        Ok(())
    }

    /// Highest set bit index (`0..=51`) of a nonzero 52-bit subnormal mantissa
    /// split into `(lo, hi_mant)` 32-bit words.
    fn subnormal_f64_msb(
        &self,
        writer: &mut Writer,
        lo: u32,
        hi_mant: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let lo_safe = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.u32_type, lo_safe, self.glsl, GLSL_UMAX, lo, self.one],
        );
        let hi_safe = writer.id();
        writer.op(
            OP_EXT_INST,
            &[
                self.u32_type,
                hi_safe,
                self.glsl,
                GLSL_UMAX,
                hi_mant,
                self.one,
            ],
        );
        let msb_lo = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.u32_type, msb_lo, self.glsl, GLSL_FIND_U_MSB, lo_safe],
        );
        let msb_hi_raw = writer.id();
        writer.op(
            OP_EXT_INST,
            &[
                self.u32_type,
                msb_hi_raw,
                self.glsl,
                GLSL_FIND_U_MSB,
                hi_safe,
            ],
        );
        let c32 = self.constant(Ty::U32, 32, offset)?;
        let msb_hi = self.binary(writer, OP_IADD, msb_hi_raw, c32);
        let hi_nz = self.compare(writer, OP_I_NOT_EQUAL, hi_mant, self.zero);
        Ok(self.select(writer, self.u32_type, hi_nz, msb_hi, msb_lo))
    }

    /// `v_cmp[x]_class_f64` (AMD RDNA 2 section 12.9).
    pub(super) fn cmp_class_f64(
        &self,
        writer: &mut Writer,
        float64_id: u32,
        mask_id: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let uvec2_ty = self.uvec2_type.ok_or(ShaderError::Unsupported {
            offset,
            what: "v_cmp_class_f64",
        })?;
        let vec = writer.id();
        writer.op(OP_BITCAST, &[uvec2_ty, vec, float64_id]);
        let lo = writer.id();
        writer.op(OP_COMPOSITE_EXTRACT, &[self.u32_type, lo, vec, 0]);
        let hi = writer.id();
        writer.op(OP_COMPOSITE_EXTRACT, &[self.u32_type, hi, vec, 1]);

        let c = |n: u32| self.constant(Ty::U32, n, offset);
        let neg = self.compare(writer, OP_S_LESS_THAN, hi, self.zero);
        let exp_bits = self.binary(writer, OP_BITWISE_AND, hi, c(0x7FF0_0000)?);
        let hi_mant = self.binary(writer, OP_BITWISE_AND, hi, c(0x000F_FFFF)?);
        let mant_or = self.binary(writer, OP_BITWISE_OR, hi_mant, lo);
        let mant_zero = self.compare(writer, OP_I_EQUAL, mant_or, self.zero);
        let exp_zero = self.compare(writer, OP_I_EQUAL, exp_bits, self.zero);
        let exp_all1 = self.compare(writer, OP_I_EQUAL, exp_bits, c(0x7FF0_0000)?);
        let qnan_bit = self.binary(writer, OP_BITWISE_AND, hi, c(0x0008_0000)?);
        let is_qnan = self.compare(writer, OP_I_NOT_EQUAL, qnan_bit, self.zero);

        let bit_norm = self.select(writer, self.u32_type, neg, c(3)?, c(8)?);
        let bit_sub = self.select(writer, self.u32_type, neg, c(4)?, c(7)?);
        let bit_zero = self.select(writer, self.u32_type, neg, c(5)?, c(6)?);
        let bit_inf = self.select(writer, self.u32_type, neg, c(2)?, c(9)?);
        let bit_nan = self.select(writer, self.u32_type, is_qnan, c(1)?, self.zero);

        let small = self.select(writer, self.u32_type, mant_zero, bit_zero, bit_sub);
        let finite = self.select(writer, self.u32_type, exp_zero, small, bit_norm);
        let non_finite = self.select(writer, self.u32_type, mant_zero, bit_inf, bit_nan);
        let class_bit = self.select(writer, self.u32_type, exp_all1, non_finite, finite);

        let shifted = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, mask_id, class_bit);
        let masked = self.binary(writer, OP_BITWISE_AND, shifted, c(1)?);
        Ok(self.compare(writer, OP_I_NOT_EQUAL, masked, self.zero))
    }

    /// `v_frexp_mant_f64` and `v_frexp_exp_i32_f64` (AMD RDNA 2 section 12.8).
    /// Returns `(mant_f64, exp_i32)`.
    pub(super) fn frexp_parts_f64(
        &self,
        writer: &mut Writer,
        val_f64: u32,
        f64_ty: u32,
        offset: usize,
    ) -> Result<(u32, u32), ShaderError> {
        let c = |n: u32| self.constant(Ty::U32, n, offset);
        let c64 = |bits: u64| self.f64_u64(bits, offset);
        let (bits64, lo, hi) = self.unpack_f64_bits(writer, val_f64, offset)?;
        let zero64 = c64(0)?;
        let sign64 = self.u64_bin(writer, OP_BITWISE_AND, bits64, c64(0x8000_0000_0000_0000)?);
        let abs64 = self.u64_bin(writer, OP_BITWISE_AND, bits64, c64(0x7FFF_FFFF_FFFF_FFFF)?);
        let is_zero = self.compare(writer, OP_I_EQUAL, abs64, zero64);
        let is_special = self.compare(
            writer,
            OP_U_GREATER_THAN_EQUAL,
            abs64,
            c64(0x7FF0_0000_0000_0000)?,
        );
        let keep_orig = writer.id();
        writer.op(
            OP_LOGICAL_OR,
            &[self.bool_type, keep_orig, is_zero, is_special],
        );
        let is_sub = self.compare(writer, OP_U_LESS_THAN, abs64, c64(0x0010_0000_0000_0000)?);

        // Normal path.
        let norm_kept = self.u64_bin(writer, OP_BITWISE_AND, bits64, c64(0x800F_FFFF_FFFF_FFFF)?);
        let norm_mant = self.u64_bin(
            writer,
            OP_BITWISE_OR,
            norm_kept,
            c64(0x3FE0_0000_0000_0000)?,
        );
        let norm_e64 = self.u64_bin(writer, OP_SHIFT_RIGHT_LOGICAL, abs64, c64(52)?);
        let norm_e32 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u32_type, norm_e32, norm_e64]);
        let norm_exp = self.binary(writer, OP_I_SUB, norm_e32, c(1022)?);

        // Subnormal path: `msb` in `0..=51`.
        let hi_mant_64 = self.u64_bin(writer, OP_BITWISE_AND, abs64, c64(0x000F_FFFF_FFFF_FFFF)?);
        let hi_mant_top = self.u64_bin(writer, OP_SHIFT_RIGHT_LOGICAL, hi_mant_64, c64(32)?);
        let hi_mant = writer.id();
        writer.op(OP_U_CONVERT, &[self.u32_type, hi_mant, hi_mant_top]);
        let _ = hi;
        let msb = self.subnormal_f64_msb(writer, lo, hi_mant, offset)?;
        let shift32 = self.binary(writer, OP_I_SUB, c(52)?, msb);
        let shift64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, shift64, shift32]);
        let sub_shifted = self.u64_bin(writer, OP_SHIFT_LEFT_LOGICAL, abs64, shift64);
        let sub_m52 = self.u64_bin(
            writer,
            OP_BITWISE_AND,
            sub_shifted,
            c64(0x000F_FFFF_FFFF_FFFF)?,
        );
        let sub_with_exp =
            self.u64_bin(writer, OP_BITWISE_OR, sub_m52, c64(0x3FE0_0000_0000_0000)?);
        let sub_mant = self.u64_bin(writer, OP_BITWISE_OR, sign64, sub_with_exp);
        let sub_exp = self.binary(writer, OP_I_SUB, msb, c(1073)?);

        let fin_mant = self.u64_sel(writer, is_sub, sub_mant, norm_mant);
        let fin_exp = self.select(writer, self.u32_type, is_sub, sub_exp, norm_exp);
        let res_mant_bits = self.u64_sel(writer, keep_orig, bits64, fin_mant);
        let res_exp = self.select(writer, self.u32_type, keep_orig, self.zero, fin_exp);
        let res_mant = writer.id();
        self.pack_f64_bits(writer, res_mant_bits, f64_ty, res_mant, offset)?;
        Ok((res_mant, res_exp))
    }

    /// `v_ldexp_f64` (VOP3 0x168, AMD RDNA 2 section 12.12): scale `val_f64`
    /// by `2^exp_i32` with exact RNE rounding for subnormal results.
    pub(super) fn emit_ldexp_f64(
        &self,
        writer: &mut Writer,
        val_f64: u32,
        exp_i32: u32,
        f64_ty: u32,
        target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let c = |n: u32| self.constant(Ty::U32, n, offset);
        let c64 = |bits: u64| self.f64_u64(bits, offset);
        let (bits64, lo, _hi) = self.unpack_f64_bits(writer, val_f64, offset)?;
        let zero64 = c64(0)?;
        let one64 = c64(1)?;
        let sign64 = self.u64_bin(writer, OP_BITWISE_AND, bits64, c64(0x8000_0000_0000_0000)?);
        let abs64 = self.u64_bin(writer, OP_BITWISE_AND, bits64, c64(0x7FFF_FFFF_FFFF_FFFF)?);
        let inf64 = c64(0x7FF0_0000_0000_0000)?;
        let min_norm64 = c64(0x0010_0000_0000_0000)?;
        let mant_mask64 = c64(0x000F_FFFF_FFFF_FFFF)?;

        let is_zero = self.compare(writer, OP_I_EQUAL, abs64, zero64);
        let is_special = self.compare(writer, OP_U_GREATER_THAN_EQUAL, abs64, inf64);
        let keep_orig = writer.id();
        writer.op(
            OP_LOGICAL_OR,
            &[self.bool_type, keep_orig, is_zero, is_special],
        );
        let is_sub = self.compare(writer, OP_U_LESS_THAN, abs64, min_norm64);

        // Normal decomposition.
        let norm_e64 = self.u64_bin(writer, OP_SHIFT_RIGHT_LOGICAL, abs64, c64(52)?);
        let norm_e32_raw = writer.id();
        writer.op(OP_U_CONVERT, &[self.u32_type, norm_e32_raw, norm_e64]);
        let norm_e_n = self.binary(writer, OP_I_SUB, norm_e32_raw, c(1023)?);
        let mant52_n = self.u64_bin(writer, OP_BITWISE_AND, abs64, mant_mask64);

        // Subnormal decomposition.
        let hi_mant_top = self.u64_bin(writer, OP_SHIFT_RIGHT_LOGICAL, mant52_n, c64(32)?);
        let hi_mant = writer.id();
        writer.op(OP_U_CONVERT, &[self.u32_type, hi_mant, hi_mant_top]);
        let msb = self.subnormal_f64_msb(writer, lo, hi_mant, offset)?;
        let shift32 = self.binary(writer, OP_I_SUB, c(52)?, msb);
        let shift64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, shift64, shift32]);
        let sub_shifted = self.u64_bin(writer, OP_SHIFT_LEFT_LOGICAL, abs64, shift64);
        let mant52_s = self.u64_bin(writer, OP_BITWISE_AND, sub_shifted, mant_mask64);
        let norm_e_s = self.binary(writer, OP_I_SUB, msb, c(1074)?);

        let norm_e = self.select(writer, self.u32_type, is_sub, norm_e_s, norm_e_n);
        let mant52 = self.u64_sel(writer, is_sub, mant52_s, mant52_n);

        // Clamp exponent addend to `[-2200, 2200]` so `new_e` never wraps `i32`.
        let exp_lo = writer.id();
        writer.op(
            OP_EXT_INST,
            &[
                self.u32_type,
                exp_lo,
                self.glsl,
                GLSL_SMAX,
                exp_i32,
                c((-2200i32) as u32)?,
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
                c(2200)?,
            ],
        );
        let new_e = self.binary(writer, OP_IADD, norm_e, exp_clamped);

        // Normal output bits.
        let biased_e32 = self.binary(writer, OP_IADD, new_e, c(1023)?);
        let biased_e64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, biased_e64, biased_e32]);
        let shifted_e = self.u64_bin(writer, OP_SHIFT_LEFT_LOGICAL, biased_e64, c64(52)?);
        let norm_mag = self.u64_bin(writer, OP_BITWISE_OR, shifted_e, mant52);
        let norm_bits = self.u64_bin(writer, OP_BITWISE_OR, sign64, norm_mag);

        // Subnormal output bits (`-1075 <= new_e <= -1023` -> `rshift` in `1..=53`).
        let raw_rshift = self.binary(writer, OP_I_SUB, c((-1022i32) as u32)?, new_e);
        let rshift_lo = writer.id();
        writer.op(
            OP_EXT_INST,
            &[
                self.u32_type,
                rshift_lo,
                self.glsl,
                GLSL_SMAX,
                raw_rshift,
                c(1)?,
            ],
        );
        let rshift32 = writer.id();
        writer.op(
            OP_EXT_INST,
            &[
                self.u32_type,
                rshift32,
                self.glsl,
                GLSL_SMIN,
                rshift_lo,
                c(53)?,
            ],
        );
        let rshift64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, rshift64, rshift32]);
        let mant53 = self.u64_bin(writer, OP_BITWISE_OR, mant52, min_norm64);
        let sub_q = self.u64_bin(writer, OP_SHIFT_RIGHT_LOGICAL, mant53, rshift64);
        let rshift_m1 = self.u64_bin(writer, OP_I_SUB, rshift64, one64);
        let round_bit = self.u64_bin(writer, OP_SHIFT_LEFT_LOGICAL, one64, rshift_m1);
        let one_sh = self.u64_bin(writer, OP_SHIFT_LEFT_LOGICAL, one64, rshift64);
        let low_mask = self.u64_bin(writer, OP_I_SUB, one_sh, one64);
        let rem = self.u64_bin(writer, OP_BITWISE_AND, mant53, low_mask);
        let odd = self.u64_bin(writer, OP_BITWISE_AND, sub_q, one64);
        let sub_inc = self.u64_bin(writer, OP_IADD, rem, odd);
        let round_up = self.compare(writer, OP_U_GREATER_THAN, sub_inc, round_bit);
        let sub_p1 = self.u64_bin(writer, OP_IADD, sub_q, one64);
        let sub_rounded = self.u64_sel(writer, round_up, sub_p1, sub_q);
        let sub_bits = self.u64_bin(writer, OP_BITWISE_OR, sign64, sub_rounded);

        let is_over = self.compare(writer, OP_S_GREATER_THAN_EQUAL, new_e, c(1024)?);
        let is_under = self.compare(writer, OP_S_LESS_THAN, new_e, c((-1075i32) as u32)?);
        let is_fin_norm = self.compare(
            writer,
            OP_S_GREATER_THAN_EQUAL,
            new_e,
            c((-1022i32) as u32)?,
        );

        let signed_inf = self.u64_bin(writer, OP_BITWISE_OR, sign64, inf64);
        let fin = self.u64_sel(writer, is_fin_norm, norm_bits, sub_bits);
        let non_over = self.u64_sel(writer, is_under, sign64, fin);
        let scaled_bits = self.u64_sel(writer, is_over, signed_inf, non_over);
        let res_bits = self.u64_sel(writer, keep_orig, bits64, scaled_bits);
        self.pack_f64_bits(writer, res_bits, f64_ty, target, offset)
    }
}
