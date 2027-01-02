//! Static `tbuffer_{load,store}_format_*`, runtime-format
//! `buffer_{load,store}_format_*`, and `d16` format conversions (RFC 0012).
//!
//! The conversion helper has two functions in the module, `decode` and
//! `encode`, whose format row (class, field width, bit offset and dword) is
//! `u32` arguments. Static `tbuffer_*` passes constants and preserves TV1's
//! exact emission when no packed float code is used; runtime-format
//! `buffer_*_format_*` loads its row from the module's 128-entry `Private`
//! constant table, applies `DST_SEL`, separates unbound resources (`FORMAT == 0`,
//! invalid code, or `TYPE != 0`) from out-of-range accesses (Table 35), and
//! uses §8.1.5 `ADD_TID_ENABLE` and swizzled addressing.
use super::super::typed_buffer::{
    FormatClass, FormatRow, TypedOp, format_row, is_runtime_format, parse_typed_buffer,
    value_has_bit23_zero,
};
use super::*;

const OP_CONVERT_F_TO_U: u32 = 109;
const OP_CONVERT_F_TO_S: u32 = 110;
const OP_CONVERT_S_TO_F: u32 = 111;
const OP_CONVERT_U_TO_F: u32 = 112;
const OP_F_NEGATE: u32 = 127;
const OP_FDIV: u32 = 136;
/// GLSL.std.450 `RoundEven`, `FMin`, `UMin`, `SMin`, `FMax`, `UMax`, `SMax`.
const GLSL_ROUND_EVEN: u32 = 2;
const GLSL_FMIN: u32 = 37;
const GLSL_UMIN: u32 = 38;
const GLSL_SMIN: u32 = 39;
const GLSL_FMAX: u32 = 40;
const GLSL_UMAX: u32 = 41;
const GLSL_SMAX: u32 = 42;

/// The ids of a module's two conversion functions and their types.
#[derive(Clone, Copy)]
pub(super) struct TypedFns {
    decode: u32,
    decode_type: u32,
    encode: u32,
    encode_type: u32,
}

impl TypedFns {
    /// Reserve the ids and write the two function types.
    pub(super) fn reserve(writer: &mut Writer, u32_type: u32) -> Self {
        // decode(dword 0..3, class, bits, shift, dword index) -> u32
        let decode_type = writer.id();
        let mut operands = vec![decode_type, u32_type];
        operands.extend([u32_type; 8]);
        writer.op(OP_TYPE_FUNCTION, &operands);
        // encode(source, class, bits) -> u32
        let encode_type = writer.id();
        let operands = [encode_type, u32_type, u32_type, u32_type, u32_type];
        writer.op(OP_TYPE_FUNCTION, &operands);
        TypedFns {
            decode: writer.id(),
            decode_type,
            encode: writer.id(),
            encode_type,
        }
    }
}

fn is_identity_store_dst_sel(word3: u32, comps: u8) -> bool {
    for i in 0..4u8 {
        let sel = (word3 >> (3 * u32::from(i))) & 7;
        let id_code = 4 + u32::from(i);
        if i < comps {
            if sel != id_code {
                return false;
            }
        } else if sel != 0 && sel != 1 && sel != id_code {
            return false;
        }
    }
    true
}

impl StageEmit<'_> {
    fn k(&self, bits: u32, at: usize) -> Result<u32, ShaderError> {
        self.constant(Ty::U32, bits, at)
    }

    fn kf(&self, value: f32, at: usize) -> Result<u32, ShaderError> {
        self.constant(Ty::F32, value.to_bits(), at)
    }

    /// A conversion between `u32`, `i32` (as `u32` bits) and `f32`.
    fn convert(&self, writer: &mut Writer, op: u32, from: u32) -> u32 {
        let id = writer.id();
        let ty = if op == OP_CONVERT_F_TO_U || op == OP_CONVERT_F_TO_S {
            self.u32_type
        } else {
            self.f32_type
        };
        writer.op(op, &[ty, id, from]);
        id
    }

    fn bitcast(&self, writer: &mut Writer, ty: u32, from: u32) -> u32 {
        let id = writer.id();
        writer.op(OP_BITCAST, &[ty, id, from]);
        id
    }

    pub(super) fn logical_or(&self, writer: &mut Writer, a: u32, b: u32) -> u32 {
        let id = writer.id();
        writer.op(OP_LOGICAL_OR, &[self.bool_type, id, a, b]);
        id
    }

    /// `(1 << bits) - 1`, all ones for a 32-bit field (a shift by 32 is not
    /// defined, so the shift is clamped and the 32-bit case selected).
    fn field_mask(&self, writer: &mut Writer, bits: u32, at: usize) -> Result<u32, ShaderError> {
        let full = self.compare(writer, OP_I_EQUAL, bits, self.k(32, at)?);
        let clamped = self.glsl(writer, self.u32_type, GLSL_UMIN, &[bits, self.k(31, at)?]);
        let bit = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, self.one, clamped);
        let low = self.binary(writer, OP_I_SUB, bit, self.one);
        Ok(self.select(writer, self.u32_type, full, self.k(u32::MAX, at)?, low))
    }

    /// `(1 << (bits - 1)) - 1`: the largest signed value of a `bits` field.
    fn signed_top(&self, writer: &mut Writer, bits: u32) -> u32 {
        let below = self.binary(writer, OP_I_SUB, bits, self.one);
        let bit = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, self.one, below);
        self.binary(writer, OP_I_SUB, bit, self.one)
    }

    /// Define `decode` and `encode`.
    pub(super) fn typed_helpers(
        &self,
        writer: &mut Writer,
        fns: TypedFns,
        packed_float: bool,
    ) -> Result<(), ShaderError> {
        self.typed_decode(writer, fns.decode, fns.decode_type, packed_float)?;
        self.typed_encode(writer, fns.encode, fns.encode_type, packed_float)
    }

    /// `f32` bits to unsigned 11-bit (`e5m6`) or 10-bit (`e5m5`) float,
    /// rounding toward zero (RFC 0012 §6.2): negatives clamp to 0, finite
    /// overflow clamps to `0x7BF`/`0x3DF`, `+inf` -> `0x7C0`/`0x3E0`, NaN ->
    /// `0x7E0`/`0x3F0`.
    fn f32_to_small_float_truncated(
        &self,
        writer: &mut Writer,
        source: u32,
        bits: u32,
        at: usize,
    ) -> Result<u32, ShaderError> {
        let u = self.u32_type;
        let is_f11 = self.compare(writer, OP_I_EQUAL, bits, self.k(11, at)?);
        let abs = self.binary(writer, OP_BITWISE_AND, source, self.k(0x7FFF_FFFF, at)?);
        let sign = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, source, self.k(31, at)?);
        let neg = self.compare(writer, OP_I_NOT_EQUAL, sign, self.zero);
        let inf_bits = self.k(0x7F80_0000, at)?;
        let nan = self.compare(writer, OP_U_GREATER_THAN, abs, inf_bits);
        let inf = self.compare(writer, OP_I_EQUAL, abs, inf_bits);
        let big = self.compare(
            writer,
            OP_U_GREATER_THAN_EQUAL,
            abs,
            self.k(0x4780_0000, at)?,
        );
        let is_normal = self.compare(
            writer,
            OP_U_GREATER_THAN_EQUAL,
            abs,
            self.k(0x3880_0000, at)?,
        );

        let trunc_shift = self.select(writer, u, is_f11, self.k(17, at)?, self.k(18, at)?);
        let rebased = self.binary(writer, OP_I_SUB, abs, self.k(0x3800_0000, at)?);
        let normal = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, rebased, trunc_shift);

        let exp = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, abs, self.k(23, at)?);
        let frac = self.binary(writer, OP_BITWISE_AND, abs, self.k(0x7F_FFFF, at)?);
        let mant = self.binary(writer, OP_BITWISE_OR, frac, self.k(0x80_0000, at)?);
        let bias_base = self.select(writer, u, is_f11, self.k(130, at)?, self.k(131, at)?);
        let raw_shift = self.binary(writer, OP_I_SUB, bias_base, exp);
        let shift = self.glsl(writer, u, GLSL_UMIN, &[raw_shift, self.k(31, at)?]);
        let subnormal = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, mant, shift);

        let max_finite = self.select(writer, u, is_f11, self.k(0x7BF, at)?, self.k(0x3DF, at)?);
        let inf_val = self.select(writer, u, is_f11, self.k(0x7C0, at)?, self.k(0x3E0, at)?);
        let nan_val = self.select(writer, u, is_f11, self.k(0x7E0, at)?, self.k(0x3F0, at)?);

        let finite_mag = self.select(writer, u, is_normal, normal, subnormal);
        let clamped = self.select(writer, u, big, max_finite, finite_mag);
        let fin_or_inf = self.select(writer, u, inf, inf_val, clamped);
        let non_nan = self.select(writer, u, neg, self.zero, fin_or_inf);
        Ok(self.select(writer, u, nan, nan_val, non_nan))
    }

    /// `u32 decode(u32 d0, d1, d2, d3, class, bits, shift, dword)`: the VGPR
    /// bits of the field at bit `shift` of dword `dword` of the texel
    /// (RFC 0012 section 6.1).
    fn typed_decode(
        &self,
        writer: &mut Writer,
        function: u32,
        ty: u32,
        packed_float: bool,
    ) -> Result<(), ShaderError> {
        let fn_control = self.helper_fn_control(HelperClass::Heavy);
        writer.op(OP_FUNCTION, &[self.u32_type, function, fn_control, ty]);
        let mut params = [0u32; 8];
        for param in &mut params {
            *param = writer.id();
            writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, *param]);
        }
        let [d0, d1, d2, d3, class, bits, shift, dword] = params;
        let entry = writer.id();
        writer.op(OP_LABEL, &[entry]);
        let at = 0;
        let u = self.u32_type;
        let is = |writer: &mut Writer, index: u32| -> Result<u32, ShaderError> {
            Ok(self.compare(writer, OP_I_EQUAL, dword, self.k(index, at)?))
        };
        let (is0, is1, is2) = (is(writer, 0)?, is(writer, 1)?, is(writer, 2)?);
        let upper = self.select(writer, u, is2, d2, d3);
        let middle = self.select(writer, u, is1, d1, upper);
        let raw = self.select(writer, u, is0, d0, middle);
        // For all valid field widths (`bits` in 1..=32), `down = 32 - bits` is
        // in 0..=31 and `u32::MAX >> down` equals `(1 << bits) - 1`.
        let down = self.binary(writer, OP_I_SUB, self.k(32, at)?, bits);
        let mask = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, self.k(u32::MAX, at)?, down);
        let moved = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, raw, shift);
        let unsigned = self.binary(writer, OP_BITWISE_AND, moved, mask);
        // The field's top bit moves to bit 31 and is shifted back with its
        // sign: `down - shift` and `down` are both in 0..=31.
        let emit_signed = |writer: &mut Writer| -> u32 {
            let up = self.binary(writer, OP_I_SUB, down, shift);
            let raised = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, raw, up);
            self.binary(writer, OP_SHIFT_RIGHT_ARITHMETIC, raised, down)
        };

        // Wave-uniform structured switch on format class:
        // 0 UNORM, 1 SNORM, 2 USCALED, 3 SSCALED, 4 UINT, 5 SINT, default FLOAT.
        let unorm_blk = writer.id();
        let snorm_blk = writer.id();
        let uscaled_blk = writer.id();
        let sscaled_blk = writer.id();
        let uint_blk = writer.id();
        let sint_blk = writer.id();
        let float_blk = writer.id();
        let merge = writer.id();
        writer.op(OP_SELECTION_MERGE, &[merge, 0]);
        writer.op(
            OP_SWITCH,
            &[
                class,
                float_blk,
                0,
                unorm_blk,
                1,
                snorm_blk,
                2,
                uscaled_blk,
                3,
                sscaled_blk,
                4,
                uint_blk,
                5,
                sint_blk,
            ],
        );

        // UNORM (0): unsigned / mask, always in [+0.0, 1.0].
        writer.op(OP_LABEL, &[unorm_blk]);
        let u_as_float = self.convert(writer, OP_CONVERT_U_TO_F, unsigned);
        let u_divisor = self.convert(writer, OP_CONVERT_U_TO_F, mask);
        let u_quot = writer.id();
        writer.op(OP_FDIV, &[self.f32_type, u_quot, u_as_float, u_divisor]);
        let unorm_val = self.bitcast(writer, u, u_quot);
        writer.op(OP_BRANCH, &[merge]);

        // SNORM (1): signed / (mask >> 1), clamped at -1.0 for the two most
        // negative values.
        writer.op(OP_LABEL, &[snorm_blk]);
        let snorm_signed = emit_signed(writer);
        let s_as_float = self.convert(writer, OP_CONVERT_S_TO_F, snorm_signed);
        let top = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, mask, self.one);
        let s_divisor = self.convert(writer, OP_CONVERT_U_TO_F, top);
        let s_quot = writer.id();
        writer.op(OP_FDIV, &[self.f32_type, s_quot, s_as_float, s_divisor]);
        let floor = self.kf(-1.0, at)?;
        let s_clamped = self.glsl(writer, self.f32_type, GLSL_FMAX, &[s_quot, floor]);
        let snorm_val = self.bitcast(writer, u, s_clamped);
        writer.op(OP_BRANCH, &[merge]);

        // USCALED (2).
        writer.op(OP_LABEL, &[uscaled_blk]);
        let us_float = self.convert(writer, OP_CONVERT_U_TO_F, unsigned);
        let uscaled_val = self.bitcast(writer, u, us_float);
        writer.op(OP_BRANCH, &[merge]);

        // SSCALED (3).
        writer.op(OP_LABEL, &[sscaled_blk]);
        let ss_signed = emit_signed(writer);
        let ss_float = self.convert(writer, OP_CONVERT_S_TO_F, ss_signed);
        let sscaled_val = self.bitcast(writer, u, ss_float);
        writer.op(OP_BRANCH, &[merge]);

        // UINT (4).
        writer.op(OP_LABEL, &[uint_blk]);
        writer.op(OP_BRANCH, &[merge]);

        // SINT (5).
        writer.op(OP_LABEL, &[sint_blk]);
        let sint_val = emit_signed(writer);
        writer.op(OP_BRANCH, &[merge]);

        // FLOAT (6 / default): pass 32-bit floats straight through without
        // evaluating half_to_f32 or packed f11/f10 shifts.
        writer.op(OP_LABEL, &[float_blk]);
        let full = self.compare(writer, OP_I_EQUAL, down, self.zero);
        let flt32_blk = writer.id();
        let flt_narrow_blk = writer.id();
        let flt_merge = writer.id();
        writer.op(OP_SELECTION_MERGE, &[flt_merge, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[full, flt32_blk, flt_narrow_blk]);

        writer.op(OP_LABEL, &[flt32_blk]);
        writer.op(OP_BRANCH, &[flt_merge]);

        writer.op(OP_LABEL, &[flt_narrow_blk]);
        // An 11-bit (`e5m6`) or 10-bit (`e5m5`) float has the exponent of a
        // half and the top of its mantissa: moved up to bit 15 it is that half,
        // exactly.
        let half_bits = if packed_float {
            let is_f11 = self.compare(writer, OP_I_EQUAL, bits, self.k(11, at)?);
            let is_f10 = self.compare(writer, OP_I_EQUAL, bits, self.k(10, at)?);
            let up = self.select(writer, u, is_f10, self.k(5, at)?, self.zero);
            let up = self.select(writer, u, is_f11, self.k(4, at)?, up);
            self.binary(writer, OP_SHIFT_LEFT_LOGICAL, unsigned, up)
        } else {
            unsigned
        };
        let half = self.half_to_f32(writer, half_bits, false, at)?;
        let narrow = self.bitcast(writer, u, half);
        writer.op(OP_BRANCH, &[flt_merge]);

        writer.op(OP_LABEL, &[flt_merge]);
        let float_val = writer.id();
        writer.op(
            OP_PHI,
            &[u, float_val, unsigned, flt32_blk, narrow, flt_narrow_blk],
        );
        writer.op(OP_BRANCH, &[merge]);

        writer.op(OP_LABEL, &[merge]);
        let result = writer.id();
        writer.op(
            OP_PHI,
            &[
                u,
                result,
                unorm_val,
                unorm_blk,
                snorm_val,
                snorm_blk,
                uscaled_val,
                uscaled_blk,
                sscaled_val,
                sscaled_blk,
                unsigned,
                uint_blk,
                sint_val,
                sint_blk,
                float_val,
                flt_merge,
            ],
        );
        writer.op(OP_RETURN_VALUE, &[result]);
        writer.op(OP_FUNCTION_END, &[]);
        Ok(())
    }

    /// `u32 encode(u32 source, class, bits)`: the field one component's VGPR
    /// bits store as, masked to `bits` (RFC 0012 section 6.2).
    fn typed_encode(
        &self,
        writer: &mut Writer,
        function: u32,
        ty: u32,
        packed_float: bool,
    ) -> Result<(), ShaderError> {
        let fn_control = self.helper_fn_control(HelperClass::Heavy);
        writer.op(OP_FUNCTION, &[self.u32_type, function, fn_control, ty]);
        let mut params = [0u32; 3];
        for param in &mut params {
            *param = writer.id();
            writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, *param]);
        }
        let [source, class, bits] = params;
        let entry = writer.id();
        writer.op(OP_LABEL, &[entry]);
        let at = 0;
        let u = self.u32_type;
        let mask = self.field_mask(writer, bits, at)?;
        let emit_nan = |writer: &mut Writer| -> Result<u32, ShaderError> {
            // A NaN is tested on its bits: a driver may assume no NaNs in a
            // float compare.
            let abs = self.binary(writer, OP_BITWISE_AND, source, self.k(0x7FFF_FFFF, at)?);
            Ok(self.compare(writer, OP_U_GREATER_THAN, abs, self.k(0x7F80_0000, at)?))
        };
        let emit_negative = |writer: &mut Writer| -> Result<u32, ShaderError> {
            let sign = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, source, self.k(31, at)?);
            Ok(self.compare(writer, OP_I_NOT_EQUAL, sign, self.zero))
        };

        // Wave-uniform structured switch on format class:
        // 0 UNORM, 1 SNORM, 2 USCALED, 3 SSCALED, 4 UINT, 5 SINT, default FLOAT.
        let unorm_blk = writer.id();
        let snorm_blk = writer.id();
        let uscaled_blk = writer.id();
        let sscaled_blk = writer.id();
        let uint_blk = writer.id();
        let sint_blk = writer.id();
        let float_blk = writer.id();
        let merge = writer.id();
        writer.op(OP_SELECTION_MERGE, &[merge, 0]);
        writer.op(
            OP_SWITCH,
            &[
                class,
                float_blk,
                0,
                unorm_blk,
                1,
                snorm_blk,
                2,
                uscaled_blk,
                3,
                sscaled_blk,
                4,
                uint_blk,
                5,
                sint_blk,
            ],
        );

        // UNORM (0): single normalised_magnitude call; drops NaN and negative.
        writer.op(OP_LABEL, &[unorm_blk]);
        let u_nan = emit_nan(writer)?;
        let u_neg = emit_negative(writer)?;
        let u_mag = self.normalised_magnitude(writer, source, mask, at)?;
        let drop = self.compare(writer, OP_LOGICAL_OR, u_nan, u_neg);
        let unorm_val = self.select(writer, u, drop, self.zero, u_mag);
        writer.op(OP_BRANCH, &[merge]);

        // SNORM (1): single normalised_magnitude call; drops NaN and negates.
        writer.op(OP_LABEL, &[snorm_blk]);
        let s_top = self.signed_top(writer, bits);
        let s_nan = emit_nan(writer)?;
        let s_neg = emit_negative(writer)?;
        let s_mag = self.normalised_magnitude(writer, source, s_top, at)?;
        let negated = self.binary(writer, OP_I_SUB, self.zero, s_mag);
        let signed_value = self.select(writer, u, s_neg, negated, s_mag);
        let signed_value = self.select(writer, u, s_nan, self.zero, signed_value);
        let snorm_val = self.binary(writer, OP_BITWISE_AND, signed_value, mask);
        writer.op(OP_BRANCH, &[merge]);

        // USCALED (2): NaN to 0, clamp to [0, mask], round half to even.
        writer.op(OP_LABEL, &[uscaled_blk]);
        let us_nan = emit_nan(writer)?;
        let us_value = self.bitcast(writer, self.f32_type, source);
        let us_zero = self.kf(0.0, at)?;
        let us_clean = self.select(writer, self.f32_type, us_nan, us_zero, us_value);
        let ceiling = self.convert(writer, OP_CONVERT_U_TO_F, mask);
        let us_above = self.glsl(writer, self.f32_type, GLSL_FMAX, &[us_clean, us_zero]);
        let us_bounded = self.glsl(writer, self.f32_type, GLSL_FMIN, &[us_above, ceiling]);
        let us_rounded = self.glsl(writer, self.f32_type, GLSL_ROUND_EVEN, &[us_bounded]);
        let us_conv = self.convert(writer, OP_CONVERT_F_TO_U, us_rounded);
        let uscaled_val = self.binary(writer, OP_BITWISE_AND, us_conv, mask);
        writer.op(OP_BRANCH, &[merge]);

        // SSCALED (3): NaN to 0, clamp to [-top - 1, top], round half to even.
        writer.op(OP_LABEL, &[sscaled_blk]);
        let ss_top = self.signed_top(writer, bits);
        let ss_nan = emit_nan(writer)?;
        let ss_value = self.bitcast(writer, self.f32_type, source);
        let ss_zero = self.kf(0.0, at)?;
        let ss_clean = self.select(writer, self.f32_type, ss_nan, ss_zero, ss_value);
        let top_float = self.convert(writer, OP_CONVERT_U_TO_F, ss_top);
        let negated_top = writer.id();
        writer.op(OP_F_NEGATE, &[self.f32_type, negated_top, top_float]);
        // The most negative value is one below `-top`.
        let bottom = writer.id();
        let one_float = self.kf(1.0, at)?;
        writer.op(OP_FSUB, &[self.f32_type, bottom, negated_top, one_float]);
        let ss_above = self.glsl(writer, self.f32_type, GLSL_FMAX, &[ss_clean, bottom]);
        let ss_bounded = self.glsl(writer, self.f32_type, GLSL_FMIN, &[ss_above, top_float]);
        let ss_rounded = self.glsl(writer, self.f32_type, GLSL_ROUND_EVEN, &[ss_bounded]);
        let ss_conv = self.convert(writer, OP_CONVERT_F_TO_S, ss_rounded);
        let sscaled_val = self.binary(writer, OP_BITWISE_AND, ss_conv, mask);
        writer.op(OP_BRANCH, &[merge]);

        // UINT (4): clamp rather than truncate; zero float/64-bit work.
        writer.op(OP_LABEL, &[uint_blk]);
        let u_full = self.compare(writer, OP_I_EQUAL, bits, self.k(32, at)?);
        let u_clamped = self.glsl(writer, u, GLSL_UMIN, &[source, mask]);
        let uint_val = self.select(writer, u, u_full, source, u_clamped);
        writer.op(OP_BRANCH, &[merge]);

        // SINT (5): clamp rather than truncate; zero float/64-bit work.
        writer.op(OP_LABEL, &[sint_blk]);
        let si_top = self.signed_top(writer, bits);
        let high = self.glsl(writer, u, GLSL_SMIN, &[source, si_top]);
        let below = writer.id();
        writer.op(OP_NOT, &[u, below, si_top]);
        let low = self.glsl(writer, u, GLSL_SMAX, &[high, below]);
        let sint_val = self.binary(writer, OP_BITWISE_AND, low, mask);
        writer.op(OP_BRANCH, &[merge]);

        // FLOAT (6 / default): pass 32-bit floats straight through.
        writer.op(OP_LABEL, &[float_blk]);
        let f_full = self.compare(writer, OP_I_EQUAL, bits, self.k(32, at)?);
        let flt32_blk = writer.id();
        let flt_narrow_blk = writer.id();
        let flt_merge = writer.id();
        writer.op(OP_SELECTION_MERGE, &[flt_merge, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[f_full, flt32_blk, flt_narrow_blk]);

        writer.op(OP_LABEL, &[flt32_blk]);
        writer.op(OP_BRANCH, &[flt_merge]);

        writer.op(OP_LABEL, &[flt_narrow_blk]);
        let (narrow_val, narrow_pred) = if packed_float {
            let is_16 = self.compare(writer, OP_I_EQUAL, bits, self.k(16, at)?);
            let f16_blk = writer.id();
            let small_blk = writer.id();
            let packed_merge = writer.id();
            writer.op(OP_SELECTION_MERGE, &[packed_merge, 0]);
            writer.op(OP_BRANCH_CONDITIONAL, &[is_16, f16_blk, small_blk]);

            writer.op(OP_LABEL, &[f16_blk]);
            let half = self.f32_to_f16_truncated(writer, source, at)?;
            writer.op(OP_BRANCH, &[packed_merge]);

            writer.op(OP_LABEL, &[small_blk]);
            let small = self.f32_to_small_float_truncated(writer, source, bits, at)?;
            writer.op(OP_BRANCH, &[packed_merge]);

            writer.op(OP_LABEL, &[packed_merge]);
            let sub32 = writer.id();
            writer.op(OP_PHI, &[u, sub32, half, f16_blk, small, small_blk]);
            (sub32, packed_merge)
        } else {
            (
                self.f32_to_f16_truncated(writer, source, at)?,
                flt_narrow_blk,
            )
        };
        writer.op(OP_BRANCH, &[flt_merge]);

        writer.op(OP_LABEL, &[flt_merge]);
        let float_val = writer.id();
        writer.op(
            OP_PHI,
            &[u, float_val, source, flt32_blk, narrow_val, narrow_pred],
        );
        writer.op(OP_BRANCH, &[merge]);

        writer.op(OP_LABEL, &[merge]);
        let result = writer.id();
        writer.op(
            OP_PHI,
            &[
                u,
                result,
                unorm_val,
                unorm_blk,
                snorm_val,
                snorm_blk,
                uscaled_val,
                uscaled_blk,
                sscaled_val,
                sscaled_blk,
                uint_val,
                uint_blk,
                sint_val,
                sint_blk,
                float_val,
                flt_merge,
            ],
        );
        writer.op(OP_RETURN_VALUE, &[result]);
        writer.op(OP_FUNCTION_END, &[]);
        Ok(())
    }

    /// Pack/insert `d16` 16-bit half values (`halves[0..op.comps]`) into
    /// destination VGPRs and finish each write through `finish_vector_pc_safe`.
    #[allow(clippy::too_many_arguments)]
    fn write_d16_load_outputs(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        op: TypedOp,
        data_reg: u8,
        halves: &[u32],
        at: usize,
    ) -> Result<(), ShaderError> {
        let mut out_words = Vec::with_capacity(op.vgprs());
        match (op.comps, op.d16_hi) {
            (1, hi) => {
                let (_, value) = inst.writes[0];
                let old = self.old_dst_for_half(writer, defined, inst, data_reg, value, hi)?;
                out_words.push(self.insert_half(writer, old, halves[0], hi, at)?);
            }
            (2, _) => {
                out_words.push(self.pack(writer, halves[0], halves[1], at)?);
            }
            (3, _) => {
                out_words.push(self.pack(writer, halves[0], halves[1], at)?);
                let (_, value) = inst.writes[1];
                let old =
                    self.old_dst_for_half(writer, defined, inst, data_reg + 1, value, false)?;
                out_words.push(self.insert_half(writer, old, halves[2], false, at)?);
            }
            _ => {
                out_words.push(self.pack(writer, halves[0], halves[1], at)?);
                out_words.push(self.pack(writer, halves[2], halves[3], at)?);
            }
        }
        for (i, word) in out_words.into_iter().enumerate() {
            let (_, value) = inst.writes[i];
            if !self.uses_exec {
                self.copy_value(writer, value, word, Ty::U32, at)?;
            }
            self.finish_vector_pc_safe(writer, defined, inst, value, word, Ty::U32)?;
        }
        Ok(())
    }

    /// The access of one static `tbuffer_*` instruction, after `mubuf_inst` has
    /// checked its address: `address` is the first texel byte and `allowed`
    /// the whole-access and EXEC guard.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tbuffer_access(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        op: TypedOp,
        row: FormatRow,
        address: u32,
        allowed: u32,
        data: Option<&Operand>,
        at: usize,
    ) -> Result<(), ShaderError> {
        let fns = self.typed_fns.ok_or(ShaderError::Unsupported {
            offset: at,
            what: "typed buffer helper",
        })?;
        let bytes = row.texel_bytes();
        let four64 = *self.u64_constants.get(&4).ok_or(ShaderError::Unsupported {
            offset: at,
            what: "buffer access size",
        })?;
        let class = self.k(row.class.code(), at)?;
        let wait_load = self.is_wait_load();
        if !op.store {
            let mut raw = Vec::new();
            if bytes < 4 {
                let loads = if wait_load {
                    &self.phys_wait_subword_loads
                } else {
                    &self.phys_subword_loads
                };
                let function =
                    loads[if bytes == 1 { 0 } else { 2 }].ok_or(ShaderError::Unsupported {
                        offset: at,
                        what: "subword load helper",
                    })?;
                let (word, byte) = self.split_phys_byte_address(writer, address, at)?;
                let id = writer.id();
                let call = [self.u32_type, id, function, word, byte, allowed];
                writer.op(OP_FUNCTION_CALL, &call);
                raw.push(id);
            } else {
                let function = if wait_load {
                    self.guarded_atomic_load
                } else {
                    self.guarded_load
                }
                .ok_or(ShaderError::Unsupported {
                    offset: at,
                    what: "buffer load helper",
                })?;
                if row.component_align_bytes() < 4 {
                    // RDNA2 §8.1.7: 8-bit/16-bit uniform formats align to
                    // component size (1B or 2B), not 4B. Read aligned
                    // containing dwords and shift-extract so every OpLoad
                    // stays 4-byte aligned.
                    let (word0, byte_in_word) =
                        self.split_phys_byte_address(writer, address, at)?;
                    let unaligned = self.compare(writer, OP_I_NOT_EQUAL, byte_in_word, self.zero);
                    let bit_shift =
                        self.binary(writer, OP_SHIFT_LEFT_LOGICAL, byte_in_word, self.k(3, at)?);
                    let raw_inv = self.binary(writer, OP_I_SUB, self.k(32, at)?, bit_shift);
                    let inv_shift = self.binary(writer, OP_BITWISE_AND, raw_inv, self.k(31, at)?);
                    let n = (bytes / 4) as usize;
                    let mut words = Vec::with_capacity(n + 1);
                    let mut cur_addr = word0;
                    for i in 0..=n {
                        let w_allow = if i < n {
                            allowed
                        } else {
                            self.logical_and(writer, allowed, unaligned)
                        };
                        let id = writer.id();
                        let call = [self.u32_type, id, function, cur_addr, w_allow];
                        writer.op(OP_FUNCTION_CALL, &call);
                        words.push(id);
                        if i < n {
                            let next = writer.id();
                            writer.op(OP_IADD, &[self.u64_type, next, cur_addr, four64]);
                            cur_addr = next;
                        }
                    }
                    for i in 0..n {
                        let lo = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, words[i], bit_shift);
                        let hi =
                            self.binary(writer, OP_SHIFT_LEFT_LOGICAL, words[i + 1], inv_shift);
                        let merged = self.binary(writer, OP_BITWISE_OR, lo, hi);
                        raw.push(self.select(writer, self.u32_type, unaligned, merged, words[i]));
                    }
                } else {
                    let mut address = address;
                    for i in 0..bytes / 4 {
                        let id = writer.id();
                        let call = [self.u32_type, id, function, address, allowed];
                        writer.op(OP_FUNCTION_CALL, &call);
                        raw.push(id);
                        if i + 1 < bytes / 4 {
                            let next = writer.id();
                            writer.op(OP_IADD, &[self.u64_type, next, address, four64]);
                            address = next;
                        }
                    }
                }
            }
            raw.resize(4, self.zero);
            if !op.d16 {
                for index in 0..op.comps {
                    let bits_id = if index < row.comps {
                        let bits = self.k(u32::from(row.comp_bits(index)), at)?;
                        let (dword, shift) = row.field(index);
                        let id = writer.id();
                        let call = [
                            self.u32_type,
                            id,
                            fns.decode,
                            raw[0],
                            raw[1],
                            raw[2],
                            raw[3],
                            class,
                            bits,
                            self.k(shift, at)?,
                            self.k(dword as u32, at)?,
                        ];
                        writer.op(OP_FUNCTION_CALL, &call);
                        id
                    } else {
                        self.zero
                    };
                    let (_, value) = inst.writes[usize::from(index)];
                    if !self.uses_exec {
                        self.copy_value(writer, value, bits_id, Ty::U32, at)?;
                    }
                    self.finish_vector_pc_safe(writer, defined, inst, value, bits_id, Ty::U32)?;
                }
                return Ok(());
            }
            let mut decoded = Vec::with_capacity(usize::from(op.comps));
            for index in 0..op.comps {
                let bits_id = if index < row.comps {
                    let bits = self.k(u32::from(row.comp_bits(index)), at)?;
                    let (dword, shift) = row.field(index);
                    let id = writer.id();
                    let call = [
                        self.u32_type,
                        id,
                        fns.decode,
                        raw[0],
                        raw[1],
                        raw[2],
                        raw[3],
                        class,
                        bits,
                        self.k(shift, at)?,
                        self.k(dword as u32, at)?,
                    ];
                    writer.op(OP_FUNCTION_CALL, &call);
                    id
                } else {
                    self.zero
                };
                decoded.push(bits_id);
            }
            let Some(Operand::Vector { reg: data_reg, .. }) = data else {
                return Err(ShaderError::Unsupported {
                    offset: at,
                    what: "load destination",
                });
            };
            let is_int = matches!(row.class, FormatClass::Uint | FormatClass::Sint);
            let is_sint = row.class == FormatClass::Sint;
            let mut halves = Vec::with_capacity(usize::from(op.comps));
            for bits_id in decoded {
                let half = if is_int {
                    self.saturate16(writer, bits_id, is_sint, at)?
                } else {
                    self.f32_to_f16_truncated(writer, bits_id, at)?
                };
                halves.push(half);
            }
            return self.write_d16_load_outputs(writer, defined, inst, op, *data_reg, &halves, at);
        }
        let Some(Operand::Vector { reg, .. }) = data else {
            return Err(ShaderError::Unsupported {
                offset: at,
                what: "store data",
            });
        };
        let mut dwords = vec![self.zero; bytes.div_ceil(4) as usize];
        for index in 0..row.comps.min(op.comps) {
            let bits = self.k(u32::from(row.comp_bits(index)), at)?;
            let source = if !op.d16 {
                self.read_vdata_u32(writer, defined, inst, reg + index, false, "store value", at)?
            } else {
                let vreg = reg + index / 2;
                let high = op.d16_hi || (index % 2 == 1);
                let raw =
                    self.read_vdata_u32(writer, defined, inst, vreg, false, "store value", at)?;
                let h = self.shift_half(writer, raw, high, at)?;
                match row.class {
                    FormatClass::Uint => self.mask16(writer, h, at)?,
                    FormatClass::Sint => self.extend16(writer, h, true, at)?,
                    _ => {
                        let f = self.half_to_f32(writer, h, false, at)?;
                        self.bitcast(writer, self.u32_type, f)
                    }
                }
            };
            let field = writer.id();
            let call = [self.u32_type, field, fns.encode, source, class, bits];
            writer.op(OP_FUNCTION_CALL, &call);
            let (dword, shift) = row.field(index);
            let placed = if shift > 0 {
                self.binary(writer, OP_SHIFT_LEFT_LOGICAL, field, self.k(shift, at)?)
            } else {
                field
            };
            dwords[dword] = if dwords[dword] == self.zero {
                placed
            } else {
                self.binary(writer, OP_BITWISE_OR, dwords[dword], placed)
            };
        }
        if bytes < 4 {
            let function = self.phys_subword_stores[usize::from(bytes == 2)].ok_or(
                ShaderError::Unsupported {
                    offset: at,
                    what: "subword store helper",
                },
            )?;
            let (word, byte) = self.split_phys_byte_address(writer, address, at)?;
            let out = writer.id();
            let call = [
                self.void_type,
                out,
                function,
                word,
                byte,
                dwords[0],
                allowed,
            ];
            writer.op(OP_FUNCTION_CALL, &call);
            return Ok(());
        }
        let function = self.guarded_store.ok_or(ShaderError::Unsupported {
            offset: at,
            what: "buffer store helper",
        })?;
        if row.component_align_bytes() < 4 {
            debug_assert!(bytes == 4 || bytes == 8);
            debug_assert!(dwords.len() <= 2);
            let wide_store_fn = self
                .unaligned_wide_store_fn
                .ok_or(ShaderError::Unsupported {
                    offset: at,
                    what: "unaligned wide store helper",
                })?;
            let (word0, byte_in_word) = self.split_phys_byte_address(writer, address, at)?;
            let unaligned = self.compare(writer, OP_I_NOT_EQUAL, byte_in_word, self.zero);
            let is_aligned = writer.id();
            writer.op(OP_LOGICAL_NOT, &[self.bool_type, is_aligned, unaligned]);
            let aligned_allow = self.logical_and(writer, allowed, is_aligned);
            let unaligned_allow = self.logical_and(writer, allowed, unaligned);
            let mut cur_addr = address;
            for (i, dword) in dwords.iter().enumerate() {
                let out = writer.id();
                let call = [
                    self.void_type,
                    out,
                    function,
                    cur_addr,
                    *dword,
                    aligned_allow,
                ];
                writer.op(OP_FUNCTION_CALL, &call);
                if i + 1 < dwords.len() {
                    let next = writer.id();
                    writer.op(OP_IADD, &[self.u64_type, next, cur_addr, four64]);
                    cur_addr = next;
                }
            }
            let dw1 = dwords.get(1).copied().unwrap_or(self.zero);
            let is_8b = if bytes == 8 {
                self.true_id
            } else {
                self.false_id
            };
            let out = writer.id();
            writer.op(
                OP_FUNCTION_CALL,
                &[
                    self.void_type,
                    out,
                    wide_store_fn,
                    word0,
                    byte_in_word,
                    dwords[0],
                    dw1,
                    is_8b,
                    unaligned_allow,
                ],
            );
            return Ok(());
        }
        let mut address = address;
        for (i, dword) in dwords.iter().enumerate() {
            let out = writer.id();
            let call = [self.void_type, out, function, address, *dword, allowed];
            writer.op(OP_FUNCTION_CALL, &call);
            if i + 1 < dwords.len() {
                let next = writer.id();
                writer.op(OP_IADD, &[self.u64_type, next, address, four64]);
                address = next;
            }
        }
        Ok(())
    }

    /// Shared runtime-format `buffer_load_format_*` helper: decodes the format
    /// row from `format_table`, resolves base/stride/swizzle/`ADD_TID`/bounds,
    /// performs guarded subword or dword loads, runs `fns.decode` for all 4
    /// components, and applies `DST_SEL` (returning `uvec4` of zeros for
    /// unbound resources).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rt_load_helper(
        &self,
        writer: &mut Writer,
        function: u32,
        ty: u32,
        fns: TypedFns,
        atomic: bool,
        one: bool,
    ) -> Result<(), ShaderError> {
        let u = self.u32_type;
        let u64_ty = self.u64_type;
        let b = self.bool_type;
        let uvec4_type = self.uvec4_type.ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "runtime format table",
        })?;
        let table = self.format_table.ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "runtime format table",
        })?;
        let table_elem_ptr = self.format_table_elem_ptr.ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "runtime format table",
        })?;
        let byte_off_helper = self
            .mubuf_byte_off
            .ok_or(ShaderError::Malformed("mubuf byte offset helper missing"))?;
        let dw_fn = if atomic {
            self.guarded_atomic_load
        } else {
            self.guarded_load
        }
        .ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "buffer load helper",
        })?;
        let at = 0;
        let four64 = *self.u64_constants.get(&4).ok_or(ShaderError::Unsupported {
            offset: at,
            what: "buffer access size",
        })?;
        let zero64 = *self.u64_constants.get(&0).ok_or(ShaderError::Unsupported {
            offset: at,
            what: "buffer offset",
        })?;

        let fn_control = self.helper_fn_control(HelperClass::Heavy);
        writer.op(OP_FUNCTION, &[uvec4_type, function, fn_control, ty]);
        let mut param = |pty: u32| -> u32 {
            let id = writer.id();
            writer.op(OP_FUNCTION_PARAMETER, &[pty, id]);
            id
        };
        let base_low = param(u);
        let high_raw = param(u);
        let size = param(u);
        let word3 = param(u);
        let raw_vindex64 = param(u64_ty);
        let voffset64 = param(u64_ty);
        let imm64 = param(u64_ty);
        let soffset64 = param(u64_ty);
        let exec_allowed = param(b);
        let view = (!self.root_views.is_empty()).then(|| (param(u64_ty), param(u64_ty)));
        let entry = writer.id();
        writer.op(OP_LABEL, &[entry]);

        let fmt_shifted = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, word3, self.k(12, at)?);
        let fmt_code = self.binary(writer, OP_BITWISE_AND, fmt_shifted, self.k(0x7F, at)?);
        let row_ptr = writer.id();
        writer.op(OP_ACCESS_CHAIN, &[table_elem_ptr, row_ptr, table, fmt_code]);
        let row_vec = writer.id();
        writer.op(OP_LOAD, &[uvec4_type, row_vec, row_ptr]);
        let extract = |writer: &mut Writer, comp: u32| -> u32 {
            let id = writer.id();
            writer.op(OP_COMPOSITE_EXTRACT, &[u, id, row_vec, comp]);
            id
        };
        let row_x = extract(writer, 0);
        let row_y = extract(writer, 1);
        let row_z = extract(writer, 2);
        let row_w = extract(writer, 3);
        let byte_field = |writer: &mut Writer, word: u32, idx: u32| -> Result<u32, ShaderError> {
            let shifted = if idx == 0 {
                word
            } else {
                self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, word, self.k(8 * idx, at)?)
            };
            Ok(self.binary(writer, OP_BITWISE_AND, shifted, self.k(0xFF, at)?))
        };
        let texel_bytes = byte_field(writer, row_x, 0)?;
        let row_comps = byte_field(writer, row_x, 1)?;
        let class = byte_field(writer, row_x, 2)?;
        let comp_align = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, row_x, self.k(24, at)?);
        let is_compute_or_mesh = matches!(self.stage, Stage::Compute | Stage::Mesh);
        let has_format = self.compare(writer, OP_I_NOT_EQUAL, texel_bytes, self.zero);
        let rsrc_type = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, word3, self.k(30, at)?);
        let is_buffer_type = self.compare(writer, OP_I_EQUAL, rsrc_type, self.zero);
        let mut bound = self.logical_and(writer, has_format, is_buffer_type);
        if !is_compute_or_mesh {
            let add_tid_sh = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, word3, self.k(23, at)?);
            let add_tid_bit = self.binary(writer, OP_BITWISE_AND, add_tid_sh, self.one);
            let no_add_tid = self.compare(writer, OP_I_EQUAL, add_tid_bit, self.zero);
            bound = self.logical_and(writer, bound, no_add_tid);
        }
        // Early-out for unbound descriptors (FORMAT == 0, invalid code,
        // non-buffer TYPE, or graphics ADD_TID): skip all address math, bounds
        // checks, memory loads, and decode calls (returns uvec4(0)).
        let bound_body = writer.id();
        let bound_merge = writer.id();
        writer.op(OP_SELECTION_MERGE, &[bound_merge, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[bound, bound_body, bound_merge]);

        writer.op(OP_LABEL, &[bound_body]);
        let is_subword = self.compare(writer, OP_U_LESS_THAN, texel_bytes, self.k(4, at)?);
        // RDNA2 §8.1.7: sub-dword texels keep byte alignment; 4B+ texels align
        // to component size (1B for 8-bit, 2B for 16-bit, 4B for 32-bit/packed).
        // `comp_align` is always 1, 2, or 4, so `0u64 - eff_align` is `~0/~1/~3`.
        let eff_align = self.select(writer, u, is_subword, self.one, comp_align);
        let eff_align64 = writer.id();
        writer.op(OP_U_CONVERT, &[u64_ty, eff_align64, eff_align]);
        let eff_align_mask64 = writer.id();
        writer.op(OP_I_SUB, &[u64_ty, eff_align_mask64, zero64, eff_align64]);

        // Address computation matching `runtime_buffer_address`.
        let high = self.mask_dword(writer, high_raw, 0xFFFF, at)?;
        let raw_base = self.pack_u64(writer, base_low, high);
        let raw_base = self.sign_extend_48bit(writer, raw_base, at)?;
        let base_address = self.align_runtime_buffer_base(writer, raw_base, eff_align, at)?;

        let shifted_stride = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, high_raw, self.k(16, at)?);
        let stride = self.binary(writer, OP_BITWISE_AND, shifted_stride, self.k(0x3FFF, at)?);
        let stride64 = writer.id();
        writer.op(OP_U_CONVERT, &[u64_ty, stride64, stride]);
        let swiz_bit = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, high_raw, self.k(31, at)?);
        let swizzle_en = self.compare(writer, OP_I_NOT_EQUAL, swiz_bit, self.zero);

        let vindex64 = if is_compute_or_mesh && let Some(lane_var) = self.subgroup_lane {
            let add_tid_sh = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, word3, self.k(23, at)?);
            let add_tid_bit = self.binary(writer, OP_BITWISE_AND, add_tid_sh, self.one);
            let add_tid = self.compare(writer, OP_I_NOT_EQUAL, add_tid_bit, self.zero);
            let raw_lane = writer.id();
            writer.op(OP_LOAD, &[u, raw_lane, lane_var]);
            let lane_mask = self.k(if self.program.wave64 { 63 } else { 31 }, at)?;
            let lane_id = self.binary(writer, OP_BITWISE_AND, raw_lane, lane_mask);
            let lane_id64 = writer.id();
            writer.op(OP_U_CONVERT, &[u64_ty, lane_id64, lane_id]);
            let tid_vindex64 = writer.id();
            writer.op(OP_IADD, &[u64_ty, tid_vindex64, raw_vindex64, lane_id64]);
            self.select(writer, u64_ty, add_tid, tid_vindex64, raw_vindex64)
        } else {
            raw_vindex64
        };

        let in_elem_off64 = writer.id();
        writer.op(OP_IADD, &[u64_ty, in_elem_off64, voffset64, imm64]);
        let addr_imm64 = writer.id();
        writer.op(
            OP_BITWISE_AND,
            &[u64_ty, addr_imm64, imm64, eff_align_mask64],
        );
        let addr_in_elem_off64 = writer.id();
        writer.op(
            OP_IADD,
            &[u64_ty, addr_in_elem_off64, voffset64, addr_imm64],
        );

        let compute_offset = |writer: &mut Writer, in_elem: u32| -> u32 {
            let res = writer.id();
            writer.op(
                OP_FUNCTION_CALL,
                &[
                    u64_ty,
                    res,
                    byte_off_helper,
                    word3,
                    stride64,
                    vindex64,
                    in_elem,
                    swizzle_en,
                ],
            );
            res
        };
        let byte_off64 = compute_offset(writer, in_elem_off64);
        let addr_byte_off64 = compute_offset(writer, addr_in_elem_off64);
        let effective_off64 = writer.id();
        writer.op(
            OP_BITWISE_AND,
            &[u64_ty, effective_off64, addr_byte_off64, eff_align_mask64],
        );
        let raw_address = writer.id();
        writer.op(
            OP_IADD,
            &[u64_ty, raw_address, base_address, effective_off64],
        );
        let eff_soff64 = writer.id();
        writer.op(
            OP_BITWISE_AND,
            &[u64_ty, eff_soff64, soffset64, eff_align_mask64],
        );
        let address = writer.id();
        writer.op(OP_IADD, &[u64_ty, address, raw_address, eff_soff64]);

        let access64 = writer.id();
        writer.op(OP_U_CONVERT, &[u64_ty, access64, texel_bytes]);
        let in_bounds = self.mubuf_bounds(
            writer,
            size,
            word3,
            stride,
            vindex64,
            in_elem_off64,
            byte_off64,
            address,
            base_address,
            access64,
            Some(soffset64),
            at,
        )?;
        let valid_access = self.logical_and(writer, bound, in_bounds);
        let mut mem_allowed = self.logical_and(writer, valid_access, exec_allowed);
        if let Some(view) = view {
            // `mem_allowed` already says that these bytes do not wrap (`mubuf_bounds`). A view's
            // size comes from a `u32`; all ones is a call for a load that no view bounds.
            let inside = self.inside_view(writer, address, access64, view);
            let none = self.compare(writer, OP_I_EQUAL, view.1, self.u64_constants[&u64::MAX]);
            let allowed = self.logical_or(writer, inside, none);
            mem_allowed = self.logical_and(writer, mem_allowed, allowed);
        }

        let is_uint = self.compare(writer, OP_I_EQUAL, class, self.k(4, at)?);
        let is_sint = self.compare(writer, OP_I_EQUAL, class, self.k(5, at)?);
        let is_int = self.logical_or(writer, is_uint, is_sint);
        let sel_one = self.select(writer, u, is_int, self.one, self.k(0x3F80_0000, at)?);

        if one {
            // Only the component that `DST_SEL` names for the first output is loaded and decoded.
            let ds = self.binary(writer, OP_BITWISE_AND, word3, self.k(7, at)?);
            let is1 = self.compare(writer, OP_I_EQUAL, ds, self.one);
            let is_stored = self.compare(writer, OP_U_GREATER_THAN_EQUAL, ds, self.k(4, at)?);
            let component = self.binary(writer, OP_BITWISE_AND, ds, self.k(3, at)?);
            let has_comp = self.compare(writer, OP_U_LESS_THAN, component, row_comps);
            let has_comp = self.logical_and(writer, has_comp, is_stored);
            let keep = self.logical_and(writer, mem_allowed, has_comp);
            let keep_blk = writer.id();
            let keep_merge = writer.id();
            writer.op(OP_SELECTION_MERGE, &[keep_merge, 0]);
            writer.op(OP_BRANCH_CONDITIONAL, &[keep, keep_blk, keep_merge]);

            writer.op(OP_LABEL, &[keep_blk]);
            let lane = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, component, self.k(3, at)?);
            let field = |writer: &mut Writer, word: u32| -> Result<u32, ShaderError> {
                let moved = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, word, lane);
                Ok(self.binary(writer, OP_BITWISE_AND, moved, self.k(0xFF, at)?))
            };
            let bits = field(writer, row_y)?;
            let shift = field(writer, row_z)?;
            let dword = field(writer, row_w)?;
            let ahead = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, dword, self.k(2, at)?);
            let ahead64 = writer.id();
            writer.op(OP_U_CONVERT, &[u64_ty, ahead64, ahead]);
            let element = writer.id();
            writer.op(OP_IADD, &[u64_ty, element, address, ahead64]);
            // For 8-bit/16-bit uniform components (`comp_align < 4`), step directly
            // to the component's byte address (`element + (shift >> 3)` with shift 0)
            // so unaligned 4B/8B texels never span unexpected boundaries; only
            // a 16-bit component at byte 3 crosses into the next dword.
            let is_narrow_comp = self.compare(writer, OP_U_LESS_THAN, comp_align, self.k(4, at)?);
            let is_16bit_comp = self.compare(writer, OP_I_EQUAL, bits, self.k(16, at)?);
            let comp_byte_off = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, shift, self.k(3, at)?);
            let comp_byte_off64 = writer.id();
            writer.op(OP_U_CONVERT, &[u64_ty, comp_byte_off64, comp_byte_off]);
            let narrow_addr = writer.id();
            writer.op(OP_IADD, &[u64_ty, narrow_addr, element, comp_byte_off64]);
            let comp_addr = self.select(writer, u64_ty, is_narrow_comp, narrow_addr, element);
            let eff_shift = self.select(writer, u, is_narrow_comp, self.zero, shift);
            let (word0, byte) = self.split_phys_byte_address(writer, comp_addr, at)?;
            let low = writer.id();
            writer.op(OP_FUNCTION_CALL, &[u, low, dw_fn, word0, self.true_id]);
            let is_last = self.compare(writer, OP_I_EQUAL, byte, self.k(3, at)?);
            let crosses = self.logical_and(writer, is_16bit_comp, is_last);
            let cross_blk = writer.id();
            let cross_merge = writer.id();
            writer.op(OP_SELECTION_MERGE, &[cross_merge, 0]);
            writer.op(OP_BRANCH_CONDITIONAL, &[crosses, cross_blk, cross_merge]);

            writer.op(OP_LABEL, &[cross_blk]);
            let next_word = writer.id();
            writer.op(OP_IADD, &[u64_ty, next_word, word0, four64]);
            let next_loaded = writer.id();
            writer.op(
                OP_FUNCTION_CALL,
                &[u, next_loaded, dw_fn, next_word, self.true_id],
            );
            let next_shifted =
                self.binary(writer, OP_SHIFT_LEFT_LOGICAL, next_loaded, self.k(8, at)?);
            writer.op(OP_BRANCH, &[cross_merge]);

            writer.op(OP_LABEL, &[cross_merge]);
            let next_hi = writer.id();
            writer.op(
                OP_PHI,
                &[u, next_hi, next_shifted, cross_blk, self.zero, keep_blk],
            );
            let down = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, byte, self.k(3, at)?);
            let low_shifted = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, low, down);
            let raw = self.binary(writer, OP_BITWISE_OR, low_shifted, next_hi);
            let decoded = writer.id();
            let zero = self.zero;
            let call = [
                u, decoded, fns.decode, raw, zero, zero, zero, class, bits, eff_shift, zero,
            ];
            writer.op(OP_FUNCTION_CALL, &call);
            writer.op(OP_BRANCH, &[keep_merge]);

            writer.op(OP_LABEL, &[keep_merge]);
            let kept = writer.id();
            writer.op(OP_PHI, &[u, kept, decoded, cross_merge, zero, bound_body]);
            let val = self.select(writer, u, is1, sel_one, kept);
            let result = writer.id();
            let parts = [uvec4_type, result, val, zero, zero, zero];
            writer.op(OP_COMPOSITE_CONSTRUCT, &parts);
            writer.op(OP_RETURN_VALUE, &[result]);

            writer.op(OP_LABEL, &[bound_merge]);
            let zero_vec = writer.id();
            writer.op(
                OP_COMPOSITE_CONSTRUCT,
                &[uvec4_type, zero_vec, zero, zero, zero, zero],
            );
            writer.op(OP_RETURN_VALUE, &[zero_vec]);
            writer.op(OP_FUNCTION_END, &[]);
            return Ok(());
        }

        let sub_loads = if atomic {
            &self.phys_wait_subword_loads
        } else {
            &self.phys_subword_loads
        };
        let sub1_fn = sub_loads[0].ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "subword load helper",
        })?;
        let sub2_fn = sub_loads[2].ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "subword load helper",
        })?;

        let (word0, byte_in_word) = self.split_phys_byte_address(writer, address, at)?;
        let load_dw = |writer: &mut Writer, addr: u32| -> u32 {
            let loaded = writer.id();
            writer.op(OP_FUNCTION_CALL, &[u, loaded, dw_fn, addr, self.true_id]);
            loaded
        };
        let zero = self.zero;
        let mem_blk = writer.id();
        let load_merge = writer.id();
        writer.op(OP_SELECTION_MERGE, &[load_merge, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[mem_allowed, mem_blk, load_merge]);

        writer.op(OP_LABEL, &[mem_blk]);
        let sub_blk = writer.id();
        let dw_blk = writer.id();
        let mem_merge = writer.id();
        writer.op(OP_SELECTION_MERGE, &[mem_merge, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[is_subword, sub_blk, dw_blk]);

        // Subword path: call only 1-byte OR 2-byte load helper.
        writer.op(OP_LABEL, &[sub_blk]);
        let is_1byte = self.compare(writer, OP_I_EQUAL, texel_bytes, self.one);
        let sub1_blk = writer.id();
        let sub2_blk = writer.id();
        let sub_merge = writer.id();
        writer.op(OP_SELECTION_MERGE, &[sub_merge, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[is_1byte, sub1_blk, sub2_blk]);

        writer.op(OP_LABEL, &[sub1_blk]);
        let sub1 = writer.id();
        writer.op(
            OP_FUNCTION_CALL,
            &[u, sub1, sub1_fn, word0, byte_in_word, self.true_id],
        );
        writer.op(OP_BRANCH, &[sub_merge]);

        writer.op(OP_LABEL, &[sub2_blk]);
        let is_2byte = self.compare(writer, OP_I_EQUAL, texel_bytes, self.k(2, at)?);
        let sub2 = writer.id();
        writer.op(
            OP_FUNCTION_CALL,
            &[u, sub2, sub2_fn, word0, byte_in_word, is_2byte],
        );
        writer.op(OP_BRANCH, &[sub_merge]);

        writer.op(OP_LABEL, &[sub_merge]);
        let sub_raw = writer.id();
        writer.op(OP_PHI, &[u, sub_raw, sub1, sub1_blk, sub2, sub2_blk]);
        writer.op(OP_BRANCH, &[mem_merge]);

        // 4B/8B/12B/16B path: each dword guard is strictly monotonic
        // (`has_16 => has_12 => need_dw2 => need_dw1`), keeping exactly 4
        // `dw_fn` call sites while skipping unused loads on aligned 4B/8B/12B
        // formats and skipping shift-merge when `byte_in_word == 0`.
        writer.op(OP_LABEL, &[dw_blk]);
        let is_unaligned_byte = self.compare(writer, OP_I_NOT_EQUAL, byte_in_word, zero);
        let has_8 = self.compare(writer, OP_U_GREATER_THAN_EQUAL, texel_bytes, self.k(8, at)?);
        let need_dw1 = self.logical_or(writer, has_8, is_unaligned_byte);
        let rw0 = load_dw(writer, word0);

        let dw1_blk = writer.id();
        let dw1_merge = writer.id();
        writer.op(OP_SELECTION_MERGE, &[dw1_merge, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[need_dw1, dw1_blk, dw1_merge]);

        writer.op(OP_LABEL, &[dw1_blk]);
        let addr1 = writer.id();
        writer.op(OP_IADD, &[u64_ty, addr1, word0, four64]);
        let rw1_val = load_dw(writer, addr1);
        let has_12 = self.compare(
            writer,
            OP_U_GREATER_THAN_EQUAL,
            texel_bytes,
            self.k(12, at)?,
        );
        let extra2 = self.logical_and(writer, has_8, is_unaligned_byte);
        let need_dw2 = self.logical_or(writer, has_12, extra2);
        let dw2_blk = writer.id();
        let dw2_merge = writer.id();
        writer.op(OP_SELECTION_MERGE, &[dw2_merge, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[need_dw2, dw2_blk, dw2_merge]);

        writer.op(OP_LABEL, &[dw2_blk]);
        let addr2 = writer.id();
        writer.op(OP_IADD, &[u64_ty, addr2, addr1, four64]);
        let rw2_val = load_dw(writer, addr2);
        let has_16 = self.compare(
            writer,
            OP_U_GREATER_THAN_EQUAL,
            texel_bytes,
            self.k(16, at)?,
        );
        let dw3_blk = writer.id();
        let dw3_merge = writer.id();
        writer.op(OP_SELECTION_MERGE, &[dw3_merge, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[has_16, dw3_blk, dw3_merge]);

        writer.op(OP_LABEL, &[dw3_blk]);
        let addr3 = writer.id();
        writer.op(OP_IADD, &[u64_ty, addr3, addr2, four64]);
        let rw3_val = load_dw(writer, addr3);
        writer.op(OP_BRANCH, &[dw3_merge]);

        writer.op(OP_LABEL, &[dw3_merge]);
        let rw3_3 = writer.id();
        writer.op(OP_PHI, &[u, rw3_3, rw3_val, dw3_blk, zero, dw2_blk]);
        writer.op(OP_BRANCH, &[dw2_merge]);

        writer.op(OP_LABEL, &[dw2_merge]);
        let rw2_2 = writer.id();
        writer.op(OP_PHI, &[u, rw2_2, rw2_val, dw3_merge, zero, dw1_blk]);
        let rw3_2 = writer.id();
        writer.op(OP_PHI, &[u, rw3_2, rw3_3, dw3_merge, zero, dw1_blk]);
        writer.op(OP_BRANCH, &[dw1_merge]);

        writer.op(OP_LABEL, &[dw1_merge]);
        let rw1 = writer.id();
        writer.op(OP_PHI, &[u, rw1, rw1_val, dw2_merge, zero, dw_blk]);
        let rw2 = writer.id();
        writer.op(OP_PHI, &[u, rw2, rw2_2, dw2_merge, zero, dw_blk]);
        let rw3 = writer.id();
        writer.op(OP_PHI, &[u, rw3, rw3_2, dw2_merge, zero, dw_blk]);

        let unal_blk = writer.id();
        let dw_merge = writer.id();
        writer.op(OP_SELECTION_MERGE, &[dw_merge, 0]);
        writer.op(
            OP_BRANCH_CONDITIONAL,
            &[is_unaligned_byte, unal_blk, dw_merge],
        );

        writer.op(OP_LABEL, &[unal_blk]);
        let bit_shift = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, byte_in_word, self.k(3, at)?);
        let raw_inv = self.binary(writer, OP_I_SUB, self.k(32, at)?, bit_shift);
        let inv_shift = self.binary(writer, OP_BITWISE_AND, raw_inv, self.k(31, at)?);
        let merge_pair = |writer: &mut Writer, a: u32, b: u32| -> u32 {
            let lo = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, a, bit_shift);
            let hi = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, b, inv_shift);
            self.binary(writer, OP_BITWISE_OR, lo, hi)
        };
        let um0 = merge_pair(writer, rw0, rw1);
        let um1 = merge_pair(writer, rw1, rw2);
        let um2 = merge_pair(writer, rw2, rw3);
        writer.op(OP_BRANCH, &[dw_merge]);

        writer.op(OP_LABEL, &[dw_merge]);
        let dw_r0 = writer.id();
        writer.op(OP_PHI, &[u, dw_r0, um0, unal_blk, rw0, dw1_merge]);
        let dw_r1 = writer.id();
        writer.op(OP_PHI, &[u, dw_r1, um1, unal_blk, rw1, dw1_merge]);
        let dw_r2 = writer.id();
        writer.op(OP_PHI, &[u, dw_r2, um2, unal_blk, rw2, dw1_merge]);
        writer.op(OP_BRANCH, &[mem_merge]);

        writer.op(OP_LABEL, &[mem_merge]);
        let r0 = writer.id();
        writer.op(OP_PHI, &[u, r0, sub_raw, sub_merge, dw_r0, dw_merge]);
        let r1 = writer.id();
        writer.op(OP_PHI, &[u, r1, zero, sub_merge, dw_r1, dw_merge]);
        let r2 = writer.id();
        writer.op(OP_PHI, &[u, r2, zero, sub_merge, dw_r2, dw_merge]);
        let r3 = writer.id();
        writer.op(OP_PHI, &[u, r3, zero, sub_merge, rw3, dw_merge]);
        writer.op(OP_BRANCH, &[load_merge]);

        writer.op(OP_LABEL, &[load_merge]);
        let raw0 = writer.id();
        writer.op(OP_PHI, &[u, raw0, r0, mem_merge, zero, bound_body]);
        let dw1 = writer.id();
        writer.op(OP_PHI, &[u, dw1, r1, mem_merge, zero, bound_body]);
        let dw2 = writer.id();
        writer.op(OP_PHI, &[u, dw2, r2, mem_merge, zero, bound_body]);
        let dw3 = writer.id();
        writer.op(OP_PHI, &[u, dw3, r3, mem_merge, zero, bound_body]);

        // Each output takes one stored component, the constant 0 or the constant 1, as
        // `DST_SEL` names it. Guard `fns.decode` so constant DST_SEL=0/1, OOB,
        // inactive lanes, and missing components skip decoding completely.
        let mut final_32 = [0u32; 4];
        let mut cur_pred = load_merge;
        for k in 0..4u32 {
            let ds_shifted = if k == 0 {
                word3
            } else {
                self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, word3, self.k(3 * k, at)?)
            };
            let ds = self.binary(writer, OP_BITWISE_AND, ds_shifted, self.k(7, at)?);
            let is1 = self.compare(writer, OP_I_EQUAL, ds, self.one);
            // `DST_SEL` 4 to 7 name components 0 to 3.
            let is_stored = self.compare(writer, OP_U_GREATER_THAN_EQUAL, ds, self.k(4, at)?);
            let component = self.binary(writer, OP_I_SUB, ds, self.k(4, at)?);
            let has_comp = self.compare(writer, OP_U_LESS_THAN, component, row_comps);
            let stored_and_has = self.logical_and(writer, is_stored, has_comp);
            let keep = self.logical_and(writer, mem_allowed, stored_and_has);

            let dec_blk = writer.id();
            let dec_merge = writer.id();
            writer.op(OP_SELECTION_MERGE, &[dec_merge, 0]);
            writer.op(OP_BRANCH_CONDITIONAL, &[keep, dec_blk, dec_merge]);

            writer.op(OP_LABEL, &[dec_blk]);
            let lane = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, component, self.k(3, at)?);
            let field = |writer: &mut Writer, word: u32| -> Result<u32, ShaderError> {
                let moved = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, word, lane);
                Ok(self.binary(writer, OP_BITWISE_AND, moved, self.k(0xFF, at)?))
            };
            let bits = field(writer, row_y)?;
            let shift = field(writer, row_z)?;
            let dword = field(writer, row_w)?;
            let decoded = writer.id();
            let call = [
                u, decoded, fns.decode, raw0, dw1, dw2, dw3, class, bits, shift, dword,
            ];
            writer.op(OP_FUNCTION_CALL, &call);
            writer.op(OP_BRANCH, &[dec_merge]);

            writer.op(OP_LABEL, &[dec_merge]);
            let kept = writer.id();
            writer.op(OP_PHI, &[u, kept, decoded, dec_blk, zero, cur_pred]);
            cur_pred = dec_merge;
            final_32[k as usize] = self.select(writer, u, is1, sel_one, kept);
        }

        let result = writer.id();
        writer.op(
            OP_COMPOSITE_CONSTRUCT,
            &[
                uvec4_type,
                result,
                final_32[0],
                final_32[1],
                final_32[2],
                final_32[3],
            ],
        );
        writer.op(OP_RETURN_VALUE, &[result]);

        writer.op(OP_LABEL, &[bound_merge]);
        let zero_vec = writer.id();
        writer.op(
            OP_COMPOSITE_CONSTRUCT,
            &[uvec4_type, zero_vec, zero, zero, zero, zero],
        );
        writer.op(OP_RETURN_VALUE, &[zero_vec]);
        writer.op(OP_FUNCTION_END, &[]);
        Ok(())
    }

    /// Loop-free (2 flat single-dword CAS loops) guarded helper for unaligned
    /// 4-byte and 8-byte typed-buffer stores where the caller guarantees
    /// `byte_in_word` is in `1..=3` whenever `allowed == true`.
    ///
    /// Writes the head partial dword at `word0` with one atomic CAS RMW,
    /// writes the middle full aligned dword at `word0 + 4` with a plain
    /// `OpStore` when `is_8b` is true, and writes the tail partial dword at
    /// `word0 + (is_8b ? 8 : 4)` with a second flat atomic CAS RMW.
    /// Avoiding nested loops or calls into `subword_store_helper` keeps driver
    /// shader compile time and memory flat across multi-store shaders.
    pub(super) fn unaligned_wide_store_helper(
        &self,
        writer: &mut Writer,
        function: u32,
        ty: u32,
    ) -> Result<(), ShaderError> {
        let u = self.u32_type;
        let u64_ty = self.u64_type;
        let b = self.bool_type;
        let at = 0;
        let three = self.k(3, at)?;
        let thirty_two = self.k(32, at)?;
        let scope = self.k(SCOPE_DEVICE, at)?;
        let semantics = self.k(MEMORY_SEMANTICS_RELAXED, at)?;
        let four64 = *self.u64_constants.get(&4).ok_or(ShaderError::Unsupported {
            offset: at,
            what: "buffer access size",
        })?;
        let eight64 = *self.u64_constants.get(&8).ok_or(ShaderError::Unsupported {
            offset: at,
            what: "buffer access size",
        })?;

        let fn_control = self.helper_fn_control(HelperClass::Heavy);
        writer.op(OP_FUNCTION, &[self.void_type, function, fn_control, ty]);
        let mut param = |pty: u32| -> u32 {
            let id = writer.id();
            writer.op(OP_FUNCTION_PARAMETER, &[pty, id]);
            id
        };
        let word0 = param(u64_ty);
        let byte_in_word = param(u);
        let dw0 = param(u);
        let dw1 = param(u);
        let is_8b = param(b);
        let allowed = param(b);

        let entry = writer.id();
        let store_blk = writer.id();
        let mid_check_blk = writer.id();
        let mid_blk = writer.id();
        let mid_merge = writer.id();
        let merge = writer.id();

        writer.op(OP_LABEL, &[entry]);
        writer.op(OP_SELECTION_MERGE, &[merge, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[allowed, store_blk, merge]);

        writer.op(OP_LABEL, &[store_blk]);
        let shift = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, byte_in_word, three);
        let inv_shift = self.binary(writer, OP_I_SUB, thirty_two, shift);
        let one_shifted = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, self.one, shift);
        let head_keep = self.binary(writer, OP_I_SUB, one_shifted, self.one);
        let tail_keep = writer.id();
        writer.op(OP_NOT, &[u, tail_keep, head_keep]);
        let head_insert = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, dw0, shift);
        let ptr0 = writer.id();
        writer.op(OP_CONVERT_U_TO_PTR, &[self.value_pointer, ptr0, word0]);
        emit_cas_rmw(
            writer,
            u,
            b,
            ptr0,
            store_blk,
            head_keep,
            head_insert,
            scope,
            semantics,
        );
        // Capture current block via a dummy branch so `mid_merge`'s CAS phi
        // predecessor is named accurately.
        writer.op(OP_BRANCH, &[mid_check_blk]);

        writer.op(OP_LABEL, &[mid_check_blk]);
        let addr4 = writer.id();
        writer.op(OP_IADD, &[u64_ty, addr4, word0, four64]);
        writer.op(OP_SELECTION_MERGE, &[mid_merge, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[is_8b, mid_blk, mid_merge]);

        writer.op(OP_LABEL, &[mid_blk]);
        let mid_lo = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, dw0, inv_shift);
        let mid_hi = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, dw1, shift);
        let mid_val = self.binary(writer, OP_BITWISE_OR, mid_lo, mid_hi);
        let mid_ptr = writer.id();
        writer.op(OP_CONVERT_U_TO_PTR, &[self.value_pointer, mid_ptr, addr4]);
        writer.op(OP_STORE, &[mid_ptr, mid_val, MEMORY_ACCESS_ALIGNED, 4]);
        writer.op(OP_BRANCH, &[mid_merge]);

        writer.op(OP_LABEL, &[mid_merge]);
        let addr8 = writer.id();
        writer.op(OP_IADD, &[u64_ty, addr8, word0, eight64]);
        let tail_addr = self.select(writer, u64_ty, is_8b, addr8, addr4);
        let tail_src = self.select(writer, u, is_8b, dw1, dw0);
        let tail_insert = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, tail_src, inv_shift);
        let tail_ptr = writer.id();
        writer.op(
            OP_CONVERT_U_TO_PTR,
            &[self.value_pointer, tail_ptr, tail_addr],
        );
        emit_cas_rmw(
            writer,
            u,
            b,
            tail_ptr,
            mid_merge,
            tail_keep,
            tail_insert,
            scope,
            semantics,
        );
        writer.op(OP_BRANCH, &[merge]);

        writer.op(OP_LABEL, &[merge]);
        writer.op(OP_RETURN, &[]);
        writer.op(OP_FUNCTION_END, &[]);
        Ok(())
    }

    /// Optional helper converting one decoded runtime-load component to its
    /// `d16` 16-bit representation according to the format class in `word3`.
    pub(super) fn rt_load_d16_half_helper(
        &self,
        writer: &mut Writer,
        function: u32,
        ty: u32,
    ) -> Result<(), ShaderError> {
        let u = self.u32_type;
        let uvec4_type = self.uvec4_type.ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "runtime format table",
        })?;
        let table = self.format_table.ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "runtime format table",
        })?;
        let table_elem_ptr = self.format_table_elem_ptr.ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "runtime format table",
        })?;
        let at = 0;

        let fn_control = self.helper_fn_control(HelperClass::SmallBranchless);
        writer.op(OP_FUNCTION, &[u, function, fn_control, ty]);
        let bits_id = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[u, bits_id]);
        let word3 = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[u, word3]);
        let entry = writer.id();
        writer.op(OP_LABEL, &[entry]);

        let fmt_shifted = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, word3, self.k(12, at)?);
        let fmt_code = self.binary(writer, OP_BITWISE_AND, fmt_shifted, self.k(0x7F, at)?);
        let row_ptr = writer.id();
        writer.op(OP_ACCESS_CHAIN, &[table_elem_ptr, row_ptr, table, fmt_code]);
        let row_vec = writer.id();
        writer.op(OP_LOAD, &[uvec4_type, row_vec, row_ptr]);
        let row_x = writer.id();
        writer.op(OP_COMPOSITE_EXTRACT, &[u, row_x, row_vec, 0]);
        let class_sh = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, row_x, self.k(16, at)?);
        let class = self.binary(writer, OP_BITWISE_AND, class_sh, self.k(0xFF, at)?);
        let is_uint = self.compare(writer, OP_I_EQUAL, class, self.k(4, at)?);
        let is_sint = self.compare(writer, OP_I_EQUAL, class, self.k(5, at)?);
        let is_int = self.logical_or(writer, is_uint, is_sint);

        let int_blk = writer.id();
        let sint_blk = writer.id();
        let uint_blk = writer.id();
        let int_merge = writer.id();
        let flt_blk = writer.id();
        let merge = writer.id();

        writer.op(OP_SELECTION_MERGE, &[merge, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[is_int, int_blk, flt_blk]);

        writer.op(OP_LABEL, &[int_blk]);
        writer.op(OP_SELECTION_MERGE, &[int_merge, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[is_sint, sint_blk, uint_blk]);

        writer.op(OP_LABEL, &[sint_blk]);
        let sat_s = self.saturate16(writer, bits_id, true, at)?;
        writer.op(OP_BRANCH, &[int_merge]);

        writer.op(OP_LABEL, &[uint_blk]);
        let sat_u = self.saturate16(writer, bits_id, false, at)?;
        writer.op(OP_BRANCH, &[int_merge]);

        writer.op(OP_LABEL, &[int_merge]);
        let int16 = writer.id();
        writer.op(OP_PHI, &[u, int16, sat_s, sint_blk, sat_u, uint_blk]);
        writer.op(OP_BRANCH, &[merge]);

        writer.op(OP_LABEL, &[flt_blk]);
        let f16 = self.f32_to_f16_truncated(writer, bits_id, at)?;
        writer.op(OP_BRANCH, &[merge]);

        writer.op(OP_LABEL, &[merge]);
        let half_raw = writer.id();
        writer.op(OP_PHI, &[u, half_raw, int16, int_merge, f16, flt_blk]);
        writer.op(OP_RETURN_VALUE, &[half_raw]);
        writer.op(OP_FUNCTION_END, &[]);
        Ok(())
    }

    /// Runtime-format `buffer_{load,store}_format_*` (including `d16` and
    /// `d16_hi_x`): format, `DST_SEL`, `ADD_TID_ENABLE`, swizzle and `TYPE`
    /// are decoded from the V# at run time.
    pub(super) fn runtime_buffer_format_inst(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let op = parse_typed_buffer(name)
            .filter(|op| op.runtime)
            .ok_or(ShaderError::Unsupported { offset, what: name })?;
        debug_assert!(is_runtime_format(inst));
        let Fields::Buffer {
            data,
            addr,
            rsrc,
            soffset,
            offset: immediate,
            offen,
            idxen,
            lds,
            tfe,
            cache,
            ..
        } = &inst.fields
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if *lds {
            return Err(ShaderError::Unsupported {
                offset,
                what: "buffer lds",
            });
        }
        if *tfe {
            return Err(ShaderError::Unsupported {
                offset,
                what: "buffer tfe",
            });
        }
        if cache.slc {
            return Err(ShaderError::Unsupported {
                offset,
                what: "buffer slc",
            });
        }
        let soffset_slot = self.buffer_soffset_slot(
            writer,
            defined,
            inst,
            soffset,
            "buffer soffset",
            "buffer soffset is not defined",
            offset,
        )?;
        let Operand::Scalar { code: rsrc, .. } = rsrc else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "buffer descriptor",
            });
        };
        let expected_writes = if op.store { 0 } else { op.vgprs() };
        if inst.writes.len() != expected_writes {
            return Err(ShaderError::Unsupported {
                offset,
                what: "buffer write count",
            });
        }
        let Operand::Vector { reg: addr_reg, .. } = *addr else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "buffer address",
            });
        };

        let size = self.read_scalar_u32(
            defined,
            inst,
            *rsrc + 2,
            offset,
            "buffer size",
            "buffer size is not defined",
        )?;
        let word3 = self.read_scalar_u32(
            defined,
            inst,
            *rsrc + 3,
            offset,
            "buffer descriptor",
            "buffer descriptor is not defined",
        )?;
        let w3_val = inst.read(Reg::S(*rsrc + 3));
        let u = self.u32_type;
        // A compile-time constant word 3 with nonzero TYPE (bits 31:30, e.g. a
        // T# descriptor) is always unbound: fold loads to zero and drop stores
        // before decoding V#-only fields (`ADD_TID_ENABLE`, `DST_SEL`).
        if w3_val
            .and_then(|val| self.scalar_const_u32.get(&val).copied())
            .is_some_and(|bits| bits >= 0x4000_0000)
        {
            if !op.store {
                if !op.d16 {
                    for i in 0..usize::from(op.comps) {
                        let (_, value) = inst.writes[i];
                        if !self.uses_exec {
                            let dst = self.slot(value, offset)?;
                            writer.op(OP_COPY_OBJECT, &[u, dst, self.zero]);
                        }
                        self.finish_vector_pc_safe(
                            writer,
                            defined,
                            inst,
                            value,
                            self.zero,
                            Ty::U32,
                        )?;
                    }
                    return Ok(());
                }
                let Some(Operand::Vector { reg: data_reg, .. }) = data else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "load destination",
                    });
                };
                let halves = vec![self.zero; usize::from(op.comps)];
                return self
                    .write_d16_load_outputs(writer, defined, inst, op, *data_reg, &halves, offset);
            }
            return Ok(());
        }
        let const_w3 = w3_val.and_then(|val| self.const_u32.get(&val).copied());
        let is_compute_or_mesh = matches!(self.stage, Stage::Compute | Stage::Mesh);
        if !is_compute_or_mesh && const_w3.is_some_and(|w3| (w3 >> 23) & 1 != 0) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "buffer add_tid in graphics stage",
            });
        }
        if op.store
            && let Some(const_w3) = const_w3
            && let Some(row) = format_row(((const_w3 >> 12) & 0x7F) as u8)
            && !is_identity_store_dst_sel(const_w3, row.comps.min(op.comps))
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "buffer store dst_sel",
            });
        }
        let add_tid_zero =
            w3_val.is_some_and(|val| value_has_bit23_zero(&self.scalar_defs, self.const_u32, val));
        let use_add_tid = is_compute_or_mesh && !add_tid_zero;

        let uvec4_type = self.uvec4_type.ok_or(ShaderError::Unsupported {
            offset,
            what: "runtime format table",
        })?;
        if !op.store {
            let rt_load_fn = if self.is_wait_load() {
                self.rt_atomic_load_fns
            } else {
                self.rt_load_fns
            }[usize::from(op.comps == 1)]
            .ok_or(ShaderError::Unsupported {
                offset,
                what: "runtime typed load helper",
            })?;
            let u64_k = |bits: u64| {
                self.u64_constants
                    .get(&bits)
                    .copied()
                    .ok_or(ShaderError::Unsupported {
                        offset,
                        what: "buffer offset",
                    })
            };
            let zero64 = u64_k(0)?;
            let base_low = self.read_scalar_u32(
                defined,
                inst,
                *rsrc,
                offset,
                "address component",
                "address component is not defined",
            )?;
            let high_raw = self.read_scalar_u32(
                defined,
                inst,
                *rsrc + 1,
                offset,
                "address component",
                "address component is not defined",
            )?;
            let raw_vindex64 = if *idxen {
                self.read_mubuf_vgpr64(writer, defined, inst, addr_reg, offset)?
            } else {
                zero64
            };
            let voffset64 = if *offen {
                self.read_mubuf_vgpr64(writer, defined, inst, addr_reg + u8::from(*idxen), offset)?
            } else {
                zero64
            };
            let imm64 = u64_k(u64::from(*immediate))?;
            let soffset64 = match soffset_slot {
                None => zero64,
                Some(slot) => {
                    let raw_soff64 = writer.id();
                    writer.op(OP_U_CONVERT, &[self.u64_type, raw_soff64, slot]);
                    raw_soff64
                }
            };
            let exec_guard = self.memory_guard(writer, defined, inst)?;
            let exec_allowed = exec_guard.unwrap_or(self.true_id);
            let res_vec = writer.id();
            let mut call = vec![
                uvec4_type,
                res_vec,
                rt_load_fn,
                base_low,
                high_raw,
                size,
                word3,
                raw_vindex64,
                voffset64,
                imm64,
                soffset64,
                exec_allowed,
            ];
            // With root view limits every call passes a view; a size of all ones means none.
            if !self.root_views.is_empty() {
                let (view_base, size) = match self.root_view(writer, offset)? {
                    Some(view) => view,
                    None => (u64_k(0)?, u64_k(u64::MAX)?),
                };
                call.extend([view_base, size]);
            }
            writer.op(OP_FUNCTION_CALL, &call);
            let mut final_32 = Vec::with_capacity(usize::from(op.comps));
            for i in 0..u32::from(op.comps) {
                let comp = writer.id();
                writer.op(OP_COMPOSITE_EXTRACT, &[u, comp, res_vec, i]);
                final_32.push(comp);
            }
            if !op.d16 {
                for (i, bits_id) in final_32.into_iter().enumerate() {
                    let (_, value) = inst.writes[i];
                    if !self.uses_exec {
                        let dst = self.slot(value, offset)?;
                        writer.op(OP_COPY_OBJECT, &[u, dst, bits_id]);
                    }
                    self.finish_vector_pc_safe(writer, defined, inst, value, bits_id, Ty::U32)?;
                }
                return Ok(());
            }
            let rt_d16_fn = self.rt_load_d16_half_fn.ok_or(ShaderError::Unsupported {
                offset,
                what: "runtime typed d16 helper",
            })?;
            let Some(Operand::Vector { reg: data_reg, .. }) = data else {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "load destination",
                });
            };
            let mut halves = Vec::with_capacity(usize::from(op.comps));
            for bits_id in final_32 {
                let half = writer.id();
                writer.op(OP_FUNCTION_CALL, &[u, half, rt_d16_fn, bits_id, word3]);
                halves.push(half);
            }
            return self
                .write_d16_load_outputs(writer, defined, inst, op, *data_reg, &halves, offset);
        }

        let fns = self.typed_fns.ok_or(ShaderError::Unsupported {
            offset,
            what: "typed buffer helper",
        })?;
        let table = self.format_table.ok_or(ShaderError::Unsupported {
            offset,
            what: "runtime format table",
        })?;
        let table_elem_ptr = self.format_table_elem_ptr.ok_or(ShaderError::Unsupported {
            offset,
            what: "runtime format table",
        })?;

        let fmt_shifted = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, word3, self.k(12, offset)?);
        let fmt_code = self.binary(writer, OP_BITWISE_AND, fmt_shifted, self.k(0x7F, offset)?);
        let row_ptr = writer.id();
        writer.op(OP_ACCESS_CHAIN, &[table_elem_ptr, row_ptr, table, fmt_code]);
        let row_vec = writer.id();
        writer.op(OP_LOAD, &[uvec4_type, row_vec, row_ptr]);
        let extract = |writer: &mut Writer, comp: u32| -> u32 {
            let id = writer.id();
            writer.op(OP_COMPOSITE_EXTRACT, &[u, id, row_vec, comp]);
            id
        };
        let row_x = extract(writer, 0);
        let row_y = extract(writer, 1);
        let row_z = extract(writer, 2);
        let row_w = extract(writer, 3);
        let byte_field = |writer: &mut Writer, word: u32, idx: u32| -> Result<u32, ShaderError> {
            let shifted = if idx == 0 {
                word
            } else {
                self.binary(
                    writer,
                    OP_SHIFT_RIGHT_LOGICAL,
                    word,
                    self.k(8 * idx, offset)?,
                )
            };
            Ok(self.binary(writer, OP_BITWISE_AND, shifted, self.k(0xFF, offset)?))
        };

        let texel_bytes = byte_field(writer, row_x, 0)?;
        let row_comps = byte_field(writer, row_x, 1)?;
        let class = byte_field(writer, row_x, 2)?;
        let comp_align = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, row_x, self.k(24, offset)?);
        let mut comp_bits = [0u32; 4];
        let mut comp_shift = [0u32; 4];
        let mut comp_dword = [0u32; 4];
        for i in 0..4u32 {
            comp_bits[i as usize] = byte_field(writer, row_y, i)?;
            comp_shift[i as usize] = byte_field(writer, row_z, i)?;
            comp_dword[i as usize] = byte_field(writer, row_w, i)?;
        }

        // Unbound check: FORMAT == 0 / invalid format (texel_bytes == 0) or
        // non-buffer TYPE (word3[31:30] != 0), plus ADD_TID_ENABLE == 1 on
        // dynamic descriptors in Vertex/Fragment (RFC 0012 §9.4). Fold away the
        // TYPE check when word 3 is a compile-time constant.
        let has_format = self.compare(writer, OP_I_NOT_EQUAL, texel_bytes, self.zero);
        let scalar_const_w3 = w3_val.and_then(|val| self.scalar_const_u32.get(&val).copied());
        let mut bound = match scalar_const_w3 {
            Some(bits) if bits < 0x4000_0000 => has_format,
            Some(_) => self.false_id,
            None => {
                let rsrc_type =
                    self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, word3, self.k(30, offset)?);
                let is_buffer_type = self.compare(writer, OP_I_EQUAL, rsrc_type, self.zero);
                self.logical_and(writer, has_format, is_buffer_type)
            }
        };
        if !is_compute_or_mesh {
            let add_tid_sh =
                self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, word3, self.k(23, offset)?);
            let add_tid_bit = self.binary(writer, OP_BITWISE_AND, add_tid_sh, self.one);
            let no_add_tid = self.compare(writer, OP_I_EQUAL, add_tid_bit, self.zero);
            bound = self.logical_and(writer, bound, no_add_tid);
        }
        let is_subword = self.compare(writer, OP_U_LESS_THAN, texel_bytes, self.k(4, offset)?);
        let eff_align = self.select(writer, u, is_subword, self.one, comp_align);

        let (address, base_address, stride, vindex64, in_elem_off64, byte_off64, soffset_full64) =
            self.runtime_buffer_address(
                writer,
                defined,
                inst,
                *rsrc,
                addr_reg,
                *idxen,
                *offen,
                *immediate,
                word3,
                eff_align,
                use_add_tid,
                soffset_slot,
                offset,
            )?;
        let access64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, access64, texel_bytes]);
        let in_bounds = self.mubuf_bounds(
            writer,
            size,
            word3,
            stride,
            vindex64,
            in_elem_off64,
            byte_off64,
            address,
            base_address,
            access64,
            soffset_full64,
            offset,
        )?;

        let exec_guard = self.side_effect_guard(writer, defined, inst)?;
        let valid_access = self.logical_and(writer, bound, in_bounds);
        let mem_allowed = match exec_guard {
            Some(guard) => self.logical_and(writer, valid_access, guard),
            None => valid_access,
        };

        let is_uint = self.compare(writer, OP_I_EQUAL, class, self.k(4, offset)?);
        let is_sint = self.compare(writer, OP_I_EQUAL, class, self.k(5, offset)?);
        let is_int = self.logical_or(writer, is_uint, is_sint);

        // Store path: apply the 4-channel DST_SEL swizzle dynamically to the
        // input components before encoding (constant non-identity DST_SEL was
        // already refused above).
        let store_allowed = mem_allowed;

        let Some(Operand::Vector { reg, .. }) = data else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "store data",
            });
        };
        let sub1_fn = self.phys_subword_stores[0].ok_or(ShaderError::Unsupported {
            offset,
            what: "subword store helper",
        })?;
        let sub2_fn = self.phys_subword_stores[1].ok_or(ShaderError::Unsupported {
            offset,
            what: "subword store helper",
        })?;
        let wide_store_fn = self
            .unaligned_wide_store_fn
            .ok_or(ShaderError::Unsupported {
                offset,
                what: "unaligned wide store helper",
            })?;
        let dw_fn = self.guarded_store.ok_or(ShaderError::Unsupported {
            offset,
            what: "buffer store helper",
        })?;
        let four64 = *self.u64_constants.get(&4).ok_or(ShaderError::Unsupported {
            offset,
            what: "buffer access size",
        })?;
        // Read all source VGPRs and split the byte address before any inline
        // structured branch so `bitcast_cache` entries stay in the dominating
        // block.
        let mut raw_vdata = [self.zero; 4];
        if !op.d16 {
            for (i, slot) in raw_vdata.iter_mut().enumerate().take(usize::from(op.comps)) {
                *slot = self.read_vdata_u32(
                    writer,
                    defined,
                    inst,
                    reg + i as u8,
                    false,
                    "store value",
                    offset,
                )?;
            }
        } else {
            let n_vregs = usize::from(op.comps).div_ceil(2);
            for (idx, slot) in raw_vdata.iter_mut().enumerate().take(n_vregs) {
                *slot = self.read_vdata_u32(
                    writer,
                    defined,
                    inst,
                    reg + idx as u8,
                    false,
                    "store value",
                    offset,
                )?;
            }
        }
        let (word0, byte_in_word) = self.split_phys_byte_address(writer, address, offset)?;
        let sel_one = self.select(writer, u, is_int, self.one, self.k(0x3F80_0000, offset)?);

        if self.can_split_store_block() {
            let k_2 = self.k(2, offset)?;
            let k_3 = self.k(3, offset)?;
            let k_4 = self.k(4, offset)?;
            let k_5 = self.k(5, offset)?;
            let k_6 = self.k(6, offset)?;
            let k_7 = self.k(7, offset)?;
            let k_8 = self.k(8, offset)?;
            let k_12 = self.k(12, offset)?;
            let k_16 = self.k(16, offset)?;
            let comp_consts = [
                self.zero,
                self.one,
                k_2,
                k_3,
                self.k(0, offset)?,
                self.k(3, offset)?,
                self.k(6, offset)?,
                self.k(9, offset)?,
            ];
            let prev_inline = self.in_inline_branch.replace(true);
            let store_blk = writer.id();
            let store_merge = writer.id();
            writer.op(OP_SELECTION_MERGE, &[store_merge, 0]);
            writer.op(
                OP_BRANCH_CONDITIONAL,
                &[store_allowed, store_blk, store_merge],
            );

            writer.op(OP_LABEL, &[store_blk]);
            let mut in_32 = [self.zero; 4];
            if !op.d16 {
                in_32 = raw_vdata;
            } else {
                for (i, slot) in in_32.iter_mut().enumerate().take(usize::from(op.comps)) {
                    let raw = raw_vdata[i / 2];
                    let high = op.d16_hi || (i % 2 == 1);
                    let h = self.shift_half(writer, raw, high, offset)?;
                    let u_val = self.mask16(writer, h, offset)?;
                    let s_val = self.extend16(writer, h, true, offset)?;
                    let f = self.half_to_f32(writer, h, false, offset)?;
                    let f_val = self.bitcast(writer, u, f);
                    let int_val = self.select(writer, u, is_sint, s_val, u_val);
                    *slot = self.select(writer, u, is_int, int_val, f_val);
                }
            }

            let emit_comp = |writer: &mut Writer, i: usize, prev_dw: [u32; 4]| -> [u32; 4] {
                let ds_shifted = if i == 0 {
                    word3
                } else {
                    self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, word3, comp_consts[4 + i])
                };
                let ds = self.binary(writer, OP_BITWISE_AND, ds_shifted, k_7);
                let is1 = self.compare(writer, OP_I_EQUAL, ds, self.one);
                let is4 = self.compare(writer, OP_I_EQUAL, ds, k_4);
                let is5 = self.compare(writer, OP_I_EQUAL, ds, k_5);
                let is6 = self.compare(writer, OP_I_EQUAL, ds, k_6);
                let is7 = self.compare(writer, OP_I_EQUAL, ds, k_7);
                let mut source = self.select(writer, u, is7, in_32[3], self.zero);
                source = self.select(writer, u, is6, in_32[2], source);
                source = self.select(writer, u, is5, in_32[1], source);
                source = self.select(writer, u, is4, in_32[0], source);
                source = self.select(writer, u, is1, sel_one, source);
                let field = writer.id();
                writer.op(
                    OP_FUNCTION_CALL,
                    &[u, field, fns.encode, source, class, comp_bits[i]],
                );
                let placed = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, field, comp_shift[i]);
                let mut out_dw = prev_dw;
                for d in 0..4usize {
                    let in_dw = self.compare(writer, OP_I_EQUAL, comp_dword[i], comp_consts[d]);
                    if prev_dw[d] == self.zero {
                        out_dw[d] = self.select(writer, u, in_dw, placed, self.zero);
                    } else {
                        let or_val = self.binary(writer, OP_BITWISE_OR, prev_dw[d], placed);
                        out_dw[d] = self.select(writer, u, in_dw, or_val, prev_dw[d]);
                    }
                }
                out_dw
            };

            // Component 0 is always present for bound formats (store_allowed implies bound).
            let mut dwords = emit_comp(writer, 0, [self.zero; 4]);
            let mut cur_lbl = store_blk;
            for i in 1..4usize {
                let has_comp = self.compare(writer, OP_U_LESS_THAN, comp_consts[i], row_comps);
                let comp_blk = writer.id();
                let comp_merge = writer.id();
                writer.op(OP_SELECTION_MERGE, &[comp_merge, 0]);
                writer.op(OP_BRANCH_CONDITIONAL, &[has_comp, comp_blk, comp_merge]);

                writer.op(OP_LABEL, &[comp_blk]);
                let updated = emit_comp(writer, i, dwords);
                writer.op(OP_BRANCH, &[comp_merge]);

                writer.op(OP_LABEL, &[comp_merge]);
                let mut merged = [0u32; 4];
                for d in 0..4usize {
                    let phi = writer.id();
                    writer.op(OP_PHI, &[u, phi, updated[d], comp_blk, dwords[d], cur_lbl]);
                    merged[d] = phi;
                }
                dwords = merged;
                cur_lbl = comp_merge;
            }

            let sub_blk = writer.id();
            let dw_blk = writer.id();
            let mem_merge = writer.id();
            writer.op(OP_SELECTION_MERGE, &[mem_merge, 0]);
            writer.op(OP_BRANCH_CONDITIONAL, &[is_subword, sub_blk, dw_blk]);

            // Subword store: 1B or 2B.
            writer.op(OP_LABEL, &[sub_blk]);
            let is_1byte = self.compare(writer, OP_I_EQUAL, texel_bytes, self.one);
            let sub1_blk = writer.id();
            let sub2_blk = writer.id();
            let sub_merge = writer.id();
            writer.op(OP_SELECTION_MERGE, &[sub_merge, 0]);
            writer.op(OP_BRANCH_CONDITIONAL, &[is_1byte, sub1_blk, sub2_blk]);

            writer.op(OP_LABEL, &[sub1_blk]);
            let out1 = writer.id();
            writer.op(
                OP_FUNCTION_CALL,
                &[
                    self.void_type,
                    out1,
                    sub1_fn,
                    word0,
                    byte_in_word,
                    dwords[0],
                    self.true_id,
                ],
            );
            writer.op(OP_BRANCH, &[sub_merge]);

            writer.op(OP_LABEL, &[sub2_blk]);
            let is_2byte = self.compare(writer, OP_I_EQUAL, texel_bytes, k_2);
            let out2 = writer.id();
            writer.op(
                OP_FUNCTION_CALL,
                &[
                    self.void_type,
                    out2,
                    sub2_fn,
                    word0,
                    byte_in_word,
                    dwords[0],
                    is_2byte,
                ],
            );
            writer.op(OP_BRANCH, &[sub_merge]);

            writer.op(OP_LABEL, &[sub_merge]);
            writer.op(OP_BRANCH, &[mem_merge]);

            // 4B+ store: branch on alignment.
            writer.op(OP_LABEL, &[dw_blk]);
            let is_unaligned_byte = self.compare(writer, OP_I_NOT_EQUAL, byte_in_word, self.zero);
            let has_8b = self.compare(writer, OP_U_GREATER_THAN_EQUAL, texel_bytes, k_8);
            let unal_blk = writer.id();
            let al_blk = writer.id();
            let dw_merge = writer.id();
            writer.op(OP_SELECTION_MERGE, &[dw_merge, 0]);
            writer.op(
                OP_BRANCH_CONDITIONAL,
                &[is_unaligned_byte, unal_blk, al_blk],
            );

            writer.op(OP_LABEL, &[unal_blk]);
            let out_wide = writer.id();
            writer.op(
                OP_FUNCTION_CALL,
                &[
                    self.void_type,
                    out_wide,
                    wide_store_fn,
                    word0,
                    byte_in_word,
                    dwords[0],
                    dwords[1],
                    has_8b,
                    self.true_id,
                ],
            );
            writer.op(OP_BRANCH, &[dw_merge]);

            writer.op(OP_LABEL, &[al_blk]);
            let out_dw0 = writer.id();
            writer.op(
                OP_FUNCTION_CALL,
                &[
                    self.void_type,
                    out_dw0,
                    dw_fn,
                    address,
                    dwords[0],
                    self.true_id,
                ],
            );
            let al8_blk = writer.id();
            let al8_merge = writer.id();
            writer.op(OP_SELECTION_MERGE, &[al8_merge, 0]);
            writer.op(OP_BRANCH_CONDITIONAL, &[has_8b, al8_blk, al8_merge]);

            writer.op(OP_LABEL, &[al8_blk]);
            let addr1 = writer.id();
            writer.op(OP_IADD, &[self.u64_type, addr1, address, four64]);
            let out_dw1 = writer.id();
            writer.op(
                OP_FUNCTION_CALL,
                &[
                    self.void_type,
                    out_dw1,
                    dw_fn,
                    addr1,
                    dwords[1],
                    self.true_id,
                ],
            );
            let has_12b = self.compare(writer, OP_U_GREATER_THAN_EQUAL, texel_bytes, k_12);
            let al12_blk = writer.id();
            let al12_merge = writer.id();
            writer.op(OP_SELECTION_MERGE, &[al12_merge, 0]);
            writer.op(OP_BRANCH_CONDITIONAL, &[has_12b, al12_blk, al12_merge]);

            writer.op(OP_LABEL, &[al12_blk]);
            let addr2 = writer.id();
            writer.op(OP_IADD, &[self.u64_type, addr2, addr1, four64]);
            let out_dw2 = writer.id();
            writer.op(
                OP_FUNCTION_CALL,
                &[
                    self.void_type,
                    out_dw2,
                    dw_fn,
                    addr2,
                    dwords[2],
                    self.true_id,
                ],
            );
            let has_16b = self.compare(writer, OP_U_GREATER_THAN_EQUAL, texel_bytes, k_16);
            let al16_blk = writer.id();
            let al16_merge = writer.id();
            writer.op(OP_SELECTION_MERGE, &[al16_merge, 0]);
            writer.op(OP_BRANCH_CONDITIONAL, &[has_16b, al16_blk, al16_merge]);

            writer.op(OP_LABEL, &[al16_blk]);
            let addr3 = writer.id();
            writer.op(OP_IADD, &[self.u64_type, addr3, addr2, four64]);
            let out_dw3 = writer.id();
            writer.op(
                OP_FUNCTION_CALL,
                &[
                    self.void_type,
                    out_dw3,
                    dw_fn,
                    addr3,
                    dwords[3],
                    self.true_id,
                ],
            );
            writer.op(OP_BRANCH, &[al16_merge]);

            writer.op(OP_LABEL, &[al16_merge]);
            writer.op(OP_BRANCH, &[al12_merge]);

            writer.op(OP_LABEL, &[al12_merge]);
            writer.op(OP_BRANCH, &[al8_merge]);

            writer.op(OP_LABEL, &[al8_merge]);
            writer.op(OP_BRANCH, &[dw_merge]);

            writer.op(OP_LABEL, &[dw_merge]);
            writer.op(OP_BRANCH, &[mem_merge]);

            writer.op(OP_LABEL, &[mem_merge]);
            writer.op(OP_BRANCH, &[store_merge]);

            writer.op(OP_LABEL, &[store_merge]);
            self.in_inline_branch.set(prev_inline);
            return Ok(());
        }

        // Fallback when the enclosing block's label is referenced as an OpPhi
        // predecessor or OpLoopMerge header by `structure.rs`: keep the block
        // unsplit while still benefiting from `OpSwitch` inside `fns.encode`.
        let mut in_32 = [self.zero; 4];
        if !op.d16 {
            in_32 = raw_vdata;
        } else {
            for (i, slot) in in_32.iter_mut().enumerate().take(usize::from(op.comps)) {
                let raw = raw_vdata[i / 2];
                let high = op.d16_hi || (i % 2 == 1);
                let h = self.shift_half(writer, raw, high, offset)?;
                let u_val = self.mask16(writer, h, offset)?;
                let s_val = self.extend16(writer, h, true, offset)?;
                let f = self.half_to_f32(writer, h, false, offset)?;
                let f_val = self.bitcast(writer, u, f);
                let int_val = self.select(writer, u, is_sint, s_val, u_val);
                *slot = self.select(writer, u, is_int, int_val, f_val);
            }
        }
        let mut dwords = [self.zero; 4];
        for i in 0..4usize {
            let ds_shifted = if i == 0 {
                word3
            } else {
                self.binary(
                    writer,
                    OP_SHIFT_RIGHT_LOGICAL,
                    word3,
                    self.k(3 * i as u32, offset)?,
                )
            };
            let ds = self.binary(writer, OP_BITWISE_AND, ds_shifted, self.k(7, offset)?);
            let is1 = self.compare(writer, OP_I_EQUAL, ds, self.one);
            let is4 = self.compare(writer, OP_I_EQUAL, ds, self.k(4, offset)?);
            let is5 = self.compare(writer, OP_I_EQUAL, ds, self.k(5, offset)?);
            let is6 = self.compare(writer, OP_I_EQUAL, ds, self.k(6, offset)?);
            let is7 = self.compare(writer, OP_I_EQUAL, ds, self.k(7, offset)?);
            let mut source = self.select(writer, u, is7, in_32[3], self.zero);
            source = self.select(writer, u, is6, in_32[2], source);
            source = self.select(writer, u, is5, in_32[1], source);
            source = self.select(writer, u, is4, in_32[0], source);
            source = self.select(writer, u, is1, sel_one, source);
            let field = writer.id();
            writer.op(
                OP_FUNCTION_CALL,
                &[u, field, fns.encode, source, class, comp_bits[i]],
            );
            let shifted = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, field, comp_shift[i]);
            let has_comp =
                self.compare(writer, OP_U_LESS_THAN, self.k(i as u32, offset)?, row_comps);
            let placed = self.select(writer, u, has_comp, shifted, self.zero);
            for d in 0..4u32 {
                let in_dw = self.compare(writer, OP_I_EQUAL, comp_dword[i], self.k(d, offset)?);
                let contrib = self.select(writer, u, in_dw, placed, self.zero);
                dwords[d as usize] = if dwords[d as usize] == self.zero {
                    contrib
                } else {
                    self.binary(writer, OP_BITWISE_OR, dwords[d as usize], contrib)
                };
            }
        }

        let not_subword = writer.id();
        writer.op(OP_LOGICAL_NOT, &[self.bool_type, not_subword, is_subword]);
        let sub_allow = self.logical_and(writer, store_allowed, is_subword);
        let is_1byte = self.compare(writer, OP_I_EQUAL, texel_bytes, self.one);
        let is_2byte = self.compare(writer, OP_I_EQUAL, texel_bytes, self.k(2, offset)?);
        let allow_1 = self.logical_and(writer, sub_allow, is_1byte);
        let allow_2 = self.logical_and(writer, sub_allow, is_2byte);
        let out1 = writer.id();
        writer.op(
            OP_FUNCTION_CALL,
            &[
                self.void_type,
                out1,
                sub1_fn,
                word0,
                byte_in_word,
                dwords[0],
                allow_1,
            ],
        );
        let out2 = writer.id();
        writer.op(
            OP_FUNCTION_CALL,
            &[
                self.void_type,
                out2,
                sub2_fn,
                word0,
                byte_in_word,
                dwords[0],
                allow_2,
            ],
        );
        let is_unaligned_byte = self.compare(writer, OP_I_NOT_EQUAL, byte_in_word, self.zero);
        let is_aligned_byte = writer.id();
        writer.op(
            OP_LOGICAL_NOT,
            &[self.bool_type, is_aligned_byte, is_unaligned_byte],
        );
        let unaligned_dw = self.logical_and(writer, not_subword, is_unaligned_byte);
        let unaligned_4b_allow = self.logical_and(writer, store_allowed, unaligned_dw);
        let has_8b = self.compare(
            writer,
            OP_U_GREATER_THAN_EQUAL,
            texel_bytes,
            self.k(8, offset)?,
        );
        let out_wide = writer.id();
        writer.op(
            OP_FUNCTION_CALL,
            &[
                self.void_type,
                out_wide,
                wide_store_fn,
                word0,
                byte_in_word,
                dwords[0],
                dwords[1],
                has_8b,
                unaligned_4b_allow,
            ],
        );

        let aligned_dw = self.logical_and(writer, not_subword, is_aligned_byte);
        let dw_allow = self.logical_and(writer, store_allowed, aligned_dw);
        let mut cur_addr = address;
        for (i, &dw) in dwords.iter().enumerate() {
            let min_bytes = 4 * (i as u32 + 1);
            let allow_dw = if i == 0 {
                dw_allow
            } else {
                let has_dw = self.compare(
                    writer,
                    OP_U_GREATER_THAN_EQUAL,
                    texel_bytes,
                    self.k(min_bytes, offset)?,
                );
                self.logical_and(writer, dw_allow, has_dw)
            };
            let out = writer.id();
            writer.op(
                OP_FUNCTION_CALL,
                &[self.void_type, out, dw_fn, cur_addr, dw, allow_dw],
            );
            if i < 3 {
                let next = writer.id();
                writer.op(OP_IADD, &[self.u64_type, next, cur_addr, four64]);
                cur_addr = next;
            }
        }
        Ok(())
    }

    /// True when splitting the current block in `main` with an inline
    /// `OpSelectionMerge` + `OpLabel` will not invalidate `OpPhi` predecessor
    /// ids or `OpLoopMerge` headers emitted by `structure.rs`.
    fn can_split_store_block(&self) -> bool {
        let Some(cur) = self.current_block.get() else {
            return false;
        };
        if self.plan.in_ladder.get(cur).copied().flatten().is_some()
            || self.plan.ladder_at.get(cur).copied().flatten().is_some()
            || self.plan.header_body.get(cur).copied().flatten().is_some()
        {
            return false;
        }
        if self
            .plan
            .loops
            .iter()
            .any(|lp| lp.header == cur || lp.latches.contains(&cur))
        {
            return false;
        }
        if self
            .plan
            .merges
            .iter()
            .any(|m| m.from_blocks.contains(&cur) || m.edges.iter().any(|&(f, _)| f == cur))
        {
            return false;
        }
        !self
            .program
            .blocks
            .iter()
            .any(|b| b.preds.contains(&cur) && b.phis.iter().any(|p| self.live.contains(&p.value)))
    }

    /// `floor(|x| * top + 0.5)` for a finite `|x| < 1`, and `top` for `|x| >= 1`
    /// (a NaN lands in that arm and is replaced by the caller), computed on the
    /// f32's own bits so no float rounding intervenes: `|x| = m * 2^(e - 150)`,
    /// so the result is `(m * top + 2^(s - 1)) >> s` with `s = 150 - e`.
    fn normalised_magnitude(
        &self,
        writer: &mut Writer,
        source: u32,
        top: u32,
        at: usize,
    ) -> Result<u32, ShaderError> {
        let abs = self.binary(writer, OP_BITWISE_AND, source, self.k(0x7FFF_FFFF, at)?);
        let one_bits = self.k(0x3F80_0000, at)?;
        let at_least_one = self.compare(writer, OP_U_GREATER_THAN_EQUAL, abs, one_bits);
        let exponent = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, abs, self.k(23, at)?);
        let fraction = self.binary(writer, OP_BITWISE_AND, abs, self.k(0x7F_FFFF, at)?);
        let normal = self.compare(writer, OP_I_NOT_EQUAL, exponent, self.zero);
        let implicit = self.k(0x80_0000, at)?;
        let hidden = self.select(writer, self.u32_type, normal, implicit, self.zero);
        let mantissa = self.binary(writer, OP_BITWISE_OR, fraction, hidden);
        // A subnormal shares the smallest normal exponent's scale.
        let scale = self.glsl(writer, self.u32_type, GLSL_UMAX, &[exponent, self.one]);
        let raw_shift = self.binary(writer, OP_I_SUB, self.k(150, at)?, scale);
        let limit = self.k(63, at)?;
        let shift = self.glsl(writer, self.u32_type, GLSL_UMIN, &[raw_shift, limit]);
        let wide = |writer: &mut Writer, value: u32| {
            let id = writer.id();
            writer.op(OP_U_CONVERT, &[self.u64_type, id, value]);
            id
        };
        let mantissa64 = wide(writer, mantissa);
        let top64 = wide(writer, top);
        let shift64 = wide(writer, shift);
        let one64 = *self.u64_constants.get(&1).ok_or(ShaderError::Unsupported {
            offset: at,
            what: "buffer access size",
        })?;
        let u64_type = self.u64_type;
        let product = writer.id();
        writer.op(OP_IMUL, &[u64_type, product, mantissa64, top64]);
        let bit = writer.id();
        writer.op(OP_SHIFT_LEFT_LOGICAL, &[u64_type, bit, one64, shift64]);
        let half = writer.id();
        writer.op(OP_SHIFT_RIGHT_LOGICAL, &[u64_type, half, bit, one64]);
        let sum = writer.id();
        writer.op(OP_IADD, &[u64_type, sum, product, half]);
        let rounded64 = writer.id();
        writer.op(OP_SHIFT_RIGHT_LOGICAL, &[u64_type, rounded64, sum, shift64]);
        let rounded = writer.id();
        writer.op(OP_U_CONVERT, &[self.u32_type, rounded, rounded64]);
        Ok(self.select(writer, self.u32_type, at_least_one, top, rounded))
    }

    /// `f32` bits to `f16` bits, rounding toward zero (RFC 0012 section 6.2):
    /// a finite source above the range stores the largest finite value, an
    /// infinity stays one, a NaN stores `0x7E00`, and a source too small for
    /// the smallest subnormal stores a signed zero.
    fn f32_to_f16_truncated(
        &self,
        writer: &mut Writer,
        source: u32,
        at: usize,
    ) -> Result<u32, ShaderError> {
        let u = self.u32_type;
        let abs = self.binary(writer, OP_BITWISE_AND, source, self.k(0x7FFF_FFFF, at)?);
        let high = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, source, self.k(16, at)?);
        let sign = self.binary(writer, OP_BITWISE_AND, high, self.k(0x8000, at)?);
        let infinity_bits = self.k(0x7F80_0000, at)?;
        let nan = self.compare(writer, OP_U_GREATER_THAN, abs, infinity_bits);
        let infinity = self.compare(writer, OP_I_EQUAL, abs, infinity_bits);
        let range = self.k(0x4780_0000, at)?;
        let big = self.compare(writer, OP_U_GREATER_THAN_EQUAL, abs, range);
        let smallest = self.k(0x3880_0000, at)?;
        let is_normal = self.compare(writer, OP_U_GREATER_THAN_EQUAL, abs, smallest);
        let rebased = self.binary(writer, OP_I_SUB, abs, self.k(0x3800_0000, at)?);
        let normal = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, rebased, self.k(13, at)?);
        let exponent = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, abs, self.k(23, at)?);
        let fraction = self.binary(writer, OP_BITWISE_AND, abs, self.k(0x7F_FFFF, at)?);
        let mantissa = self.binary(writer, OP_BITWISE_OR, fraction, self.k(0x80_0000, at)?);
        let raw_shift = self.binary(writer, OP_I_SUB, self.k(126, at)?, exponent);
        let shift = self.glsl(writer, u, GLSL_UMIN, &[raw_shift, self.k(31, at)?]);
        let subnormal = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, mantissa, shift);
        let magnitude = self.select(writer, u, is_normal, normal, subnormal);
        let magnitude = self.select(writer, u, big, self.k(0x7BFF, at)?, magnitude);
        let value = self.binary(writer, OP_BITWISE_OR, sign, magnitude);
        let signed_infinity = self.binary(writer, OP_BITWISE_OR, sign, self.k(0x7C00, at)?);
        let value = self.select(writer, u, infinity, signed_infinity, value);
        Ok(self.select(writer, u, nan, self.k(0x7E00, at)?, value))
    }
}
