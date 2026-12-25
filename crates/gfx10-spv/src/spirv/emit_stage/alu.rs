//! The ALU instruction arms: moves, compares, `v_cndmask_b32`, the
//! `alu_spec` table, the fused and legacy multiply-adds, and the legacy float
//! rules (denormal flush and revolution reduction).
use super::*;

pub(super) fn uses_legacy_mul(name: &str) -> bool {
    matches!(name, "v_mul_legacy_f32" | "v_mad_legacy_f32")
}

pub(super) fn uses_flush_denormal(name: &str) -> bool {
    uses_legacy_mul(name)
        || matches!(
            name,
            "v_mad_f32"
                | "v_madmk_f32"
                | "v_madak_f32"
                | "v_mac_f32"
                | "v_rcp_f32"
                | "v_rcp_iflag_f32"
        )
}

/// Shared module-level helper: `f32 flush_denormal(f32 x)`.
///
/// `abs(x) < 2^-126` is true for a denormal and for either zero, and false
/// for a normal, an infinity and a NaN. A zero maps to itself once the sign
/// is rebuilt from the bit pattern, so the test needs no case for it.
/// Comparing the absolute value is safe whether the device keeps denormals
/// or flushes them: in both cases the test is true for them.
#[allow(clippy::too_many_arguments)]
pub(super) fn flush_denormal_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    f32_type: u32,
    u32_type: u32,
    bool_type: u32,
    glsl: u32,
    min_normal: u32,
    sign_bit: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[f32_type, function, FN_CONTROL_DONT_INLINE, function_type],
    );
    let x = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[f32_type, x]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    // GLSL FAbs=4.
    let abs = writer.id();
    writer.op(OP_EXT_INST, &[f32_type, abs, glsl, 4, x]);
    let denormal = writer.id();
    writer.op(OP_F_ORD_LESS_THAN, &[bool_type, denormal, abs, min_normal]);
    let bits = writer.id();
    writer.op(OP_BITCAST, &[u32_type, bits, x]);
    let sign = writer.id();
    writer.op(OP_BITWISE_AND, &[u32_type, sign, bits, sign_bit]);
    let flushed = writer.id();
    writer.op(OP_SELECT, &[u32_type, flushed, denormal, sign, bits]);
    let result = writer.id();
    writer.op(OP_BITCAST, &[f32_type, result, flushed]);
    writer.op(OP_RETURN_VALUE, &[result]);
    writer.op(OP_FUNCTION_END, &[]);
}

/// Shared module-level helper: `f32 legacy_mul(f32 left, f32 right)`.
///
/// Flushes both operands to signed zero, multiplies into `product_id`
/// (decorated `NoContraction` in the header so a driver cannot fuse or
/// re-associate across it), flushes a denormal product, and replaces
/// `0.0 * anything` (including `±inf` and `NaN`) with `+0.0`.
#[allow(clippy::too_many_arguments)]
pub(super) fn legacy_mul_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    f32_type: u32,
    u32_type: u32,
    bool_type: u32,
    flush_denormal_fn: u32,
    product_id: u32,
    abs_mask: u32,
    zero: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[f32_type, function, FN_CONTROL_DONT_INLINE, function_type],
    );
    let left_in = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[f32_type, left_in]);
    let right_in = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[f32_type, right_in]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    let left = writer.id();
    writer.op(
        OP_FUNCTION_CALL,
        &[f32_type, left, flush_denormal_fn, left_in],
    );
    let right = writer.id();
    writer.op(
        OP_FUNCTION_CALL,
        &[f32_type, right, flush_denormal_fn, right_in],
    );
    writer.op(OP_FMUL, &[f32_type, product_id, left, right]);
    let flushed = writer.id();
    writer.op(
        OP_FUNCTION_CALL,
        &[f32_type, flushed, flush_denormal_fn, product_id],
    );
    let left_bits = writer.id();
    writer.op(OP_BITCAST, &[u32_type, left_bits, left]);
    let left_abs = writer.id();
    writer.op(OP_BITWISE_AND, &[u32_type, left_abs, left_bits, abs_mask]);
    let left_zero = writer.id();
    writer.op(OP_I_EQUAL, &[bool_type, left_zero, left_abs, zero]);
    let right_bits = writer.id();
    writer.op(OP_BITCAST, &[u32_type, right_bits, right]);
    let right_abs = writer.id();
    writer.op(OP_BITWISE_AND, &[u32_type, right_abs, right_bits, abs_mask]);
    let right_zero = writer.id();
    writer.op(OP_I_EQUAL, &[bool_type, right_zero, right_abs, zero]);
    let any_zero = writer.id();
    writer.op(OP_LOGICAL_OR, &[bool_type, any_zero, left_zero, right_zero]);
    let flushed_bits = writer.id();
    writer.op(OP_BITCAST, &[u32_type, flushed_bits, flushed]);
    let res_bits = writer.id();
    writer.op(
        OP_SELECT,
        &[u32_type, res_bits, any_zero, zero, flushed_bits],
    );
    let out = writer.id();
    writer.op(OP_BITCAST, &[f32_type, out, res_bits]);
    writer.op(OP_RETURN_VALUE, &[out]);
    writer.op(OP_FUNCTION_END, &[]);
}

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
    pub(super) fn med3_f32(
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

    /// Flush a denormal to signed zero the way the legacy float ops do.
    ///
    /// `abs(x) < 2^-126` is true for a denormal and for either zero, and
    /// false for a normal, an infinity and a NaN. A zero maps to itself once
    /// the sign is rebuilt from the bit pattern, so the test needs no case
    /// for it. Comparing the absolute value is safe whether the device keeps
    /// denormals or flushes them: in both cases the test is true for them.
    fn flush_denormal(
        &self,
        writer: &mut Writer,
        id: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let flushed = writer.id();
        self.flush_denormal_to(writer, id, flushed, offset)?;
        Ok(flushed)
    }

    /// [`Self::flush_denormal`] into an id the caller already has.
    fn flush_denormal_to(
        &self,
        writer: &mut Writer,
        id: u32,
        target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let helper = self.flush_denormal_fn.ok_or(ShaderError::Unsupported {
            offset,
            what: "flush denormal helper",
        })?;
        writer.op(OP_FUNCTION_CALL, &[self.f32_type, target, helper, id]);
        Ok(())
    }

    /// Legacy f32 multiply (`v_mul_legacy_f32`, and the product of
    /// `v_mad_legacy_f32`): calls the shared `legacy_mul` helper.
    fn emit_legacy_mul(
        &self,
        writer: &mut Writer,
        left: u32,
        right: u32,
        target: Option<u32>,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let helper = self.legacy_mul_fn.ok_or(ShaderError::Unsupported {
            offset,
            what: "legacy mul helper",
        })?;
        let out = target.unwrap_or_else(|| writer.id());
        writer.op(OP_FUNCTION_CALL, &[self.f32_type, out, helper, left, right]);
        Ok(out)
    }

    /// The legacy multiply-add: flush its three operands, round the product,
    /// flush it, add, and flush the sum. `product` and `sum` are the ids the
    /// annotation section decorated `NoContraction`; the final (flushed) sum
    /// is written to `target`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn legacy_mad(
        &self,
        writer: &mut Writer,
        left: u32,
        right: u32,
        addend: u32,
        product: u32,
        sum: u32,
        target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let left = self.flush_denormal(writer, left, offset)?;
        let right = self.flush_denormal(writer, right, offset)?;
        let addend = self.flush_denormal(writer, addend, offset)?;
        writer.op(OP_FMUL, &[self.f32_type, product, left, right]);
        let rounded = self.flush_denormal(writer, product, offset)?;
        writer.op(OP_FADD, &[self.f32_type, sum, rounded, addend]);
        self.flush_denormal_to(writer, sum, target, offset)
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
    pub(super) fn revolution(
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
    pub(super) fn half_to_f32(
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

    fn allows_exec_b32_dst(&self, reg: Reg) -> bool {
        if self.program.wave64 {
            self.stage != Stage::Fragment && is_exec_reg(reg)
        } else {
            reg == Reg::S(crate::ir::EXEC)
        }
    }

    pub(super) fn alu_move(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let Some(source) = operands(inst).first().copied() else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if mask_flag(&source) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "mask flag operand",
            });
        }
        if name == "s_mov_b32" {
            for &(reg, value) in &inst.writes {
                if let Operand::Scalar { code, .. } = source
                    && let Some(src_val) = inst.read(Reg::S(code))
                    && let Some(class) = self.root_ptrs.get(&src_val)
                {
                    if !defined.contains(&src_val) {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "move source is not defined",
                        });
                    }
                    if !is_vcc_reg(reg) && !is_exec_reg(reg) && reg != Reg::S(crate::ir::M0) {
                        defined.insert(value);
                        return Ok(());
                    }
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: class.read_as_data(),
                    });
                }
                if is_exec_reg(reg) {
                    let what = "write to exec";
                    if !self.allows_exec_b32_dst(reg) {
                        return Err(ShaderError::Unsupported { offset, what });
                    }
                    let is_hi = reg == Reg::S(crate::ir::EXEC + 1);
                    let bool_id = self.int_dword_mask_bool_for_half(
                        writer, defined, inst, &source, is_hi, what,
                    )?;
                    let dst = self.slot(value, offset)?;
                    writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, bool_id]);
                    defined.insert(value);
                    return Ok(());
                }
                if is_vcc_reg(reg) && mask_operand(&source) == Some(Reg::Scc) {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "raw mask write",
                    });
                }
                if is_vcc_reg(reg)
                    && let Operand::Scalar { code, .. } = source
                    && is_vcc_reg(Reg::S(code))
                    && Reg::S(code) != reg
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "raw mask write",
                    });
                }
                let want = self.ty(value);
                if want == Ty::Bool {
                    let Operand::Scalar { code, .. } = source else {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "move source",
                        });
                    };
                    let src_val = inst.read(Reg::S(code)).ok_or(ShaderError::Unsupported {
                        offset,
                        what: "move source",
                    })?;
                    if !defined.contains(&src_val) {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "move source is not defined",
                        });
                    }
                    let dst = self.slot(value, offset)?;
                    writer.op(
                        OP_COPY_OBJECT,
                        &[self.bool_type, dst, self.slot(src_val, offset)?],
                    );
                    defined.insert(value);
                    return Ok(());
                }
                if let Operand::Scalar { code, .. } = source
                    && (is_exec_reg(Reg::S(code))
                        || inst
                            .read(Reg::S(code))
                            .is_some_and(|v| self.ty(v) == Ty::Bool))
                {
                    let u32_id = self.operand_int_or_mask_dword(writer, defined, inst, &source)?;
                    let converted = self.coerce(writer, u32_id, Ty::U32, want);
                    let dst = self.slot(value, offset)?;
                    writer.op(OP_COPY_OBJECT, &[self.type_id(want), dst, converted]);
                    defined.insert(value);
                    return Ok(());
                }
            }
        }
        let vmov_mask_dword = name == "v_mov_b32"
            && valu_plain_no_mods(inst)
            && matches!(source, Operand::Scalar { code, dwords: 1 }
                if is_exec_reg(Reg::S(code))
                    || inst
                        .read(Reg::S(code))
                        .is_some_and(|v| self.ty(v) == Ty::Bool));
        // EXEC as a dword is the whole wave's bits, not this
        // invocation's boolean.
        if !vmov_mask_dword
            && let Operand::Scalar { code, .. } = source
            && is_exec_reg(Reg::S(code))
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask read",
            });
        }
        let mut source_reg = None;
        let (source_id, source_ty) = if vmov_mask_dword {
            let u32_id = self.operand_int_or_mask_dword(writer, defined, inst, &source)?;
            (u32_id, Ty::U32)
        } else if let Some(reg) = mask_operand(&source) {
            let value = inst.read(reg).ok_or(ShaderError::Unsupported {
                offset,
                what: "move source",
            })?;
            if !defined.contains(&value) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "move source is not defined",
                });
            }
            source_reg = Some(reg);
            (self.slot(value, offset)?, Ty::Bool)
        } else if let Some(bits) = inline_bits(&source) {
            let id = *self
                .u32_constants
                .get(&bits)
                .ok_or(ShaderError::Unsupported {
                    offset,
                    what: "move literal",
                })?;
            (id, Ty::U32)
        } else {
            let reg = match source {
                Operand::Vector { reg, .. } => Reg::V(reg),
                Operand::Scalar { code, .. } => Reg::S(code),
                _ => {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "move source",
                    });
                }
            };
            let value = inst.read(reg).ok_or(ShaderError::Unsupported {
                offset,
                what: "move source",
            })?;
            if !defined.contains(&value) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "move source is not defined",
                });
            }
            if let Some(class) = self.root_ptrs.get(&value) {
                if name == "s_mov_b32"
                    && let [(Reg::S(dst), dst_val)] = inst.writes.as_slice()
                    && !is_vcc_reg(Reg::S(*dst))
                    && !is_exec_reg(Reg::S(*dst))
                    && *dst != crate::ir::M0
                {
                    defined.insert(*dst_val);
                    return Ok(());
                }
                return Err(ShaderError::Unsupported {
                    offset,
                    what: class.read_as_data(),
                });
            }
            source_reg = Some(reg);
            (self.slot(value, offset)?, self.ty(value))
        };
        for &(reg, value) in &inst.writes {
            if is_exec_reg(reg) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "write to exec",
                });
            }
            // A dword of a saved mask pair or VCC mask is a wave-wide bit
            // pattern on the hardware; the model has one boolean per
            // invocation, so it cannot be an ordinary dword. Only
            // `s_mov_b64` moves mask pairs, and only SCC is a 0/1 bit.
            if source_ty == Ty::Bool && source_reg.is_some_and(|src| src != Reg::Scc) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: if is_exec_reg(reg) || is_vcc_reg(reg) {
                        "raw mask write"
                    } else {
                        "raw mask read"
                    },
                });
            }
            let want = if is_exec_reg(reg) {
                Ty::Bool
            } else if source_ty == Ty::Bool {
                Ty::U32
            } else if let Fields::Valu(v) = &inst.fields {
                if v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0 {
                    Ty::F32
                } else if let Some(sdwa) = v.sdwa
                    && (sdwa.sext != 0 || sdwa.src_sel[0] != 6 || sdwa.dst_sel != 6)
                {
                    Ty::U32
                } else {
                    source_ty
                }
            } else {
                source_ty
            };
            let dst = self.slot(value, offset)?;
            if let Fields::Valu(v) = &inst.fields
                && (v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0 || v.sdwa.is_some())
            {
                let has_float = v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0;
                let old_u32 = self.read_old_dst_u32(writer, defined, inst, offset)?;
                let u32_src = self.coerce(writer, source_id, source_ty, Ty::U32);
                let mod_u32 =
                    self.apply_valu_src_mods(writer, u32_src, 0, Ty::U32, has_float, inst)?;
                let val = self.coerce(writer, mod_u32, Ty::U32, want);
                let target = if matches!(reg, Reg::V(_)) && self.uses_exec {
                    writer.id()
                } else {
                    dst
                };
                let has_post = (want == Ty::F32 && (v.omod != 0 || v.clamp))
                    || v.sdwa.is_some_and(|s| s.dst_sel != 6);
                if has_post {
                    self.apply_valu_post(writer, val, want, v, old_u32, target, offset)?;
                } else {
                    writer.op(OP_COPY_OBJECT, &[self.type_id(want), target, val]);
                }
                self.finish_vector_pc_safe(writer, defined, inst, value, target, want)?;
                continue;
            }
            let converted = self.coerce(writer, source_id, source_ty, want);
            if matches!(reg, Reg::V(_)) && self.uses_exec {
                self.select_write_pc_safe(writer, defined, inst, reg, dst, converted, want)?;
                defined.insert(value);
            } else {
                writer.op(OP_COPY_OBJECT, &[self.type_id(want), dst, converted]);
                defined.insert(value);
            }
        }
        Ok(())
    }

    /// The M0 index of a relative VGPR move: its id as `Ty::U32`, with the
    /// constant it provably holds when the root analysis found one.
    ///
    /// M0 is one register per wavefront (RDNA2 ISA section 3.7), so a
    /// lane-varying M0 has no single index to select with and is refused.
    ///
    /// The constant half is currently never taken: the root analysis skips
    /// M0 destinations when it records constants, so no M0 value is ever in
    /// the map and the select chain always runs. The result is exact either
    /// way; a constant-index shortcut would need the analysis to record M0.
    fn movrel_m0(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(u32, Option<u32>), ShaderError> {
        let offset = inst.machine.offset;
        let value = inst
            .read(Reg::S(crate::ir::M0))
            .ok_or(ShaderError::Unsupported {
                offset,
                what: "movrel m0",
            })?;
        if !defined.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "movrel m0 is not defined",
            });
        }
        if self.lane_varying.contains(&value) || self.ty(value) == Ty::Bool {
            return Err(ShaderError::Unsupported {
                offset,
                what: "movrel m0 non-uniform",
            });
        }
        let id = self.coerce(writer, self.slot(value, offset)?, self.ty(value), Ty::U32);
        Ok((id, self.const_u32.get(&value).copied()))
    }

    /// The size of the window a relative move may touch: `vgprs - base`, the
    /// range the IR names for the instruction. It is bounded by the declared
    /// VGPR count (at most 256 registers); anything else is refused.
    fn movrel_window(&self, inst: &Inst, base: u8) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let vgprs = u32::from(self.program.vgprs);
        if self.program.vgprs == 0 || self.program.vgprs > 256 || u32::from(base) >= vgprs {
            return Err(ShaderError::Unsupported {
                offset,
                what: "movrel window",
            });
        }
        Ok(vgprs - u32::from(base))
    }

    /// Define one VGPR write of a relative move or swap from its `Ty::U32`
    /// bits, keeping the old value on lanes EXEC switched off (ISA section
    /// 6.2.2: a thread only writes a result if its EXEC bit is set).
    fn movrel_define(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        reg: Reg,
        value: Value,
        new_u32: u32,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let want = self.ty(value);
        let converted = self.coerce(writer, new_u32, Ty::U32, want);
        let dst = self.slot(value, offset)?;
        if matches!(reg, Reg::V(_)) && self.uses_exec {
            self.select_write(writer, defined, inst, reg, dst, converted, want)?;
        } else {
            writer.op(OP_COPY_OBJECT, &[self.type_id(want), dst, converted]);
        }
        defined.insert(value);
        Ok(())
    }

    /// `v_movrels_b32 vD, vS`: `vD = VGPR[S + M0]` (ISA sections 6.6 and
    /// 12.8), under EXEC for the write. An index past the program's VGPRs
    /// reads VGPR0 (sections 3.6.1 and 6.2.6), so the select chain over the
    /// whole window `S .. vgprs` falls back to VGPR0: exact for every M0.
    pub(super) fn movrel_src(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        if !valu_plain_no_mods(inst) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "valu modifier",
            });
        }
        let Fields::Valu(v) = &inst.fields else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let Some(Operand::Vector { reg: base, .. }) = v.src.first() else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "movrel source",
            });
        };
        let Some(Operand::Vector { reg: dst, .. }) = &v.dst else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "movrel destination",
            });
        };
        let (base, dst) = (*base, *dst);
        let window = self.movrel_window(inst, base)?;
        let (m0_id, m0_const) = self.movrel_m0(writer, defined, inst)?;
        let var = self.movrel_var.expect("movrel var");
        let elem_ptr = self.movrel_elem_ptr.expect("movrel element ptr");
        let idx = match m0_const {
            Some(k) => {
                let target = if k < window { u32::from(base) + k } else { 0 };
                self.constant(Ty::U32, target, offset)?
            }
            None => {
                let base_id = self.constant(Ty::U32, u32::from(base), offset)?;
                let win_id = self.constant(Ty::U32, window, offset)?;
                let in_range = writer.id();
                writer.op(OP_U_LESS_THAN, &[self.bool_type, in_range, m0_id, win_id]);
                let target = writer.id();
                writer.op(OP_IADD, &[self.u32_type, target, base_id, m0_id]);
                let sel = writer.id();
                writer.op(
                    OP_SELECT,
                    &[self.u32_type, sel, in_range, target, self.zero],
                );
                sel
            }
        };
        let ptr = writer.id();
        writer.op(OP_ACCESS_CHAIN, &[elem_ptr, ptr, var, idx]);
        let picked = writer.id();
        writer.op(OP_LOAD, &[self.u32_type, picked, ptr]);
        let Some(&(_, value)) = inst.writes.iter().find(|&&(reg, _)| reg == Reg::V(dst)) else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "movrel destination",
            });
        };
        self.movrel_define(writer, defined, inst, Reg::V(dst), value, picked)
    }

    /// `v_movreld_b32 vD, vS`: `VGPR[D + M0] = vS` (ISA sections 6.6 and
    /// 12.8), under EXEC for the write. An index past the program's VGPRs
    /// writes nothing (sections 3.6.1 and 6.2.6), so an out-of-range write or
    /// inactive EXEC lane preserves the existing slot in `movrel_var`.
    pub(super) fn movrel_dst(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        if !valu_plain_no_mods(inst) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "valu modifier",
            });
        }
        let Fields::Valu(v) = &inst.fields else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let Some(Operand::Vector { reg: base, .. }) = &v.dst else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "movrel destination",
            });
        };
        let Some(source) = v.src.first().copied() else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let base = *base;
        let window = self.movrel_window(inst, base)?;
        let (m0_id, m0_const) = self.movrel_m0(writer, defined, inst)?;
        let source_id = self.operand(writer, defined, source, Ty::U32, inst)?;
        let var = self.movrel_var.expect("movrel var");
        let elem_ptr = self.movrel_elem_ptr.expect("movrel element ptr");
        let exec = if self.uses_exec {
            self.exec_mask(writer, defined, inst)?
        } else {
            None
        };
        match m0_const {
            Some(k) if k >= window => {}
            Some(k) => {
                let idx = self.constant(Ty::U32, u32::from(base) + k, offset)?;
                let ptr = writer.id();
                writer.op(OP_ACCESS_CHAIN, &[elem_ptr, ptr, var, idx]);
                let store_val = if let Some(exec_id) = exec {
                    let old = writer.id();
                    writer.op(OP_LOAD, &[self.u32_type, old, ptr]);
                    let sel = writer.id();
                    writer.op(OP_SELECT, &[self.u32_type, sel, exec_id, source_id, old]);
                    sel
                } else {
                    source_id
                };
                writer.op(OP_STORE, &[ptr, store_val]);
            }
            None => {
                let win_id = self.constant(Ty::U32, window, offset)?;
                let in_range = writer.id();
                writer.op(OP_U_LESS_THAN, &[self.bool_type, in_range, m0_id, win_id]);
                let cond = if let Some(exec_id) = exec {
                    let c = writer.id();
                    writer.op(OP_LOGICAL_AND, &[self.bool_type, c, exec_id, in_range]);
                    c
                } else {
                    in_range
                };
                let base_id = self.constant(Ty::U32, u32::from(base), offset)?;
                let target = writer.id();
                writer.op(OP_IADD, &[self.u32_type, target, base_id, m0_id]);
                let safe_idx = writer.id();
                writer.op(
                    OP_SELECT,
                    &[self.u32_type, safe_idx, cond, target, self.zero],
                );
                let ptr = writer.id();
                writer.op(OP_ACCESS_CHAIN, &[elem_ptr, ptr, var, safe_idx]);
                let old = writer.id();
                writer.op(OP_LOAD, &[self.u32_type, old, ptr]);
                let new_val = writer.id();
                writer.op(OP_SELECT, &[self.u32_type, new_val, cond, source_id, old]);
                writer.op(OP_STORE, &[ptr, new_val]);
            }
        }
        for r in u32::from(base)..u32::from(base) + window {
            let reg = Reg::V(r as u8);
            let Some(&(_, value)) = inst.writes.iter().find(|&&(w, _)| w == reg) else {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "movrel destination",
                });
            };
            if !self.live.contains(&value) {
                continue;
            }
            let idx = self.constant(Ty::U32, r, offset)?;
            let ptr = writer.id();
            writer.op(OP_ACCESS_CHAIN, &[elem_ptr, ptr, var, idx]);
            let want = self.ty(value);
            let dst = self.slot(value, offset)?;
            if want == Ty::U32 {
                writer.op(OP_LOAD, &[self.u32_type, dst, ptr]);
            } else {
                let raw = writer.id();
                writer.op(OP_LOAD, &[self.u32_type, raw, ptr]);
                let converted = self.coerce(writer, raw, Ty::U32, want);
                writer.op(OP_COPY_OBJECT, &[self.type_id(want), dst, converted]);
            }
            defined.insert(value);
        }
        Ok(())
    }

    /// `v_swap_b32 vD, vS` (ISA section 12.8): exchange the two VGPRs per
    /// lane, `tmp = D; D = S; S = tmp`, each write under EXEC so a lane
    /// switched off keeps both registers.
    pub(super) fn swap_regs(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        if !valu_plain_no_mods(inst) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "valu modifier",
            });
        }
        let Fields::Valu(v) = &inst.fields else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let Some(Operand::Vector { reg: src, .. }) = v.src.first() else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "swap operand",
            });
        };
        let Some(Operand::Vector { reg: dst, .. }) = &v.dst else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "swap operand",
            });
        };
        let (src, dst) = (*src, *dst);
        let mut operand = |reg: u8| -> Result<u32, ShaderError> {
            let old = inst.read(Reg::V(reg)).ok_or(ShaderError::Unsupported {
                offset,
                what: "swap operand",
            })?;
            if !defined.contains(&old) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "swap operand is not defined",
                });
            }
            Ok(self.coerce(writer, self.slot(old, offset)?, self.ty(old), Ty::U32))
        };
        let write_of = |reg: u8, skip_first: bool| -> Result<Value, ShaderError> {
            let mut found = inst.writes.iter().filter(|&&(w, _)| w == Reg::V(reg));
            let entry = if skip_first {
                found.nth(1)
            } else {
                found.next()
            };
            entry
                .map(|&(_, value)| value)
                .ok_or(ShaderError::Unsupported {
                    offset,
                    what: "swap operand",
                })
        };
        let dst_old_id = operand(dst)?;
        let src_old_id = operand(src)?;
        let dst_value = write_of(dst, false)?;
        let src_value = write_of(src, dst == src)?;
        self.movrel_define(writer, defined, inst, Reg::V(dst), dst_value, src_old_id)?;
        self.movrel_define(writer, defined, inst, Reg::V(src), src_value, dst_old_id)
    }

    /// Read a VALU operand and apply SDWA source selectors (`src_sel`/`sext`)
    /// and/or `abs`/`neg` modifiers when `want == Ty::F32` (in RDNA2 order:
    /// `abs` first, then `neg`).
    pub(super) fn valu_operand(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        index: usize,
        source: Operand,
        want: Ty,
        inst: &Inst,
    ) -> Result<u32, ShaderError> {
        let id = self.operand(writer, defined, source, want, inst)?;
        self.apply_valu_src_mods(writer, id, index, want, want == Ty::F32, inst)
    }

    /// Apply bitwise `abs`/`neg` on raw 32-bit IEEE-754 bits (`abs` first, then
    /// `neg`), preserving `-0.0`, `NaN` payloads, and denormals without relying
    /// on `SignedZeroInfNanPreserve`.
    pub(super) fn apply_abs_neg_bits(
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
        if abs && neg {
            // `-(abs(x))` sets the sign bit unconditionally.
            let sign_bit = self.constant(Ty::U32, SIGN_BIT, offset)?;
            let res = writer.id();
            writer.op(OP_BITWISE_OR, &[self.u32_type, res, bits, sign_bit]);
            Ok(res)
        } else if abs {
            let abs_mask = self.constant(Ty::U32, ABS_MASK, offset)?;
            let res = writer.id();
            writer.op(OP_BITWISE_AND, &[self.u32_type, res, bits, abs_mask]);
            Ok(res)
        } else {
            let sign_bit = self.constant(Ty::U32, SIGN_BIT, offset)?;
            let res = writer.id();
            writer.op(OP_BITWISE_XOR, &[self.u32_type, res, bits, sign_bit]);
            Ok(res)
        }
    }

    /// Extract and optionally sign-extend an SDWA source sub-dword (`BYTE_0..3`,
    /// `WORD_0..1`, `DWORD`) from a 32-bit `u32` value.
    pub(super) fn apply_sdwa_src_bits(
        &self,
        writer: &mut Writer,
        bits: u32,
        sel: u8,
        sext: bool,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let (shift, width, mask) = match sel {
            0..=3 => (8 * u32::from(sel), 8u32, 0xFFu32),
            4..=5 => (16 * u32::from(sel - 4), 16u32, 0xFFFFu32),
            6 => return Ok(bits),
            _ => {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "valu modifier",
                });
            }
        };
        if sext {
            let left_shift = 32 - width - shift;
            let right_shift = 32 - width;
            let top = if left_shift == 0 {
                bits
            } else {
                let shl = self.constant(Ty::U32, left_shift, offset)?;
                let id = writer.id();
                writer.op(OP_SHIFT_LEFT_LOGICAL, &[self.u32_type, id, bits, shl]);
                id
            };
            let shr = self.constant(Ty::U32, right_shift, offset)?;
            let res = writer.id();
            writer.op(OP_SHIFT_RIGHT_ARITHMETIC, &[self.u32_type, res, top, shr]);
            Ok(res)
        } else {
            let shifted = if shift == 0 {
                bits
            } else {
                let shr = self.constant(Ty::U32, shift, offset)?;
                let id = writer.id();
                writer.op(OP_SHIFT_RIGHT_LOGICAL, &[self.u32_type, id, bits, shr]);
                id
            };
            let mask_id = self.constant(Ty::U32, mask, offset)?;
            let res = writer.id();
            writer.op(OP_BITWISE_AND, &[self.u32_type, res, shifted, mask_id]);
            Ok(res)
        }
    }

    /// Apply SDWA source selection/sign-extension and/or float `abs`/`neg`
    /// modifiers to an already-loaded operand `id` of type `ty`.
    pub(super) fn apply_valu_src_mods(
        &self,
        writer: &mut Writer,
        id: u32,
        index: usize,
        ty: Ty,
        apply_float_mods: bool,
        inst: &Inst,
    ) -> Result<u32, ShaderError> {
        let Fields::Valu(value) = &inst.fields else {
            return Ok(id);
        };
        let sdwa_src = value
            .sdwa
            .filter(|_| index < sdwa_src_count(inst))
            .map(|sdwa| (sdwa.src_sel[index], (sdwa.sext >> index) & 1 != 0))
            .filter(|&(sel, _)| sel != 6);
        let abs = apply_float_mods && ((value.abs >> index) & 1 != 0);
        let neg = apply_float_mods && ((value.neg >> index) & 1 != 0);
        if sdwa_src.is_none() && !abs && !neg {
            return Ok(id);
        }
        let offset = inst.machine.offset;
        let mut bits = self.coerce(writer, id, ty, Ty::U32);
        if let Some((sel, sext)) = sdwa_src {
            bits = self.apply_sdwa_src_bits(writer, bits, sel, sext, offset)?;
        }
        bits = self.apply_abs_neg_bits(writer, bits, abs, neg, offset)?;
        Ok(self.coerce(writer, bits, Ty::U32, ty))
    }

    /// Read the old destination VGPR as `Ty::U32` when SDWA `dst_unused ==
    /// PRESERVE` and `dst_sel != DWORD`.
    pub(super) fn read_old_dst_u32(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        offset: usize,
    ) -> Result<Option<u32>, ShaderError> {
        let Fields::Valu(value) = &inst.fields else {
            return Ok(None);
        };
        let Some(sdwa) = value.sdwa else {
            return Ok(None);
        };
        if sdwa.dst_sel == 6 || sdwa.dst_unused != 2 {
            return Ok(None);
        }
        let Some(&(reg, dst_val)) = inst.writes.iter().find(|(reg, _)| matches!(reg, Reg::V(_)))
        else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "valu modifier",
            });
        };
        if matches!(sdwa.dst_sel, 4 | 5)
            && !matches!(
                inst.name(),
                "v_fmac_f32" | "v_mac_f32" | "v_fmac_f16" | "v_pk_fmac_f16"
            )
            && self
                .half_live
                .kept_half_dead(inst, dst_val, sdwa.dst_sel == 5)
        {
            return Ok(Some(self.zero));
        }
        let old = inst.read(reg).ok_or(ShaderError::Unsupported {
            offset,
            what: "old value",
        })?;
        if !defined.contains(&old)
            || (self.helper_lane_policy == HelperLanePolicy::Approximate && self.pc_rel.is_pc(old))
        {
            if self.helper_lane_policy == HelperLanePolicy::Approximate && self.pc_rel.is_pc(old) {
                return Ok(Some(self.zero));
            }
            return Err(ShaderError::Unsupported {
                offset,
                what: "old value is not defined",
            });
        }
        Ok(Some(self.coerce(
            writer,
            self.slot(old, offset)?,
            self.ty(old),
            Ty::U32,
        )))
    }

    /// Apply SDWA destination selection (`BYTE_0..3`, `WORD_0..1`, `DWORD`) and
    /// `dst_unused` (`0 = PAD`, `1 = SEXT`, `2 = PRESERVE`) on a 32-bit `u32`
    /// result, writing into `target` if provided.
    pub(super) fn apply_sdwa_dst_bits(
        &self,
        writer: &mut Writer,
        val: u32,
        sdwa: crate::gfx10::Sdwa,
        old_u32: Option<u32>,
        target: Option<u32>,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let (shift, width, mask, preserve_mask) = match sdwa.dst_sel {
            0..=3 => {
                let shift = 8 * u32::from(sdwa.dst_sel);
                (shift, 8u32, 0xFFu32, !(0xFFu32 << shift))
            }
            4..=5 => {
                let shift = 16 * u32::from(sdwa.dst_sel - 4);
                (shift, 16u32, 0xFFFFu32, !(0xFFFFu32 << shift))
            }
            6 => {
                if let Some(target) = target {
                    writer.op(OP_COPY_OBJECT, &[self.u32_type, target, val]);
                    return Ok(target);
                }
                return Ok(val);
            }
            _ => {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "valu modifier",
                });
            }
        };
        let out = target.unwrap_or_else(|| writer.id());
        match sdwa.dst_unused {
            0 => {
                let mask_id = self.constant(Ty::U32, mask, offset)?;
                if shift == 0 {
                    writer.op(OP_BITWISE_AND, &[self.u32_type, out, val, mask_id]);
                } else {
                    let low = writer.id();
                    writer.op(OP_BITWISE_AND, &[self.u32_type, low, val, mask_id]);
                    let shl = self.constant(Ty::U32, shift, offset)?;
                    writer.op(OP_SHIFT_LEFT_LOGICAL, &[self.u32_type, out, low, shl]);
                }
            }
            1 => {
                let left_shift = 32 - width;
                let right_shift = 32 - width - shift;
                let shl = self.constant(Ty::U32, left_shift, offset)?;
                if right_shift == 0 {
                    writer.op(OP_SHIFT_LEFT_LOGICAL, &[self.u32_type, out, val, shl]);
                } else {
                    let top = writer.id();
                    writer.op(OP_SHIFT_LEFT_LOGICAL, &[self.u32_type, top, val, shl]);
                    let shr = self.constant(Ty::U32, right_shift, offset)?;
                    writer.op(OP_SHIFT_RIGHT_ARITHMETIC, &[self.u32_type, out, top, shr]);
                }
            }
            2 => {
                let old = old_u32.ok_or(ShaderError::Unsupported {
                    offset,
                    what: "old value",
                })?;
                let mask_id = self.constant(Ty::U32, mask, offset)?;
                let low = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, low, val, mask_id]);
                let placed = if shift == 0 {
                    low
                } else {
                    let shl = self.constant(Ty::U32, shift, offset)?;
                    let id = writer.id();
                    writer.op(OP_SHIFT_LEFT_LOGICAL, &[self.u32_type, id, low, shl]);
                    id
                };
                let keep_mask = self.constant(Ty::U32, preserve_mask, offset)?;
                let kept = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, kept, old, keep_mask]);
                writer.op(OP_BITWISE_OR, &[self.u32_type, out, kept, placed]);
            }
            _ => {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "valu modifier",
                });
            }
        }
        Ok(out)
    }

    /// Apply GFX10.3 `f32` output modifiers in ISA order: `omod` (`*2.0`,
    /// `*4.0`, `*0.5`) BEFORE `clamp` (`[0.0, 1.0]`).
    pub(super) fn apply_f32_output_mods(
        &self,
        writer: &mut Writer,
        mut id: u32,
        value: &crate::gfx10::Valu,
        target: Option<u32>,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        if let Some(scale_bits) = omod_scale(value.omod) {
            let scale = self.constant(Ty::F32, scale_bits, offset)?;
            let scaled = if !value.clamp {
                target.unwrap_or_else(|| writer.id())
            } else {
                writer.id()
            };
            writer.op(OP_FMUL, &[self.f32_type, scaled, id, scale]);
            id = scaled;
        }
        if value.clamp {
            let clamped = target.unwrap_or_else(|| writer.id());
            self.clamp_f32_to(writer, id, clamped, offset)?;
            id = clamped;
        }
        Ok(id)
    }

    /// Apply `f32` output modifiers (`omod` then `clamp`) and SDWA destination
    /// selection (`dst_sel`/`dst_unused`), writing the final value into `target`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_valu_post(
        &self,
        writer: &mut Writer,
        id: u32,
        ty: Ty,
        value: &crate::gfx10::Valu,
        old_u32: Option<u32>,
        target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let has_f32_mods = ty == Ty::F32 && (value.omod != 0 || value.clamp);
        let sdwa_dst = value.sdwa.filter(|sdwa| sdwa.dst_sel != 6);
        match (has_f32_mods, sdwa_dst) {
            (false, None) => Ok(()),
            (true, None) => {
                self.apply_f32_output_mods(writer, id, value, Some(target), offset)?;
                Ok(())
            }
            (_, Some(sdwa)) => {
                let val = if has_f32_mods {
                    self.apply_f32_output_mods(writer, id, value, None, offset)?
                } else {
                    id
                };
                let bits = self.coerce(writer, val, ty, Ty::U32);
                if ty == Ty::U32 {
                    self.apply_sdwa_dst_bits(writer, bits, sdwa, old_u32, Some(target), offset)?;
                } else {
                    let masked =
                        self.apply_sdwa_dst_bits(writer, bits, sdwa, old_u32, None, offset)?;
                    writer.op(OP_BITCAST, &[self.type_id(ty), target, masked]);
                }
                Ok(())
            }
        }
    }

    /// Clamp an `f32` value to `[0.0, 1.0]` with RDNA2 IEEE semantics:
    /// `NaN -> +0.0`, `-0.0 -> +0.0`, `< 0.0 -> +0.0`, `> 1.0 -> 1.0`.
    /// Implemented on raw IEEE-754 bits via signed integer comparisons so
    /// `-0.0` and `NaN` behave identically regardless of `SignedZeroInfNanPreserve`.
    pub(super) fn clamp_f32_to(
        &self,
        writer: &mut Writer,
        id: u32,
        target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let inf_bits = self.constant(Ty::U32, INF_BITS, offset)?;
        let one_bits = self.constant(Ty::U32, 1.0f32.to_bits(), offset)?;
        let bits = writer.id();
        writer.op(OP_BITCAST, &[self.u32_type, bits, id]);
        // Negative values (including -0.0, -Inf, and negative NaNs) all have
        // `i32(bits) <= 0`; positive NaNs have `i32(bits) > 0x7F80_0000`.
        let le_zero = writer.id();
        writer.op(
            OP_S_LESS_THAN_EQUAL,
            &[self.bool_type, le_zero, bits, self.zero],
        );
        let pos_nan = writer.id();
        writer.op(
            OP_S_GREATER_THAN,
            &[self.bool_type, pos_nan, bits, inf_bits],
        );
        let to_zero = writer.id();
        writer.op(OP_LOGICAL_OR, &[self.bool_type, to_zero, le_zero, pos_nan]);
        let ge_one = writer.id();
        writer.op(
            OP_S_GREATER_THAN_EQUAL,
            &[self.bool_type, ge_one, bits, one_bits],
        );
        let hi_clamped = writer.id();
        writer.op(
            OP_SELECT,
            &[self.u32_type, hi_clamped, ge_one, one_bits, bits],
        );
        let clamped = writer.id();
        writer.op(
            OP_SELECT,
            &[self.u32_type, clamped, to_zero, self.zero, hi_clamped],
        );
        writer.op(OP_BITCAST, &[self.f32_type, target, clamped]);
        Ok(())
    }

    pub(super) fn alu_compare(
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
        let (left, right) = match spec.half {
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
                    let h1 = self.src_half(writer, defined, inst, 1, (valu.opsel >> 1) & 1 != 0)?;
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
                let left = self.valu_operand(writer, defined, 0, sources[0], spec.args[0], inst)?;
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
        };
        let mut writes = inst.writes.iter();
        let Some(&(_, low)) = writes.next() else {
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
            let high_id = self.slot(high, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.bool_type, high_id, low_id]);
            defined.insert(high);
        }
        Ok(())
    }

    /// `s_cmp_eq_u64` / `s_cmp_lg_u64`: 64-bit unsigned scalar compare
    /// writing `Reg::Scc`, allowed in all stages for integer operands.
    /// Per RDNA2 §6.2, a 32-bit literal zero-extends to `(lit, 0)` while
    /// inline integer constants sign-extend via `inline_int64`.
    pub(super) fn alu_cmp_u64(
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
            let dst = self.slot(*scc, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, result]);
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
        let dst = self.slot(*scc, offset)?;
        writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, result]);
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
            let hi = self.pair_dword_int(
                writer,
                defined,
                inst,
                code,
                1,
                "operand value",
                "operand is not defined",
            )?;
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

    /// Read the lane mask operand (`vcc`, `exec`, or an aligned mask SGPR pair
    /// `s[d:d+1]`) for `v_cndmask_b32` as a per-lane `bool`.
    pub(super) fn cndmask_condition(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        mask_operand: Operand,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let expected_dwords = if self.program.wave64 { 2 } else { 1 };
        let Operand::Scalar { code, dwords } = mask_operand else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "cndmask mask",
            });
        };
        let valid_code = if self.program.wave64 {
            (code <= crate::ir::VCC && code % 2 == 0) || code == crate::ir::EXEC
        } else {
            code <= crate::ir::VCC || code == crate::ir::EXEC
        };
        if dwords != expected_dwords || !valid_code {
            return Err(ShaderError::Unsupported {
                offset,
                what: "cndmask mask",
            });
        }
        if code == crate::ir::EXEC && !self.uses_exec {
            return Ok(self.true_id);
        }
        let mask = inst.read(Reg::S(code)).ok_or(ShaderError::Unsupported {
            offset,
            what: "cndmask mask",
        })?;
        if self.program.wave64
            && code == crate::ir::VCC
            && let Some(high) = inst.read(Reg::S(code + 1))
            && (self.ty(mask) == Ty::Bool) != (self.ty(high) == Ty::Bool)
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        if !defined.contains(&mask) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "cndmask mask is not defined",
            });
        }
        if self.ty(mask) == Ty::Bool {
            if self.mask_high.contains(&mask) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "cndmask mask",
                });
            }
            if self.program.wave64 && code <= crate::ir::VCC {
                let high = inst
                    .read(Reg::S(code + 1))
                    .ok_or(ShaderError::Unsupported {
                        offset,
                        what: "cndmask mask",
                    })?;
                if self.ty(high) != Ty::Bool {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: if code == crate::ir::VCC {
                            "raw mask write"
                        } else {
                            "cndmask mask"
                        },
                    });
                }
                if !defined.contains(&high) {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "cndmask mask is not defined",
                    });
                }
            }
            if code == crate::ir::EXEC {
                return self.exec_lane_bool(writer, defined, inst);
            }
            return Ok(self.coerce(writer, self.slot(mask, offset)?, self.ty(mask), Ty::Bool));
        }
        if self.program.wave64 {
            if code == crate::ir::VCC {
                let high = inst
                    .read(Reg::S(code + 1))
                    .ok_or(ShaderError::Unsupported {
                        offset,
                        what: "cndmask mask",
                    })?;
                if self.ty(high) == Ty::Bool {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "raw mask write",
                    });
                }
            }
            self.int_pair_mask_bool(writer, defined, inst, &mask_operand, "cndmask mask")
        } else {
            self.int_dword_mask_bool(writer, defined, inst, &mask_operand, "cndmask mask")
        }
    }

    pub(super) fn alu_cndmask(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let sources = operands(inst);
        if sources.len() < 3 {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let condition = self.cndmask_condition(writer, defined, inst, sources[2])?;
        let left_raw = self.operand(writer, defined, sources[0], Ty::U32, inst)?;
        let right_raw = self.operand(writer, defined, sources[1], Ty::U32, inst)?;
        let left = self.apply_valu_src_mods(writer, left_raw, 0, Ty::U32, true, inst)?;
        let right = self.apply_valu_src_mods(writer, right_raw, 1, Ty::U32, true, inst)?;
        let old_u32 = self.read_old_dst_u32(writer, defined, inst, offset)?;
        let Some(&(_, value)) = inst.writes.first() else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let dst = self.slot(value, offset)?;
        let target = if self.uses_exec { writer.id() } else { dst };
        let Fields::Valu(valu) = &inst.fields else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let has_post = valu.sdwa.is_some_and(|sdwa| sdwa.dst_sel != 6);
        let op_target = if has_post { writer.id() } else { target };
        // V_CNDMASK_B32 is `VCC ? S1 : S0`; OpSelect takes the true
        // object first.
        writer.op(
            OP_SELECT,
            &[self.u32_type, op_target, condition, right, left],
        );
        self.apply_valu_post(writer, op_target, Ty::U32, valu, old_u32, target, offset)?;
        self.finish_vector_pc_safe(writer, defined, inst, value, target, Ty::U32)?;
        Ok(())
    }

    pub(super) fn alu_fmac(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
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
        writer.op(
            OP_EXT_INST,
            &[self.f32_type, op_target, self.glsl, 50, left, right, addend],
        );
        self.apply_valu_post(writer, op_target, Ty::F32, value, old_u32, target, offset)?;
        self.finish_vector(writer, defined, inst, result, target, Ty::F32)?;
        Ok(())
    }

    pub(super) fn alu_mac(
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

    pub(super) fn alu_fma_mix(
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

    /// The SCC an instruction reads, as a boolean. SCC is one wave-wide bit:
    /// scalar operands are the same in every invocation, so the boolean is
    /// too.
    pub(super) fn scc_in(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let value = inst.read(Reg::Scc).ok_or(ShaderError::Unsupported {
            offset,
            what: "scc operand",
        })?;
        if !defined.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "scc operand is not defined",
            });
        }
        let id = self.slot(value, offset)?;
        Ok(self.coerce(writer, id, self.ty(value), Ty::Bool))
    }

    /// Write the SCC a scalar opcode leaves into `flag`, by the GFX10 rule
    /// for that opcode. `args` are the operands, `result` the 32-bit result
    /// and `carry` the incoming SCC as 0/1 for `s_addc_u32`/`s_subb_u32`.
    pub(super) fn scc_out(
        &self,
        writer: &mut Writer,
        rule: SccRule,
        args: &[u32],
        result: u32,
        carry: Option<u32>,
        flag: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        match (rule, carry) {
            // `S0 + S1` wraps exactly when the sum is below an operand.
            (SccRule::Carry, None) => {
                writer.op(OP_U_LESS_THAN, &[self.bool_type, flag, result, args[0]]);
            }
            // `S0 + S1 + C`: a carry out of the first add, or out of adding
            // the carry (only when `S0 + S1` is 0xFFFFFFFF and C is 1).
            (SccRule::Carry, Some(_)) => {
                let partial = writer.id();
                writer.op(OP_IADD, &[self.u32_type, partial, args[0], args[1]]);
                let first = writer.id();
                writer.op(OP_U_LESS_THAN, &[self.bool_type, first, partial, args[0]]);
                let second = writer.id();
                writer.op(OP_U_LESS_THAN, &[self.bool_type, second, result, partial]);
                writer.op(OP_LOGICAL_OR, &[self.bool_type, flag, first, second]);
            }
            // `S1 > S0`.
            (SccRule::Borrow, None) => {
                writer.op(OP_U_LESS_THAN, &[self.bool_type, flag, args[0], args[1]]);
            }
            // `S1 + C > S0`: `S1 > S0`, or `S0 - S1` is below the borrow
            // (0 with C = 1).
            (SccRule::Borrow, Some(carry)) => {
                let first = writer.id();
                writer.op(OP_U_LESS_THAN, &[self.bool_type, first, args[0], args[1]]);
                let partial = writer.id();
                writer.op(OP_I_SUB, &[self.u32_type, partial, args[0], args[1]]);
                let second = writer.id();
                writer.op(OP_U_LESS_THAN, &[self.bool_type, second, partial, carry]);
                writer.op(OP_LOGICAL_OR, &[self.bool_type, flag, first, second]);
            }
            // Both operands of one sign and the result of the other: the
            // sign bit of `(S0 ^ D) & (S1 ^ D)`.
            (SccRule::AddOverflow, _) => {
                let left = writer.id();
                writer.op(OP_BITWISE_XOR, &[self.u32_type, left, args[0], result]);
                let right = writer.id();
                writer.op(OP_BITWISE_XOR, &[self.u32_type, right, args[1], result]);
                let both = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, both, left, right]);
                writer.op(OP_S_LESS_THAN, &[self.bool_type, flag, both, self.zero]);
            }
            // Operands of different signs and the result's sign not S0's:
            // the sign bit of `(S0 ^ S1) & (S0 ^ D)`.
            (SccRule::SubOverflow, _) => {
                let operands = writer.id();
                writer.op(OP_BITWISE_XOR, &[self.u32_type, operands, args[0], args[1]]);
                let changed = writer.id();
                writer.op(OP_BITWISE_XOR, &[self.u32_type, changed, args[0], result]);
                let both = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, both, operands, changed]);
                writer.op(OP_S_LESS_THAN, &[self.bool_type, flag, both, self.zero]);
            }
            (SccRule::Nonzero, _) => {
                writer.op(OP_I_NOT_EQUAL, &[self.bool_type, flag, result, self.zero]);
            }
            (SccRule::MinU, _) => {
                writer.op(OP_U_LESS_THAN, &[self.bool_type, flag, args[0], args[1]]);
            }
            (SccRule::MaxU, _) => {
                writer.op(OP_U_GREATER_THAN, &[self.bool_type, flag, args[0], args[1]]);
            }
            (SccRule::LshlAddOverflow(k), _) => {
                let hi_shift = self.constant(Ty::U32, 32 - k, offset)?;
                let hi = writer.id();
                writer.op(
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[self.u32_type, hi, args[0], hi_shift],
                );
                let shift_over = writer.id();
                writer.op(OP_I_NOT_EQUAL, &[self.bool_type, shift_over, hi, self.zero]);
                let add_over = writer.id();
                writer.op(OP_U_LESS_THAN, &[self.bool_type, add_over, result, args[1]]);
                writer.op(OP_LOGICAL_OR, &[self.bool_type, flag, shift_over, add_over]);
            }
        }
        Ok(())
    }

    /// `s_cselect_b32`: `D = SCC ? S0 : S1`.
    pub(super) fn alu_cselect(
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
        let Some(&(reg, result)) = inst.writes.first() else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        // Wave32 EXEC_LO or wave64 non-Fragment EXEC_LO/EXEC_HI destination: convert both operands per lane.
        if is_exec_reg(reg) {
            let what = "write to exec";
            if !self.allows_exec_b32_dst(reg) {
                return Err(ShaderError::Unsupported { offset, what });
            }
            let is_hi = reg == Reg::S(crate::ir::EXEC + 1);
            let left =
                self.int_dword_mask_bool_for_half(writer, defined, inst, &sources[0], is_hi, what)?;
            let right =
                self.int_dword_mask_bool_for_half(writer, defined, inst, &sources[1], is_hi, what)?;
            let condition = self.scc_in(writer, defined, inst)?;
            let selected = writer.id();
            writer.op(
                OP_SELECT,
                &[self.bool_type, selected, condition, left, right],
            );
            let dst = self.slot(result, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, selected]);
            defined.insert(result);
            return Ok(());
        }
        // Wave32 `Ty::Bool` destination (VCC_LO or graphics ordinary SGPR): pure bool select.
        if !self.program.wave64 && self.ty(result) == Ty::Bool {
            let what = if reg == Reg::S(crate::ir::VCC) {
                "raw mask write"
            } else {
                name
            };
            let left = self.int_dword_mask_bool(writer, defined, inst, &sources[0], what)?;
            let right = self.int_dword_mask_bool(writer, defined, inst, &sources[1], what)?;
            let condition = self.scc_in(writer, defined, inst)?;
            let selected = writer.id();
            writer.op(
                OP_SELECT,
                &[self.bool_type, selected, condition, left, right],
            );
            let dst = self.slot(result, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, selected]);
            defined.insert(result);
            return Ok(());
        }
        // Wave32 Compute/Mesh ordinary `Ty::U32` destination with a mask dword
        // and inline 0/-1: materialise the mask dword by ballot against 0/-1.
        if !self.program.wave64 {
            let mask_form = match (
                self.operand_is_mask_dword(inst, &sources[0]),
                self.operand_is_mask_dword(inst, &sources[1]),
            ) {
                (true, false) => Some(0usize),
                (false, true) => Some(1usize),
                _ => None,
            };
            if let Some(mask_index) = mask_form {
                let other_op = &sources[1 - mask_index];
                let const_bits = inline_bits(other_op).or_else(|| match *other_op {
                    Operand::Literal(bits) => Some(bits),
                    Operand::Scalar { code: 125, .. } => Some(0),
                    Operand::Scalar { code, .. }
                        if !is_exec_reg(Reg::S(code))
                            && !is_vcc_reg(Reg::S(code))
                            && code != crate::ir::M0 =>
                    {
                        inst.read(Reg::S(code))
                            .filter(|v| defined.contains(v))
                            .and_then(|v| self.const_u32.get(&v).copied())
                    }
                    _ => None,
                });
                let formed = matches!(const_bits, Some(0) | Some(u32::MAX));
                if formed {
                    let bits = const_bits.expect("checked");
                    let Operand::Scalar { code, .. } = sources[mask_index] else {
                        unreachable!("a mask dword source is scalar");
                    };
                    let mask_value = inst.read(Reg::S(code)).expect("the mask dword reads");
                    if defined.contains(&mask_value) && !self.mask_high.contains(&mask_value) {
                        let condition = self.scc_in(writer, defined, inst)?;
                        self.check_partial_unlaunched(mask_value, offset)?;
                        let mask_bool = self.slot(mask_value, offset)?;
                        let ballot = self.ballot_data_mask(writer, mask_bool, offset)?;
                        let packed = self.ballot_half(writer, ballot, 0);
                        let const_dword = self.constant(Ty::U32, bits, offset)?;
                        let (src0_dword, src1_dword) = if mask_index == 0 {
                            (packed, const_dword)
                        } else {
                            (const_dword, packed)
                        };
                        let dst = self.slot(result, offset)?;
                        writer.op(
                            OP_SELECT,
                            &[self.u32_type, dst, condition, src0_dword, src1_dword],
                        );
                        defined.insert(result);
                        return Ok(());
                    }
                }
            }
        }
        let left = self.operand_int_or_mask_dword(writer, defined, inst, &sources[0])?;
        let right = self.operand_int_or_mask_dword(writer, defined, inst, &sources[1])?;
        let condition = self.scc_in(writer, defined, inst)?;
        let dst = self.slot(result, offset)?;
        writer.op(OP_SELECT, &[self.u32_type, dst, condition, left, right]);
        defined.insert(result);
        Ok(())
    }

    /// `s_cselect_b64`: `D.u64 = SCC ? S0.u64 : S1.u64`, SCC unchanged.
    ///
    /// Termination and forms: with both sources wave-mask pairs (VCC, EXEC
    /// or a saved pair) the result is the selected per-invocation boolean,
    /// written to every destination dword (EXEC/VCC or a saved pair); with
    /// neither source a mask pair the result is an ordinary integer pair,
    /// selected dword by dword, and a VCC/EXEC destination is a raw mask
    /// write. One mask source with the inline constant `0` or `-1` selects
    /// between the mask and the constant boolean (#379 scope addition):
    /// an ordinary destination materialises the result by ballot, with the
    /// unlaunched-bits check of the mixed logic ops. Any other mask/integer
    /// mix is refused by name. Inline integer constants act as the
    /// sign-extended 64-bit operands `wide_pair` reads; a 32-bit literal
    /// or a float/inline-flag source is refused there or by name below.
    pub(super) fn alu_cselect_b64(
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
            if mask_flag(source) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "mask flag operand",
                });
            }
            if mask_operand(source).is_some() {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "raw mask read",
                });
            }
        }
        let left_mask = self.operand_is_mask_pair(inst, &sources[0]);
        let right_mask = self.operand_is_mask_pair(inst, &sources[1]);
        let data: Vec<(Reg, Value)> = inst
            .writes
            .iter()
            .filter(|(reg, _)| *reg != Reg::Scc)
            .copied()
            .collect();
        if data.is_empty() {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let bool_dst = data
            .iter()
            .any(|&(reg, val)| is_exec_reg(reg) || self.ty(val) == Ty::Bool);
        let emit_select_mask = |writer: &mut Writer,
                                defined: &mut std::collections::HashSet<Value>|
         -> Result<(), ShaderError> {
            let condition = self.scc_in(writer, defined, inst)?;
            let left = self.int_pair_mask_bool(writer, defined, inst, &sources[0], name)?;
            let right = self.int_pair_mask_bool(writer, defined, inst, &sources[1], name)?;
            let result = writer.id();
            writer.op(OP_SELECT, &[self.bool_type, result, condition, left, right]);
            self.write_cselect_b64_bool_data(
                writer, defined, inst, sources, &data, condition, result, name, offset,
            )
        };
        if left_mask ^ right_mask {
            // Mask pair with a constant 0 or -1 (inline or SGPR-held, #379):
            // the constant is the all-false / all-true mask for every launched
            // lane, so the result is the SCC select of the mask boolean and
            // the constant boolean. An ordinary destination holds the
            // result's per-lane bits by ballot, refusing unprovable
            // unlaunched bits as the mixed logic ops do.
            let const_of = |operand: &Operand| -> Option<bool> {
                if matches!(operand, Operand::Literal(_)) {
                    return None;
                }
                self.sgpr_const_64_bits(defined, inst, operand)
                    .and_then(|(lo, hi)| {
                        if self.program.wave64 {
                            match (lo, hi) {
                                (0, 0) => Some(false),
                                (u32::MAX, u32::MAX) => Some(true),
                                _ => None,
                            }
                        } else {
                            match lo {
                                0 => Some(false),
                                u32::MAX => Some(true),
                                _ => None,
                            }
                        }
                    })
            };
            let form = if left_mask {
                const_of(&sources[1]).map(|value| (true, value))
            } else {
                const_of(&sources[0]).map(|value| (false, value))
            };
            let Some((mask_is_left, const_val)) = form else {
                if bool_dst {
                    return emit_select_mask(writer, defined);
                }
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "mask operand mix",
                });
            };
            let mask_op = if left_mask { &sources[0] } else { &sources[1] };
            let const_op = if left_mask { &sources[1] } else { &sources[0] };
            let condition = self.scc_in(writer, defined, inst)?;
            if self.ty(data[0].1) == Ty::Bool {
                // Mask destination: the SCC select between the mask
                // boolean and the constant boolean.
                let mask_bool = self.int_pair_mask_bool(writer, defined, inst, mask_op, name)?;
                let const_id = if const_val {
                    self.true_id
                } else {
                    self.false_id
                };
                let (src0_bool, src1_bool) = if mask_is_left {
                    (mask_bool, const_id)
                } else {
                    (const_id, mask_bool)
                };
                let result = writer.id();
                writer.op(
                    OP_SELECT,
                    &[self.bool_type, result, condition, src0_bool, src1_bool],
                );
                return self.write_cselect_b64_bool_data(
                    writer, defined, inst, sources, &data, condition, result, name, offset,
                );
            }
            if data.len() != 2
                || data
                    .iter()
                    .any(|(reg, _)| is_exec_reg(*reg) || !matches!(reg, Reg::S(_)))
            {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "raw mask write",
                });
            }
            // Ordinary destination (#379 round 2): check the mask source's
            // unlaunched bits, materialise the mask pair by ballot (its
            // packed lane bits; wave32 high dword from the tracked upper
            // bits), then select dwords against the constant pair. The
            // result is the integer pair the hardware writes, unlaunched
            // bits included exactly when the source proves them.
            let Operand::Scalar { code, .. } = *mask_op else {
                return Err(ShaderError::Unsupported { offset, what: name });
            };
            let mask_lo = inst
                .read(Reg::S(code))
                .ok_or(ShaderError::Unsupported { offset, what: name })?;
            self.check_partial_unlaunched(mask_lo, offset)?;
            if self.program.wave64 {
                let mask_hi = inst
                    .read(Reg::S(code + 1))
                    .ok_or(ShaderError::Unsupported { offset, what: name })?;
                self.check_partial_unlaunched(mask_hi, offset)?;
            }
            let (mlo, mhi) = self.pair_int_ids(writer, defined, inst, mask_op, name, name)?;
            let (clo, chi) = self.wide_pair(writer, defined, inst, *const_op)?;
            let (src0_lo, src1_lo) = if mask_is_left { (mlo, clo) } else { (clo, mlo) };
            let (src0_hi, src1_hi) = if mask_is_left { (mhi, chi) } else { (chi, mhi) };
            let sel_lo = writer.id();
            writer.op(
                OP_SELECT,
                &[self.u32_type, sel_lo, condition, src0_lo, src1_lo],
            );
            let sel_hi = writer.id();
            writer.op(
                OP_SELECT,
                &[self.u32_type, sel_hi, condition, src0_hi, src1_hi],
            );
            for (&(_, value), id) in data.iter().zip([sel_lo, sel_hi]) {
                let dst = self.slot(value, offset)?;
                writer.op(OP_COPY_OBJECT, &[self.u32_type, dst, id]);
                defined.insert(value);
            }
            return Ok(());
        }
        if left_mask {
            let left = self.mask_pair_ids(writer, inst, &sources[0], 2, defined, name)?;
            let right = self.mask_pair_ids(writer, inst, &sources[1], 2, defined, name)?;
            let condition = self.scc_in(writer, defined, inst)?;
            let result = writer.id();
            writer.op(
                OP_SELECT,
                &[self.bool_type, result, condition, left[0], right[0]],
            );
            return self.write_cselect_b64_bool_data(
                writer, defined, inst, &sources, &data, condition, result, name, offset,
            );
        }
        if bool_dst {
            if data.len() != 2 || data.iter().any(|(reg, _)| !matches!(reg, Reg::S(_))) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "raw mask write",
                });
            }
            return emit_select_mask(writer, defined);
        }
        if data.len() != 2
            || data
                .iter()
                .any(|(reg, _)| is_exec_reg(*reg) || !matches!(reg, Reg::S(_)))
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        let (alo, ahi) = self.wide_pair(writer, defined, inst, sources[0])?;
        let (blo, bhi) = self.wide_pair(writer, defined, inst, sources[1])?;
        let condition = self.scc_in(writer, defined, inst)?;
        for (&(_, value), (a, b)) in data.iter().zip([(alo, blo), (ahi, bhi)]) {
            let dst = self.slot(value, offset)?;
            writer.op(OP_SELECT, &[self.u32_type, dst, condition, a, b]);
            defined.insert(value);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn write_cselect_b64_bool_data(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        sources: &[Operand],
        data: &[(Reg, Value)],
        condition: u32,
        result: u32,
        name: &'static str,
        offset: usize,
    ) -> Result<(), ShaderError> {
        for (idx, &(_, value)) in data.iter().enumerate() {
            if idx == 1 && !self.program.wave64 && self.ty(value) != Ty::Bool {
                if !self.live.contains(&value) {
                    continue;
                }
                let mut hi_for_op = |op: &Operand| -> Result<u32, ShaderError> {
                    if self.operand_is_mask_pair(inst, op) {
                        let Operand::Scalar { code, dwords: 2 } = *op else {
                            return Err(ShaderError::Unsupported { offset, what: name });
                        };
                        if is_exec_reg(Reg::S(code)) {
                            return self.wave32_exec_hi_bits(offset);
                        }
                        let hi_src = code
                            .checked_add(1)
                            .and_then(|c| inst.read(Reg::S(c)))
                            .ok_or(ShaderError::Unsupported { offset, what: name })?;
                        if self.ty(hi_src) == Ty::Bool || self.mask_high.contains(&hi_src) {
                            self.wave32_upper_bits(writer, hi_src, offset)
                        } else {
                            Ok(self.coerce(
                                writer,
                                self.slot(hi_src, offset)?,
                                self.ty(hi_src),
                                Ty::U32,
                            ))
                        }
                    } else {
                        let (_, hi_id) = self.wide_pair(writer, defined, inst, *op)?;
                        Ok(hi_id)
                    }
                };
                let hi0 = hi_for_op(&sources[0])?;
                let hi1 = hi_for_op(&sources[1])?;
                let sel_hi = writer.id();
                writer.op(OP_SELECT, &[self.u32_type, sel_hi, condition, hi0, hi1]);
                let dst = self.slot(value, offset)?;
                writer.op(OP_COPY_OBJECT, &[self.u32_type, dst, sel_hi]);
                defined.insert(value);
            } else {
                let dst = self.slot(value, offset)?;
                writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, result]);
                defined.insert(value);
            }
        }
        Ok(())
    }

    /// SOPK 16-bit sign-extended immediate scalar arithmetic (`s_movk_i32`,
    /// `s_addk_i32`, `s_mulk_i32`).
    pub(super) fn alu_sopk(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let Fields::Sop {
            dst: Some(dst_op),
            imm: Some(imm),
            ..
        } = &inst.fields
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let Some(&(reg, result)) = inst.writes.iter().find(|(reg, _)| *reg != Reg::Scc) else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if is_exec_reg(reg) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        let imm_bits = i32::from(*imm as i16) as u32;
        let imm_id = self.constant(Ty::U32, imm_bits, offset)?;
        let dst = self.slot(result, offset)?;
        match name {
            "s_movk_i32" => {
                writer.op(OP_COPY_OBJECT, &[self.u32_type, dst, imm_id]);
            }
            "s_addk_i32" | "s_mulk_i32" => {
                let old_id = self.operand(writer, defined, *dst_op, Ty::U32, inst)?;
                let op = if name == "s_addk_i32" {
                    OP_IADD
                } else {
                    OP_I_MUL
                };
                writer.op(op, &[self.u32_type, dst, old_id, imm_id]);
                if name == "s_addk_i32"
                    && let Some(&(_, scc)) = inst.writes.iter().find(|(reg, _)| *reg == Reg::Scc)
                    && self.live.contains(&scc)
                {
                    let flag = self.slot(scc, offset)?;
                    self.scc_out(
                        writer,
                        SccRule::AddOverflow,
                        &[old_id, imm_id],
                        dst,
                        None,
                        flag,
                        offset,
                    )?;
                    defined.insert(scc);
                }
            }
            _ => return Err(ShaderError::Unsupported { offset, what: name }),
        }
        defined.insert(result);
        Ok(())
    }

    /// `s_bitset0_b32` / `s_bitset1_b32` / `s_bitset0_b64` / `s_bitset1_b64`:
    /// clear or set bit `S0[4:0]` (`b32`) or `S0[5:0]` (`b64`) of `dst`.
    pub(super) fn alu_bitset(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let Fields::Sop {
            dst: Some(dst_op), ..
        } = &inst.fields
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let Some(src_op) = operands(inst).first().copied() else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let data: Vec<(Reg, Value)> = inst
            .writes
            .iter()
            .filter(|(reg, _)| *reg != Reg::Scc)
            .copied()
            .collect();
        if data.is_empty() {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let is_b64 = name.ends_with("_b64");
        let is_set1 = name.starts_with("s_bitset1");
        let is_exec_dst = data.iter().any(|&(reg, _)| is_exec_reg(reg));
        if is_exec_dst {
            let valid_exec = if is_b64 {
                data.len() == 2
                    && data[0].0 == Reg::S(crate::ir::EXEC)
                    && data.iter().all(|&(reg, _)| is_exec_reg(reg))
            } else {
                data.len() == 1 && self.allows_exec_b32_dst(data[0].0)
            };
            if !valid_exec {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "write to exec",
                });
            }
            let is_hi = !is_b64 && data[0].0 == Reg::S(crate::ir::EXEC + 1);
            let bit_idx = self.operand(writer, defined, src_op, Ty::U32, inst)?;
            let old_bool = if is_b64 {
                self.int_pair_mask_bool(writer, defined, inst, dst_op, "write to exec")?
            } else {
                self.int_dword_mask_bool_for_half(
                    writer,
                    defined,
                    inst,
                    dst_op,
                    is_hi,
                    "write to exec",
                )?
            };
            let mask_bits = if is_b64 { 63 } else { SHIFT_MASK };
            let shift_mask = self.constant(Ty::U32, mask_bits, offset)?;
            let target_bit = writer.id();
            writer.op(
                OP_BITWISE_AND,
                &[self.u32_type, target_bit, bit_idx, shift_mask],
            );
            let raw_lane = self.subgroup_lane_id(writer, offset)?;
            let lane = if !is_b64 && self.program.wave64 {
                let half_mask = self.constant(Ty::U32, SHIFT_MASK, offset)?;
                let masked = writer.id();
                writer.op(
                    OP_BITWISE_AND,
                    &[self.u32_type, masked, raw_lane, half_mask],
                );
                masked
            } else {
                raw_lane
            };
            let is_target = writer.id();
            writer.op(OP_I_EQUAL, &[self.bool_type, is_target, lane, target_bit]);
            let bit_val = if is_set1 { self.true_id } else { self.false_id };
            let new_bool = writer.id();
            writer.op(
                OP_SELECT,
                &[self.bool_type, new_bool, is_target, bit_val, old_bool],
            );
            for &(_, value) in &data {
                let dst = self.slot(value, offset)?;
                writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, new_bool]);
                defined.insert(value);
            }
            return Ok(());
        }
        let bit_idx = self.operand(writer, defined, src_op, Ty::U32, inst)?;
        let shift_mask = self.constant(Ty::U32, SHIFT_MASK, offset)?;
        let shift = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, shift, bit_idx, shift_mask]);
        let one = self.constant(Ty::U32, 1, offset)?;
        let mask = writer.id();
        writer.op(OP_SHIFT_LEFT_LOGICAL, &[self.u32_type, mask, one, shift]);
        let update_dword = |writer: &mut Writer, old: u32| -> u32 {
            let out = writer.id();
            if is_set1 {
                writer.op(OP_BITWISE_OR, &[self.u32_type, out, old, mask]);
            } else {
                let inv = writer.id();
                writer.op(OP_NOT, &[self.u32_type, inv, mask]);
                writer.op(OP_BITWISE_AND, &[self.u32_type, out, old, inv]);
            }
            out
        };
        if is_b64 {
            if data.len() != 2 || data.iter().any(|(reg, _)| !matches!(reg, Reg::S(_))) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "raw mask write",
                });
            }
            let (old_lo, old_hi) = self.wide_pair(writer, defined, inst, *dst_op)?;
            let hi_flag = self.constant(Ty::U32, 32, offset)?;
            let in_hi_bits = writer.id();
            writer.op(
                OP_BITWISE_AND,
                &[self.u32_type, in_hi_bits, bit_idx, hi_flag],
            );
            let in_hi = writer.id();
            writer.op(
                OP_I_NOT_EQUAL,
                &[self.bool_type, in_hi, in_hi_bits, self.zero],
            );
            let lo_new = update_dword(writer, old_lo);
            let hi_new = update_dword(writer, old_hi);
            let lo_out = writer.id();
            writer.op(OP_SELECT, &[self.u32_type, lo_out, in_hi, old_lo, lo_new]);
            let hi_out = writer.id();
            writer.op(OP_SELECT, &[self.u32_type, hi_out, in_hi, hi_new, old_hi]);
            for (&(_, value), id) in data.iter().zip([lo_out, hi_out]) {
                let dst = self.slot(value, offset)?;
                writer.op(OP_COPY_OBJECT, &[self.u32_type, dst, id]);
                defined.insert(value);
            }
            return Ok(());
        }
        let Some(&(reg, result)) = data.first() else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if !matches!(reg, Reg::S(_)) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        let old = self.operand(writer, defined, *dst_op, Ty::U32, inst)?;
        let out = update_dword(writer, old);
        let dst = self.slot(result, offset)?;
        writer.op(OP_COPY_OBJECT, &[self.u32_type, dst, out]);
        defined.insert(result);
        Ok(())
    }

    fn emit_bfm_u32(
        &self,
        writer: &mut Writer,
        raw_width: u32,
        raw_shift: u32,
        target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let mask = self.constant(Ty::U32, SHIFT_MASK, offset)?;
        let width = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, width, raw_width, mask]);
        let shift = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, shift, raw_shift, mask]);
        let one_shifted = writer.id();
        writer.op(
            OP_SHIFT_LEFT_LOGICAL,
            &[self.u32_type, one_shifted, self.one, width],
        );
        let field = writer.id();
        writer.op(OP_I_SUB, &[self.u32_type, field, one_shifted, self.one]);
        writer.op(
            OP_SHIFT_LEFT_LOGICAL,
            &[self.u32_type, target, field, shift],
        );
        Ok(())
    }

    pub(super) fn alu_inst(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let spec = alu_spec(name).expect("checked");
        let sources = operands(inst);
        if sources.len() < spec.args.len() {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let Some(&(reg, result)) = inst.writes.iter().find(|(reg, _)| *reg != Reg::Scc) else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let is_mask_dst = is_exec_reg(reg);
        let err_label = if is_exec_reg(reg) {
            "write to exec"
        } else if reg == Reg::S(crate::ir::VCC) {
            "raw mask write"
        } else {
            name
        };
        let mask_b32_dst_ok = if is_mask_dst {
            self.allows_exec_b32_dst(reg)
        } else {
            !self.program.wave64 && self.ty(result) == Ty::Bool
        };
        if mask_b32_dst_ok
            && matches!(
                name,
                "s_not_b32"
                    | "s_and_b32"
                    | "s_or_b32"
                    | "s_xor_b32"
                    | "s_andn2_b32"
                    | "s_orn2_b32"
                    | "s_nand_b32"
                    | "s_nor_b32"
                    | "s_xnor_b32"
            )
        {
            let is_hi = is_mask_dst && reg == Reg::S(crate::ir::EXEC + 1);
            let left = self.int_dword_mask_bool_for_half(
                writer,
                defined,
                inst,
                &sources[0],
                is_hi,
                err_label,
            )?;
            let bool_res = if name == "s_not_b32" {
                let res = writer.id();
                writer.op(OP_LOGICAL_NOT, &[self.bool_type, res, left]);
                res
            } else {
                let right = self.int_dword_mask_bool_for_half(
                    writer,
                    defined,
                    inst,
                    &sources[1],
                    is_hi,
                    err_label,
                )?;
                self.emit_bool_logic(writer, name, left, right)
            };
            if self.program.wave64 && is_mask_dst {
                self.write_half_mask_scc(writer, defined, inst, result, bool_res, is_hi, offset)?;
            } else {
                self.write_mask_scc(writer, defined, inst, bool_res, offset)?;
            }
            let dst = self.slot(result, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, bool_res]);
            defined.insert(result);
            return Ok(());
        }
        if mask_b32_dst_ok
            && matches!(
                name,
                "s_bfm_b32" | "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32"
            )
        {
            let a = self.operand_int_or_mask_dword(writer, defined, inst, &sources[0])?;
            let b = self.operand_int_or_mask_dword(writer, defined, inst, &sources[1])?;
            let dword = match spec.op {
                AluOp::Bfm => {
                    let id = writer.id();
                    self.emit_bfm_u32(writer, a, b, id, offset)?;
                    id
                }
                AluOp::Shift(code) => {
                    let mask = self.constant(Ty::U32, SHIFT_MASK, offset)?;
                    let amount = writer.id();
                    writer.op(OP_BITWISE_AND, &[self.u32_type, amount, b, mask]);
                    let id = writer.id();
                    writer.op(code, &[self.u32_type, id, a, amount]);
                    id
                }
                _ => return Err(ShaderError::Unsupported { offset, what: name }),
            };
            let bool_res = if self.program.wave64 {
                self.int_half_bit(writer, dword, offset)?
            } else {
                self.int_pair_bit(writer, dword, dword, offset)?
            };
            if self.program.wave64 && is_mask_dst {
                if let Some(&(_, scc)) = inst.writes.iter().find(|(reg, _)| *reg == Reg::Scc)
                    && self.live.contains(&scc)
                {
                    let flag = self.slot(scc, offset)?;
                    writer.op(OP_I_NOT_EQUAL, &[self.bool_type, flag, dword, self.zero]);
                    defined.insert(scc);
                }
            } else {
                self.write_mask_scc(writer, defined, inst, bool_res, offset)?;
            }
            let dst = self.slot(result, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, bool_res]);
            defined.insert(result);
            return Ok(());
        }
        if is_mask_dst {
            return Err(ShaderError::Unsupported {
                offset,
                what: err_label,
            });
        }
        let mut args = Vec::with_capacity(spec.args.len());
        let mask_dword_reader = matches!(
            name,
            "s_and_b32"
                | "s_or_b32"
                | "s_xor_b32"
                | "s_andn2_b32"
                | "s_orn2_b32"
                | "s_nand_b32"
                | "s_nor_b32"
                | "s_xnor_b32"
                | "s_not_b32"
                | "s_ff1_i32_b32"
                | "s_bcnt1_i32_b32"
                | "s_flbit_i32_b32"
        );
        for (i, (source, want)) in sources.iter().zip(spec.args).enumerate() {
            let arg = if mask_dword_reader {
                self.operand_int_or_mask_dword(writer, defined, inst, source)?
            } else {
                self.valu_operand(writer, defined, i, *source, *want, inst)?
            };
            args.push(arg);
        }
        if spec.reverse {
            args.swap(0, 1);
        }
        // SCC is computed only for the opcodes with a rule; every other
        // scalar writer is supported only while its flag is dead.
        let scc = match inst.writes.iter().find(|(reg, _)| *reg == Reg::Scc) {
            Some(&(_, scc)) if self.live.contains(&scc) => match scc_rule(name) {
                Some(rule) => Some((scc, rule)),
                None => {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "scc after arithmetic",
                    });
                }
            },
            _ => None,
        };
        // `s_addc_u32`/`s_subb_u32` read the incoming SCC as a 0/1 dword.
        let carry_in = match spec.op {
            AluOp::WithCarry(_) => {
                let carry = self.scc_in(writer, defined, inst)?;
                Some(self.coerce(writer, carry, Ty::Bool, Ty::U32))
            }
            _ => None,
        };
        let old_u32 = self.read_old_dst_u32(writer, defined, inst, offset)?;
        let dst = self.slot(result, offset)?;
        let target = if matches!(reg, Reg::V(_)) && self.uses_exec {
            writer.id()
        } else {
            dst
        };
        let valu = match &inst.fields {
            Fields::Valu(v) => Some(v),
            _ => None,
        };
        let has_post = valu.is_some_and(|v| {
            (spec.result == Ty::F32 && (v.omod != 0 || v.clamp))
                || v.sdwa.is_some_and(|sdwa| sdwa.dst_sel != 6)
        });
        let op_target = if has_post { writer.id() } else { target };
        self.emit_alu_op_core(
            writer, defined, inst, site, name, spec, valu, &args, None, carry_in, reg, result,
            op_target, offset,
        )?;
        if let Some(value) = valu {
            self.apply_valu_post(
                writer,
                op_target,
                spec.result,
                value,
                old_u32,
                target,
                offset,
            )?;
        }
        if let Some((scc, rule)) = scc {
            let flag = self.slot(scc, offset)?;
            self.scc_out(writer, rule, &args, target, carry_in, flag, offset)?;
            defined.insert(scc);
        }
        if matches!(reg, Reg::V(_)) {
            self.finish_vector_pc_safe(writer, defined, inst, result, target, spec.result)?;
        } else {
            defined.insert(result);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_alu_op_core(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
        name: &'static str,
        spec: AluSpec,
        valu: Option<&crate::gfx10::Valu>,
        args: &[u32],
        dpp_old: Option<u32>,
        carry_in: Option<u32>,
        reg: Reg,
        result: Value,
        op_target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let result_type = self.type_id(spec.result);
        match spec.op {
            AluOp::Core(code) => {
                if valu.is_some_and(|v| v.clamp)
                    && matches!(
                        name,
                        "v_add_nc_u32"
                            | "v_sub_nc_u32"
                            | "v_subrev_nc_u32"
                            | "v_add_nc_i32"
                            | "v_sub_nc_i32"
                    )
                {
                    self.emit_int_clamp(writer, name, args, op_target, offset)?;
                } else {
                    let mut ops = vec![result_type, op_target];
                    ops.extend(args);
                    writer.op(code, &ops);
                }
            }
            AluOp::Ext(code) => {
                let mut ops = vec![result_type, op_target, self.glsl, code];
                ops.extend(args);
                writer.op(OP_EXT_INST, &ops);
            }
            AluOp::Recip => {
                // The ISA flushes denormals: a denormal operand reads as
                // signed zero (so `rcp(denormal)` is a signed infinity,
                // like `rcp(±0)`) and a denormal quotient (from a huge
                // finite operand such as FLT_MAX) flushes to signed zero.
                // Infinities, NaNs and zeros pass the flush unchanged.
                let src = self.flush_denormal(writer, args[0], offset)?;
                let one =
                    *self
                        .f32_constants
                        .get(&1.0f32.to_bits())
                        .ok_or(ShaderError::Unsupported {
                            offset,
                            what: "one",
                        })?;
                let quotient = writer.id();
                writer.op(136, &[self.f32_type, quotient, one, src]);
                self.flush_denormal_to(writer, quotient, op_target, offset)?;
            }
            AluOp::LegacyMul => {
                self.emit_legacy_mul(writer, args[0], args[1], Some(op_target), offset)?;
            }
            AluOp::LegacyMad => {
                let Some(&(_, sum)) = self.legacy_mads.get(&site) else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "legacy mad ids",
                    });
                };
                let legacy_product =
                    self.emit_legacy_mul(writer, args[0], args[1], None, offset)?;
                let addend = self.flush_denormal(writer, args[2], offset)?;
                writer.op(OP_FADD, &[self.f32_type, sum, legacy_product, addend]);
                self.flush_denormal_to(writer, sum, op_target, offset)?;
            }
            AluOp::UnfusedMad => {
                let Some(&(Some(product), sum)) = self.legacy_mads.get(&site) else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "legacy mad ids",
                    });
                };
                self.legacy_mad(
                    writer, args[0], args[1], args[2], product, sum, op_target, offset,
                )?;
            }
            AluOp::Shift(code) => {
                // After the swap the amount is always the second
                // operand: `s_lshl_b32` is `S0 << S1[4:0]` and
                // `v_lshlrev_b32` is `S1 << S0[4:0]`.
                let mask = self.constant(Ty::U32, SHIFT_MASK, offset)?;
                let amount = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, amount, args[1], mask]);
                writer.op(code, &[result_type, op_target, args[0], amount]);
            }
            AluOp::Revolutions(code) => {
                self.revolution(writer, args[0], code, op_target, offset)?;
            }
            AluOp::Saturate(bounds) => {
                self.emit_saturate(writer, result_type, args[0], bounds, op_target, offset)?;
            }
            AluOp::Byte(shift) => {
                // Byte 0 needs no shift and byte 3 no mask: after a
                // shift by 24 the dword already holds 8 bits.
                let mut byte = args[0];
                if shift != 0 {
                    let amount = self.constant(Ty::U32, shift, offset)?;
                    let shifted = writer.id();
                    writer.op(
                        OP_SHIFT_RIGHT_LOGICAL,
                        &[self.u32_type, shifted, byte, amount],
                    );
                    byte = shifted;
                }
                if shift != 24 {
                    let mask = self.constant(Ty::U32, 0xFF, offset)?;
                    let masked = writer.id();
                    writer.op(OP_BITWISE_AND, &[self.u32_type, masked, byte, mask]);
                    byte = masked;
                }
                // OpConvertUToF: unsigned, so 0xFF becomes 255.0.
                writer.op(112, &[self.f32_type, op_target, byte]);
            }
            AluOp::BitField { signed, scalar } => {
                self.emit_bitfield(writer, args, signed, scalar, op_target, offset)?;
            }
            AluOp::MulMad24 { signed, mad } => {
                if valu.is_some_and(|v| v.clamp) {
                    self.emit_mul_mad24_clamp(writer, args, signed, mad, op_target, offset)?;
                } else {
                    self.emit_mul_mad24(writer, args, signed, mad, op_target, offset)?;
                }
            }
            AluOp::LshlAdd => {
                let mask = self.constant(Ty::U32, SHIFT_MASK, offset)?;
                let amount = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, amount, args[1], mask]);
                let shifted = writer.id();
                writer.op(
                    OP_SHIFT_LEFT_LOGICAL,
                    &[self.u32_type, shifted, args[0], amount],
                );
                writer.op(OP_IADD, &[self.u32_type, op_target, shifted, args[2]]);
            }
            AluOp::AddLshl => {
                // `(args[0] + args[1]) << (args[2] & 31)`: the sum wraps in
                // 32 bits first, as the ISA reads it.
                let mask = self.constant(Ty::U32, SHIFT_MASK, offset)?;
                let amount = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, amount, args[2], mask]);
                let sum = writer.id();
                writer.op(OP_IADD, &[self.u32_type, sum, args[0], args[1]]);
                writer.op(
                    OP_SHIFT_LEFT_LOGICAL,
                    &[self.u32_type, op_target, sum, amount],
                );
            }
            AluOp::Med3 => {
                self.med3_f32(writer, args[0], args[1], args[2], op_target, offset)?;
            }
            AluOp::ExtPair(code) => {
                let first = writer.id();
                writer.op(
                    OP_EXT_INST,
                    &[result_type, first, self.glsl, code, args[0], args[1]],
                );
                writer.op(
                    OP_EXT_INST,
                    &[result_type, op_target, self.glsl, code, first, args[2]],
                );
            }
            AluOp::Med3Int { signed } => {
                self.emit_med3_int(writer, args[0], args[1], args[2], signed, op_target);
            }
            AluOp::Add3 => {
                let sum0 = writer.id();
                writer.op(OP_IADD, &[self.u32_type, sum0, args[0], args[1]]);
                writer.op(OP_IADD, &[self.u32_type, op_target, sum0, args[2]]);
            }
            AluOp::Logic3(kind) => {
                self.emit_logic3(writer, kind, args, op_target, offset)?;
            }
            AluOp::LogicNeg(kind) => {
                self.emit_logic_neg(writer, kind, args[0], args[1], op_target);
            }
            AluOp::MulHi { signed } => {
                self.emit_mul_hi(writer, args[0], args[1], signed, op_target, offset)?;
            }
            AluOp::Bfi => {
                let lhs = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, lhs, args[0], args[1]]);
                let not_a = writer.id();
                writer.op(OP_NOT, &[self.u32_type, not_a, args[0]]);
                let rhs = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, rhs, not_a, args[2]]);
                writer.op(OP_BITWISE_OR, &[self.u32_type, op_target, lhs, rhs]);
            }
            AluOp::Bfm => {
                self.emit_bfm_u32(writer, args[0], args[1], op_target, offset)?;
            }
            AluOp::BcntAdd => {
                let count = writer.id();
                writer.op(OP_BIT_COUNT, &[self.u32_type, count, args[0]]);
                writer.op(OP_IADD, &[self.u32_type, op_target, count, args[1]]);
            }
            AluOp::FindBitMsb { signed } => {
                self.emit_find_bit_msb(writer, args[0], signed, op_target, offset)?;
            }
            AluOp::Perm => {
                self.emit_perm_b32(writer, args[0], args[1], args[2], op_target, offset)?;
            }
            AluOp::Align64 { byte } => {
                self.emit_align64(writer, args[0], args[1], args[2], byte, op_target, offset)?;
            }
            AluOp::F16ToF32 => {
                let raw = if dpp_old.is_some() {
                    args[0]
                } else {
                    let high = valu.is_some_and(|v| v.opsel & 1 != 0);
                    if high || matches!(operands(inst).first(), Some(Operand::Const(240..=248))) {
                        self.src_half(writer, defined, inst, 0, high)?
                    } else {
                        args[0]
                    }
                };
                let src = match valu {
                    Some(v) => {
                        self.apply_f16_abs_neg(writer, raw, v.abs & 1 != 0, v.neg & 1 != 0, offset)?
                    }
                    None => raw,
                };
                let converted = self.half_to_f32(writer, src, false, offset)?;
                writer.op(OP_COPY_OBJECT, &[self.f32_type, op_target, converted]);
            }
            AluOp::F32ToF16 { rtz, pack } => {
                let clamp_pack = pack && valu.is_some_and(|v| v.clamp);
                let src0 = if (!rtz && !pack && valu.is_some_and(|v| v.omod != 0 || v.clamp))
                    || clamp_pack
                {
                    let v = valu.expect("checked");
                    self.apply_f32_output_mods(writer, args[0], v, None, offset)?
                } else {
                    args[0]
                };
                let lo = self.f32_to_f16_bits(writer, src0, rtz, offset)?;
                if pack {
                    let src1 = if clamp_pack {
                        let v = valu.expect("checked");
                        self.apply_f32_output_mods(writer, args[1], v, None, offset)?
                    } else {
                        args[1]
                    };
                    let hi = self.f32_to_f16_bits(writer, src1, rtz, offset)?;
                    let shift = self.constant(Ty::U32, 16, offset)?;
                    let hi_shifted = writer.id();
                    writer.op(
                        OP_SHIFT_LEFT_LOGICAL,
                        &[self.u32_type, hi_shifted, hi, shift],
                    );
                    writer.op(OP_BITWISE_OR, &[self.u32_type, op_target, lo, hi_shifted]);
                } else if let Some(old) = dpp_old {
                    let merged = self.insert_half(writer, old, lo, false, offset)?;
                    writer.op(OP_COPY_OBJECT, &[self.u32_type, op_target, merged]);
                } else if valu.is_none_or(|v| v.sdwa.is_none()) {
                    let Reg::V(dst_reg) = reg else {
                        return Err(ShaderError::Unsupported { offset, what: name });
                    };
                    let high = valu.is_some_and(|v| v.opsel & 8 != 0);
                    let old =
                        self.old_dst_for_half(writer, defined, inst, dst_reg, result, high)?;
                    let merged = self.insert_half(writer, old, lo, high, offset)?;
                    writer.op(OP_COPY_OBJECT, &[self.u32_type, op_target, merged]);
                } else {
                    writer.op(OP_COPY_OBJECT, &[self.u32_type, op_target, lo]);
                }
            }
            AluOp::CvtPkU8F32 => {
                self.emit_cvt_pk_u8_f32(writer, args[0], args[1], args[2], op_target, offset)?;
            }
            AluOp::PackF16 => {
                let sources = operands(inst);
                let (mut s0, mut s1) = if valu.is_some_and(|v| v.opsel & 3 != 0)
                    || sources[..2]
                        .iter()
                        .any(|s| matches!(s, Operand::Const(240..=248)))
                {
                    let opsel = valu.map_or(0, |v| v.opsel);
                    (
                        self.src_half(writer, defined, inst, 0, opsel & 1 != 0)?,
                        self.src_half(writer, defined, inst, 1, opsel >> 1 & 1 != 0)?,
                    )
                } else {
                    (args[0], args[1])
                };
                if let Some(v) = valu {
                    s0 =
                        self.apply_f16_abs_neg(writer, s0, v.abs & 1 != 0, v.neg & 1 != 0, offset)?;
                    s1 = self.apply_f16_abs_neg(
                        writer,
                        s1,
                        (v.abs >> 1) & 1 != 0,
                        (v.neg >> 1) & 1 != 0,
                        offset,
                    )?;
                }
                let mask16 = self.constant(Ty::U32, 0xFFFF, offset)?;
                let shift = self.constant(Ty::U32, 16, offset)?;
                let lo = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, lo, s0, mask16]);
                let hi_masked = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, hi_masked, s1, mask16]);
                let hi = writer.id();
                writer.op(
                    OP_SHIFT_LEFT_LOGICAL,
                    &[self.u32_type, hi, hi_masked, shift],
                );
                writer.op(OP_BITWISE_OR, &[self.u32_type, op_target, lo, hi]);
            }
            AluOp::Ldexp => {
                self.emit_ldexp_f32(writer, args[0], args[1], op_target, offset)?;
            }
            AluOp::Cube(kind) => {
                self.emit_cube(writer, kind, args[0], args[1], args[2], op_target, offset)?;
            }
            AluOp::Frexp { exp } => {
                let (mant, exp_id) = self.frexp_parts(writer, args[0], offset)?;
                let chosen = if exp { exp_id } else { mant };
                writer.op(OP_COPY_OBJECT, &[result_type, op_target, chosen]);
            }
            AluOp::CvtRoundI32 { half_up } => {
                let floored = writer.id();
                writer.op(
                    OP_EXT_INST,
                    &[self.f32_type, floored, self.glsl, 8, args[0]],
                );
                let adjusted = if half_up {
                    let half = self.constant(Ty::F32, 0.5f32.to_bits(), offset)?;
                    let one = self.constant(Ty::F32, 1.0f32.to_bits(), offset)?;
                    let frac = writer.id();
                    writer.op(OP_FSUB, &[self.f32_type, frac, args[0], floored]);
                    let ge_half = writer.id();
                    writer.op(
                        OP_F_ORD_GREATER_THAN_EQUAL,
                        &[self.bool_type, ge_half, frac, half],
                    );
                    let next = writer.id();
                    writer.op(OP_FADD, &[self.f32_type, next, floored, one]);
                    let picked = writer.id();
                    writer.op(OP_SELECT, &[self.f32_type, picked, ge_half, next, floored]);
                    picked
                } else {
                    floored
                };
                self.emit_saturate(writer, result_type, adjusted, TO_I32, op_target, offset)?;
            }
            AluOp::LshlConstAdd(k) => {
                let shift = self.constant(Ty::U32, k, offset)?;
                let shifted = writer.id();
                writer.op(
                    OP_SHIFT_LEFT_LOGICAL,
                    &[self.u32_type, shifted, args[0], shift],
                );
                writer.op(OP_IADD, &[self.u32_type, op_target, shifted, args[1]]);
            }
            AluOp::WithCarry(code) => {
                let carry = carry_in.expect("read above");
                let partial = writer.id();
                writer.op(code, &[self.u32_type, partial, args[0], args[1]]);
                writer.op(code, &[self.u32_type, op_target, partial, carry]);
            }
        }
        Ok(())
    }

    fn emit_saturate(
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

    fn emit_cvt_pk_u8_f32(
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

    fn emit_bitfield(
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

    fn emit_int_clamp(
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

    fn emit_mul_mad24_clamp(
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

    fn emit_mul_mad24(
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

    pub(super) fn emit_med3_int(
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

    fn emit_logic3(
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

    fn emit_logic_neg(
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

    fn emit_mul_hi(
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

    pub(super) fn emit_find_bit_msb(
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

    fn emit_perm_b32(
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

    fn emit_align64(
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

    pub(super) fn apply_f16_abs_neg(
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

    pub(super) fn f32_to_f16_bits(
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

    fn frexp_parts(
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

    fn emit_ldexp_f32(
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

    fn emit_cube(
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

    pub(super) fn f64_inst(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        const OP_FNEGATE: u32 = 127;
        const OP_FDIV: u32 = 136;
        const OP_CONVERT_F_TO_U: u32 = 109;
        const OP_CONVERT_F_TO_S: u32 = 110;
        const OP_CONVERT_S_TO_F: u32 = 111;
        const OP_CONVERT_U_TO_F: u32 = 112;
        const OP_FCONVERT: u32 = 115;
        const GLSL_ROUND_EVEN: u32 = 2;
        const GLSL_TRUNC: u32 = 3;
        const GLSL_FABS: u32 = 4;
        const GLSL_FLOOR: u32 = 8;
        const GLSL_CEIL: u32 = 9;
        const GLSL_FRACT: u32 = 10;
        const GLSL_SQRT: u32 = 31;
        const GLSL_INVERSE_SQRT: u32 = 32;
        const GLSL_FMIN: u32 = 37;
        const GLSL_FMAX: u32 = 40;
        const GLSL_FCLAMP: u32 = 43;
        const GLSL_FMA: u32 = 50;

        let offset = inst.machine.offset;
        let name = inst.name();
        let Fields::Valu(v) = &inst.fields else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let Some(Operand::Vector { reg: dst_reg, .. }) = v.dst else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let f64_ty = self
            .f64_type
            .ok_or(ShaderError::Unsupported { offset, what: name })?;
        let uvec2_ty = self
            .uvec2_type
            .ok_or(ShaderError::Unsupported { offset, what: name })?;
        let f64_const = |bits: u64| -> Result<u32, ShaderError> {
            self.f64_constants
                .get(&bits)
                .copied()
                .ok_or(ShaderError::Unsupported { offset, what: name })
        };
        let read_f64_src = |writer: &mut Writer, idx: usize| -> Result<u32, ShaderError> {
            let op = v
                .src
                .get(idx)
                .copied()
                .ok_or(ShaderError::Unsupported { offset, what: name })?;
            let mut id = if let Some(bits) = f64_const_bits(&op) {
                f64_const(bits)?
            } else {
                let (lo_op, hi_op) = match op {
                    Operand::Scalar { code, dwords: 2 } => {
                        let next = code
                            .checked_add(1)
                            .ok_or(ShaderError::Unsupported { offset, what: name })?;
                        (
                            Operand::Scalar { code, dwords: 1 },
                            Operand::Scalar {
                                code: next,
                                dwords: 1,
                            },
                        )
                    }
                    Operand::Vector { reg, dwords: 2 } => {
                        let next = reg
                            .checked_add(1)
                            .ok_or(ShaderError::Unsupported { offset, what: name })?;
                        (
                            Operand::Vector { reg, dwords: 1 },
                            Operand::Vector {
                                reg: next,
                                dwords: 1,
                            },
                        )
                    }
                    _ => return Err(ShaderError::Unsupported { offset, what: name }),
                };
                let lo = self.operand(writer, defined, lo_op, Ty::U32, inst)?;
                let hi = self.operand(writer, defined, hi_op, Ty::U32, inst)?;
                let vec_id = writer.id();
                writer.op(OP_COMPOSITE_CONSTRUCT, &[uvec2_ty, vec_id, lo, hi]);
                let packed = writer.id();
                writer.op(OP_BITCAST, &[f64_ty, packed, vec_id]);
                packed
            };
            if (v.abs >> idx) & 1 != 0 {
                let abs_id = writer.id();
                writer.op(OP_EXT_INST, &[f64_ty, abs_id, self.glsl, GLSL_FABS, id]);
                id = abs_id;
            }
            if (v.neg >> idx) & 1 != 0 {
                let neg_id = writer.id();
                writer.op(OP_FNEGATE, &[f64_ty, neg_id, id]);
                id = neg_id;
            }
            Ok(id)
        };

        let write_dst_val = |writer: &mut Writer,
                             defined: &mut std::collections::HashSet<Value>,
                             reg: u8,
                             raw_id: u32,
                             raw_ty: Ty|
         -> Result<(), ShaderError> {
            let Some(&(_, value)) = inst.writes.iter().find(|&&(w, _)| w == Reg::V(reg)) else {
                return Err(ShaderError::Unsupported { offset, what: name });
            };
            let want = self.ty(value);
            let converted = self.coerce(writer, raw_id, raw_ty, want);
            let dst = self.slot(value, offset)?;
            if self.uses_exec {
                self.finish_vector(writer, defined, inst, value, converted, want)?;
            } else {
                writer.op(OP_COPY_OBJECT, &[self.type_id(want), dst, converted]);
                defined.insert(value);
            }
            Ok(())
        };

        if let Some(dst_ty) = f64_dst_is_32(name) {
            let src = read_f64_src(writer, 0)?;
            let res = writer.id();
            let (out_id, out_ty) = match name {
                "v_cvt_f32_f64" => {
                    writer.op(OP_FCONVERT, &[self.f32_type, res, src]);
                    let val = if v.omod != 0 || v.clamp {
                        self.apply_f32_output_mods(writer, res, v, None, offset)?
                    } else {
                        res
                    };
                    (val, Ty::F32)
                }
                "v_cvt_i32_f64" => {
                    writer.op(OP_CONVERT_F_TO_S, &[self.u32_type, res, src]);
                    (res, Ty::U32)
                }
                "v_cvt_u32_f64" => {
                    writer.op(OP_CONVERT_F_TO_U, &[self.u32_type, res, src]);
                    (res, Ty::U32)
                }
                _ => return Err(ShaderError::Unsupported { offset, what: name }),
            };
            let _ = dst_ty;
            return write_dst_val(writer, defined, dst_reg, out_id, out_ty);
        }

        let mut res = writer.id();
        match name {
            "v_add_f64" => {
                let a = read_f64_src(writer, 0)?;
                let b = read_f64_src(writer, 1)?;
                writer.op(OP_FADD, &[f64_ty, res, a, b]);
            }
            "v_mul_f64" => {
                let a = read_f64_src(writer, 0)?;
                let b = read_f64_src(writer, 1)?;
                writer.op(OP_FMUL, &[f64_ty, res, a, b]);
            }
            "v_fma_f64" => {
                let a = read_f64_src(writer, 0)?;
                let b = read_f64_src(writer, 1)?;
                let c = read_f64_src(writer, 2)?;
                writer.op(OP_EXT_INST, &[f64_ty, res, self.glsl, GLSL_FMA, a, b, c]);
            }
            "v_min_f64" => {
                let a = read_f64_src(writer, 0)?;
                let b = read_f64_src(writer, 1)?;
                writer.op(OP_EXT_INST, &[f64_ty, res, self.glsl, GLSL_FMIN, a, b]);
            }
            "v_max_f64" => {
                let a = read_f64_src(writer, 0)?;
                let b = read_f64_src(writer, 1)?;
                writer.op(OP_EXT_INST, &[f64_ty, res, self.glsl, GLSL_FMAX, a, b]);
            }
            "v_trunc_f64" | "v_ceil_f64" | "v_rndne_f64" | "v_floor_f64" | "v_sqrt_f64"
            | "v_fract_f64" | "v_rsq_f64" => {
                let ext_op = match name {
                    "v_trunc_f64" => GLSL_TRUNC,
                    "v_ceil_f64" => GLSL_CEIL,
                    "v_rndne_f64" => GLSL_ROUND_EVEN,
                    "v_floor_f64" => GLSL_FLOOR,
                    "v_sqrt_f64" => GLSL_SQRT,
                    "v_fract_f64" => GLSL_FRACT,
                    "v_rsq_f64" => GLSL_INVERSE_SQRT,
                    _ => unreachable!(),
                };
                let a = read_f64_src(writer, 0)?;
                writer.op(OP_EXT_INST, &[f64_ty, res, self.glsl, ext_op, a]);
            }
            "v_rcp_f64" => {
                let a = read_f64_src(writer, 0)?;
                let one = f64_const(1.0f64.to_bits())?;
                writer.op(OP_FDIV, &[f64_ty, res, one, a]);
            }
            "v_cvt_f64_f32" => {
                let op0 = v
                    .src
                    .first()
                    .copied()
                    .ok_or(ShaderError::Unsupported { offset, what: name })?;
                let mut s = self.operand(writer, defined, op0, Ty::F32, inst)?;
                if v.abs & 1 != 0 {
                    let abs_id = writer.id();
                    writer.op(
                        OP_EXT_INST,
                        &[self.f32_type, abs_id, self.glsl, GLSL_FABS, s],
                    );
                    s = abs_id;
                }
                if v.neg & 1 != 0 {
                    let neg_id = writer.id();
                    writer.op(OP_FNEGATE, &[self.f32_type, neg_id, s]);
                    s = neg_id;
                }
                writer.op(OP_FCONVERT, &[f64_ty, res, s]);
            }
            "v_cvt_f64_i32" | "v_cvt_f64_u32" => {
                let op0 = v
                    .src
                    .first()
                    .copied()
                    .ok_or(ShaderError::Unsupported { offset, what: name })?;
                let s = self.operand(writer, defined, op0, Ty::U32, inst)?;
                let conv = if name == "v_cvt_f64_i32" {
                    OP_CONVERT_S_TO_F
                } else {
                    OP_CONVERT_U_TO_F
                };
                writer.op(conv, &[f64_ty, res, s]);
            }
            _ => return Err(ShaderError::Unsupported { offset, what: name }),
        }

        let omod_bits = match v.omod {
            1 => Some(2.0f64.to_bits()),
            2 => Some(4.0f64.to_bits()),
            3 => Some(0.5f64.to_bits()),
            _ => None,
        };
        if let Some(scale_bits) = omod_bits {
            let scale = f64_const(scale_bits)?;
            let scaled = writer.id();
            writer.op(OP_FMUL, &[f64_ty, scaled, res, scale]);
            res = scaled;
        }
        if v.clamp {
            let f64_zero = f64_const(0)?;
            let f64_one = f64_const(1.0f64.to_bits())?;
            let nan = writer.id();
            writer.op(OP_IS_NAN, &[self.bool_type, nan, res]);
            let num = writer.id();
            writer.op(OP_SELECT, &[f64_ty, num, nan, f64_zero, res]);
            let clamped = writer.id();
            writer.op(
                OP_EXT_INST,
                &[
                    f64_ty,
                    clamped,
                    self.glsl,
                    GLSL_FCLAMP,
                    num,
                    f64_zero,
                    f64_one,
                ],
            );
            res = clamped;
        }

        let vec_id = writer.id();
        writer.op(OP_BITCAST, &[uvec2_ty, vec_id, res]);
        let lo = writer.id();
        writer.op(OP_COMPOSITE_EXTRACT, &[self.u32_type, lo, vec_id, 0]);
        let hi = writer.id();
        writer.op(OP_COMPOSITE_EXTRACT, &[self.u32_type, hi, vec_id, 1]);
        let dst_hi = dst_reg
            .checked_add(1)
            .ok_or(ShaderError::Unsupported { offset, what: name })?;
        write_dst_val(writer, defined, dst_reg, lo, Ty::U32)?;
        write_dst_val(writer, defined, dst_hi, hi, Ty::U32)?;
        Ok(())
    }
}

pub(in crate::spirv) fn is_f64_op(name: &str) -> bool {
    matches!(
        name,
        "v_add_f64"
            | "v_mul_f64"
            | "v_fma_f64"
            | "v_min_f64"
            | "v_max_f64"
            | "v_trunc_f64"
            | "v_ceil_f64"
            | "v_rndne_f64"
            | "v_floor_f64"
            | "v_sqrt_f64"
            | "v_fract_f64"
            | "v_rcp_f64"
            | "v_rsq_f64"
            | "v_cvt_f64_f32"
            | "v_cvt_f32_f64"
            | "v_cvt_f64_i32"
            | "v_cvt_f64_u32"
            | "v_cvt_i32_f64"
            | "v_cvt_u32_f64"
    )
}

fn f64_src_is_32(name: &str) -> Option<Ty> {
    match name {
        "v_cvt_f64_f32" => Some(Ty::F32),
        "v_cvt_f64_i32" | "v_cvt_f64_u32" => Some(Ty::U32),
        _ => None,
    }
}

fn f64_dst_is_32(name: &str) -> Option<Ty> {
    match name {
        "v_cvt_f32_f64" => Some(Ty::F32),
        "v_cvt_i32_f64" | "v_cvt_u32_f64" => Some(Ty::U32),
        _ => None,
    }
}

pub(in crate::spirv) fn f64_unsupported_modifier(inst: &Inst) -> bool {
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    if v.opsel != 0 || v.opsel_hi != 0 || v.neg_hi != 0 || v.dpp.is_some() || v.sdwa.is_some() {
        return true;
    }
    let name = inst.name();
    if matches!(name, "v_cvt_f64_i32" | "v_cvt_f64_u32") && (v.abs != 0 || v.neg != 0) {
        return true;
    }
    if matches!(name, "v_cvt_i32_f64" | "v_cvt_u32_f64") && (v.omod != 0 || v.clamp) {
        return true;
    }
    false
}

fn f64_const_bits(operand: &Operand) -> Option<u64> {
    match *operand {
        Operand::Const(128)
        | Operand::Scalar {
            code: crate::gfx10::NULL,
            ..
        } => Some(0),
        Operand::Const(240) => Some(0.5f64.to_bits()),
        Operand::Const(241) => Some((-0.5f64).to_bits()),
        Operand::Const(242) => Some(1.0f64.to_bits()),
        Operand::Const(243) => Some((-1.0f64).to_bits()),
        Operand::Const(244) => Some(2.0f64.to_bits()),
        Operand::Const(245) => Some((-2.0f64).to_bits()),
        Operand::Const(246) => Some(4.0f64.to_bits()),
        Operand::Const(247) => Some((-4.0f64).to_bits()),
        Operand::Const(248) => Some((0.5 * std::f64::consts::FRAC_1_PI).to_bits()),
        Operand::Const(c) => crate::spirv::wide::inline_int64(&Operand::Const(c))
            .map(|(lo, hi)| u64::from(lo) | (u64::from(hi) << 32)),
        Operand::Literal(bits) => Some(u64::from(bits) << 32),
        _ => None,
    }
}

pub(super) fn collect_f64_literals(
    program: &Program,
    u32_bits: &mut Vec<u32>,
    f32_bits: &mut Vec<u32>,
) -> (bool, Vec<u64>) {
    let mut uses_f64 = false;
    let mut f64_bits: Vec<u64> = Vec::new();
    for block in &program.blocks {
        for inst in &block.insts {
            let name = inst.name();
            if !is_f64_op(name) {
                continue;
            }
            uses_f64 = true;
            if let Fields::Valu(v) = &inst.fields {
                if let Some(src_ty) = f64_src_is_32(name) {
                    if let Some(op0) = v.src.first()
                        && let Some(bits) = crate::spirv::inline_bits(op0)
                    {
                        if src_ty == Ty::F32 {
                            f32_bits.push(bits);
                        } else {
                            u32_bits.push(bits);
                        }
                    }
                } else {
                    for s in &v.src {
                        if let Some(bits) = f64_const_bits(s) {
                            f64_bits.push(bits);
                        }
                    }
                }
                if name == "v_cvt_f32_f64" && (v.omod != 0 || v.clamp) {
                    f32_bits.extend([
                        0.0f32.to_bits(),
                        1.0f32.to_bits(),
                        0.5f32.to_bits(),
                        2.0f32.to_bits(),
                        4.0f32.to_bits(),
                    ]);
                    u32_bits.extend([0, INF_BITS, 1.0f32.to_bits()]);
                }
            }
        }
    }
    if uses_f64 {
        u32_bits.extend([0, 1]);
        f64_bits.extend([
            0u64,
            0.5f64.to_bits(),
            1.0f64.to_bits(),
            2.0f64.to_bits(),
            4.0f64.to_bits(),
        ]);
    }
    (uses_f64, f64_bits)
}
