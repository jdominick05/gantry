//! `f64` ALU lowering and `f64` literal/modifier classification helpers.
use super::*;

impl StageEmit<'_> {
    /// Read `f64` source operand `idx` of a VALU instruction, applying VOP3
    /// `abs`/`neg` source modifiers. Shared by `f64_inst` and `alu_compare`.
    /// The modifiers change the sign bit in the high word, so a `NaN`, an
    /// infinity and `-0.0` come through without `SignedZeroInfNanPreserve`.
    pub(super) fn read_f64_src(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        idx: usize,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let Fields::Valu(v) = &inst.fields else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let f64_ty = self
            .f64_type
            .ok_or(ShaderError::Unsupported { offset, what: name })?;
        let uvec2_ty = self
            .uvec2_type
            .ok_or(ShaderError::Unsupported { offset, what: name })?;
        let op = v
            .src
            .get(idx)
            .copied()
            .ok_or(ShaderError::Unsupported { offset, what: name })?;
        let abs = (v.abs >> idx) & 1 != 0;
        let neg = (v.neg >> idx) & 1 != 0;
        let (lo, hi) = if let Some(bits) = f64_const_bits(&op) {
            let constant = self
                .f64_constants
                .get(&bits)
                .copied()
                .ok_or(ShaderError::Unsupported { offset, what: name })?;
            if !abs && !neg {
                return Ok(constant);
            }
            let words = writer.id();
            writer.op(OP_BITCAST, &[uvec2_ty, words, constant]);
            let lo = writer.id();
            writer.op(OP_COMPOSITE_EXTRACT, &[self.u32_type, lo, words, 0]);
            let hi = writer.id();
            writer.op(OP_COMPOSITE_EXTRACT, &[self.u32_type, hi, words, 1]);
            (lo, hi)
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
            (lo, hi)
        };
        let hi = self.apply_abs_neg_bits(writer, hi, abs, neg, offset)?;
        let words = writer.id();
        writer.op(OP_COMPOSITE_CONSTRUCT, &[uvec2_ty, words, lo, hi]);
        let value = writer.id();
        writer.op(OP_BITCAST, &[f64_ty, value, words]);
        Ok(value)
    }

    pub(in crate::spirv::emit_stage) fn f64_inst(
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
        const GLSL_FCLAMP: u32 = 43;
        const GLSL_FMA: u32 = 50;
        const GLSL_NMIN: u32 = 79;
        const GLSL_NMAX: u32 = 80;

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
            self.read_f64_src(writer, defined, inst, idx)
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
                "v_cvt_i32_f64" | "v_cvt_u32_f64" => {
                    // AMD RDNA 2 ISA Reference Guide section 12.8: saturate
                    // out-of-range / ±Inf values to the 32-bit integer bounds
                    // and map NaN to 0. Both bounds are exact in f64.
                    let (low, high, convert) = if name == "v_cvt_i32_f64" {
                        (f64::from(i32::MIN), f64::from(i32::MAX), OP_CONVERT_F_TO_S)
                    } else {
                        (0.0f64, f64::from(u32::MAX), OP_CONVERT_F_TO_U)
                    };
                    let f64_zero = f64_const(0)?;
                    let f64_low = f64_const(low.to_bits())?;
                    let f64_high = f64_const(high.to_bits())?;
                    // `NaN` and the infinities are found in the bits and
                    // replaced before the float operations: without
                    // `SignedZeroInfNanPreserve` a device may assume that
                    // neither occurs.
                    let words = writer.id();
                    writer.op(OP_BITCAST, &[uvec2_ty, words, src]);
                    let lo = writer.id();
                    writer.op(OP_COMPOSITE_EXTRACT, &[self.u32_type, lo, words, 0]);
                    let hi = writer.id();
                    writer.op(OP_COMPOSITE_EXTRACT, &[self.u32_type, hi, words, 1]);
                    let k = |bits: u32| self.constant(Ty::U32, bits, offset);
                    let infinity = k(0x7FF0_0000)?;
                    let magnitude = self.binary(writer, OP_BITWISE_AND, hi, k(0x7FFF_FFFF)?);
                    let lo_set = self.compare(writer, OP_I_NOT_EQUAL, lo, self.zero);
                    let lo_set = self.select(writer, self.u32_type, lo_set, k(1)?, self.zero);
                    // Above `infinity` for a `NaN`, equal to it for `±Inf`.
                    let top = self.binary(writer, OP_BITWISE_OR, magnitude, lo_set);
                    let nan = self.compare(writer, OP_U_GREATER_THAN, top, infinity);
                    let infinite = self.compare(writer, OP_I_EQUAL, top, infinity);
                    let negative = self.compare(writer, OP_S_LESS_THAN, hi, self.zero);
                    let end = writer.id();
                    writer.op(OP_SELECT, &[f64_ty, end, negative, f64_low, f64_high]);
                    let bounded = writer.id();
                    writer.op(OP_SELECT, &[f64_ty, bounded, infinite, end, src]);
                    let num = writer.id();
                    writer.op(OP_SELECT, &[f64_ty, num, nan, f64_zero, bounded]);
                    let clamped = writer.id();
                    writer.op(
                        OP_EXT_INST,
                        &[
                            f64_ty,
                            clamped,
                            self.glsl,
                            GLSL_FCLAMP,
                            num,
                            f64_low,
                            f64_high,
                        ],
                    );
                    writer.op(convert, &[self.u32_type, res, clamped]);
                    (res, Ty::U32)
                }
                "v_frexp_exp_i32_f64" => {
                    let (_, exp_id) = self.frexp_parts_f64(writer, src, f64_ty, offset)?;
                    (exp_id, Ty::U32)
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
                writer.op(OP_EXT_INST, &[f64_ty, res, self.glsl, GLSL_NMIN, a, b]);
            }
            "v_max_f64" => {
                let a = read_f64_src(writer, 0)?;
                let b = read_f64_src(writer, 1)?;
                writer.op(OP_EXT_INST, &[f64_ty, res, self.glsl, GLSL_NMAX, a, b]);
            }
            "v_trunc_f64" | "v_ceil_f64" | "v_rndne_f64" | "v_floor_f64" | "v_fract_f64" => {
                let ext_op = match name {
                    "v_trunc_f64" => GLSL_TRUNC,
                    "v_ceil_f64" => GLSL_CEIL,
                    "v_rndne_f64" => GLSL_ROUND_EVEN,
                    "v_floor_f64" => GLSL_FLOOR,
                    "v_fract_f64" => GLSL_FRACT,
                    _ => unreachable!(),
                };
                let a = read_f64_src(writer, 0)?;
                writer.op(OP_EXT_INST, &[f64_ty, res, self.glsl, ext_op, a]);
            }
            "v_sqrt_f64" | "v_rsq_f64" => {
                let ext_op = if name == "v_sqrt_f64" {
                    GLSL_SQRT
                } else {
                    GLSL_INVERSE_SQRT
                };
                let a = read_f64_src(writer, 0)?;
                self.emit_f64_transcendental(writer, inst, ext_op, f64_ty, a, res, offset)?;
            }
            "v_rcp_f64" => {
                let a = read_f64_src(writer, 0)?;
                let one = f64_const(1.0f64.to_bits())?;
                writer.op(OP_FDIV, &[f64_ty, res, one, a]);
            }
            "v_frexp_mant_f64" => {
                let a = read_f64_src(writer, 0)?;
                let (mant, _) = self.frexp_parts_f64(writer, a, f64_ty, offset)?;
                res = mant;
            }
            "v_ldexp_f64" => {
                let a = read_f64_src(writer, 0)?;
                let op1 = v
                    .src
                    .get(1)
                    .copied()
                    .ok_or(ShaderError::Unsupported { offset, what: name })?;
                let exp = self.operand(writer, defined, op1, Ty::U32, inst)?;
                self.emit_ldexp_f64(writer, a, exp, f64_ty, res, offset)?;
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
            // `FClamp` may keep `-0.0`; the clamp gives `+0.0`, as for f32.
            let parts = writer.id();
            writer.op(OP_BITCAST, &[uvec2_ty, parts, num]);
            let high = writer.id();
            writer.op(OP_COMPOSITE_EXTRACT, &[self.u32_type, high, parts, 1]);
            let negative = writer.id();
            writer.op(OP_S_LESS_THAN, &[self.bool_type, negative, high, self.zero]);
            res = writer.id();
            writer.op(OP_SELECT, &[f64_ty, res, negative, f64_zero, clamped]);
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
            | "v_ldexp_f64"
            | "v_frexp_mant_f64"
            | "v_frexp_exp_i32_f64"
            | "v_cvt_f64_f32"
            | "v_cvt_f32_f64"
            | "v_cvt_f64_i32"
            | "v_cvt_f64_u32"
            | "v_cvt_i32_f64"
            | "v_cvt_u32_f64"
    ) || compare_spec(name).is_some_and(|spec| spec.f64_cmp)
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
        "v_cvt_i32_f64" | "v_cvt_u32_f64" | "v_frexp_exp_i32_f64" => Some(Ty::U32),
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
    if let Some(spec) = compare_spec(name)
        && spec.f64_cmp
    {
        if v.omod != 0 {
            return true;
        }
        if matches!(spec.kind, CompareKind::ClassF64) {
            return v.clamp || ((v.abs | v.neg) >> 1 != 0);
        }
        let clamp_ok = inst.machine.encoding == crate::gfx10::Encoding::Vop3;
        return (v.clamp && !clamp_ok) || ((v.abs | v.neg) >> 2 != 0);
    }
    if matches!(name, "v_cvt_f64_i32" | "v_cvt_f64_u32") && (v.abs != 0 || v.neg != 0) {
        return true;
    }
    if matches!(
        name,
        "v_cvt_i32_f64" | "v_cvt_u32_f64" | "v_frexp_exp_i32_f64"
    ) && (v.omod != 0 || v.clamp)
    {
        return true;
    }
    if matches!(
        name,
        "v_ldexp_f64" | "v_frexp_mant_f64" | "v_frexp_exp_i32_f64"
    ) && ((v.abs | v.neg) >> 1 != 0)
    {
        return true;
    }
    false
}

pub(super) fn f64_const_bits(operand: &Operand) -> Option<u64> {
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

pub(in crate::spirv::emit_stage) fn collect_f64_literals(
    program: &Program,
    stage: Stage,
    const_u32: &std::collections::HashMap<Value, u32>,
    u32_bits: &mut Vec<u32>,
    f32_bits: &mut Vec<u32>,
    u64_bits: &mut Vec<u64>,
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
                } else if matches!(name, "v_cmp_class_f64" | "v_cmpx_class_f64" | "v_ldexp_f64") {
                    if let Some(op0) = v.src.first()
                        && let Some(bits) = f64_const_bits(op0)
                    {
                        f64_bits.push(bits);
                    }
                    if let Some(op1) = v.src.get(1)
                        && let Some(bits) = crate::spirv::inline_bits(op1)
                    {
                        u32_bits.push(bits);
                    }
                } else {
                    for s in &v.src {
                        if let Some(bits) = f64_const_bits(s) {
                            f64_bits.push(bits);
                        }
                    }
                }
                if matches!(name, "v_cmp_class_f64" | "v_cmpx_class_f64") {
                    u32_bits.extend(super::f64_ops::F64_CLASS_U32S);
                } else if matches!(name, "v_frexp_mant_f64" | "v_frexp_exp_i32_f64") {
                    u32_bits.extend(super::f64_ops::F64_FREXP_U32S);
                    u64_bits.extend(super::f64_ops::F64_FREXP_U64S);
                    u64_bits.extend(super::f64_ops::F64_FREXP_EXTRA_U64S);
                } else if name == "v_ldexp_f64" {
                    u32_bits.extend(super::f64_ops::F64_LDEXP_U32S);
                    u64_bits.extend(super::f64_ops::F64_LDEXP_U64S);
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
                if matches!(name, "v_cvt_i32_f64" | "v_cvt_u32_f64") {
                    u32_bits.extend([0x7FFF_FFFF, 0x7FF0_0000]);
                }
                if name == "v_cvt_i32_f64" {
                    f64_bits.extend([
                        0.0f64.to_bits(),
                        f64::from(i32::MIN).to_bits(),
                        f64::from(i32::MAX).to_bits(),
                    ]);
                } else if name == "v_cvt_u32_f64" {
                    f64_bits.extend([0.0f64.to_bits(), f64::from(u32::MAX).to_bits()]);
                } else if matches!(name, "v_sqrt_f64" | "v_rsq_f64") {
                    let glsl_op = if name == "v_sqrt_f64" { 31 } else { 32 };
                    if !super::transcendental::f64_transcendental_in_range(
                        program, stage, const_u32, inst, glsl_op,
                    ) {
                        super::transcendental::push_f64_transcendental_constants(
                            u64_bits,
                            &mut f64_bits,
                        );
                    }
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
