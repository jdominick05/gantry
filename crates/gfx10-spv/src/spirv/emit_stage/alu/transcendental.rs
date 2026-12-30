//! Domain guards for `v_sqrt_f32`, `v_rsq_f32`, `v_log_f32`, `v_sqrt_f64`,
//! and `v_rsq_f64`.
//!
//! SPIR-V `GLSL.std.450` leaves `Sqrt(x)` undefined for `x < 0` and
//! `InverseSqrt(x)` / `Log2(x)` undefined for `x <= 0`. AMD RDNA 2 ISA
//! Reference Guide section 12.8 defines exact outputs for every edge case
//! (`+0`, `-0`, `< 0`, `-Inf`, `+Inf`, `NaN`). When an operand is statically
//! proven to lie inside the defined positive domain, the emitter emits the
//! bare `GLSL.std.450` instruction with zero extra words.

use super::*;

const GLSL_LOG2: u32 = 30;
const GLSL_SQRT: u32 = 31;
const GLSL_INVERSE_SQRT: u32 = 32;
const OP_CONVERT_U_TO_F: u32 = 112;

const NEG_INF_BITS_F32: u32 = 0xFF80_0000;
const NEG_QNAN_BITS_F32: u32 = 0xFFC0_0000;

const SIGN_BIT_64: u64 = 0x8000_0000_0000_0000;
const ABS_MASK_64: u64 = 0x7FFF_FFFF_FFFF_FFFF;
const INF_BITS_64: u64 = 0x7FF0_0000_0000_0000;
const MIN_NORMAL_64: u64 = 0x0010_0000_0000_0000;
/// `2^537`: what `1 / sqrt` of an integer is scaled by for that integer times
/// `2^-1074`.
const TWO_POW_537_BITS_64: u64 = (1023 + 537) << 52;
const QNAN_BITS_64: u64 = 0x7FF8_0000_0000_0000;
const NEG_QNAN_BITS_64: u64 = 0xFFF8_0000_0000_0000;

fn f32_bits_in_range(mut bits: u32, abs: bool, neg: bool, allow_zero: bool) -> bool {
    if abs {
        bits &= ABS_MASK;
    }
    if neg {
        bits ^= SIGN_BIT;
    }
    // A denormal is not in range: a bare root of one depends on whether the
    // device flushes it.
    bits < INF_BITS && (bits >= MIN_NORMAL || allow_zero && bits == 0)
}

fn static_f32_bits(
    inst: &Inst,
    op: Operand,
    const_u32: &std::collections::HashMap<Value, u32>,
) -> Option<u32> {
    if let Some(bits) = inline_bits(&op) {
        return Some(bits);
    }
    if let Operand::Scalar { code, dwords: 1 } = op {
        return inst
            .read(Reg::S(code))
            .and_then(|v| const_u32.get(&v).copied());
    }
    None
}

/// Whether `def` ran with every lane active (either the shader never narrows
/// `EXEC`, or `def` reads the entry `EXEC` value), so no inactive lane can
/// hold an old VGPR value outside the proven range. In a Fragment shader the
/// entry `EXEC` is off in helper lanes, so there only the first case counts.
fn def_has_all_lanes_active(program: &Program, stage: Stage, def: &Inst) -> bool {
    if !crate::spirv::exec::program_uses_exec(program) {
        return true;
    }
    if stage == Stage::Fragment {
        return false;
    }
    let entry_matches = |reg: Reg| {
        def.read(reg).is_some_and(|v| {
            program
                .inputs
                .iter()
                .any(|&(r, input)| r == reg && input == v)
        })
    };
    entry_matches(Reg::S(crate::ir::EXEC))
        && (!program.wave64 || entry_matches(Reg::S(crate::ir::EXEC + 1)))
}

/// Whether `inst` (`v_log_f32`, `v_sqrt_f32`, or `v_rsq_f32`) has a statically
/// proven in-range operand so bare `GLSL.std.450` is fully defined.
pub(in crate::spirv::emit_stage) fn f32_transcendental_in_range(
    program: &Program,
    stage: Stage,
    const_u32: &std::collections::HashMap<Value, u32>,
    inst: &Inst,
    glsl_op: u32,
) -> bool {
    let allow_zero = glsl_op == GLSL_SQRT;
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    if v.sdwa.is_some() || v.dpp.is_some() {
        return false;
    }
    let Some(&op0) = v.src.first() else {
        return false;
    };
    let abs = v.abs & 1 != 0;
    let neg = v.neg & 1 != 0;
    if let Some(bits) = static_f32_bits(inst, op0, const_u32) {
        return f32_bits_in_range(bits, abs, neg, allow_zero);
    }
    let Operand::Vector { reg, dwords: 1 } = op0 else {
        return false;
    };
    let Some(val) = inst.read(Reg::V(reg)) else {
        return false;
    };
    let Some(def) = program
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find(|def| def.writes.iter().any(|&(_, w)| w == val))
    else {
        return false;
    };
    let Fields::Valu(dv) = &def.fields else {
        return false;
    };
    if dv.sdwa.is_some() || dv.dpp.is_some() || !def_has_all_lanes_active(program, stage, def) {
        return false;
    }
    if def.name() == "v_mov_b32"
        && dv.omod == 0
        && !dv.clamp
        && let Some(&mov_op) = dv.src.first()
        && let Some(mut bits) = static_f32_bits(def, mov_op, const_u32)
    {
        if dv.abs & 1 != 0 {
            bits &= ABS_MASK;
        }
        if dv.neg & 1 != 0 {
            bits ^= SIGN_BIT;
        }
        return f32_bits_in_range(bits, abs, neg, allow_zero);
    }
    if neg {
        return false;
    }
    // Not a clamped result: a clamp to [0, 1] keeps a denormal.
    if allow_zero
        && dv.omod == 0
        && matches!(
            def.name(),
            "v_cvt_f32_u32"
                | "v_cvt_f32_ubyte0"
                | "v_cvt_f32_ubyte1"
                | "v_cvt_f32_ubyte2"
                | "v_cvt_f32_ubyte3"
        )
    {
        return true;
    }
    if def.name() == "v_max_f32" && dv.omod == 0 && dv.clamp {
        // `NMax(x, c)` with a finite normal positive constant `c` is `>= c > 0` and never
        // `NaN` (even when `x` is `NaN`); the clamp keeps `+Inf` out.
        for (i, &src) in dv.src.iter().take(2).enumerate() {
            if let Some(bits) = static_f32_bits(def, src, const_u32)
                && f32_bits_in_range(bits, dv.abs >> i & 1 != 0, dv.neg >> i & 1 != 0, false)
            {
                return true;
            }
        }
    }
    false
}

/// Which of [`guard_helper`]'s three functions a program calls, in the order of
/// the GLSL operations `Log2`, `Sqrt` and `InverseSqrt`: those of its
/// `v_log_f32`, `v_sqrt_f32` and `v_rsq_f32` whose operands are not statically
/// known to be in range.
pub(in crate::spirv::emit_stage) fn guarded_transcendentals(
    program: &Program,
    stage: Stage,
    const_u32: &std::collections::HashMap<Value, u32>,
) -> [bool; 3] {
    let mut needed = [false; 3];
    for block in &program.blocks {
        for inst in &block.insts {
            let glsl_op = match inst.name() {
                "v_log_f32" => GLSL_LOG2,
                "v_sqrt_f32" => GLSL_SQRT,
                "v_rsq_f32" | "v_rsqrt_f32" => GLSL_INVERSE_SQRT,
                _ => continue,
            };
            let index = (glsl_op - GLSL_LOG2) as usize;
            needed[index] |= !f32_transcendental_in_range(program, stage, const_u32, inst, glsl_op);
        }
    }
    needed
}

/// The constants of the guard functions a program calls.
pub(in crate::spirv::emit_stage) fn collect_transcendental_literals(
    program: &Program,
    stage: Stage,
    const_u32: &std::collections::HashMap<Value, u32>,
    u32_bits: &mut Vec<u32>,
    f32_bits: &mut Vec<u32>,
) {
    let needed = guarded_transcendentals(program, stage, const_u32);
    if needed.contains(&true) {
        u32_bits.extend([0, 1, SIGN_BIT, INF_BITS, INF_BITS << 1, MIN_NORMAL << 1]);
        f32_bits.extend([CANONICAL_QNAN, NEG_QNAN_BITS_F32]);
    }
    if needed[0] {
        f32_bits.push(NEG_INF_BITS_F32);
    }
}

/// The ids a guard function is written with.
pub(in crate::spirv::emit_stage) struct GuardIds {
    pub(in crate::spirv::emit_stage) f32_type: u32,
    pub(in crate::spirv::emit_stage) u32_type: u32,
    pub(in crate::spirv::emit_stage) bool_type: u32,
    pub(in crate::spirv::emit_stage) glsl: u32,
}

/// `f32 -> f32`: `v_log_f32`, `v_sqrt_f32` or `v_rsq_f32` of any input.
///
/// One function per operation and module, called at every site: a site costs one
/// call, not the guard. `GLSL.std.450` is left to itself wherever it has a
/// result; what it computes for the other inputs is thrown away by a select.
///
/// - Below zero, `-Inf` included: the negative quiet NaN.
/// - A zero or a denormal, by its sign: `-Inf` for the logarithm, the infinity
///   of that sign for the reciprocal root, the zero of that sign for the root
///   (AMD RDNA 2 ISA Reference Guide section 12.8).
/// - A NaN: the canonical quiet NaN.
///
/// These three flush a denormal operand on the hardware, and Vulkan lets a
/// device flush it here or keep it, `DenormFlushToZero` or not. So the bits
/// decide, not `raw`, which is undefined for a flushed `Log2` or `InverseSqrt`
/// operand. The tests are on integers, so they do not depend on
/// `SignedZeroInfNanPreserve`.
pub(in crate::spirv::emit_stage) fn guard_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    glsl_op: u32,
    ids: &GuardIds,
    u32_constants: &std::collections::HashMap<u32, u32>,
    f32_constants: &std::collections::HashMap<u32, u32>,
) {
    let &GuardIds {
        f32_type,
        u32_type,
        bool_type,
        glsl,
    } = ids;
    writer.op(
        OP_FUNCTION,
        &[f32_type, function, fn_control, function_type],
    );
    let x = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[f32_type, x]);
    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    let result = |writer: &mut Writer, op: u32, ty: u32, operands: &[u32]| {
        let id = writer.id();
        let mut words = vec![ty, id];
        words.extend_from_slice(operands);
        writer.op(op, &words);
        id
    };

    let raw = result(writer, OP_EXT_INST, f32_type, &[glsl, glsl_op, x]);
    let bits = result(writer, OP_BITCAST, u32_type, &[x]);
    // The bits without the sign: zero for either zero, above twice the
    // infinity's for a NaN.
    let unsigned = result(
        writer,
        OP_SHIFT_LEFT_LOGICAL,
        u32_type,
        &[bits, u32_constants[&1]],
    );
    let negative = result(
        writer,
        OP_U_GREATER_THAN,
        bool_type,
        &[bits, u32_constants[&SIGN_BIT]],
    );
    let mut out = result(
        writer,
        OP_SELECT,
        f32_type,
        &[negative, f32_constants[&NEG_QNAN_BITS_F32], raw],
    );
    // Either zero or a denormal: all of the exponent is clear.
    let tiny = result(
        writer,
        OP_U_LESS_THAN,
        bool_type,
        &[unsigned, u32_constants[&(MIN_NORMAL << 1)]],
    );
    let at_tiny = if glsl_op == GLSL_LOG2 {
        f32_constants[&NEG_INF_BITS_F32]
    } else {
        let sign = result(
            writer,
            OP_BITWISE_AND,
            u32_type,
            &[bits, u32_constants[&SIGN_BIT]],
        );
        let signed = if glsl_op == GLSL_SQRT {
            sign
        } else {
            result(
                writer,
                OP_BITWISE_OR,
                u32_type,
                &[sign, u32_constants[&INF_BITS]],
            )
        };
        result(writer, OP_BITCAST, f32_type, &[signed])
    };
    out = result(writer, OP_SELECT, f32_type, &[tiny, at_tiny, out]);
    // Without `SignedZeroInfNanPreserve` the operation need not take `+Inf`.
    let infinite = result(
        writer,
        OP_I_EQUAL,
        bool_type,
        &[bits, u32_constants[&INF_BITS]],
    );
    let at_infinity = if glsl_op == GLSL_INVERSE_SQRT {
        let sign = result(
            writer,
            OP_BITWISE_AND,
            u32_type,
            &[bits, u32_constants[&SIGN_BIT]],
        );
        result(writer, OP_BITCAST, f32_type, &[sign])
    } else {
        x
    };
    out = result(writer, OP_SELECT, f32_type, &[infinite, at_infinity, out]);
    let nan = result(
        writer,
        OP_U_GREATER_THAN,
        bool_type,
        &[unsigned, u32_constants[&(INF_BITS << 1)]],
    );
    let out = result(
        writer,
        OP_SELECT,
        f32_type,
        &[nan, f32_constants[&CANONICAL_QNAN], out],
    );
    writer.op(OP_RETURN_VALUE, &[out]);
    writer.op(OP_FUNCTION_END, &[]);
}

fn f64_bits_in_range(mut bits: u64, abs: bool, neg: bool, allow_zero: bool) -> bool {
    if abs {
        bits &= ABS_MASK_64;
    }
    if neg {
        bits ^= SIGN_BIT_64;
    }
    if allow_zero {
        bits < INF_BITS_64
    } else {
        bits >= MIN_NORMAL_64 && bits < INF_BITS_64
    }
}

fn static_f64_bits(
    inst: &Inst,
    op: Operand,
    const_u32: &std::collections::HashMap<Value, u32>,
) -> Option<u64> {
    if let Some(bits) = super::f64::f64_const_bits(&op) {
        return Some(bits);
    }
    if let Operand::Scalar { code, dwords: 2 } = op
        && let Some(next) = code.checked_add(1)
        && let (Some(lo_val), Some(hi_val)) = (inst.read(Reg::S(code)), inst.read(Reg::S(next)))
        && let (Some(&lo), Some(&hi)) = (const_u32.get(&lo_val), const_u32.get(&hi_val))
    {
        return Some(u64::from(lo) | (u64::from(hi) << 32));
    }
    None
}

/// Whether `inst` (`v_sqrt_f64` or `v_rsq_f64`) has a statically proven
/// in-range operand so bare `GLSL.std.450` is fully defined.
pub(in crate::spirv::emit_stage) fn f64_transcendental_in_range(
    program: &Program,
    stage: Stage,
    const_u32: &std::collections::HashMap<Value, u32>,
    inst: &Inst,
    glsl_op: u32,
) -> bool {
    let allow_zero = glsl_op == GLSL_SQRT;
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    if v.sdwa.is_some() || v.dpp.is_some() {
        return false;
    }
    let Some(&op0) = v.src.first() else {
        return false;
    };
    let abs = v.abs & 1 != 0;
    let neg = v.neg & 1 != 0;
    if let Some(bits) = static_f64_bits(inst, op0, const_u32) {
        return f64_bits_in_range(bits, abs, neg, allow_zero);
    }
    if neg {
        return false;
    }
    let Operand::Vector { reg, dwords: 2 } = op0 else {
        return false;
    };
    let Some(next) = reg.checked_add(1) else {
        return false;
    };
    let (Some(lo_val), Some(hi_val)) = (inst.read(Reg::V(reg)), inst.read(Reg::V(next))) else {
        return false;
    };
    let Some(def) = program.blocks.iter().flat_map(|b| &b.insts).find(|def| {
        def.writes.iter().any(|&(_, w)| w == lo_val) && def.writes.iter().any(|&(_, w)| w == hi_val)
    }) else {
        return false;
    };
    let Fields::Valu(dv) = &def.fields else {
        return false;
    };
    if dv.sdwa.is_some() || dv.dpp.is_some() || !def_has_all_lanes_active(program, stage, def) {
        return false;
    }
    if allow_zero {
        if dv.clamp && super::f64::is_f64_op(def.name()) && !def.name().starts_with("v_cmp") {
            return true;
        }
        if def.name() == "v_cvt_f64_u32" && dv.omod == 0 {
            return true;
        }
    }
    // The clamp keeps `+Inf` out of the maximum.
    if def.name() == "v_max_f64" && dv.omod == 0 && dv.clamp {
        for (i, &src) in dv.src.iter().take(2).enumerate() {
            if let Some(bits) = static_f64_bits(def, src, const_u32)
                && f64_bits_in_range(bits, dv.abs >> i & 1 != 0, dv.neg >> i & 1 != 0, false)
            {
                return true;
            }
        }
    }
    false
}

/// Constants needed by guarded `v_sqrt_f64` / `v_rsq_f64`.
pub(in crate::spirv::emit_stage) fn push_f64_transcendental_constants(
    u64_bits: &mut Vec<u64>,
    f64_bits: &mut Vec<u64>,
) {
    u64_bits.extend([
        0,
        SIGN_BIT_64,
        ABS_MASK_64,
        INF_BITS_64,
        QNAN_BITS_64,
        NEG_QNAN_BITS_64,
        MIN_NORMAL_64,
    ]);
    f64_bits.extend([1.0f64.to_bits(), TWO_POW_537_BITS_64]);
}

impl StageEmit<'_> {
    pub(super) fn emit_f32_transcendental(
        &self,
        writer: &mut Writer,
        inst: &Inst,
        glsl_op: u32,
        x: u32,
        op_target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let known = self.scalar_const_u32;
        if f32_transcendental_in_range(self.program, self.stage, known, inst, glsl_op) {
            writer.op(
                OP_EXT_INST,
                &[self.f32_type, op_target, self.glsl, glsl_op, x],
            );
            return Ok(());
        }
        let helper = self.transcendental_fns[(glsl_op - GLSL_LOG2) as usize].ok_or(
            ShaderError::Unsupported {
                offset,
                what: "transcendental helper",
            },
        )?;
        writer.op(OP_FUNCTION_CALL, &[self.f32_type, op_target, helper, x]);
        Ok(())
    }

    pub(super) fn emit_f64_transcendental(
        &self,
        writer: &mut Writer,
        inst: &Inst,
        glsl_op: u32,
        f64_ty: u32,
        x: u32,
        op_target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let known = self.scalar_const_u32;
        if f64_transcendental_in_range(self.program, self.stage, known, inst, glsl_op) {
            writer.op(OP_EXT_INST, &[f64_ty, op_target, self.glsl, glsl_op, x]);
            return Ok(());
        }
        let u64c = |bits: u64| {
            self.u64_constants
                .get(&bits)
                .copied()
                .ok_or(ShaderError::Unsupported {
                    offset,
                    what: inst.name(),
                })
        };
        let zero64 = u64c(0)?;
        let sign_bit = u64c(SIGN_BIT_64)?;
        let abs_mask = u64c(ABS_MASK_64)?;
        let inf_bits = u64c(INF_BITS_64)?;
        let pos_qnan = u64c(QNAN_BITS_64)?;
        let neg_qnan = u64c(NEG_QNAN_BITS_64)?;
        let fone = *self
            .f64_constants
            .get(&1.0f64.to_bits())
            .ok_or(ShaderError::Unsupported {
                offset,
                what: inst.name(),
            })?;

        let bin64 = |writer: &mut Writer, op: u32, l: u32, r: u32| {
            let id = writer.id();
            writer.op(op, &[self.u64_type, id, l, r]);
            id
        };
        let cmp = |writer: &mut Writer, op: u32, l: u32, r: u32| {
            let id = writer.id();
            writer.op(op, &[self.bool_type, id, l, r]);
            id
        };
        let sel = |writer: &mut Writer, ty: u32, cond: u32, t: u32, f: u32| {
            let id = writer.id();
            writer.op(OP_SELECT, &[ty, id, cond, t, f]);
            id
        };

        let bits = writer.id();
        writer.op(OP_BITCAST, &[self.u64_type, bits, x]);
        let sign = bin64(writer, OP_BITWISE_AND, bits, sign_bit);
        let mag = bin64(writer, OP_BITWISE_AND, bits, abs_mask);
        let is_zero = cmp(writer, OP_I_EQUAL, mag, zero64);
        let not_zero = cmp(writer, OP_I_NOT_EQUAL, mag, zero64);
        let is_neg = cmp(writer, OP_I_NOT_EQUAL, sign, zero64);
        let not_neg = writer.id();
        writer.op(OP_LOGICAL_NOT, &[self.bool_type, not_neg, is_neg]);
        let is_nan = cmp(writer, OP_U_GREATER_THAN, mag, inf_bits);
        let not_nan = writer.id();
        writer.op(OP_LOGICAL_NOT, &[self.bool_type, not_nan, is_nan]);
        let is_finite = cmp(writer, OP_U_LESS_THAN, mag, inf_bits);
        let is_pos_inf = cmp(writer, OP_I_EQUAL, bits, inf_bits);

        let fin_non_neg = writer.id();
        writer.op(
            OP_LOGICAL_AND,
            &[self.bool_type, fin_non_neg, is_finite, not_neg],
        );
        let valid = writer.id();
        writer.op(
            OP_LOGICAL_AND,
            &[self.bool_type, valid, fin_non_neg, not_zero],
        );
        let mut safe_x = sel(writer, f64_ty, valid, x, fone);
        // The hardware keeps f64 denormals, and a device may flush them here,
        // where `InverseSqrt` of the zero left over is undefined. A positive
        // denormal is its bits, as an integer, times `2^-1074`: the root is
        // taken of that integer, which no device flushes, and scaled after.
        let denormal = (glsl_op == GLSL_INVERSE_SQRT)
            .then(|| {
                let min_normal = u64c(MIN_NORMAL_64)?;
                let small = cmp(writer, OP_U_LESS_THAN, bits, min_normal);
                let denormal = writer.id();
                writer.op(OP_LOGICAL_AND, &[self.bool_type, denormal, small, not_zero]);
                let integer = writer.id();
                writer.op(OP_CONVERT_U_TO_F, &[f64_ty, integer, bits]);
                safe_x = sel(writer, f64_ty, denormal, integer, safe_x);
                Ok::<_, ShaderError>(denormal)
            })
            .transpose()?;
        let mut raw_f = writer.id();
        writer.op(OP_EXT_INST, &[f64_ty, raw_f, self.glsl, glsl_op, safe_x]);
        if let Some(denormal) = denormal {
            let scale =
                *self
                    .f64_constants
                    .get(&TWO_POW_537_BITS_64)
                    .ok_or(ShaderError::Unsupported {
                        offset,
                        what: inst.name(),
                    })?;
            let scaled = writer.id();
            writer.op(OP_FMUL, &[f64_ty, scaled, raw_f, scale]);
            raw_f = sel(writer, f64_ty, denormal, scaled, raw_f);
        }
        let raw = writer.id();
        writer.op(OP_BITCAST, &[self.u64_type, raw, raw_f]);

        let neg_nz = writer.id();
        writer.op(OP_LOGICAL_AND, &[self.bool_type, neg_nz, is_neg, not_zero]);
        let neg_dom = writer.id();
        writer.op(OP_LOGICAL_AND, &[self.bool_type, neg_dom, neg_nz, not_nan]);

        let zero_res = match glsl_op {
            GLSL_SQRT => bits,
            GLSL_INVERSE_SQRT => bin64(writer, OP_BITWISE_OR, sign, inf_bits),
            _ => unreachable!(),
        };
        let pos_inf_res = match glsl_op {
            GLSL_SQRT => inf_bits,
            GLSL_INVERSE_SQRT => zero64,
            _ => unreachable!(),
        };
        let r1 = sel(writer, self.u64_type, is_pos_inf, pos_inf_res, raw);
        let r2 = sel(writer, self.u64_type, is_zero, zero_res, r1);
        let r3 = sel(writer, self.u64_type, neg_dom, neg_qnan, r2);
        let res_bits = sel(writer, self.u64_type, is_nan, pos_qnan, r3);
        writer.op(OP_BITCAST, &[f64_ty, op_target, res_bits]);
        Ok(())
    }
}
