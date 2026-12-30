//! Packed dot products: `v_dot2_f32_f16` (VOP3P 0x13), `v_dot2c_f32_f16`
//! (VOP2 0x02), `v_dot2_i32_i16` (VOP3P 0x14), `v_dot2_u32_u16` (VOP3P 0x15),
//! `v_dot4_i32_i8` (VOP3P 0x16), `v_dot4c_i32_i8` (VOP2 0x0d),
//! `v_dot4_u32_u8` (VOP3P 0x17), `v_dot8_i32_i4` (VOP3P 0x18), and
//! `v_dot8_u32_u4` (VOP3P 0x19).
//!
//! AMD RDNA 2 ISA Reference Guide sections 12.7 and 12.10:
//! - `v_dot2[c]_f32_f16`: widens two packed `f16` pairs to `f32` (applying
//!   VOP3P `opsel`/`opsel_hi`/`neg`/`neg_hi` on `src0`/`src1` and `neg[2]` on
//!   `src2`), accumulates via two `GLSL.std.450 Fma` steps into `S2`/`D`, and
//!   optionally clamps to `[0.0, 1.0]` (`NaN -> +0.0`).
//! - `v_dot4[c]_i32_i8` and `v_dot4_u32_u8`: lowered to SPIR-V 1.6 `OpSDot` /
//!   `OpUDot` (and `OpSDotAccSat` / `OpUDotAccSat` when `clamp` is set) with
//!   `PackedVectorFormat4x8Bit` (`shaderIntegerDotProduct`, required by Vulkan
//!   1.3).
//! - `v_dot2_{i,u}32_{i,u}16` and `v_dot8_{i,u}32_{i,u}4`: Vulkan 1.3 only
//!   guarantees `DotProductInput4x8BitPacked`, so 2x16 and 8x4 dot products
//!   lower with portable `OpBitField{S,U}Extract`, `OpIMul`, and `OpIAdd`
//!   (widening to 64-bit for saturating `clamp=1`).
//!
//! Operand selects: table 86 of the guide defines them for the VOP3P format,
//! whose sources it calls pairs of 16-bit inputs: `op_sel` picks the half of
//! the register that is a source's low input (bytes 0 and 1) and `op_sel_hi`
//! the half that is its high input (bytes 2 and 3). The instruction's own entry
//! says nothing about them, and LLVM's definition has no `op_sel` operand for
//! it, so this reading rests on the format table alone. The identity is public
//! for the instruction itself: LLVM's assembler test
//! `llvm/test/MC/AMDGPU/gfx1011_dlops.s` encodes the plain
//! `v_dot4_i32_i8 v0, v1, v2, v3` with `op_sel` 0 and `op_sel_hi` 7.
//!
//! An inline constant source is one 32-bit value before the selects, as these
//! instructions read a source as 32 bits: an integer is sign-extended and a
//! float is its single-precision bits. The public text that says so of the
//! hardware, the comment on `getInlineEncodingV216` in LLVM's
//! `AMDGPUBaseInfo.cpp`, is about the packed 16-bit forms.
//!
//! `src2` is one 32-bit addend, so `opsel[2]=0` and `opsel_hi[2]=1` are
//! required.

use super::*;

const OP_FNEGATE: u32 = 127;
/// `OpSDot`, `OpUDot`, `OpSDotAccSat`, `OpUDotAccSat` (SPIR-V 1.6).
const OP_SDOT: u32 = 4450;
const OP_UDOT: u32 = 4451;
const OP_SDOT_ACC_SAT: u32 = 4453;
const OP_UDOT_ACC_SAT: u32 = 4454;
/// The packed vector format `PackedVectorFormat4x8Bit`.
const PACKED_4X8: u32 = 0;
/// `OpBitFieldInsert`, `OpBitFieldSExtract`, and `OpBitFieldUExtract`.
const OP_BIT_FIELD_INSERT: u32 = 201;
const OP_BIT_FIELD_S_EXTRACT: u32 = 202;
const OP_BIT_FIELD_U_EXTRACT: u32 = 203;
const GLSL_FMA: u32 = 50;

/// The unsigned constants the operand selects use.
const DOT_U32S: [u32; 2] = [0, 16];

#[derive(Clone, Copy, PartialEq, Eq)]
enum DotKind {
    Dot2F16 { accum: bool },
    Dot2Int { signed: bool },
    Dot4Int { signed: bool, accum: bool },
    Dot8Int { signed: bool },
}

fn dot_kind(name: &str) -> Option<DotKind> {
    Some(match name {
        "v_dot2_f32_f16" => DotKind::Dot2F16 { accum: false },
        "v_dot2c_f32_f16" => DotKind::Dot2F16 { accum: true },
        "v_dot2_i32_i16" => DotKind::Dot2Int { signed: true },
        "v_dot2_u32_u16" => DotKind::Dot2Int { signed: false },
        "v_dot4_i32_i8" => DotKind::Dot4Int {
            signed: true,
            accum: false,
        },
        "v_dot4c_i32_i8" => DotKind::Dot4Int {
            signed: true,
            accum: true,
        },
        "v_dot4_u32_u8" => DotKind::Dot4Int {
            signed: false,
            accum: false,
        },
        "v_dot8_i32_i4" => DotKind::Dot8Int { signed: true },
        "v_dot8_u32_u4" => DotKind::Dot8Int { signed: false },
        _ => return None,
    })
}

pub(in crate::spirv) fn is_dot_op(name: &str) -> bool {
    dot_kind(name).is_some()
}

/// Whether `name` emits SPIR-V `OpSDot`/`OpUDot` (`DotProduct` +
/// `DotProductInput4x8BitPacked` capabilities).
pub(in crate::spirv) fn uses_dot4_capability(name: &str) -> bool {
    matches!(dot_kind(name), Some(DotKind::Dot4Int { .. }))
}

/// Why this form of a dot product is not lowered, by name, if it is not.
pub(in crate::spirv) fn dot_refusal(inst: &Inst) -> Option<&'static str> {
    let kind = dot_kind(inst.name())?;
    let Fields::Valu(value) = &inst.fields else {
        return Some("dot product encoding");
    };
    if value.dpp.is_some() {
        return Some("dot product with DPP");
    }
    if value.sdwa.is_some() {
        return Some("dot product with SDWA");
    }
    let packed = !matches!(
        kind,
        DotKind::Dot2F16 { accum: true } | DotKind::Dot4Int { accum: true, .. }
    );
    let expected = if packed {
        crate::gfx10::Encoding::Vop3p
    } else {
        crate::gfx10::Encoding::Vop2
    };
    if inst.machine.encoding != expected {
        return Some("dot product encoding");
    }
    if value.abs != 0 || value.omod != 0 {
        return Some("dot product source modifier");
    }
    match kind {
        DotKind::Dot2F16 { accum: false } => {
            // `neg[2:0]` and `neg_hi[1:0]` are valid on `v_dot2_f32_f16`;
            // `src2` is scalar f32, so `neg_hi[2]` has no meaning.
            if value.neg_hi & 0b100 != 0 {
                return Some("dot product source modifier");
            }
        }
        DotKind::Dot2F16 { accum: true } => {
            if value.neg != 0 || value.neg_hi != 0 || value.clamp {
                return Some("dot product source modifier");
            }
            return None;
        }
        DotKind::Dot4Int { accum: true, .. } => {
            if value.neg != 0 || value.neg_hi != 0 {
                return Some("dot product source modifier");
            }
            return None;
        }
        _ => {
            if value.neg != 0 || value.neg_hi != 0 {
                return Some("dot product source modifier");
            }
        }
    }
    // `src2` is one 32-bit addend, not a pair of 16-bit inputs.
    if value.opsel & 0b100 != 0 || value.opsel_hi & 0b100 == 0 {
        return Some("dot product operand select on src2");
    }
    None
}

/// Constants needed by a dot-product instruction, registered by `literals.rs`.
pub(in crate::spirv) fn dot_literals(
    inst: &Inst,
    u32s: &mut Vec<u32>,
    f32s: &mut Vec<u32>,
    u64s: &mut Vec<u64>,
) {
    let Some(kind) = dot_kind(inst.name()) else {
        return;
    };
    let sources = operands(inst);
    match kind {
        DotKind::Dot2F16 { accum } => {
            for source in sources.iter().take(2) {
                if let Some(half) = crate::spirv::half::half_constant(source) {
                    u32s.push(half);
                }
                if let Operand::Literal(bits) = source {
                    u32s.push(bits >> 16);
                }
                if let Some(bits) = inline_bits(source) {
                    u32s.push(bits);
                }
            }
            if !accum
                && let Some(src2) = sources.get(2)
                && let Some(bits) = inline_bits(src2)
            {
                f32s.push(bits);
            }
            u32s.extend(MIX_U32S);
            f32s.push(MIX_SUBNORMAL_SCALE);
            if matches!(&inst.fields, Fields::Valu(v) if v.clamp) {
                f32s.extend([0.0f32.to_bits(), 1.0f32.to_bits()]);
            }
        }
        DotKind::Dot4Int { .. } => {
            for source in sources {
                if let Some(bits) = inline_bits(&source) {
                    u32s.push(bits);
                }
            }
            u32s.extend(DOT_U32S);
        }
        DotKind::Dot2Int { signed } => {
            for source in sources {
                if let Some(bits) = inline_bits(&source) {
                    u32s.push(bits);
                }
            }
            u32s.extend(DOT_U32S);
            if matches!(&inst.fields, Fields::Valu(v) if v.clamp) {
                if signed {
                    u64s.extend([0xFFFF_FFFF_8000_0000, 0x0000_0000_7FFF_FFFF]);
                } else {
                    u64s.push(0x0000_0000_FFFF_FFFF);
                }
            }
        }
        DotKind::Dot8Int { signed } => {
            for source in sources {
                if let Some(bits) = inline_bits(&source) {
                    u32s.push(bits);
                }
            }
            u32s.extend([0, 4, 8, 12, 16, 20, 24, 28]);
            if matches!(&inst.fields, Fields::Valu(v) if v.clamp) {
                if signed {
                    u64s.extend([0xFFFF_FFFF_8000_0000, 0x0000_0000_7FFF_FFFF]);
                } else {
                    u64s.push(0x0000_0000_FFFF_FFFF);
                }
            }
        }
    }
}

impl StageEmit<'_> {
    pub(in crate::spirv::emit_stage) fn alu_dot(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let unsupported = || ShaderError::Unsupported { offset, what: name };
        let kind = dot_kind(name).ok_or_else(unsupported)?;
        if let Some(what) = dot_refusal(inst) {
            return Err(ShaderError::Unsupported { offset, what });
        }
        let Fields::Valu(value) = &inst.fields else {
            return Err(unsupported());
        };
        let sources = operands(inst);
        if let DotKind::Dot2F16 { accum } = kind {
            return self.emit_dot2_f32_f16(writer, defined, inst, value, &sources, accum);
        }
        let packed = !matches!(kind, DotKind::Dot4Int { accum: true, .. });
        if sources.len() < if packed { 3 } else { 2 } {
            return Err(unsupported());
        }
        let mut factors = [0u32; 2];
        for (index, factor) in factors.iter_mut().enumerate() {
            let word = self.operand(writer, defined, sources[index], Ty::U32, inst)?;
            *factor = if packed {
                let low = value.opsel >> index & 1;
                let high = value.opsel_hi >> index & 1;
                self.dot_halves(writer, word, low, high, offset)?
            } else {
                word
            };
        }
        let addend = if packed {
            self.operand(writer, defined, sources[2], Ty::U32, inst)?
        } else {
            self.dot_accum_old(writer, defined, inst, value, Ty::U32)?
        };
        let Some(&(_, result)) = inst.writes.first() else {
            return Err(unsupported());
        };
        let dst = self.slot(result, offset)?;
        let target = if self.uses_exec { writer.id() } else { dst };
        let [a, b] = factors;
        match kind {
            DotKind::Dot4Int { signed, .. } => {
                if value.clamp {
                    let op = if signed {
                        OP_SDOT_ACC_SAT
                    } else {
                        OP_UDOT_ACC_SAT
                    };
                    writer.op(op, &[self.u32_type, target, a, b, addend, PACKED_4X8]);
                } else {
                    let op = if signed { OP_SDOT } else { OP_UDOT };
                    let dot = writer.id();
                    writer.op(op, &[self.u32_type, dot, a, b, PACKED_4X8]);
                    writer.op(OP_IADD, &[self.u32_type, target, dot, addend]);
                }
            }
            DotKind::Dot2Int { signed } => {
                self.emit_dot2_int(writer, a, b, addend, signed, value.clamp, target, offset)?;
            }
            DotKind::Dot8Int { signed } => {
                self.emit_dot8_int(writer, a, b, addend, signed, value.clamp, target, offset)?;
            }
            DotKind::Dot2F16 { .. } => unreachable!(),
        }
        self.finish_vector(writer, defined, inst, result, target, Ty::U32)
    }

    fn dot_accum_old(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        value: &crate::gfx10::Valu,
        want: Ty,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let Some(Operand::Vector { reg: dst, .. }) = value.dst else {
            return Err(ShaderError::Unsupported {
                offset,
                what: inst.name(),
            });
        };
        let old = inst.read(Reg::V(dst)).ok_or(ShaderError::Unsupported {
            offset,
            what: "accumulator",
        })?;
        if !defined.contains(&old) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "accumulator is not defined",
            });
        }
        let slot = self.slot(old, offset)?;
        let ty = self.ty(old);
        Ok(self.coerce(writer, slot, ty, want))
    }

    fn emit_dot2_f32_f16(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        value: &crate::gfx10::Valu,
        sources: &[Operand],
        accum: bool,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        if sources.len() < if accum { 2 } else { 3 } {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let mut pair = [[0u32; 2]; 2];
        for (i, lanes) in pair.iter_mut().enumerate() {
            let (low_sel, high_sel, neg_lo, neg_hi) = if accum {
                (false, true, false, false)
            } else {
                (
                    value.opsel >> i & 1 != 0,
                    value.opsel_hi >> i & 1 != 0,
                    value.neg >> i & 1 != 0,
                    value.neg_hi >> i & 1 != 0,
                )
            };
            let lo_bits = self.src_half(writer, defined, inst, i, low_sel)?;
            let lo_bits = self.apply_f16_abs_neg(writer, lo_bits, false, neg_lo, offset)?;
            lanes[0] = self.half_to_f32(writer, lo_bits, false, offset)?;

            let hi_bits = self.src_half(writer, defined, inst, i, high_sel)?;
            let hi_bits = self.apply_f16_abs_neg(writer, hi_bits, false, neg_hi, offset)?;
            lanes[1] = self.half_to_f32(writer, hi_bits, false, offset)?;
        }
        let mut addend = if accum {
            self.dot_accum_old(writer, defined, inst, value, Ty::F32)?
        } else {
            self.operand(writer, defined, sources[2], Ty::F32, inst)?
        };
        if !accum && value.neg & 0b100 != 0 {
            let negated = writer.id();
            writer.op(OP_FNEGATE, &[self.f32_type, negated, addend]);
            addend = negated;
        }
        let Some(&(_, result)) = inst.writes.first() else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let dst = self.slot(result, offset)?;
        let target = if self.uses_exec { writer.id() } else { dst };
        let step0 = writer.id();
        writer.op(
            OP_EXT_INST,
            &[
                self.f32_type,
                step0,
                self.glsl,
                GLSL_FMA,
                pair[0][0],
                pair[1][0],
                addend,
            ],
        );
        if value.clamp {
            let step1 = writer.id();
            writer.op(
                OP_EXT_INST,
                &[
                    self.f32_type,
                    step1,
                    self.glsl,
                    GLSL_FMA,
                    pair[0][1],
                    pair[1][1],
                    step0,
                ],
            );
            self.clamp_f32_to(writer, step1, target, offset)?;
        } else {
            writer.op(
                OP_EXT_INST,
                &[
                    self.f32_type,
                    target,
                    self.glsl,
                    GLSL_FMA,
                    pair[0][1],
                    pair[1][1],
                    step0,
                ],
            );
        }
        self.finish_vector(writer, defined, inst, result, target, Ty::F32)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_dot2_int(
        &self,
        writer: &mut Writer,
        a: u32,
        b: u32,
        addend: u32,
        signed: bool,
        clamp: bool,
        target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let extract_op = if signed {
            OP_BIT_FIELD_S_EXTRACT
        } else {
            OP_BIT_FIELD_U_EXTRACT
        };
        let zero = self.constant(Ty::U32, 0, offset)?;
        let sixteen = self.constant(Ty::U32, 16, offset)?;
        let extract = |writer: &mut Writer, word: u32, at: u32| {
            let id = writer.id();
            writer.op(extract_op, &[self.u32_type, id, word, at, sixteen]);
            id
        };
        let a0 = extract(writer, a, zero);
        let a1 = extract(writer, a, sixteen);
        let b0 = extract(writer, b, zero);
        let b1 = extract(writer, b, sixteen);
        if clamp {
            // `a0 * b0 + a1 * b1` can exceed 32 bits before adding `addend`,
            // so widen all operands to 64 bits before multiplying and summing.
            let conv = if signed { OP_S_CONVERT } else { OP_U_CONVERT };
            let widen = |writer: &mut Writer, val: u32| {
                let id = writer.id();
                writer.op(conv, &[self.u64_type, id, val]);
                id
            };
            let p0 = writer.id();
            let (a0_64, b0_64) = (widen(writer, a0), widen(writer, b0));
            writer.op(OP_I_MUL, &[self.u64_type, p0, a0_64, b0_64]);
            let p1 = writer.id();
            let (a1_64, b1_64) = (widen(writer, a1), widen(writer, b1));
            writer.op(OP_I_MUL, &[self.u64_type, p1, a1_64, b1_64]);
            let dot64 = writer.id();
            writer.op(OP_IADD, &[self.u64_type, dot64, p0, p1]);
            let acc64 = widen(writer, addend);
            let sum64 = writer.id();
            writer.op(OP_IADD, &[self.u64_type, sum64, dot64, acc64]);
            self.saturate_u64_to_u32(writer, sum64, signed, target, offset)
        } else {
            let p0 = writer.id();
            writer.op(OP_I_MUL, &[self.u32_type, p0, a0, b0]);
            let p1 = writer.id();
            writer.op(OP_I_MUL, &[self.u32_type, p1, a1, b1]);
            let dot = writer.id();
            writer.op(OP_IADD, &[self.u32_type, dot, p0, p1]);
            writer.op(OP_IADD, &[self.u32_type, target, dot, addend]);
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_dot8_int(
        &self,
        writer: &mut Writer,
        a: u32,
        b: u32,
        addend: u32,
        signed: bool,
        clamp: bool,
        target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let extract_op = if signed {
            OP_BIT_FIELD_S_EXTRACT
        } else {
            OP_BIT_FIELD_U_EXTRACT
        };
        let four = self.constant(Ty::U32, 4, offset)?;
        let mut dot = 0u32;
        for k in 0..8u32 {
            let at = self.constant(Ty::U32, k * 4, offset)?;
            let ak = writer.id();
            writer.op(extract_op, &[self.u32_type, ak, a, at, four]);
            let bk = writer.id();
            writer.op(extract_op, &[self.u32_type, bk, b, at, four]);
            let prod = writer.id();
            writer.op(OP_I_MUL, &[self.u32_type, prod, ak, bk]);
            if k == 0 {
                dot = prod;
            } else {
                let next = writer.id();
                writer.op(OP_IADD, &[self.u32_type, next, dot, prod]);
                dot = next;
            }
        }
        // Sum of 8 4-bit products lies in [-448, 512] (signed) or [0, 1800]
        // (unsigned), so 32-bit `dot` is always exact before adding `addend`.
        if clamp {
            let conv = if signed { OP_S_CONVERT } else { OP_U_CONVERT };
            let dot64 = writer.id();
            writer.op(conv, &[self.u64_type, dot64, dot]);
            let acc64 = writer.id();
            writer.op(conv, &[self.u64_type, acc64, addend]);
            let sum64 = writer.id();
            writer.op(OP_IADD, &[self.u64_type, sum64, dot64, acc64]);
            self.saturate_u64_to_u32(writer, sum64, signed, target, offset)
        } else {
            writer.op(OP_IADD, &[self.u32_type, target, dot, addend]);
            Ok(())
        }
    }

    fn saturate_u64_to_u32(
        &self,
        writer: &mut Writer,
        sum64: u32,
        signed: bool,
        target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let clamped64 = if signed {
            let min64 = *self.u64_constants.get(&0xFFFF_FFFF_8000_0000).ok_or(
                ShaderError::Unsupported {
                    offset,
                    what: "dot clamp",
                },
            )?;
            let max64 = *self.u64_constants.get(&0x0000_0000_7FFF_FFFF).ok_or(
                ShaderError::Unsupported {
                    offset,
                    what: "dot clamp",
                },
            )?;
            let lt = writer.id();
            writer.op(OP_S_LESS_THAN, &[self.bool_type, lt, sum64, min64]);
            let lo = writer.id();
            writer.op(OP_SELECT, &[self.u64_type, lo, lt, min64, sum64]);
            let gt = writer.id();
            writer.op(OP_S_GREATER_THAN, &[self.bool_type, gt, lo, max64]);
            let hi = writer.id();
            writer.op(OP_SELECT, &[self.u64_type, hi, gt, max64, lo]);
            hi
        } else {
            let max64 = *self.u64_constants.get(&0x0000_0000_FFFF_FFFF).ok_or(
                ShaderError::Unsupported {
                    offset,
                    what: "dot clamp",
                },
            )?;
            let gt = writer.id();
            writer.op(OP_U_GREATER_THAN, &[self.bool_type, gt, sum64, max64]);
            let hi = writer.id();
            writer.op(OP_SELECT, &[self.u64_type, hi, gt, max64, sum64]);
            hi
        };
        writer.op(OP_U_CONVERT, &[self.u32_type, target, clamped64]);
        Ok(())
    }

    /// `word` with its low 16 bits taken from half `low` of the register and
    /// its high 16 bits from half `high`.
    fn dot_halves(
        &self,
        writer: &mut Writer,
        word: u32,
        low: u8,
        high: u8,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        if (low, high) == (0, 1) {
            return Ok(word);
        }
        let sixteen = self.constant(Ty::U32, 16, offset)?;
        let zero = self.constant(Ty::U32, 0, offset)?;
        let mut halves = [0u32; 2];
        for (half, from) in halves.iter_mut().zip([low, high]) {
            let at = if from == 0 { zero } else { sixteen };
            *half = writer.id();
            writer.op(
                OP_BIT_FIELD_U_EXTRACT,
                &[self.u32_type, *half, word, at, sixteen],
            );
        }
        let joined = writer.id();
        writer.op(
            OP_BIT_FIELD_INSERT,
            &[
                self.u32_type,
                joined,
                halves[0],
                halves[1],
                sixteen,
                sixteen,
            ],
        );
        Ok(joined)
    }
}
