//! Vector media / SAD / LERP / saturating pack ALU lowering.
//!
//! AMD RDNA 2 ISA Reference Guide sections 12.8 and 12.12:
//! - `v_sad_u8`, `v_sad_hi_u8`, `v_sad_u16`, `v_sad_u32`, `v_msad_u8`
//! - `v_qsad_pk_u16_u8`, `v_mqsad_pk_u16_u8`, `v_mqsad_u32_u8`
//! - `v_lerp_u8`
//! - `v_sat_pk_u8_i16`

use super::*;

const GLSL_UMIN: u32 = 38;
const GLSL_SMIN: u32 = 39;
const GLSL_UMAX: u32 = 41;
const GLSL_SMAX: u32 = 42;

/// Single-dword SAD variants lowered through `AluOp::Sad`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::spirv) enum SadOp {
    U8,
    HiU8,
    U16,
    U32,
    MsadU8,
}

/// Multi-dword SAD variants (`2` or `4` destination VGPRs).
#[derive(Clone, Copy, PartialEq, Eq)]
enum WideMediaOp {
    QsadPkU16U8 { masked: bool },
    MqsadU32U8,
}

fn wide_media_op(name: &str) -> Option<WideMediaOp> {
    Some(match name {
        "v_qsad_pk_u16_u8" => WideMediaOp::QsadPkU16U8 { masked: false },
        "v_mqsad_pk_u16_u8" => WideMediaOp::QsadPkU16U8 { masked: true },
        "v_mqsad_u32_u8" => WideMediaOp::MqsadU32U8,
        _ => return None,
    })
}

pub(in crate::spirv) fn is_wide_media_op(name: &str) -> bool {
    wide_media_op(name).is_some()
}

pub(in crate::spirv) fn wide_media_unsupported_modifier(inst: &Inst) -> bool {
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    v.abs != 0
        || v.neg != 0
        || v.neg_hi != 0
        || v.opsel != 0
        || v.opsel_hi != 0
        || v.omod != 0
        || v.sdwa.is_some()
        || v.dpp.is_some()
}

pub(in crate::spirv) fn wide_media_literals(inst: &Inst, u32s: &mut Vec<u32>) {
    let Some(op) = wide_media_op(inst.name()) else {
        return;
    };
    let sources = operands(inst);
    if let Some((lo, hi)) = sources.first().and_then(crate::spirv::wide::inline_int64) {
        u32s.extend([lo, hi]);
    }
    if let Some(bits) = sources.get(1).and_then(inline_bits) {
        u32s.push(bits);
    }
    if matches!(op, WideMediaOp::QsadPkU16U8 { .. })
        && let Some((lo, hi)) = sources.get(2).and_then(crate::spirv::wide::inline_int64)
    {
        u32s.extend([lo, hi]);
    }
    u32s.extend([0, 8, 16, 24, 0xFF, 0xFFFF]);
    if matches!(op, WideMediaOp::MqsadU32U8) && matches!(&inst.fields, Fields::Valu(v) if v.clamp) {
        u32s.push(u32::MAX);
    }
}

impl StageEmit<'_> {
    fn u32_bin(&self, writer: &mut Writer, op: u32, l: u32, r: u32) -> u32 {
        let id = writer.id();
        writer.op(op, &[self.u32_type, id, l, r]);
        id
    }

    fn u32_ext(&self, writer: &mut Writer, ext: u32, l: u32, r: u32) -> u32 {
        let id = writer.id();
        writer.op(OP_EXT_INST, &[self.u32_type, id, self.glsl, ext, l, r]);
        id
    }

    fn absdiff_u(&self, writer: &mut Writer, a: u32, b: u32) -> u32 {
        let hi = self.u32_ext(writer, GLSL_UMAX, a, b);
        let lo = self.u32_ext(writer, GLSL_UMIN, a, b);
        self.u32_bin(writer, OP_I_SUB, hi, lo)
    }

    fn extract_byte(
        &self,
        writer: &mut Writer,
        word: u32,
        idx: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let mask_ff = self.constant(Ty::U32, 0xFF, offset)?;
        let shifted = if idx == 0 {
            word
        } else {
            let sh = self.constant(Ty::U32, idx * 8, offset)?;
            self.u32_bin(writer, OP_SHIFT_RIGHT_LOGICAL, word, sh)
        };
        Ok(self.u32_bin(writer, OP_BITWISE_AND, shifted, mask_ff))
    }

    fn sad4_bytes(
        &self,
        writer: &mut Writer,
        a_bytes: [u32; 4],
        b_bytes: [u32; 4],
        masked: bool,
    ) -> u32 {
        let mut sum = 0u32;
        for i in 0..4 {
            let mut diff = self.absdiff_u(writer, a_bytes[i], b_bytes[i]);
            if masked {
                let is_zero = writer.id();
                writer.op(
                    OP_I_EQUAL,
                    &[self.bool_type, is_zero, b_bytes[i], self.zero],
                );
                let gated = writer.id();
                writer.op(OP_SELECT, &[self.u32_type, gated, is_zero, self.zero, diff]);
                diff = gated;
            }
            sum = if i == 0 {
                diff
            } else {
                self.u32_bin(writer, OP_IADD, sum, diff)
            };
        }
        sum
    }

    fn add_u32_opt_clamp(
        &self,
        writer: &mut Writer,
        acc: u32,
        delta: u32,
        clamp: bool,
        target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        if clamp {
            let sum = self.u32_bin(writer, OP_IADD, acc, delta);
            let wrapped = writer.id();
            writer.op(OP_U_LESS_THAN, &[self.bool_type, wrapped, sum, acc]);
            let max_u32 = self.constant(Ty::U32, u32::MAX, offset)?;
            writer.op(OP_SELECT, &[self.u32_type, target, wrapped, max_u32, sum]);
        } else {
            writer.op(OP_IADD, &[self.u32_type, target, acc, delta]);
        }
        Ok(())
    }

    pub(super) fn emit_sad(
        &self,
        writer: &mut Writer,
        kind: SadOp,
        args: &[u32],
        clamp: bool,
        op_target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let delta = match kind {
            SadOp::U8 | SadOp::HiU8 | SadOp::MsadU8 => {
                let a = [
                    self.extract_byte(writer, args[0], 0, offset)?,
                    self.extract_byte(writer, args[0], 1, offset)?,
                    self.extract_byte(writer, args[0], 2, offset)?,
                    self.extract_byte(writer, args[0], 3, offset)?,
                ];
                let b = [
                    self.extract_byte(writer, args[1], 0, offset)?,
                    self.extract_byte(writer, args[1], 1, offset)?,
                    self.extract_byte(writer, args[1], 2, offset)?,
                    self.extract_byte(writer, args[1], 3, offset)?,
                ];
                let sad4 = self.sad4_bytes(writer, a, b, kind == SadOp::MsadU8);
                if kind == SadOp::HiU8 {
                    let c16 = self.constant(Ty::U32, 16, offset)?;
                    self.u32_bin(writer, OP_SHIFT_LEFT_LOGICAL, sad4, c16)
                } else {
                    sad4
                }
            }
            SadOp::U16 => {
                let mask16 = self.constant(Ty::U32, 0xFFFF, offset)?;
                let c16 = self.constant(Ty::U32, 16, offset)?;
                let a0 = self.u32_bin(writer, OP_BITWISE_AND, args[0], mask16);
                let b0 = self.u32_bin(writer, OP_BITWISE_AND, args[1], mask16);
                let a1 = self.u32_bin(writer, OP_SHIFT_RIGHT_LOGICAL, args[0], c16);
                let b1 = self.u32_bin(writer, OP_SHIFT_RIGHT_LOGICAL, args[1], c16);
                let d0 = self.absdiff_u(writer, a0, b0);
                let d1 = self.absdiff_u(writer, a1, b1);
                self.u32_bin(writer, OP_IADD, d0, d1)
            }
            SadOp::U32 => self.absdiff_u(writer, args[0], args[1]),
        };
        self.add_u32_opt_clamp(writer, args[2], delta, clamp, op_target, offset)
    }

    /// `v_lerp_u8`: per byte `i in 0..4`,
    /// `D.u8[i] = (S0.u8[i] + S1.u8[i] + (S2.u8[i] & 1)) >> 1`.
    pub(super) fn emit_lerp_u8(
        &self,
        writer: &mut Writer,
        s0: u32,
        s1: u32,
        s2: u32,
        op_target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let mut acc = self.zero;
        for i in 0..4u32 {
            let a = self.extract_byte(writer, s0, i, offset)?;
            let b = self.extract_byte(writer, s1, i, offset)?;
            let r_byte = self.extract_byte(writer, s2, i, offset)?;
            let r = self.u32_bin(writer, OP_BITWISE_AND, r_byte, self.one);
            let ab = self.u32_bin(writer, OP_IADD, a, b);
            let sum = self.u32_bin(writer, OP_IADD, ab, r);
            let avg = self.u32_bin(writer, OP_SHIFT_RIGHT_LOGICAL, sum, self.one);
            let placed = if i == 0 {
                avg
            } else {
                let sh = self.constant(Ty::U32, i * 8, offset)?;
                self.u32_bin(writer, OP_SHIFT_LEFT_LOGICAL, avg, sh)
            };
            acc = if i == 0 {
                placed
            } else {
                self.u32_bin(writer, OP_BITWISE_OR, acc, placed)
            };
        }
        writer.op(OP_COPY_OBJECT, &[self.u32_type, op_target, acc]);
        Ok(())
    }

    /// `v_sat_pk_u8_i16` (VOP1 0x062, AMD RDNA 2 section 12.8):
    /// sign-extend each 16-bit lane of `S0`, saturate to `[0, 255]`, and pack
    /// into bits `[15:0]` with `[31:16] = 0`.
    pub(super) fn emit_sat_pk_u8_i16(
        &self,
        writer: &mut Writer,
        src: u32,
        op_target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let c8 = self.constant(Ty::U32, 8, offset)?;
        let c16 = self.constant(Ty::U32, 16, offset)?;
        let c255 = self.constant(Ty::U32, 0xFF, offset)?;
        let lo_up = self.u32_bin(writer, OP_SHIFT_LEFT_LOGICAL, src, c16);
        let lo_s = self.u32_bin(writer, OP_SHIFT_RIGHT_ARITHMETIC, lo_up, c16);
        let hi_s = self.u32_bin(writer, OP_SHIFT_RIGHT_ARITHMETIC, src, c16);
        let sat = |writer: &mut Writer, x: u32| {
            let ge0 = self.u32_ext(writer, GLSL_SMAX, x, self.zero);
            self.u32_ext(writer, GLSL_SMIN, ge0, c255)
        };
        let b0 = sat(writer, lo_s);
        let b1 = sat(writer, hi_s);
        let b1_hi = self.u32_bin(writer, OP_SHIFT_LEFT_LOGICAL, b1, c8);
        writer.op(OP_BITWISE_OR, &[self.u32_type, op_target, b0, b1_hi]);
        Ok(())
    }

    /// `v_qsad_pk_u16_u8`, `v_mqsad_pk_u16_u8`, and `v_mqsad_u32_u8`.
    pub(in crate::spirv::emit_stage) fn alu_wide_media(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let unsupported = || ShaderError::Unsupported { offset, what: name };
        let op = wide_media_op(name).ok_or_else(unsupported)?;
        let Fields::Valu(v) = &inst.fields else {
            return Err(unsupported());
        };
        let sources = operands(inst);
        if sources.len() < 3 {
            return Err(unsupported());
        }
        let (s0_lo, s0_hi) = self.wide_pair(writer, defined, inst, sources[0])?;
        let s1 = self.operand(writer, defined, sources[1], Ty::U32, inst)?;
        let src_bytes = [
            self.extract_byte(writer, s0_lo, 0, offset)?,
            self.extract_byte(writer, s0_lo, 1, offset)?,
            self.extract_byte(writer, s0_lo, 2, offset)?,
            self.extract_byte(writer, s0_lo, 3, offset)?,
            self.extract_byte(writer, s0_hi, 0, offset)?,
            self.extract_byte(writer, s0_hi, 1, offset)?,
            self.extract_byte(writer, s0_hi, 2, offset)?,
        ];
        let ref_bytes = [
            self.extract_byte(writer, s1, 0, offset)?,
            self.extract_byte(writer, s1, 1, offset)?,
            self.extract_byte(writer, s1, 2, offset)?,
            self.extract_byte(writer, s1, 3, offset)?,
        ];
        let masked = !matches!(op, WideMediaOp::QsadPkU16U8 { masked: false });
        let sads = [
            self.sad4_bytes(
                writer,
                [src_bytes[0], src_bytes[1], src_bytes[2], src_bytes[3]],
                ref_bytes,
                masked,
            ),
            self.sad4_bytes(
                writer,
                [src_bytes[1], src_bytes[2], src_bytes[3], src_bytes[4]],
                ref_bytes,
                masked,
            ),
            self.sad4_bytes(
                writer,
                [src_bytes[2], src_bytes[3], src_bytes[4], src_bytes[5]],
                ref_bytes,
                masked,
            ),
            self.sad4_bytes(
                writer,
                [src_bytes[3], src_bytes[4], src_bytes[5], src_bytes[6]],
                ref_bytes,
                masked,
            ),
        ];

        match op {
            WideMediaOp::QsadPkU16U8 { .. } => {
                let &[(Reg::V(base), lo_val), (reg1, hi_val)] = inst.writes.as_slice() else {
                    return Err(unsupported());
                };
                if base
                    .checked_add(1)
                    .is_none_or(|hi_reg| reg1 != Reg::V(hi_reg))
                {
                    return Err(unsupported());
                }
                let (s2_lo, s2_hi) = self.wide_pair(writer, defined, inst, sources[2])?;
                let mask16 = self.constant(Ty::U32, 0xFFFF, offset)?;
                let c16 = self.constant(Ty::U32, 16, offset)?;
                let accs = [
                    self.u32_bin(writer, OP_BITWISE_AND, s2_lo, mask16),
                    self.u32_bin(writer, OP_SHIFT_RIGHT_LOGICAL, s2_lo, c16),
                    self.u32_bin(writer, OP_BITWISE_AND, s2_hi, mask16),
                    self.u32_bin(writer, OP_SHIFT_RIGHT_LOGICAL, s2_hi, c16),
                ];
                let mut lanes = [0u32; 4];
                for i in 0..4 {
                    let sum = self.u32_bin(writer, OP_IADD, accs[i], sads[i]);
                    lanes[i] = if v.clamp {
                        self.u32_ext(writer, GLSL_UMIN, sum, mask16)
                    } else {
                        self.u32_bin(writer, OP_BITWISE_AND, sum, mask16)
                    };
                }
                let l1_hi = self.u32_bin(writer, OP_SHIFT_LEFT_LOGICAL, lanes[1], c16);
                let out_lo = self.u32_bin(writer, OP_BITWISE_OR, lanes[0], l1_hi);
                let l3_hi = self.u32_bin(writer, OP_SHIFT_LEFT_LOGICAL, lanes[3], c16);
                let out_hi = self.u32_bin(writer, OP_BITWISE_OR, lanes[2], l3_hi);
                for (val, res) in [(lo_val, out_lo), (hi_val, out_hi)] {
                    self.write_vector_result(writer, defined, inst, val, res, offset)?;
                }
                Ok(())
            }
            WideMediaOp::MqsadU32U8 => {
                if inst.writes.len() != 4 {
                    return Err(unsupported());
                }
                let Reg::V(base) = inst.writes[0].0 else {
                    return Err(unsupported());
                };
                for (i, &(r, _)) in inst.writes.iter().enumerate() {
                    if base
                        .checked_add(i as u8)
                        .is_none_or(|want| r != Reg::V(want))
                    {
                        return Err(unsupported());
                    }
                }
                let accs = self.read_u32_quad(writer, defined, inst, sources[2])?;
                for i in 0..4 {
                    let out = writer.id();
                    self.add_u32_opt_clamp(writer, accs[i], sads[i], v.clamp, out, offset)?;
                    self.write_vector_result(writer, defined, inst, inst.writes[i].1, out, offset)?;
                }
                Ok(())
            }
        }
    }

    fn read_u32_quad(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        operand: Operand,
    ) -> Result<[u32; 4], ShaderError> {
        let offset = inst.machine.offset;
        match operand {
            Operand::Scalar {
                code: crate::gfx10::NULL,
                ..
            } => Ok([self.zero; 4]),
            Operand::Vector { reg, dwords: 4 } => {
                let mut out = [0u32; 4];
                for (i, slot) in out.iter_mut().enumerate() {
                    let r = reg.checked_add(i as u8).ok_or(ShaderError::Unsupported {
                        offset,
                        what: inst.name(),
                    })?;
                    *slot = self.operand(
                        writer,
                        defined,
                        Operand::Vector { reg: r, dwords: 1 },
                        Ty::U32,
                        inst,
                    )?;
                }
                Ok(out)
            }
            Operand::Scalar { code, dwords: 4 } => {
                let mut out = [0u32; 4];
                for (i, slot) in out.iter_mut().enumerate() {
                    let c = code.checked_add(i as u8).ok_or(ShaderError::Unsupported {
                        offset,
                        what: inst.name(),
                    })?;
                    *slot = self.operand(
                        writer,
                        defined,
                        Operand::Scalar { code: c, dwords: 1 },
                        Ty::U32,
                        inst,
                    )?;
                }
                Ok(out)
            }
            _ => Err(ShaderError::Unsupported {
                offset,
                what: "128-bit media operand",
            }),
        }
    }

    fn write_vector_result(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        val: Value,
        res: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        if self.uses_exec {
            self.finish_vector(writer, defined, inst, val, res, Ty::U32)
        } else {
            self.copy_value(writer, val, res, Ty::U32, offset)?;
            defined.insert(val);
            Ok(())
        }
    }
}
