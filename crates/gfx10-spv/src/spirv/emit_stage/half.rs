//! The 16-bit and packed 16-bit VALU arms (see `spirv/half.rs`).
//!
//! Each 16-bit lane is read as the low half of a u32 (upper bits are
//! don't-cares until masked), computed in 32-bit arithmetic, and inserted
//! back into a dword. Float lanes convert exactly to f32
//! ([`StageEmit::half_to_f32`]) and round once to f16
//! ([`StageEmit::f32_to_f16_bits`], round to nearest even).
//!
//! Rounding twice (the exact result to f32, then f32 to f16) is avoided, not
//! argued away: an f16 product is exact in f32 (11 x 11 significand bits fit
//! 24, and every product of finite halves lies between 2^-48 and 2^32), and
//! a sum is computed with Knuth's TwoSum, which also yields its exact
//! rounding error. The sum is then rounded *to odd* (its last bit is forced
//! to 1 when the error is non-zero), and an odd rounding at 24 bits followed
//! by a nearest-even rounding at 11 bits equals one nearest-even rounding of
//! the exact value (2 + 11 <= 24). The f32 intermediates are multiples of
//! 2^-49 below 2^33, never f32 subnormals, so a device that flushes f32
//! denormals computes the same bits; and since the product is exact, a driver
//! contracting `a * b + c` into a fused multiply-add computes the same sums.
//! `omod` scales the odd-rounded f32 by a power of two (exact), and `clamp`
//! is applied before the final rounding (rounding is monotonic and 0 and 1
//! are representable, so clamping first changes nothing).
//!
//! `v_fma_mix{lo,hi}_f16` with an f32 source is the exception: its f32
//! product is not exact, so it is a GLSL `Fma` (as `v_fma_mix_f32` is)
//! rounded again to f16, and the result can differ from one rounding when
//! the f32 value lands exactly on an f16 midpoint. With three f16 sources it
//! takes the exact path above.
//!
//! A NaN result is the canonical quiet f16 NaN 0x7E00: the converted inputs
//! carry no payload, and a device's f32 NaN bits are not specified. `min`
//! and `max` order the f32 bit patterns (so `-0 < +0`) and return the other
//! operand when one is NaN, as `v_med3_f32`'s fallback does.
use super::super::half::{F16Op, HalfOp, IntOp, UnaryF16, half_constant, half_op};
use super::*;

const OP_CONVERT_F_TO_U: u32 = 109;
const OP_CONVERT_F_TO_S: u32 = 110;
const OP_CONVERT_S_TO_F: u32 = 111;
const OP_CONVERT_U_TO_F: u32 = 112;
const OP_U_DIV: u32 = 134;
const OP_U_MOD: u32 = 137;
/// GLSL.std.450 opcodes used by the 16-bit emitter.
const GLSL_ROUND_EVEN: u32 = 2;
const GLSL_TRUNC: u32 = 3;
const GLSL_FLOOR: u32 = 8;
const GLSL_CEIL: u32 = 9;
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_EXP2: u32 = 29;
const GLSL_LOG2: u32 = 30;
const GLSL_SQRT: u32 = 31;
const GLSL_UMIN: u32 = 38;
const GLSL_SMIN: u32 = 39;
const GLSL_FMIN: u32 = 37;
const GLSL_UMAX: u32 = 41;
const GLSL_SMAX: u32 = 42;
const GLSL_FMAX: u32 = 40;
const GLSL_FMA: u32 = 50;

/// The output modifiers of a float lane.
#[derive(Clone, Copy)]
struct OutMods {
    clamp: bool,
    omod: u8,
}

impl StageEmit<'_> {
    pub(super) fn half_inst(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let refuse = |what| ShaderError::Unsupported { offset, what };
        let op = half_op(name).ok_or(refuse(name))?;
        let Fields::Valu(value) = &inst.fields else {
            return Err(refuse(name));
        };
        let Some(Operand::Vector { reg: dst_reg, .. }) = value.dst else {
            return Err(refuse(name));
        };
        let Some(&(_, result)) = inst.writes.iter().find(|(reg, _)| *reg == Reg::V(dst_reg)) else {
            return Err(refuse(name));
        };
        if value.src.len() < op.sources() {
            return Err(refuse("16-bit sources"));
        }
        let packed = inst.machine.encoding == crate::gfx10::Encoding::Vop3p;
        let mods = OutMods {
            clamp: value.clamp,
            omod: value.omod,
        };
        // The half a VOP3 16-bit result is written to (`opsel[3]`).
        let dst_high = !packed && value.opsel & 8 != 0;
        let write_scalar_half =
            |writer: &mut Writer, half: u32, old: Option<u32>| -> Result<u32, ShaderError> {
                if let Some(sdwa) = value.sdwa {
                    let old_u32 = match old {
                        Some(v) => Some(v),
                        None if matches!(sdwa.dst_sel, 4 | 5) && sdwa.dst_unused == 2 => {
                            Some(self.old_dst_for_half(
                                writer,
                                defined,
                                inst,
                                dst_reg,
                                result,
                                sdwa.dst_sel == 5,
                            )?)
                        }
                        None if sdwa.dst_sel != 6 && sdwa.dst_unused == 2 => {
                            Some(self.old_dst(writer, defined, inst, dst_reg)?)
                        }
                        None => None,
                    };
                    self.apply_sdwa_dst_bits(writer, half, sdwa, old_u32, None, offset)
                } else {
                    let old = match old {
                        Some(v) => v,
                        None => {
                            self.old_dst_for_half(writer, defined, inst, dst_reg, result, dst_high)?
                        }
                    };
                    self.insert_half(writer, old, half, dst_high, offset)
                }
            };
        let bits = match op {
            HalfOp::F16 { op, packed: true } => {
                let lo = self.f16_lane(writer, defined, inst, op, false, mods, None)?;
                let hi = self.f16_lane(writer, defined, inst, op, true, mods, None)?;
                self.pack(writer, lo, hi, offset)?
            }
            HalfOp::Rcp
            | HalfOp::Rsq
            | HalfOp::F16 {
                op: F16Op::Unary(_),
                packed: false,
            } => {
                let h = self.src_half(writer, defined, inst, 0, false)?;
                let half = self.f16_scalar_unary(writer, inst, op, h, mods)?;
                if value.sdwa.is_some() {
                    write_scalar_half(writer, half, None)?
                } else {
                    let old =
                        self.old_dst_for_half(writer, defined, inst, dst_reg, result, false)?;
                    self.insert_half(writer, old, half, false, offset)?
                }
            }
            HalfOp::F16 { op, packed: false } => {
                let half = self.f16_lane(writer, defined, inst, op, false, mods, None)?;
                write_scalar_half(writer, half, None)?
            }
            HalfOp::FmaLit => {
                let half = self.f16_lane(writer, defined, inst, F16Op::Fma, false, mods, None)?;
                write_scalar_half(writer, half, None)?
            }
            HalfOp::Ldexp => {
                let h0 = self.src_half(writer, defined, inst, 0, false)?;
                let h1 = self.src_half(writer, defined, inst, 1, false)?;
                let half = self.f16_ldexp_value(writer, inst, h0, h1, mods)?;
                write_scalar_half(writer, half, None)?
            }
            HalfOp::FrexpMant | HalfOp::FrexpExp => {
                let h0 = self.src_half(writer, defined, inst, 0, false)?;
                let half =
                    self.f16_frexp_value(writer, inst, h0, matches!(op, HalfOp::FrexpExp), mods)?;
                write_scalar_half(writer, half, None)?
            }
            HalfOp::CvtNorm { signed } => {
                let h0 = self.src_half(writer, defined, inst, 0, false)?;
                let half = self.f16_cvt_norm_value(writer, inst, h0, signed)?;
                write_scalar_half(writer, half, None)?
            }
            HalfOp::Fmac => {
                // RDNA2 §6.2.5 / §12.19.2: `v_fmac_f16` is not OPSEL-capable
                // and has no SDWA encoding; it always accumulates into `D.lo`
                // and preserves `D.hi`.
                let old = self.old_dst(writer, defined, inst, dst_reg)?;
                let a = self.src_half(writer, defined, inst, 0, false)?;
                self.f16_fmac_value(writer, defined, inst, a, old, mods)?
            }
            HalfOp::PkFmac => {
                let old = self.old_dst(writer, defined, inst, dst_reg)?;
                self.pk_fmac_value(writer, defined, inst, None, old, mods)?
            }
            HalfOp::Mix { high } => {
                let half = self.mix_lane(writer, defined, inst, mods)?;
                let old = self.old_dst_for_half(writer, defined, inst, dst_reg, result, high)?;
                self.insert_half(writer, old, half, high, offset)?
            }
            HalfOp::Int {
                op,
                packed: true,
                signed,
            } => {
                let lo = self.int_lane(writer, defined, inst, op, signed, false)?;
                let hi = self.int_lane(writer, defined, inst, op, signed, true)?;
                self.pack(writer, lo, hi, offset)?
            }
            HalfOp::Int {
                op,
                packed: false,
                signed,
            } => {
                let half = self.int_lane(writer, defined, inst, op, signed, false)?;
                let old =
                    self.old_dst_for_half(writer, defined, inst, dst_reg, result, dst_high)?;
                self.insert_half(writer, old, half, dst_high, offset)?
            }
            HalfOp::MadU32 { signed } => {
                let sel = |i: usize| value.opsel >> i & 1 != 0;
                let a = self.src_half(writer, defined, inst, 0, sel(0))?;
                let b = self.src_half(writer, defined, inst, 1, sel(1))?;
                let a = self.extend16(writer, a, signed, offset)?;
                let b = self.extend16(writer, b, signed, offset)?;
                let c = self.operand(writer, defined, value.src[2], Ty::U32, inst)?;
                if value.clamp {
                    let conv = if signed { OP_S_CONVERT } else { OP_U_CONVERT };
                    let a64 = writer.id();
                    writer.op(conv, &[self.u64_type, a64, a]);
                    let b64 = writer.id();
                    writer.op(conv, &[self.u64_type, b64, b]);
                    let c64 = writer.id();
                    writer.op(conv, &[self.u64_type, c64, c]);
                    let product = writer.id();
                    writer.op(OP_I_MUL, &[self.u64_type, product, a64, b64]);
                    let sum = writer.id();
                    writer.op(OP_IADD, &[self.u64_type, sum, product, c64]);
                    let clamped64 = if signed {
                        let min64 = *self.u64_constants.get(&0xFFFF_FFFF_8000_0000).ok_or(
                            ShaderError::Unsupported {
                                offset,
                                what: "mad32 clamp",
                            },
                        )?;
                        let max64 = *self.u64_constants.get(&0x0000_0000_7FFF_FFFF).ok_or(
                            ShaderError::Unsupported {
                                offset,
                                what: "mad32 clamp",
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
                                what: "mad32 clamp",
                            },
                        )?;
                        let gt = self.compare(writer, OP_U_GREATER_THAN, sum, max64);
                        self.select(writer, self.u64_type, gt, max64, sum)
                    };
                    let out = writer.id();
                    writer.op(OP_U_CONVERT, &[self.u32_type, out, clamped64]);
                    out
                } else {
                    let product = self.binary(writer, OP_I_MUL, a, b);
                    self.binary(writer, OP_IADD, product, c)
                }
            }
            HalfOp::CvtPk { signed } => {
                let mut lanes = [0; 2];
                for (i, lane) in lanes.iter_mut().enumerate() {
                    let x = self.operand(writer, defined, value.src[i], Ty::U32, inst)?;
                    *lane = self.saturate16(writer, x, signed, offset)?;
                }
                self.pack(writer, lanes[0], lanes[1], offset)?
            }
            HalfOp::PkNorm { signed, f16 } => {
                let mut lanes = [0; 2];
                for (i, lane) in lanes.iter_mut().enumerate() {
                    let abs = value.abs >> i & 1 != 0;
                    let neg = value.neg >> i & 1 != 0;
                    let x = if f16 {
                        let high = value.opsel >> i & 1 != 0;
                        let h = self.src_half(writer, defined, inst, i, high)?;
                        let h = self.apply_f16_abs_neg(writer, h, abs, neg, offset)?;
                        self.half_to_f32(writer, h, false, offset)?
                    } else {
                        let bits = self.operand(writer, defined, value.src[i], Ty::U32, inst)?;
                        let bits = self.apply_abs_neg_bits(writer, bits, abs, neg, offset)?;
                        self.coerce(writer, bits, Ty::U32, Ty::F32)
                    };
                    *lane = self.norm16(writer, x, signed, offset)?;
                }
                self.pack(writer, lanes[0], lanes[1], offset)?
            }
            HalfOp::CvtF16 { signed } => {
                let h = self.src_half(writer, defined, inst, 0, value.opsel & 1 != 0)?;
                let half = self.cvt_f16_half(writer, h, signed, mods, offset)?;
                write_scalar_half(writer, half, None)?
            }
            HalfOp::CvtInt { signed } => {
                let h = self.src_half(writer, defined, inst, 0, value.opsel & 1 != 0)?;
                let half = self.cvt_int_half(writer, inst, h, signed)?;
                write_scalar_half(writer, half, None)?
            }
        };
        if !self.uses_exec {
            self.copy_value(writer, result, bits, Ty::U32, offset)?;
        }
        self.finish_vector(writer, defined, inst, result, bits, Ty::U32)
    }

    /// Lower a VOP1/VOP2 `HalfOp` base value under DPP with already-shuffled
    /// (and `bound_ctrl:1`-zeroed) `src0`, preserving `old[31:16]` for scalar
    /// 16-bit results.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dpp_half_base_value(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        op: HalfOp,
        src0: u32,
        old: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let mods = OutMods {
            clamp: false,
            omod: 0,
        };
        match op {
            HalfOp::Rcp
            | HalfOp::Rsq
            | HalfOp::F16 {
                op: F16Op::Unary(_),
                packed: false,
            } => {
                let half = self.f16_scalar_unary(writer, inst, op, src0, mods)?;
                self.insert_half(writer, old, half, false, offset)
            }
            HalfOp::F16 { op, packed: false } => {
                let half = self.f16_lane(writer, defined, inst, op, false, mods, Some(src0))?;
                self.insert_half(writer, old, half, false, offset)
            }
            HalfOp::Fmac => self.f16_fmac_value(writer, defined, inst, src0, old, mods),
            HalfOp::PkFmac => self.pk_fmac_value(writer, defined, inst, Some(src0), old, mods),
            HalfOp::CvtF16 { signed } => {
                let half = self.cvt_f16_half(writer, src0, signed, mods, offset)?;
                self.insert_half(writer, old, half, false, offset)
            }
            HalfOp::CvtInt { signed } => {
                let half = self.cvt_int_half(writer, inst, src0, signed)?;
                self.insert_half(writer, old, half, false, offset)
            }
            HalfOp::Ldexp => {
                let h1 = self.src_half(writer, defined, inst, 1, false)?;
                let half = self.f16_ldexp_value(writer, inst, src0, h1, mods)?;
                self.insert_half(writer, old, half, false, offset)
            }
            HalfOp::FrexpMant | HalfOp::FrexpExp => {
                let half =
                    self.f16_frexp_value(writer, inst, src0, matches!(op, HalfOp::FrexpExp), mods)?;
                self.insert_half(writer, old, half, false, offset)
            }
            HalfOp::CvtNorm { signed } => {
                let half = self.f16_cvt_norm_value(writer, inst, src0, signed)?;
                self.insert_half(writer, old, half, false, offset)
            }
            _ => Err(ShaderError::Unsupported {
                offset,
                what: "valu dpp",
            }),
        }
    }

    fn f16_ldexp_value(
        &self,
        writer: &mut Writer,
        inst: &Inst,
        h0_raw: u32,
        h1_raw: u32,
        mods: OutMods,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let Fields::Valu(value) = &inst.fields else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "16-bit source",
            });
        };
        let h0 = self.apply_f16_abs_neg(
            writer,
            h0_raw,
            value.abs & 1 != 0,
            value.neg & 1 != 0,
            offset,
        )?;
        let h16 = self.mask16(writer, h0, offset)?;
        let exp = self.extend16(writer, h1_raw, true, offset)?;
        let exact = self.f16_ldexp_exact(writer, h16, exp, offset)?;
        if mods.omod != 0 {
            let f = self.half_to_f32(writer, exact, false, offset)?;
            self.f16_out(writer, f, mods, offset)
        } else if mods.clamp {
            self.clamp_f16_bits(writer, exact, offset)
        } else {
            Ok(exact)
        }
    }

    fn f16_frexp_value(
        &self,
        writer: &mut Writer,
        inst: &Inst,
        h0_raw: u32,
        exp: bool,
        mods: OutMods,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let Fields::Valu(value) = &inst.fields else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "16-bit source",
            });
        };
        let h0 = self.apply_f16_abs_neg(
            writer,
            h0_raw,
            value.abs & 1 != 0,
            value.neg & 1 != 0,
            offset,
        )?;
        let h16 = self.mask16(writer, h0, offset)?;
        let (mant, exp_val) = self.frexp_parts_f16(writer, h16, offset)?;
        if exp {
            Ok(exp_val)
        } else if mods.clamp {
            self.clamp_f16_bits(writer, mant, offset)
        } else {
            Ok(mant)
        }
    }

    fn f16_cvt_norm_value(
        &self,
        writer: &mut Writer,
        inst: &Inst,
        h0_raw: u32,
        signed: bool,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let Fields::Valu(value) = &inst.fields else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "16-bit source",
            });
        };
        let h0 = self.apply_f16_abs_neg(
            writer,
            h0_raw,
            value.abs & 1 != 0,
            value.neg & 1 != 0,
            offset,
        )?;
        let f = self.half_to_f32(writer, h0, false, offset)?;
        self.norm16(writer, f, signed, offset)
    }

    fn f16_scalar_unary(
        &self,
        writer: &mut Writer,
        inst: &Inst,
        op: HalfOp,
        h: u32,
        mods: OutMods,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let Fields::Valu(value) = &inst.fields else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "16-bit source",
            });
        };
        let h =
            self.apply_f16_abs_neg(writer, h, value.abs & 1 != 0, value.neg & 1 != 0, offset)?;
        let h16 = self.mask16(writer, h, offset)?;
        let exact = match op {
            HalfOp::Rcp => self.f16_rcp_exact(writer, h16, offset)?,
            HalfOp::Rsq => self.f16_rsq_exact(writer, h16, offset)?,
            HalfOp::F16 {
                op: F16Op::Unary(unary),
                ..
            } => self.f16_unary_exact(writer, h16, unary, offset)?,
            _ => unreachable!(),
        };
        if mods.clamp {
            self.clamp_f16_bits(writer, exact, offset)
        } else {
            Ok(exact)
        }
    }

    fn f16_fmac_value(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        a_raw: u32,
        old: u32,
        mods: OutMods,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let Fields::Valu(value) = &inst.fields else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "16-bit source",
            });
        };
        let a = self.apply_f16_abs_neg(
            writer,
            a_raw,
            value.abs & 1 != 0,
            value.neg & 1 != 0,
            offset,
        )?;
        let b = self.src_half(writer, defined, inst, 1, false)?;
        let b = self.apply_f16_abs_neg(
            writer,
            b,
            value.abs >> 1 & 1 != 0,
            value.neg >> 1 & 1 != 0,
            offset,
        )?;
        let a = self.half_to_f32(writer, a, false, offset)?;
        let b = self.half_to_f32(writer, b, false, offset)?;
        let c = self.half_to_f32(writer, old, false, offset)?;
        let exact = self.f16_fma_exact(writer, a, b, c, offset)?;
        let half = self.f16_out(writer, exact, mods, offset)?;
        self.insert_half(writer, old, half, false, offset)
    }

    fn pk_fmac_value(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        dpp_src0: Option<u32>,
        old: u32,
        mods: OutMods,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let mut lanes = [0; 2];
        for (lane, high) in [false, true].into_iter().enumerate() {
            let a = match dpp_src0 {
                Some(a_word) => self.shift_half(writer, a_word, high, offset)?,
                None => self.src_half(writer, defined, inst, 0, high)?,
            };
            let b = self.src_half(writer, defined, inst, 1, high)?;
            let c = self.shift_half(writer, old, high, offset)?;
            let a = self.half_to_f32(writer, a, false, offset)?;
            let b = self.half_to_f32(writer, b, false, offset)?;
            let c = self.half_to_f32(writer, c, false, offset)?;
            let exact = self.f16_fma_exact(writer, a, b, c, offset)?;
            lanes[lane] = self.f16_out(writer, exact, mods, offset)?;
        }
        self.pack(writer, lanes[0], lanes[1], offset)
    }

    fn cvt_f16_half(
        &self,
        writer: &mut Writer,
        h: u32,
        signed: bool,
        mods: OutMods,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let x = self.extend16(writer, h, signed, offset)?;
        let convert = if signed {
            OP_CONVERT_S_TO_F
        } else {
            OP_CONVERT_U_TO_F
        };
        let f = writer.id();
        writer.op(convert, &[self.f32_type, f, x]);
        self.f16_out(writer, f, mods, offset)
    }

    fn cvt_int_half(
        &self,
        writer: &mut Writer,
        inst: &Inst,
        h: u32,
        signed: bool,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let Fields::Valu(value) = &inst.fields else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "16-bit source",
            });
        };
        let h =
            self.apply_f16_abs_neg(writer, h, value.abs & 1 != 0, value.neg & 1 != 0, offset)?;
        let f = self.half_to_f32(writer, h, false, offset)?;
        self.f16_to_int16(writer, f, signed, offset)
    }

    /// A binary u32 operation.
    pub(super) fn binary(&self, writer: &mut Writer, op: u32, left: u32, right: u32) -> u32 {
        let id = writer.id();
        writer.op(op, &[self.u32_type, id, left, right]);
        id
    }

    /// A GLSL.std.450 instruction on u32 or f32 operands.
    pub(super) fn glsl(&self, writer: &mut Writer, ty: u32, code: u32, args: &[u32]) -> u32 {
        let id = writer.id();
        let mut operands = vec![ty, id, self.glsl, code];
        operands.extend_from_slice(args);
        writer.op(OP_EXT_INST, &operands);
        id
    }

    pub(super) fn select(&self, writer: &mut Writer, ty: u32, cond: u32, t: u32, f: u32) -> u32 {
        let id = writer.id();
        writer.op(OP_SELECT, &[ty, id, cond, t, f]);
        id
    }

    pub(super) fn compare(&self, writer: &mut Writer, op: u32, left: u32, right: u32) -> u32 {
        let id = writer.id();
        writer.op(op, &[self.bool_type, id, left, right]);
        id
    }

    /// Like [`Self::old_dst`], except when a non-accumulator partial-half
    /// write runs under all-active `EXEC` (no DPP) and its untouched half is
    /// provably dead, substitute `self.zero` instead of reading `old_dst`.
    pub(super) fn old_dst_for_half(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        reg: u8,
        dst_value: Value,
        written_high: bool,
    ) -> Result<u32, ShaderError> {
        if self.half_live.kept_half_dead(inst, dst_value, written_high) {
            return Ok(self.zero);
        }
        self.old_dst(writer, defined, inst, reg)
    }

    /// The destination's old dword, which keeps the half a 16-bit result
    /// does not write (the IR records it as a read of every VGPR write).
    pub(super) fn old_dst(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        reg: u8,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let old = inst.read(Reg::V(reg)).ok_or(ShaderError::Unsupported {
            offset,
            what: "old value",
        })?;
        if !defined.contains(&old)
            || (self.helper_lane_policy == HelperLanePolicy::Approximate && self.pc_rel.is_pc(old))
        {
            if self.helper_lane_policy == HelperLanePolicy::Approximate && self.pc_rel.is_pc(old) {
                return Ok(self.zero);
            }
            return Err(ShaderError::Unsupported {
                offset,
                what: "old value is not defined",
            });
        }
        Ok(self.coerce(writer, self.slot(old, offset)?, self.ty(old), Ty::U32))
    }

    /// `bits >> 16` for the high half; the low half as is (upper bits are
    /// the consumer's to mask).
    pub(super) fn shift_half(
        &self,
        writer: &mut Writer,
        bits: u32,
        high: bool,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        if !high {
            return Ok(bits);
        }
        let sixteen = self.constant(Ty::U32, 16, offset)?;
        Ok(self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, bits, sixteen))
    }

    /// One 16-bit half of source `index`, in the low bits of a u32. A
    /// constant gives its 16-bit pattern (see `half_constant`); only a
    /// literal also has a defined high half. Under SDWA, applies `src_sel`
    /// and `sext` from the 32-bit source.
    pub(super) fn src_half(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        index: usize,
        high: bool,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let Fields::Valu(value) = &inst.fields else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "16-bit source",
            });
        };
        let source = value.src[index];
        if let Some(sdwa) = value.sdwa {
            let bits = if let Some(half) = half_constant(&source) {
                let raw = match source {
                    Operand::Const(240..=248) => half,
                    _ => inline_bits(&source).unwrap_or(half),
                };
                self.constant(Ty::U32, raw, offset)?
            } else {
                self.operand(writer, defined, source, Ty::U32, inst)?
            };
            let sel = sdwa.src_sel[index];
            let sext = (sdwa.sext >> index) & 1 != 0;
            return self.apply_sdwa_src_bits(writer, bits, sel, sext, offset);
        }
        if let Some(half) = half_constant(&source) {
            return match (source, high) {
                (_, false) => self.constant(Ty::U32, half, offset),
                (Operand::Literal(bits), true) => self.constant(Ty::U32, bits >> 16, offset),
                (Operand::Const(193..=208), true) => self.constant(Ty::U32, 0xFFFF, offset),
                (Operand::Const(_), true)
                | (
                    Operand::Scalar {
                        code: crate::gfx10::NULL,
                        ..
                    },
                    true,
                ) => self.constant(Ty::U32, 0, offset),
                _ => Err(ShaderError::Unsupported {
                    offset,
                    what: "16-bit constant high half",
                }),
            };
        }
        let bits = self.operand(writer, defined, source, Ty::U32, inst)?;
        self.shift_half(writer, bits, high, offset)
    }

    /// `lo[15:0] | hi[15:0] << 16`; `lo` and `hi` must already be 16-bit.
    pub(super) fn pack(
        &self,
        writer: &mut Writer,
        lo: u32,
        hi: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let sixteen = self.constant(Ty::U32, 16, offset)?;
        let shifted = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, hi, sixteen);
        Ok(self.binary(writer, OP_BITWISE_OR, lo, shifted))
    }

    /// `old` with one half replaced by the 16-bit `half`.
    pub(super) fn insert_half(
        &self,
        writer: &mut Writer,
        old: u32,
        half: u32,
        high: bool,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        if high {
            let low_mask = self.constant(Ty::U32, 0xFFFF, offset)?;
            let kept = self.binary(writer, OP_BITWISE_AND, old, low_mask);
            self.pack(writer, kept, half, offset)
        } else {
            let high_mask = self.constant(Ty::U32, 0xFFFF_0000, offset)?;
            let kept = self.binary(writer, OP_BITWISE_AND, old, high_mask);
            Ok(self.binary(writer, OP_BITWISE_OR, kept, half))
        }
    }

    /// A 16-bit value sign- or zero-extended to 32 bits.
    pub(super) fn extend16(
        &self,
        writer: &mut Writer,
        bits: u32,
        signed: bool,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        if signed {
            let sixteen = self.constant(Ty::U32, 16, offset)?;
            let up = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, bits, sixteen);
            Ok(self.binary(writer, OP_SHIFT_RIGHT_ARITHMETIC, up, sixteen))
        } else {
            let mask = self.constant(Ty::U32, 0xFFFF, offset)?;
            Ok(self.binary(writer, OP_BITWISE_AND, bits, mask))
        }
    }

    pub(super) fn mask16(
        &self,
        writer: &mut Writer,
        bits: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let mask = self.constant(Ty::U32, 0xFFFF, offset)?;
        Ok(self.binary(writer, OP_BITWISE_AND, bits, mask))
    }

    /// A 32-bit integer saturated to the 16-bit range, as 16 bits.
    pub(super) fn saturate16(
        &self,
        writer: &mut Writer,
        x: u32,
        signed: bool,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let ty = self.u32_type;
        let clamped = if signed {
            let max = self.constant(Ty::U32, 0x7FFF, offset)?;
            let min = self.constant(Ty::U32, 0xFFFF_8000, offset)?;
            let low = self.glsl(writer, ty, GLSL_SMIN, &[x, max]);
            self.glsl(writer, ty, GLSL_SMAX, &[low, min])
        } else {
            let max = self.constant(Ty::U32, 0xFFFF, offset)?;
            self.glsl(writer, ty, GLSL_UMIN, &[x, max])
        };
        self.mask16(writer, clamped, offset)
    }

    /// One lane of `f16` arithmetic: the lane's sources (by `opsel` or
    /// `opsel_hi`, negated by `neg` or `neg_hi`, VOP3 `abs`), computed and
    /// rounded once to f16.
    #[allow(clippy::too_many_arguments)]
    fn f16_lane(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        op: F16Op,
        high_lane: bool,
        mods: OutMods,
        dpp_src0: Option<u32>,
        // returns the 16-bit result
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let Fields::Valu(value) = &inst.fields else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "16-bit source",
            });
        };
        let count = match op {
            F16Op::Fma | F16Op::Med3 | F16Op::Min3 | F16Op::Max3 => 3,
            _ => 2,
        };
        let (sel, neg) = if high_lane {
            (value.opsel_hi, value.neg_hi)
        } else {
            (value.opsel, value.neg)
        };
        let mut args = Vec::with_capacity(count);
        for i in 0..count {
            let h = if i == 0
                && let Some(s0) = dpp_src0
            {
                s0
            } else {
                self.src_half(writer, defined, inst, i, sel >> i & 1 != 0)?
            };
            let mut negate = neg >> i & 1 != 0;
            // A difference is a sum with the subtrahend's sign flipped.
            if (op == F16Op::Sub && i == 1) || (op == F16Op::SubRev && i == 0) {
                negate = !negate;
            }
            let h = self.apply_f16_abs_neg(writer, h, value.abs >> i & 1 != 0, negate, offset)?;
            args.push(self.half_to_f32(writer, h, false, offset)?);
        }
        let exact = match op {
            F16Op::Add | F16Op::Sub | F16Op::SubRev => {
                let (s, e) = self.two_sum(writer, args[0], args[1]);
                self.round_odd(writer, s, e, offset)?
            }
            F16Op::Mul => {
                // Exact: the single rounding is the f16 one.
                let product = writer.id();
                writer.op(OP_FMUL, &[self.f32_type, product, args[0], args[1]]);
                product
            }
            F16Op::Fma => self.f16_fma_exact(writer, args[0], args[1], args[2], offset)?,
            F16Op::Min | F16Op::Max => {
                self.f32_min_max(writer, args[0], args[1], op == F16Op::Max, offset)?
            }
            F16Op::Min3 | F16Op::Max3 => {
                let is_max = op == F16Op::Max3;
                let first = self.f32_min_max(writer, args[0], args[1], is_max, offset)?;
                self.f32_min_max(writer, first, args[2], is_max, offset)?
            }
            F16Op::Med3 => {
                let target = writer.id();
                self.med3_f32(writer, args[0], args[1], args[2], target, offset)?;
                target
            }
            F16Op::Unary(_) => unreachable!("unary f16 ops bypass f16_lane"),
        };
        self.f16_out(writer, exact, mods, offset)
    }

    /// Knuth's TwoSum: `s = fl(a + b)` and the exact error `e = a + b - s`.
    fn two_sum(&self, writer: &mut Writer, a: u32, b: u32) -> (u32, u32) {
        let f = self.f32_type;
        let op = |writer: &mut Writer, code: u32, l: u32, r: u32| {
            let id = writer.id();
            writer.op(code, &[f, id, l, r]);
            id
        };
        let s = op(writer, OP_FADD, a, b);
        let bb = op(writer, OP_FSUB, s, a);
        let a_part = op(writer, OP_FSUB, s, bb);
        let a_err = op(writer, OP_FSUB, a, a_part);
        let b_err = op(writer, OP_FSUB, b, bb);
        let e = op(writer, OP_FADD, a_err, b_err);
        (s, e)
    }

    /// `s` rounded to odd given its exact error `e`: when `e` is non-zero and
    /// the last significand bit of `s` is even, step one ulp toward `e`. A NaN
    /// or infinite `s` (whose `e` is NaN) is kept.
    fn round_odd(
        &self,
        writer: &mut Writer,
        s: u32,
        e: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let zero = self.constant(Ty::F32, 0, offset)?;
        let sign_bit = self.constant(Ty::U32, SIGN_BIT, offset)?;
        let minus_one = self.constant(Ty::U32, u32::MAX, offset)?;
        let inexact = self.compare(writer, OP_F_ORD_NOT_EQUAL, e, zero);
        let s_bits = self.coerce(writer, s, Ty::F32, Ty::U32);
        let e_bits = self.coerce(writer, e, Ty::F32, Ty::U32);
        let last = self.binary(writer, OP_BITWISE_AND, s_bits, self.one);
        let even = self.compare(writer, OP_I_EQUAL, last, self.zero);
        let adjust = writer.id();
        writer.op(OP_LOGICAL_AND, &[self.bool_type, adjust, inexact, even]);
        let signs = self.binary(writer, OP_BITWISE_XOR, s_bits, e_bits);
        let differ = self.binary(writer, OP_BITWISE_AND, signs, sign_bit);
        let same = self.compare(writer, OP_I_EQUAL, differ, self.zero);
        let step = self.select(writer, self.u32_type, same, self.one, minus_one);
        let stepped = self.binary(writer, OP_IADD, s_bits, step);
        let bits = self.select(writer, self.u32_type, adjust, stepped, s_bits);
        Ok(self.coerce(writer, bits, Ty::U32, Ty::F32))
    }

    /// `1.0 / x` for a 16-bit f16 pattern `h16` (in low 16 bits), returning the
    /// exact IEEE-754 RNE 16-bit pattern using integer division + sticky/odd
    /// rounding (zero `OpFDiv` ULP dependence across every conformant Vulkan
    /// device): `+/-0 -> +/-Inf`, `+/-Inf -> +/-0`, `NaN -> 0x7E00`.
    fn f16_rcp_exact(
        &self,
        writer: &mut Writer,
        h16: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let sign_mask = self.constant(Ty::U32, 0x8000, offset)?;
        let mag_mask = self.constant(Ty::U32, 0x7FFF, offset)?;
        let inf16 = self.constant(Ty::U32, 0x7C00, offset)?;
        let qnan16 = self.constant(Ty::U32, 0x7E00, offset)?;
        let one_f16 = self.constant(Ty::U32, 0x3C00, offset)?;
        let c10 = self.constant(Ty::U32, 10, offset)?;
        let mask10 = self.constant(Ty::U32, 0x3FF, offset)?;
        let c1024 = self.constant(Ty::U32, 1024, offset)?;
        let dividend = self.constant(Ty::U32, 1 << 22, offset)?;
        let c2048 = self.constant(Ty::U32, 2048, offset)?;
        let neg2 = self.constant(Ty::U32, 0xFFFF_FFFE, offset)?;
        let c29 = self.constant(Ty::U32, 29, offset)?;
        let c27 = self.constant(Ty::U32, 27, offset)?;
        let c28 = self.constant(Ty::U32, 28, offset)?;

        let sign16 = self.binary(writer, OP_BITWISE_AND, h16, sign_mask);
        let mag16 = self.binary(writer, OP_BITWISE_AND, h16, mag_mask);
        let is_zero = self.compare(writer, OP_I_EQUAL, mag16, self.zero);
        let is_inf = self.compare(writer, OP_I_EQUAL, mag16, inf16);
        let is_nan = self.compare(writer, OP_U_GREATER_THAN, mag16, inf16);
        let ge_inf = self.compare(writer, OP_U_GREATER_THAN_EQUAL, mag16, inf16);
        let is_special = writer.id();
        writer.op(
            OP_LOGICAL_OR,
            &[self.bool_type, is_special, is_zero, ge_inf],
        );

        let safe_mag = self.select(writer, self.u32_type, is_special, one_f16, mag16);
        let e_in = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, safe_mag, c10);
        let m_raw = self.binary(writer, OP_BITWISE_AND, safe_mag, mask10);
        let is_sub_in = self.compare(writer, OP_I_EQUAL, e_in, self.zero);
        let safe_m_raw = self.select(writer, self.u32_type, is_sub_in, m_raw, self.one);
        let k = self.glsl(writer, self.u32_type, 75, &[safe_m_raw]); // FindUMsb
        let shift_norm = self.binary(writer, OP_I_SUB, c10, k);
        let m_sub = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, m_raw, shift_norm);
        let m_norm = self.binary(writer, OP_BITWISE_OR, m_raw, c1024);
        let m = self.select(writer, self.u32_type, is_sub_in, m_sub, m_norm);
        let e_sub = self.binary(writer, OP_I_SUB, self.one, shift_norm);
        let e_eff = self.select(writer, self.u32_type, is_sub_in, e_sub, e_in);

        let q = self.binary(writer, OP_U_DIV, dividend, m);
        let r = self.binary(writer, OP_U_MOD, dividend, m);
        let is_pow2 = self.compare(writer, OP_I_EQUAL, m, c1024);
        let q_adj = self.select(writer, self.u32_type, is_pow2, c2048, q);
        let e_m1 = self.binary(writer, OP_I_SUB, e_eff, self.one);
        let e_adj = self.select(writer, self.u32_type, is_pow2, e_m1, e_eff);

        let overflow = self.compare(writer, OP_S_LESS_THAN_EQUAL, e_adj, neg2);
        let is_sub_out = self.compare(writer, OP_S_GREATER_THAN_EQUAL, e_adj, c29);
        let sub_shift = self.binary(writer, OP_I_SUB, e_adj, c27);
        let tot_shift = self.select(writer, self.u32_type, is_sub_out, sub_shift, self.one);

        let mant = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, q_adj, tot_shift);
        let one_sh = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, self.one, tot_shift);
        let mask_q = self.binary(writer, OP_I_SUB, one_sh, self.one);
        let rem_q = self.binary(writer, OP_BITWISE_AND, q_adj, mask_q);
        let rem_mul = self.binary(writer, OP_I_MUL, rem_q, m);
        let num = self.binary(writer, OP_IADD, rem_mul, r);
        let half_sh = self.binary(writer, OP_I_SUB, tot_shift, self.one);
        let half = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, m, half_sh);
        let gt_half = self.compare(writer, OP_U_GREATER_THAN, num, half);
        let eq_half = self.compare(writer, OP_I_EQUAL, num, half);
        let mant_odd = self.binary(writer, OP_BITWISE_AND, mant, self.one);
        let is_odd = self.compare(writer, OP_I_NOT_EQUAL, mant_odd, self.zero);
        let tie_odd = writer.id();
        writer.op(OP_LOGICAL_AND, &[self.bool_type, tie_odd, eq_half, is_odd]);
        let round_up = writer.id();
        writer.op(OP_LOGICAL_OR, &[self.bool_type, round_up, gt_half, tie_odd]);
        let round_inc = self.select(writer, self.u32_type, round_up, self.one, self.zero);
        let mant_r = self.binary(writer, OP_IADD, mant, round_inc);

        let e_out_norm = self.binary(writer, OP_I_SUB, c28, e_adj);
        let base_e = self.select(writer, self.u32_type, is_sub_out, self.zero, e_out_norm);
        let base_shifted = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, base_e, c10);
        let finite_mag = self.binary(writer, OP_IADD, base_shifted, mant_r);
        let res_mag = self.select(writer, self.u32_type, overflow, inf16, finite_mag);
        let finite_or_ovf = self.binary(writer, OP_BITWISE_OR, sign16, res_mag);
        let signed_inf16 = self.binary(writer, OP_BITWISE_OR, sign16, inf16);
        let r1 = self.select(writer, self.u32_type, is_zero, signed_inf16, finite_or_ovf);
        let r2 = self.select(writer, self.u32_type, is_inf, sign16, r1);
        Ok(self.select(writer, self.u32_type, is_nan, qnan16, r2))
    }

    /// Clamp a 16-bit IEEE f16 pattern `h16` (in low 16 bits) to `[+0.0, 1.0]`:
    /// `NaN -> +0.0`, `-0.0 -> +0.0`, `< 0.0 -> +0.0`, `> 1.0 -> 1.0`.
    fn clamp_f16_bits(
        &self,
        writer: &mut Writer,
        h16: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let sign_mask = self.constant(Ty::U32, 0x8000, offset)?;
        let mag_mask = self.constant(Ty::U32, 0x7FFF, offset)?;
        let inf16 = self.constant(Ty::U32, 0x7C00, offset)?;
        let one_f16 = self.constant(Ty::U32, 0x3C00, offset)?;

        let sign = self.binary(writer, OP_BITWISE_AND, h16, sign_mask);
        let is_neg = self.compare(writer, OP_I_NOT_EQUAL, sign, self.zero);
        let mag = self.binary(writer, OP_BITWISE_AND, h16, mag_mask);
        let is_nan = self.compare(writer, OP_U_GREATER_THAN, mag, inf16);
        let zero_out = writer.id();
        writer.op(OP_LOGICAL_OR, &[self.bool_type, zero_out, is_neg, is_nan]);
        let gt_one = self.compare(writer, OP_U_GREATER_THAN, mag, one_f16);
        let clamped_hi = self.select(writer, self.u32_type, gt_one, one_f16, h16);
        Ok(self.select(writer, self.u32_type, zero_out, self.zero, clamped_hi))
    }

    /// `1.0 / sqrt(x)` for a 16-bit f16 pattern `h16` (in low 16 bits), returning
    /// the 16-bit IEEE f16 result: `+0 -> +Inf`, `-0 -> -Inf`, `< -0` (including
    /// `-Inf`) `-> 0xFE00` (negative qNaN), `+Inf -> +0`, `NaN -> 0x7E00`, and
    /// positive finite `x` passes through `GLSL InverseSqrt` + `f32_to_f16_bits`
    /// (preserving f16 subnormals without Vulkan `InverseSqrt(<= 0)` UB).
    fn f16_rsq_exact(
        &self,
        writer: &mut Writer,
        h16: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let sign_mask = self.constant(Ty::U32, 0x8000, offset)?;
        let mag_mask = self.constant(Ty::U32, 0x7FFF, offset)?;
        let inf16 = self.constant(Ty::U32, 0x7C00, offset)?;
        let qnan16 = self.constant(Ty::U32, 0x7E00, offset)?;
        let neg_qnan16 = self.constant(Ty::U32, 0xFE00, offset)?;
        let one_f32 = self.constant(Ty::F32, 1.0f32.to_bits(), offset)?;

        let sign16 = self.binary(writer, OP_BITWISE_AND, h16, sign_mask);
        let is_neg = self.compare(writer, OP_I_NOT_EQUAL, sign16, self.zero);
        let mag16 = self.binary(writer, OP_BITWISE_AND, h16, mag_mask);
        let is_zero = self.compare(writer, OP_I_EQUAL, mag16, self.zero);
        let not_zero = self.compare(writer, OP_I_NOT_EQUAL, mag16, self.zero);
        let is_inf = self.compare(writer, OP_I_EQUAL, mag16, inf16);
        let is_nan = self.compare(writer, OP_U_GREATER_THAN, mag16, inf16);
        let not_nan = writer.id();
        writer.op(OP_LOGICAL_NOT, &[self.bool_type, not_nan, is_nan]);
        let is_neg_nz = writer.id();
        writer.op(
            OP_LOGICAL_AND,
            &[self.bool_type, is_neg_nz, is_neg, not_zero],
        );
        let is_neg_non_nan = writer.id();
        writer.op(
            OP_LOGICAL_AND,
            &[self.bool_type, is_neg_non_nan, is_neg_nz, not_nan],
        );
        let ge_inf = self.compare(writer, OP_U_GREATER_THAN_EQUAL, mag16, inf16);
        let is_special_lo = writer.id();
        writer.op(
            OP_LOGICAL_OR,
            &[self.bool_type, is_special_lo, is_zero, is_neg],
        );
        let is_special = writer.id();
        writer.op(
            OP_LOGICAL_OR,
            &[self.bool_type, is_special, is_special_lo, ge_inf],
        );

        let x_f32 = self.half_to_f32(writer, h16, false, offset)?;
        let safe_x = self.select(writer, self.f32_type, is_special, one_f32, x_f32);
        let rsq = self.glsl(writer, self.f32_type, 32, &[safe_x]);
        let rsq_h16 = self.f32_to_f16_bits(writer, rsq, false, offset)?;
        let signed_inf16 = self.binary(writer, OP_BITWISE_OR, sign16, inf16);
        let r1 = self.select(writer, self.u32_type, is_zero, signed_inf16, rsq_h16);
        let r2 = self.select(writer, self.u32_type, is_inf, self.zero, r1);
        let r3 = self.select(writer, self.u32_type, is_neg_non_nan, neg_qnan16, r2);
        Ok(self.select(writer, self.u32_type, is_nan, qnan16, r3))
    }

    /// Lower a unary VOP1 `f16` op (`sqrt`/`log`/`exp`/rounding/`fract`/
    /// `sin`/`cos`) on `h16` (in low 16 bits) in pure 32-bit SPIR-V with Vulkan
    /// UB domain guards and exact RDNA 2 §12.19 special-value handling.
    fn f16_unary_exact(
        &self,
        writer: &mut Writer,
        h16: u32,
        unary: UnaryF16,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let sign_mask = self.constant(Ty::U32, 0x8000, offset)?;
        let mag_mask = self.constant(Ty::U32, 0x7FFF, offset)?;
        let inf16 = self.constant(Ty::U32, 0x7C00, offset)?;
        let qnan16 = self.constant(Ty::U32, 0x7E00, offset)?;
        let fzero = self.constant(Ty::F32, 0, offset)?;
        let fone = self.constant(Ty::F32, 1.0f32.to_bits(), offset)?;

        let sign16 = self.binary(writer, OP_BITWISE_AND, h16, sign_mask);
        let mag16 = self.binary(writer, OP_BITWISE_AND, h16, mag_mask);
        let is_zero = self.compare(writer, OP_I_EQUAL, mag16, self.zero);
        let not_zero = self.compare(writer, OP_I_NOT_EQUAL, mag16, self.zero);
        let is_neg = self.compare(writer, OP_I_NOT_EQUAL, sign16, self.zero);
        let not_neg = writer.id();
        writer.op(OP_LOGICAL_NOT, &[self.bool_type, not_neg, is_neg]);
        let is_inf = self.compare(writer, OP_I_EQUAL, mag16, inf16);
        let is_nan = self.compare(writer, OP_U_GREATER_THAN, mag16, inf16);
        let is_finite = self.compare(writer, OP_U_LESS_THAN, mag16, inf16);
        let f = self.half_to_f32(writer, h16, false, offset)?;

        match unary {
            UnaryF16::Sqrt | UnaryF16::Log => {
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
                let safe = self.select(writer, self.f32_type, valid, f, fone);
                let glsl_op = if unary == UnaryF16::Sqrt {
                    GLSL_SQRT
                } else {
                    GLSL_LOG2
                };
                let computed = self.glsl(writer, self.f32_type, glsl_op, &[safe]);
                let raw = self.f32_to_f16_bits(writer, computed, false, offset)?;

                let bad = writer.id();
                writer.op(OP_LOGICAL_OR, &[self.bool_type, bad, is_nan, is_neg]);
                let r0 = self.select(writer, self.u32_type, bad, qnan16, raw);
                let pos_inf = writer.id();
                writer.op(OP_LOGICAL_AND, &[self.bool_type, pos_inf, is_inf, not_neg]);
                let r1 = self.select(writer, self.u32_type, pos_inf, inf16, r0);
                let zero_val = if unary == UnaryF16::Sqrt {
                    h16
                } else {
                    self.constant(Ty::U32, 0xFC00, offset)?
                };
                Ok(self.select(writer, self.u32_type, is_zero, zero_val, r1))
            }
            UnaryF16::Exp => {
                let lo = self.constant(Ty::F32, (-32.0f32).to_bits(), offset)?;
                let hi = self.constant(Ty::F32, 32.0f32.to_bits(), offset)?;
                let non_nan = self.select(writer, self.f32_type, is_nan, fzero, f);
                let above = self.glsl(writer, self.f32_type, GLSL_FMAX, &[non_nan, lo]);
                let clamped = self.glsl(writer, self.f32_type, GLSL_FMIN, &[above, hi]);
                let computed = self.glsl(writer, self.f32_type, GLSL_EXP2, &[clamped]);
                let raw = self.f32_to_f16_bits(writer, computed, false, offset)?;
                Ok(self.select(writer, self.u32_type, is_nan, qnan16, raw))
            }
            UnaryF16::Floor | UnaryF16::Ceil | UnaryF16::Trunc | UnaryF16::Rndne => {
                let glsl_op = match unary {
                    UnaryF16::Floor => GLSL_FLOOR,
                    UnaryF16::Ceil => GLSL_CEIL,
                    UnaryF16::Trunc => GLSL_TRUNC,
                    UnaryF16::Rndne => GLSL_ROUND_EVEN,
                    _ => unreachable!(),
                };
                let safe = self.select(writer, self.f32_type, is_finite, f, fzero);
                let computed = self.glsl(writer, self.f32_type, glsl_op, &[safe]);
                let r = self.f32_to_f16_bits(writer, computed, false, offset)?;
                let r_mag = self.binary(writer, OP_BITWISE_AND, r, mag_mask);
                let r_zero = self.compare(writer, OP_I_EQUAL, r_mag, self.zero);
                let r_signed = self.select(writer, self.u32_type, r_zero, sign16, r);
                let r_inf = self.select(writer, self.u32_type, is_inf, h16, r_signed);
                Ok(self.select(writer, self.u32_type, is_nan, qnan16, r_inf))
            }
            UnaryF16::Fract => {
                let safe = self.select(writer, self.f32_type, is_finite, f, fzero);
                let fl = self.glsl(writer, self.f32_type, GLSL_FLOOR, &[safe]);
                let diff = writer.id();
                writer.op(OP_FSUB, &[self.f32_type, diff, safe, fl]);
                let raw = self.f32_to_f16_bits(writer, diff, false, offset)?;
                let r_mag = self.binary(writer, OP_BITWISE_AND, raw, mag_mask);
                let r_zero = self.compare(writer, OP_I_EQUAL, r_mag, self.zero);
                let canon = self.select(writer, self.u32_type, r_zero, self.zero, raw);
                Ok(self.select(writer, self.u32_type, is_finite, canon, qnan16))
            }
            UnaryF16::Sin | UnaryF16::Cos => {
                let glsl_op = if unary == UnaryF16::Sin {
                    GLSL_SIN
                } else {
                    GLSL_COS
                };
                let safe = self.select(writer, self.f32_type, is_finite, f, fzero);
                let res_f32 = writer.id();
                self.revolution(writer, safe, glsl_op, res_f32, offset)?;
                let raw = self.f32_to_f16_bits(writer, res_f32, false, offset)?;
                let zero_val = if unary == UnaryF16::Sin {
                    h16
                } else {
                    self.constant(Ty::U32, 0x3C00, offset)?
                };
                let r_zero = self.select(writer, self.u32_type, is_zero, zero_val, raw);
                Ok(self.select(writer, self.u32_type, is_finite, r_zero, qnan16))
            }
        }
    }

    /// `a * b + c` of three f16 values (as f32), rounded to odd at f32:
    /// the product is exact, so TwoSum of it and `c` is the exact sum.
    fn f16_fma_exact(
        &self,
        writer: &mut Writer,
        a: u32,
        b: u32,
        c: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let product = writer.id();
        writer.op(OP_FMUL, &[self.f32_type, product, a, b]);
        let (s, e) = self.two_sum(writer, product, c);
        self.round_odd(writer, s, e, offset)
    }

    /// `min`/`max` on f32 bit patterns: `-0 < +0`, and a NaN operand yields
    /// the other one.
    fn f32_min_max(
        &self,
        writer: &mut Writer,
        a: u32,
        b: u32,
        max: bool,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let abs_mask = self.constant(Ty::U32, ABS_MASK, offset)?;
        let inf_bits = self.constant(Ty::U32, INF_BITS, offset)?;
        let sign_bit = self.constant(Ty::U32, SIGN_BIT, offset)?;
        let unpack = |writer: &mut Writer, x: u32| {
            let bits = self.coerce(writer, x, Ty::F32, Ty::U32);
            let abs = self.binary(writer, OP_BITWISE_AND, bits, abs_mask);
            let nan = self.compare(writer, OP_U_GREATER_THAN, abs, inf_bits);
            let negative = self.compare(writer, OP_S_LESS_THAN, bits, self.zero);
            let flipped = writer.id();
            writer.op(OP_NOT, &[self.u32_type, flipped, bits]);
            let biased = self.binary(writer, OP_BITWISE_XOR, bits, sign_bit);
            let key = self.select(writer, self.u32_type, negative, flipped, biased);
            (bits, key, nan)
        };
        let (a_bits, a_key, a_nan) = unpack(writer, a);
        let (b_bits, b_key, b_nan) = unpack(writer, b);
        let order = if max {
            OP_U_GREATER_THAN
        } else {
            OP_U_LESS_THAN
        };
        let take_b = self.compare(writer, order, b_key, a_key);
        let ordered = self.select(writer, self.u32_type, take_b, b_bits, a_bits);
        let skip_b = self.select(writer, self.u32_type, b_nan, a_bits, ordered);
        let bits = self.select(writer, self.u32_type, a_nan, b_bits, skip_b);
        Ok(self.coerce(writer, bits, Ty::U32, Ty::F32))
    }

    /// One rounding of an f32 to f16 bits (the low 16 bits of the result), a NaN
    /// the canonical `0x7E00`, with no output modifier: `v_interp_p2_f16`'s
    /// write (RFC 0015 section 5.2), under RNE (`rtz = false`) or RTZ
    /// (`rtz = true`).
    pub(super) fn round_to_half(
        &self,
        writer: &mut Writer,
        value: u32,
        rtz: bool,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let mods = OutMods {
            clamp: false,
            omod: 0,
        };
        self.f16_out_with_mode(writer, value, mods, rtz, offset)
    }

    fn f16_out(
        &self,
        writer: &mut Writer,
        value: u32,
        mods: OutMods,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        self.f16_out_with_mode(writer, value, mods, false, offset)
    }

    fn f16_out_with_mode(
        &self,
        writer: &mut Writer,
        value: u32,
        mods: OutMods,
        rtz: bool,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let mut value = value;
        if let Some(scale) = omod_scale(mods.omod) {
            let scale = self.constant(Ty::F32, scale, offset)?;
            let scaled = writer.id();
            writer.op(OP_FMUL, &[self.f32_type, scaled, value, scale]);
            value = scaled;
        }
        if mods.clamp {
            let clamped = writer.id();
            self.clamp_f32_to(writer, value, clamped, offset)?;
            value = clamped;
        }
        let h = self.f32_to_f16_bits(writer, value, rtz, offset)?;
        let magnitude_mask = self.constant(Ty::U32, 0x7FFF, offset)?;
        let infinity = self.constant(Ty::U32, 0x7C00, offset)?;
        let quiet = self.constant(Ty::U32, 0x7E00, offset)?;
        let magnitude = self.binary(writer, OP_BITWISE_AND, h, magnitude_mask);
        let nan = self.compare(writer, OP_U_GREATER_THAN, magnitude, infinity);
        Ok(self.select(writer, self.u32_type, nan, quiet, h))
    }

    /// `v_fma_mix{lo,hi}_f16`'s value: sources as `v_fma_mix_f32` reads them
    /// (`opsel_hi` marks an f16 source, `opsel` its half, `neg_hi` is `abs`
    /// and `neg` negates), the f16 result of their fused multiply-add.
    fn mix_lane(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        mods: OutMods,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let Fields::Valu(value) = &inst.fields else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "mix sources",
            });
        };
        let mut args = Vec::with_capacity(3);
        let mut all_half = true;
        for (i, &source) in value.src.iter().take(3).enumerate() {
            let half = value.opsel_hi >> i & 1 != 0;
            let high = value.opsel >> i & 1 != 0;
            let abs = value.neg_hi >> i & 1 != 0;
            let neg = value.neg >> i & 1 != 0;
            let operand = if half {
                let bits = self.src_half(writer, defined, inst, i, high)?;
                let bits = self.apply_f16_abs_neg(writer, bits, abs, neg, offset)?;
                self.half_to_f32(writer, bits, false, offset)?
            } else {
                if high {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "mix f32 half select",
                    });
                }
                all_half = false;
                let bits = self.operand(writer, defined, source, Ty::U32, inst)?;
                let bits = self.apply_abs_neg_bits(writer, bits, abs, neg, offset)?;
                self.coerce(writer, bits, Ty::U32, Ty::F32)
            };
            args.push(operand);
        }
        let value = if all_half {
            self.f16_fma_exact(writer, args[0], args[1], args[2], offset)?
        } else {
            self.glsl(writer, self.f32_type, GLSL_FMA, &args)
        };
        self.f16_out(writer, value, mods, offset)
    }

    /// One lane of 16-bit integer arithmetic, as 16 bits. `clamp` saturates
    /// an add or subtract to the signed or unsigned 16-bit range.
    fn int_lane(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        op: IntOp,
        signed: bool,
        high_lane: bool,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let Fields::Valu(value) = &inst.fields else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "16-bit source",
            });
        };
        let count = match op {
            IntOp::Med3 | IntOp::Min3 | IntOp::Max3 | IntOp::Mad => 3,
            _ => 2,
        };
        let sel = if high_lane {
            value.opsel_hi
        } else {
            value.opsel
        };
        let mut args = Vec::with_capacity(count);
        for i in 0..count {
            args.push(self.src_half(writer, defined, inst, i, sel >> i & 1 != 0)?);
        }
        let ty = self.u32_type;
        let fifteen = self.constant(Ty::U32, 15, offset)?;
        let raw = match op {
            IntOp::Add | IntOp::Sub => {
                let code = if op == IntOp::Add { OP_IADD } else { OP_I_SUB };
                if value.clamp {
                    let a = self.extend16(writer, args[0], signed, offset)?;
                    let b = self.extend16(writer, args[1], signed, offset)?;
                    // Both operands are 16-bit, so the 32-bit result is
                    // exact; a negative unsigned difference saturates to 0.
                    let exact = self.binary(writer, code, a, b);
                    let exact = if signed || op == IntOp::Add {
                        exact
                    } else {
                        self.glsl(writer, ty, GLSL_SMAX, &[exact, self.zero])
                    };
                    return self.saturate16(writer, exact, signed, offset);
                }
                self.binary(writer, code, args[0], args[1])
            }
            IntOp::MulLo => self.binary(writer, OP_I_MUL, args[0], args[1]),
            IntOp::Mad => {
                if value.clamp {
                    let a = self.extend16(writer, args[0], signed, offset)?;
                    let b = self.extend16(writer, args[1], signed, offset)?;
                    let c = self.extend16(writer, args[2], signed, offset)?;
                    let product = self.binary(writer, OP_I_MUL, a, b);
                    let exact = self.binary(writer, OP_IADD, product, c);
                    return self.saturate16(writer, exact, signed, offset);
                }
                let product = self.binary(writer, OP_I_MUL, args[0], args[1]);
                self.binary(writer, OP_IADD, product, args[2])
            }
            IntOp::Min | IntOp::Max | IntOp::Min3 | IntOp::Max3 | IntOp::Med3 => {
                let mut ext = Vec::with_capacity(count);
                for &arg in &args {
                    ext.push(self.extend16(writer, arg, signed, offset)?);
                }
                match op {
                    IntOp::Med3 => {
                        let target = writer.id();
                        self.emit_med3_int(writer, ext[0], ext[1], ext[2], signed, target);
                        target
                    }
                    IntOp::Min3 | IntOp::Max3 => {
                        let code = match (op == IntOp::Max3, signed) {
                            (false, false) => GLSL_UMIN,
                            (false, true) => GLSL_SMIN,
                            (true, false) => GLSL_UMAX,
                            (true, true) => GLSL_SMAX,
                        };
                        let first = self.glsl(writer, ty, code, &[ext[0], ext[1]]);
                        self.glsl(writer, ty, code, &[first, ext[2]])
                    }
                    _ => {
                        let code = match (op == IntOp::Max, signed) {
                            (false, false) => GLSL_UMIN,
                            (false, true) => GLSL_SMIN,
                            (true, false) => GLSL_UMAX,
                            (true, true) => GLSL_SMAX,
                        };
                        self.glsl(writer, ty, code, &ext)
                    }
                }
            }
            IntOp::Lshl | IntOp::Lshr | IntOp::Ashr => {
                // The `rev` forms: the amount is the first source.
                let amount = self.binary(writer, OP_BITWISE_AND, args[0], fifteen);
                let (code, value) = match op {
                    IntOp::Lshl => (OP_SHIFT_LEFT_LOGICAL, args[1]),
                    IntOp::Lshr => (
                        OP_SHIFT_RIGHT_LOGICAL,
                        self.extend16(writer, args[1], false, offset)?,
                    ),
                    _ => (
                        OP_SHIFT_RIGHT_ARITHMETIC,
                        self.extend16(writer, args[1], true, offset)?,
                    ),
                };
                self.binary(writer, code, value, amount)
            }
        };
        self.mask16(writer, raw, offset)
    }

    /// `v_cvt_pknorm_*`: `clamp(x)` to `[-1, 1]` or `[0, 1]`, scaled by
    /// 32767 or 65535 and rounded to the nearest integer (ties to even); a
    /// NaN is 0. The tie test compares the f32 product with `floor + 0.5`
    /// instead of subtracting from it, so a driver cannot contract the
    /// multiply into the rounding.
    fn norm16(
        &self,
        writer: &mut Writer,
        x: u32,
        signed: bool,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let f = self.f32_type;
        let zero = self.constant(Ty::F32, 0, offset)?;
        let one = self.constant(Ty::F32, 1.0f32.to_bits(), offset)?;
        let low = self.constant(
            Ty::F32,
            if signed { -1.0f32 } else { 0.0 }.to_bits(),
            offset,
        )?;
        let scale = self.constant(
            Ty::F32,
            if signed { 32767.0f32 } else { 65535.0 }.to_bits(),
            offset,
        )?;
        let half = self.constant(Ty::F32, 0.5f32.to_bits(), offset)?;
        let nan = writer.id();
        writer.op(OP_IS_NAN, &[self.bool_type, nan, x]);
        let number = self.select(writer, f, nan, zero, x);
        let above = self.glsl(writer, f, GLSL_FMAX, &[number, low]);
        let clamped = self.glsl(writer, f, GLSL_FMIN, &[above, one]);
        let y = writer.id();
        writer.op(OP_FMUL, &[f, y, clamped, scale]);
        let floor = self.glsl(writer, f, GLSL_FLOOR, &[y]);
        let midpoint = writer.id();
        writer.op(OP_FADD, &[f, midpoint, floor, half]);
        let above_mid = self.compare(writer, OP_F_ORD_GREATER_THAN, y, midpoint);
        let at_mid = self.compare(writer, OP_F_ORD_EQUAL, y, midpoint);
        let whole = writer.id();
        writer.op(OP_CONVERT_F_TO_S, &[self.u32_type, whole, floor]);
        let parity = self.binary(writer, OP_BITWISE_AND, whole, self.one);
        let odd = self.compare(writer, OP_I_NOT_EQUAL, parity, self.zero);
        let tie_up = writer.id();
        writer.op(OP_LOGICAL_AND, &[self.bool_type, tie_up, at_mid, odd]);
        let up = writer.id();
        writer.op(OP_LOGICAL_OR, &[self.bool_type, up, above_mid, tie_up]);
        let step = self.select(writer, self.u32_type, up, self.one, self.zero);
        let rounded = self.binary(writer, OP_IADD, whole, step);
        self.mask16(writer, rounded, offset)
    }

    /// `v_cvt_{i16,u16}_f16`: truncate toward zero, saturating to the 16-bit
    /// range; a NaN is 0.
    fn f16_to_int16(
        &self,
        writer: &mut Writer,
        x: u32,
        signed: bool,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let f = self.f32_type;
        let zero = self.constant(Ty::F32, 0, offset)?;
        let (low, high, convert) = if signed {
            (-32768.0f32, 32767.0f32, OP_CONVERT_F_TO_S)
        } else {
            (0.0, 65535.0, OP_CONVERT_F_TO_U)
        };
        let low = self.constant(Ty::F32, low.to_bits(), offset)?;
        let high = self.constant(Ty::F32, high.to_bits(), offset)?;
        let nan = writer.id();
        writer.op(OP_IS_NAN, &[self.bool_type, nan, x]);
        let number = self.select(writer, f, nan, zero, x);
        let above = self.glsl(writer, f, GLSL_FMAX, &[number, low]);
        let clamped = self.glsl(writer, f, GLSL_FMIN, &[above, high]);
        let converted = writer.id();
        writer.op(convert, &[self.u32_type, converted, clamped]);
        self.mask16(writer, converted, offset)
    }
}
