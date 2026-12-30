//! The 16-bit and packed 16-bit VALU family (scalar `f16`/`i16`/`u16` ops,
//! VOP3P packed ops, `v_fma_mixlo/hi_f16` and the 16-bit pack conversions).
//!
//! Every value stays a 32-bit dword: halves are extracted and inserted with
//! integer operations, and `f16` arithmetic goes through exact `f16 <-> f32`
//! integer conversions, so no `Float16`/`Int16` capability (and no
//! `shaderFloat16`/`shaderInt16` device feature) is needed.
//!
//! The register model is GFX10.3's: a scalar 16-bit result lands in the low
//! half of its destination (or the high half with VOP3 `opsel[3]`) and the
//! other half keeps the destination's old value; a packed (VOP3P) result and
//! the 32-bit results of `v_mad_{u32_u16,i32_i16}` and the pack conversions
//! replace the whole dword. VOP3 `opsel[0..2]` picks the half each 16-bit
//! source reads; VOP3P `opsel` picks it for the low result lane and `opsel_hi`
//! for the high lane, and `neg`/`neg_hi` negate the low/high lane's inputs.
//!
//! This module holds the device-free classification the shared passes use:
//! which opcodes belong to the family, which modifier combinations each one
//! lowers, and the literals the pre-pass must register. The lowering itself
//! is `emit_stage/half.rs`.
use super::alu_spec::{self, AluOp};
use crate::gfx10::{Encoding, Operand, inline_float};
use crate::ir::Inst;

/// Unary VOP1 `f16` math and rounding ops (RDNA2 §12.19; not Table 21
/// OPSEL-capable).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum UnaryF16 {
    Sqrt,
    Log,
    Exp,
    Floor,
    Ceil,
    Trunc,
    Rndne,
    Fract,
    Sin,
    Cos,
}

/// The `f16` arithmetic of the family.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum F16Op {
    Add,
    /// `S0 - S1`.
    Sub,
    /// `S1 - S0`.
    SubRev,
    Mul,
    /// `S0 * S1 + S2`, one rounding.
    Fma,
    Min,
    Max,
    Min3,
    Max3,
    Med3,
    /// Unary VOP1 `f16` math / rounding.
    Unary(UnaryF16),
}

/// The 16-bit integer arithmetic of the family.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum IntOp {
    Add,
    Sub,
    /// The low 16 bits of the product.
    MulLo,
    Min,
    Max,
    Min3,
    Max3,
    Med3,
    /// `S1 << S0[3:0]`.
    Lshl,
    /// `S1 >> S0[3:0]`, logical.
    Lshr,
    /// `S1 >> S0[3:0]`, arithmetic.
    Ashr,
    /// The low 16 bits of `S0 * S1 + S2`.
    Mad,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum HalfOp {
    /// Scalar (`packed: false`, VOP1/VOP2/VOP3) or VOP3P `f16` arithmetic.
    F16 { op: F16Op, packed: bool },
    /// `v_fmac_f16`: `D.h = fma(S0.h, S1.h, D.h)` (VOP2/VOP3/SDWA).
    Fmac,
    /// `v_fmamk_f16` / `v_fmaak_f16`: VOP2 literal-taking `f16` FMA.
    FmaLit,
    /// `v_ldexp_f16`: `D.h = ldexp(S0.h, S1.i16)` (VOP2/VOP3/SDWA/DPP).
    Ldexp,
    /// `v_frexp_mant_f16` (VOP1/VOP3/SDWA/DPP).
    FrexpMant,
    /// `v_frexp_exp_i16_f16` (VOP1/VOP3/SDWA/DPP).
    FrexpExp,
    /// `v_cvt_norm_i16_f16` / `v_cvt_norm_u16_f16` (VOP1/VOP3/SDWA/DPP).
    CvtNorm { signed: bool },
    /// `v_rcp_f16`: `D.h = 1.0 / S0.h` (VOP1/VOP3/SDWA).
    Rcp,
    /// `v_rsq_f16`: `D.h = 1.0 / sqrt(S0.h)` (VOP1/VOP3/SDWA).
    Rsq,
    /// `v_pk_fmac_f16`: each half is `fma(S0.h, S1.h, D.h)`.
    PkFmac,
    /// `v_fma_mixlo_f16` / `v_fma_mixhi_f16`.
    Mix { high: bool },
    /// Scalar or VOP3P 16-bit integer arithmetic.
    Int {
        op: IntOp,
        packed: bool,
        signed: bool,
    },
    /// `v_mad_u32_u16` / `v_mad_i32_i16`: `ext(S0.h) * ext(S1.h) + S2`.
    MadU32 { signed: bool },
    /// `v_cvt_pk_i16_i32` / `v_cvt_pk_u16_u32`: saturate each dword and pack.
    CvtPk { signed: bool },
    /// `v_cvt_pknorm_{i16,u16}_{f32,f16}`.
    PkNorm { signed: bool, f16: bool },
    /// `v_cvt_f16_i16` / `v_cvt_f16_u16`.
    CvtF16 { signed: bool },
    /// `v_cvt_i16_f16` / `v_cvt_u16_f16`, saturating and truncating.
    CvtInt { signed: bool },
}

impl HalfOp {
    /// The sources the lowering reads.
    pub(super) fn sources(self) -> usize {
        match self {
            HalfOp::F16 { op, .. } => match op {
                F16Op::Fma | F16Op::Med3 | F16Op::Min3 | F16Op::Max3 => 3,
                F16Op::Unary(_) => 1,
                _ => 2,
            },
            HalfOp::Int { op, .. } => match op {
                IntOp::Med3 | IntOp::Min3 | IntOp::Max3 | IntOp::Mad => 3,
                _ => 2,
            },
            HalfOp::Mix { .. } | HalfOp::MadU32 { .. } | HalfOp::FmaLit => 3,
            HalfOp::Fmac
            | HalfOp::Ldexp
            | HalfOp::PkFmac
            | HalfOp::CvtPk { .. }
            | HalfOp::PkNorm { .. } => 2,
            HalfOp::Rcp
            | HalfOp::Rsq
            | HalfOp::FrexpMant
            | HalfOp::FrexpExp
            | HalfOp::CvtNorm { .. }
            | HalfOp::CvtF16 { .. }
            | HalfOp::CvtInt { .. } => 1,
        }
    }
}

pub(super) fn half_op(name: &str) -> Option<HalfOp> {
    use F16Op as F;
    use IntOp as I;
    let f16 = |op, packed| Some(HalfOp::F16 { op, packed });
    let unary = |op| f16(F::Unary(op), false);
    let int = |op, packed, signed| Some(HalfOp::Int { op, packed, signed });
    match name {
        "v_pk_add_f16" => f16(F::Add, true),
        "v_pk_mul_f16" => f16(F::Mul, true),
        "v_pk_fma_f16" => f16(F::Fma, true),
        "v_pk_min_f16" => f16(F::Min, true),
        "v_pk_max_f16" => f16(F::Max, true),
        "v_pk_fmac_f16" => Some(HalfOp::PkFmac),
        "v_fma_mixlo_f16" => Some(HalfOp::Mix { high: false }),
        "v_fma_mixhi_f16" => Some(HalfOp::Mix { high: true }),
        "v_add_f16" => f16(F::Add, false),
        "v_sub_f16" => f16(F::Sub, false),
        "v_subrev_f16" => f16(F::SubRev, false),
        "v_mul_f16" => f16(F::Mul, false),
        "v_fmac_f16" => Some(HalfOp::Fmac),
        "v_fmamk_f16" | "v_fmaak_f16" => Some(HalfOp::FmaLit),
        "v_ldexp_f16" => Some(HalfOp::Ldexp),
        "v_frexp_mant_f16" => Some(HalfOp::FrexpMant),
        "v_frexp_exp_i16_f16" => Some(HalfOp::FrexpExp),
        "v_cvt_norm_i16_f16" => Some(HalfOp::CvtNorm { signed: true }),
        "v_cvt_norm_u16_f16" => Some(HalfOp::CvtNorm { signed: false }),
        "v_rcp_f16" => Some(HalfOp::Rcp),
        "v_rsq_f16" => Some(HalfOp::Rsq),
        "v_sqrt_f16" => unary(UnaryF16::Sqrt),
        "v_log_f16" => unary(UnaryF16::Log),
        "v_exp_f16" => unary(UnaryF16::Exp),
        "v_floor_f16" => unary(UnaryF16::Floor),
        "v_ceil_f16" => unary(UnaryF16::Ceil),
        "v_trunc_f16" => unary(UnaryF16::Trunc),
        "v_rndne_f16" => unary(UnaryF16::Rndne),
        "v_fract_f16" => unary(UnaryF16::Fract),
        "v_sin_f16" => unary(UnaryF16::Sin),
        "v_cos_f16" => unary(UnaryF16::Cos),
        "v_fma_f16" => f16(F::Fma, false),
        "v_min_f16" => f16(F::Min, false),
        "v_max_f16" => f16(F::Max, false),
        "v_min3_f16" => f16(F::Min3, false),
        "v_max3_f16" => f16(F::Max3, false),
        "v_med3_f16" => f16(F::Med3, false),
        "v_pk_add_i16" => int(I::Add, true, true),
        "v_pk_add_u16" => int(I::Add, true, false),
        "v_pk_sub_i16" => int(I::Sub, true, true),
        "v_pk_sub_u16" => int(I::Sub, true, false),
        "v_pk_mad_i16" => int(I::Mad, true, true),
        "v_pk_mad_u16" => int(I::Mad, true, false),
        "v_pk_mul_lo_u16" => int(I::MulLo, true, false),
        "v_pk_min_i16" => int(I::Min, true, true),
        "v_pk_min_u16" => int(I::Min, true, false),
        "v_pk_max_i16" => int(I::Max, true, true),
        "v_pk_max_u16" => int(I::Max, true, false),
        "v_pk_lshlrev_b16" => int(I::Lshl, true, false),
        "v_pk_lshrrev_b16" => int(I::Lshr, true, false),
        "v_pk_ashrrev_i16" => int(I::Ashr, true, true),
        "v_add_nc_i16" => int(I::Add, false, true),
        "v_add_nc_u16" => int(I::Add, false, false),
        "v_sub_nc_i16" => int(I::Sub, false, true),
        "v_sub_nc_u16" => int(I::Sub, false, false),
        "v_mul_lo_u16" => int(I::MulLo, false, false),
        "v_min_i16" => int(I::Min, false, true),
        "v_min_u16" => int(I::Min, false, false),
        "v_max_i16" => int(I::Max, false, true),
        "v_max_u16" => int(I::Max, false, false),
        "v_min3_i16" => int(I::Min3, false, true),
        "v_min3_u16" => int(I::Min3, false, false),
        "v_max3_i16" => int(I::Max3, false, true),
        "v_max3_u16" => int(I::Max3, false, false),
        "v_med3_i16" => int(I::Med3, false, true),
        "v_med3_u16" => int(I::Med3, false, false),
        "v_lshlrev_b16" => int(I::Lshl, false, false),
        "v_lshrrev_b16" => int(I::Lshr, false, false),
        "v_ashrrev_i16" => int(I::Ashr, false, true),
        "v_mad_u16" => int(I::Mad, false, false),
        "v_mad_i16" => int(I::Mad, false, true),
        "v_mad_u32_u16" => Some(HalfOp::MadU32 { signed: false }),
        "v_mad_i32_i16" => Some(HalfOp::MadU32 { signed: true }),
        "v_cvt_pk_i16_i32" => Some(HalfOp::CvtPk { signed: true }),
        "v_cvt_pk_u16_u32" => Some(HalfOp::CvtPk { signed: false }),
        "v_cvt_pknorm_i16_f32" => Some(HalfOp::PkNorm {
            signed: true,
            f16: false,
        }),
        "v_cvt_pknorm_u16_f32" => Some(HalfOp::PkNorm {
            signed: false,
            f16: false,
        }),
        "v_cvt_pknorm_i16_f16" => Some(HalfOp::PkNorm {
            signed: true,
            f16: true,
        }),
        "v_cvt_pknorm_u16_f16" => Some(HalfOp::PkNorm {
            signed: false,
            f16: true,
        }),
        "v_cvt_f16_i16" => Some(HalfOp::CvtF16 { signed: true }),
        "v_cvt_f16_u16" => Some(HalfOp::CvtF16 { signed: false }),
        "v_cvt_i16_f16" => Some(HalfOp::CvtInt { signed: true }),
        "v_cvt_u16_f16" => Some(HalfOp::CvtInt { signed: false }),
        _ => None,
    }
}

/// Whether `name` belongs to the 16-bit / packed 16-bit family.
pub(super) fn is_half_op(name: &str) -> bool {
    half_op(name).is_some()
}

/// The f16 encodings of the inline float constants 240-248 (0.5, -0.5, 1.0,
/// -1.0, 2.0, -2.0, 4.0, -4.0, 1/(2*pi)): a 16-bit float operand reads the
/// constant at its own precision, not the f32 pattern's low half.
const F16_INLINE: [u32; 9] = [
    0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118,
];

/// The 16-bit pattern a constant operand gives a 16-bit source: an inline
/// integer is its two's-complement low half, an inline float its f16
/// encoding, and a literal its low half.
pub(super) fn half_constant(operand: &Operand) -> Option<u32> {
    match *operand {
        Operand::Const(code @ 128..=192) => Some(u32::from(code) - 128),
        Operand::Const(code @ 193..=208) => Some((-(i32::from(code) - 192)) as u32 & 0xFFFF),
        Operand::Const(code) if inline_float(code).is_some() => {
            Some(F16_INLINE[usize::from(code - 240)])
        }
        Operand::Literal(bits) => Some(bits & 0xFFFF),
        Operand::Scalar {
            code: crate::gfx10::NULL,
            ..
        } => Some(0),
        _ => None,
    }
}

/// Returns `Some(float_srcs)` if `op` is a VOP1/VOP2 16-bit op that supports
/// DPP16/DPP8 encoding, where `float_srcs` is the number of leading sources
/// that accept DPP16 float `abs`/`neg` modifiers (`0`, `1`, or `2`).
pub(super) fn half_dpp_float_srcs(op: HalfOp) -> Option<usize> {
    match op {
        HalfOp::F16 {
            op: F16Op::Add | F16Op::Sub | F16Op::SubRev | F16Op::Mul | F16Op::Min | F16Op::Max,
            packed: false,
        }
        | HalfOp::Fmac => Some(2),
        HalfOp::F16 {
            op: F16Op::Unary(_),
            packed: false,
        }
        | HalfOp::Rcp
        | HalfOp::Rsq
        | HalfOp::Ldexp
        | HalfOp::FrexpMant
        | HalfOp::FrexpExp
        | HalfOp::CvtNorm { .. }
        | HalfOp::CvtInt { .. } => Some(1),
        HalfOp::PkFmac | HalfOp::CvtF16 { .. } => Some(0),
        _ => None,
    }
}

/// Whether a family instruction carries a modifier its lowering does not
/// implement. Only called when [`is_half_op`] is true.
///
/// DPP16 and DPP8 are lowered on all 24 VOP1/VOP2 16-bit & packed-16-bit ops
/// (`half_dpp_float_srcs`), accepting DPP16 float `abs`/`neg` on float
/// sources while refusing DPP8 float modifiers, `opsel`, `clamp`, and `omod`.
/// SDWA is lowered on VOP1/VOP2 scalar 16-bit ops
/// (except `v_fmac_f16` and `v_pk_fmac_f16`), with `src_sel`/`sext`/`abs`/`neg`/
/// `clamp`/`omod`/`dst_sel`/`dst_unused` matching the RDNA2 ISA operand and
/// result types (refusing `omod` on `v_rcp_f16`/`v_rsq_f16` per ISA §6.3 because
/// output denormals are preserved). Within VOP3/VOP3P, only the bits of the
/// sources the op reads may be set, and each family accepts only the modifiers
/// its lowering applies: float `abs`/`neg` on float sources (VOP3) or
/// `neg`/`neg_hi` on packed float lanes (VOP3P), `clamp` and `omod` on Table 21
/// float results (`omod` refused on `v_fmac_f16`/`v_rcp_f16`/`v_rsq_f16`),
/// `clamp` as saturation on integer add/sub/mad and mixed 32x16 mad, and the
/// half selects of Table 21 and VOP3P 16-bit sources and destinations (refusing
/// `opsel` on VOP1/VOP2 opcodes `v_fmac_f16`/`v_rcp_f16`/`v_rsq_f16` per ISA
/// §6.2.5).
pub(super) fn half_unsupported_modifier(inst: &Inst) -> bool {
    let crate::gfx10::Fields::Valu(value) = &inst.fields else {
        return true;
    };
    let Some(op) = half_op(inst.name()) else {
        return true;
    };
    let n = op.sources();
    let within = |bits: u8, count: usize| u32::from(bits) >> count == 0;
    if let Some(dpp) = value.dpp {
        if !matches!(inst.machine.encoding, Encoding::Vop1 | Encoding::Vop2)
            || value.sdwa.is_some()
            || value.opsel != 0
            || value.opsel_hi != 0
            || value.neg_hi != 0
            || value.clamp
            || value.omod != 0
        {
            return true;
        }
        let Some(float_srcs) = half_dpp_float_srcs(op) else {
            return true;
        };
        let is_dpp8 = matches!(dpp, crate::gfx10::Dpp::Lanes { .. });
        let mod_bits = value.abs | value.neg;
        if is_dpp8 && mod_bits != 0 {
            return true;
        }
        return !within(mod_bits, float_srcs);
    }
    if let Some(sdwa) = value.sdwa {
        if !matches!(inst.machine.encoding, Encoding::Vop1 | Encoding::Vop2) {
            return true;
        }
        let (float_srcs, clamp_ok, omod_ok) = match op {
            HalfOp::F16 {
                op: F16Op::Unary(_),
                packed: false,
            }
            | HalfOp::Rcp
            | HalfOp::Rsq
            | HalfOp::FrexpMant => (n, true, false),
            HalfOp::Ldexp => (1, true, true),
            HalfOp::F16 { packed: false, .. } => (n, true, true),
            HalfOp::CvtF16 { .. } => (0, true, true),
            HalfOp::CvtInt { .. } | HalfOp::FrexpExp | HalfOp::CvtNorm { .. } => (1, false, false),
            _ => return true,
        };
        if value.opsel != 0 || value.opsel_hi != 0 || value.neg_hi != 0 {
            return true;
        }
        if sdwa.dst_sel > 6 || sdwa.dst_unused > 2 {
            return true;
        }
        if (0..n).any(|i| sdwa.src_sel[i] > 6) {
            return true;
        }
        if value
            .src
            .iter()
            .take(n)
            .any(|src| matches!(src, Operand::Literal(_)))
        {
            return true;
        }
        if !within(value.abs | value.neg | sdwa.sext, n) {
            return true;
        }
        if !within(value.abs | value.neg, float_srcs) {
            return true;
        }
        for i in 0..n {
            if (sdwa.sext >> i) & 1 != 0 && i < float_srcs {
                return true;
            }
        }
        return (value.clamp && !clamp_ok) || (value.omod != 0 && !omod_ok);
    }
    match inst.machine.encoding {
        Encoding::Vop3p => {
            // `opsel_hi` bits past the sources are don't-cares: assemblers
            // default them to 1. Packed ops have no `abs` or `omod` field.
            let (neg_ok, clamp_ok) = match op {
                HalfOp::F16 { packed: true, .. } | HalfOp::Mix { .. } => (true, true),
                HalfOp::Int {
                    op, packed: true, ..
                } => (false, matches!(op, IntOp::Add | IntOp::Sub | IntOp::Mad)),
                _ => return true,
            };
            if !within(value.opsel, n) || value.abs != 0 || value.omod != 0 {
                return true;
            }
            if !neg_ok && (value.neg != 0 || value.neg_hi != 0) {
                return true;
            }
            if !within(value.neg, n) || !within(value.neg_hi, n) {
                return true;
            }
            value.clamp && !clamp_ok
        }
        Encoding::Vop3 => {
            // (float sources that take abs/neg, opsel source bits, opsel[3],
            // clamp, omod)
            let (float_srcs, opsel_srcs, dst_half, clamp_ok, omod_ok) = match op {
                HalfOp::F16 {
                    op: F16Op::Unary(_),
                    packed: false,
                }
                | HalfOp::Fmac
                | HalfOp::Rcp
                | HalfOp::Rsq
                | HalfOp::FrexpMant => (n, 0, false, true, false),
                HalfOp::Ldexp => (1, 0, false, true, true),
                HalfOp::FrexpExp | HalfOp::CvtNorm { .. } => (1, 0, false, false, false),
                HalfOp::F16 { packed: false, .. } => (n, n, true, true, true),
                HalfOp::Int {
                    op, packed: false, ..
                } => (
                    0,
                    n,
                    true,
                    matches!(op, IntOp::Add | IntOp::Sub | IntOp::Mad),
                    false,
                ),
                HalfOp::MadU32 { .. } => (0, 2, false, true, false),
                HalfOp::CvtPk { .. } => (0, 0, false, false, false),
                HalfOp::PkNorm { f16, .. } => (2, if f16 { 2 } else { 0 }, false, false, false),
                HalfOp::CvtF16 { .. } => (0, 1, true, true, true),
                HalfOp::CvtInt { .. } => (1, 1, true, false, false),
                // `v_pk_fmac_f16` is a VOP2 opcode; its VOP3 form is only
                // accepted bare.
                HalfOp::PkFmac => (0, 0, false, false, false),
                _ => return true,
            };
            let source_sel = value.opsel & 7;
            if !within(source_sel, opsel_srcs) || (value.opsel & 8 != 0 && !dst_half) {
                return true;
            }
            if !within(value.abs | value.neg, float_srcs) {
                return true;
            }
            if value.neg_hi != 0 || value.opsel_hi != 0 {
                return true;
            }
            (value.clamp && !clamp_ok) || (value.omod != 0 && !omod_ok)
        }
        Encoding::Vop1 | Encoding::Vop2 => {
            let plain = matches!(
                op,
                HalfOp::F16 { packed: false, .. }
                    | HalfOp::Fmac
                    | HalfOp::FmaLit
                    | HalfOp::Ldexp
                    | HalfOp::FrexpMant
                    | HalfOp::FrexpExp
                    | HalfOp::CvtNorm { .. }
                    | HalfOp::Rcp
                    | HalfOp::Rsq
                    | HalfOp::PkFmac
                    | HalfOp::CvtF16 { .. }
                    | HalfOp::CvtInt { .. }
            );
            !plain
                || value.abs != 0
                || value.neg != 0
                || value.neg_hi != 0
                || value.opsel != 0
                || value.opsel_hi != 0
                || value.clamp
                || value.omod != 0
        }
        _ => true,
    }
}

/// The u32 constants every family lowering may use: the half masks and
/// shifts, the f16 sign/magnitude/NaN patterns, the signed 16-bit bounds,
/// the f32 bit-ordering masks of min/max/med3 and the clamp's bounds.
const HALF_U32S: [u32; 16] = [
    0xFFFF,
    0xFFFF_0000,
    16,
    15,
    0x7C00,
    0x7E00,
    0x7FFF,
    0xFFFF_8000,
    alu_spec::ABS_MASK,
    alu_spec::INF_BITS,
    alu_spec::SIGN_BIT,
    alu_spec::CANONICAL_QNAN,
    0x3F80_0000,
    0,
    1,
    u32::MAX,
];

/// The f32 constants: zero, the normalised-integer scales and bounds, the
/// rounding midpoint and the saturating conversions' bounds.
const HALF_F32S: [f32; 9] = [0.0, 0.5, 1.0, -1.0, 32767.0, 65535.0, -32768.0, 2.0, 4.0];

/// The u32 and f32 constants a family instruction's lowering uses. Only
/// called when [`is_half_op`] is true.
pub(super) fn half_literals(
    inst: &Inst,
    u32s: &mut Vec<u32>,
    f32s: &mut Vec<u32>,
    u64s: &mut Vec<u64>,
) {
    u32s.extend(HALF_U32S);
    f32s.extend(HALF_F32S.iter().map(|value| value.to_bits()));
    // The exact f16 <-> f32 conversions.
    u32s.extend(alu_spec::MIX_U32S);
    f32s.push(alu_spec::MIX_SUBNORMAL_SCALE);
    let (convert, _) = AluOp::F32ToF16 {
        rtz: false,
        pack: false,
    }
    .constants();
    u32s.extend(convert);
    match half_op(inst.name()) {
        Some(HalfOp::Rcp) => u32s.extend([
            0x3C00,
            10,
            0x3FF,
            1024,
            1 << 22,
            2048,
            0xFFFF_FFFE,
            29,
            27,
            28,
            2,
            3,
        ]),
        Some(HalfOp::Rsq) => u32s.extend([0x3C00, 0xFE00]),
        Some(HalfOp::Ldexp) => u32s.extend([
            0x0400,
            0x3C00,
            10,
            11,
            14,
            24,
            (-14i32) as u32,
            (-25i32) as u32,
            (-64i32) as u32,
            64,
        ]),
        Some(HalfOp::FrexpMant | HalfOp::FrexpExp) => {
            u32s.extend([0x0400, 0x3C00, 0x83FF, 0x3800, 10, 14, 23]);
        }
        Some(HalfOp::F16 {
            op: F16Op::Unary(unary),
            ..
        }) => {
            u32s.extend([0x8000, 0x3C00]);
            match unary {
                UnaryF16::Log => u32s.push(0xFC00),
                UnaryF16::Exp => f32s.extend([(-32.0f32).to_bits(), 32.0f32.to_bits()]),
                UnaryF16::Sin | UnaryF16::Cos => {
                    u32s.extend([2, 3]);
                    f32s.extend([4.0f32.to_bits(), core::f32::consts::FRAC_PI_2.to_bits()]);
                }
                _ => {}
            }
        }
        Some(HalfOp::MadU32 { signed }) if matches!(&inst.fields, crate::gfx10::Fields::Valu(v) if v.clamp) => {
            if signed {
                u64s.extend([0xFFFF_FFFF_8000_0000, 0x0000_0000_7FFF_FFFF]);
            } else {
                u64s.push(0x0000_0000_FFFF_FFFF);
            }
        }
        _ => {}
    }
    // A constant source: its 16-bit pattern (low half), the literal's high
    // half, and the whole pattern at both types for 32-bit sources.
    if let crate::gfx10::Fields::Valu(value) = &inst.fields {
        for source in &value.src {
            if let Some(half) = half_constant(source) {
                u32s.push(half);
            }
            if let Operand::Literal(bits) = source {
                u32s.push(bits >> 16);
            }
            if let Some(bits) = super::inline_bits(source) {
                u32s.push(bits);
                f32s.push(bits);
            }
        }
    }
}
