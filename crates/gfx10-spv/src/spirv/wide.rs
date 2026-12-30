//! The carry / 64-bit family: `v_{add,sub,subrev}_co[_ci]_u32` with a
//! per-lane carry mask, the 64-bit integer compares `v_cmp[x]_*_{i64,u64}`,
//! and the 64-bit scalar shifts, bit-field mask and bit scans.
//!
//! The vector forms stay in 32-bit arithmetic: a 64-bit compare orders the
//! `(hi, lo)` dword pairs (signed or unsigned high dword, unsigned low
//! dword), and a carry or borrow is the unsigned wrap of each 32-bit step. The
//! scalar shifts and `s_bfm_b64` use the module's 64-bit integer type (already
//! declared for physical addresses) with the amount masked to 6 bits, so no
//! shift is ever out of range. A bit scan of a wave mask (`exec`, `vcc` or a
//! saved mask pair) ballots the per-lane boolean first; an ordinary pair is
//! scanned dword by dword with 32-bit GLSL bit operations.
//!
//! This module holds the device-free classification the shared passes use;
//! the lowering is `emit_stage/wide.rs`.
use super::Ty;
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Reg};

/// The vector carry / borrow opcodes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum CarryOp {
    /// `S0 + S1 (+ cin)`.
    Add,
    /// `S0 - S1 (- bin)`.
    Sub,
    /// `S1 - S0 (- bin)`.
    SubRev,
}

/// A 64-bit integer compare predicate.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Cmp64 {
    False,
    Lt,
    Eq,
    Le,
    Gt,
    Ne,
    Ge,
    True,
}

/// The 64-bit scalar opcodes of this family.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Scalar64 {
    /// `s_lshl_b64` (196), `s_lshr_b64` (194), `s_ashr_i64` (195): the
    /// SPIR-V shift opcode.
    Shift(u32),
    /// `s_bfm_b64`.
    Bfm,
    /// `s_bfe_u64` (`signed: false`) and `s_bfe_i64` (`signed: true`).
    Bfe { signed: bool },
    /// `s_bcnt0_i32_b64`.
    Bcnt0,
    /// `s_bcnt1_i32_b64`.
    Bcnt1,
    /// `s_ff0_i32_b64`.
    Ff0,
    /// `s_ff1_i32_b64`.
    Ff1,
    /// `s_flbit_i32_b64` (`signed: false`) and `s_flbit_i32_i64`.
    Flbit { signed: bool },
    /// `s_bitreplicate_b64_b32`.
    BitReplicate,
    /// `s_quadmask_b64`.
    QuadMask,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum WideOp {
    Carry {
        op: CarryOp,
        carry_in: bool,
    },
    Cmp64 {
        pred: Cmp64,
        signed: bool,
        exec: bool,
    },
    Scalar(Scalar64),
    /// Vector 64-bit shift with the amount first: `v_lshlrev_b64` is
    /// `OP_SHIFT_LEFT_LOGICAL` (196), `v_lshrrev_b64`
    /// `OP_SHIFT_RIGHT_LOGICAL` (194), and `v_ashrrev_i64`
    /// `OP_SHIFT_RIGHT_ARITHMETIC` (195).
    VecShift64(u32),
    /// VOP3B `v_mad_u64_u32` (0x176) and `v_mad_i64_i32` (0x177):
    /// `{SDST, D.64} = 64(S0.32) * 64(S1.32) + S2.64`.
    Mad64 {
        signed: bool,
    },
}

pub(super) fn wide_op(name: &str) -> Option<WideOp> {
    let carry = |op, carry_in| Some(WideOp::Carry { op, carry_in });
    let scalar = |op| Some(WideOp::Scalar(op));
    match name {
        "v_add_co_u32" => return carry(CarryOp::Add, false),
        "v_sub_co_u32" => return carry(CarryOp::Sub, false),
        "v_subrev_co_u32" => return carry(CarryOp::SubRev, false),
        "v_add_co_ci_u32" => return carry(CarryOp::Add, true),
        "v_sub_co_ci_u32" => return carry(CarryOp::Sub, true),
        "v_subrev_co_ci_u32" => return carry(CarryOp::SubRev, true),
        "s_lshl_b64" => return scalar(Scalar64::Shift(196)),
        "s_lshr_b64" => return scalar(Scalar64::Shift(194)),
        "s_ashr_i64" => return scalar(Scalar64::Shift(195)),
        "s_bfm_b64" => return scalar(Scalar64::Bfm),
        "s_bfe_u64" => return scalar(Scalar64::Bfe { signed: false }),
        "s_bfe_i64" => return scalar(Scalar64::Bfe { signed: true }),
        "s_bcnt0_i32_b64" => return scalar(Scalar64::Bcnt0),
        "s_bcnt1_i32_b64" => return scalar(Scalar64::Bcnt1),
        "s_ff0_i32_b64" => return scalar(Scalar64::Ff0),
        "s_ff1_i32_b64" => return scalar(Scalar64::Ff1),
        "s_flbit_i32_b64" => return scalar(Scalar64::Flbit { signed: false }),
        "s_flbit_i32_i64" => return scalar(Scalar64::Flbit { signed: true }),
        "s_bitreplicate_b64_b32" => return scalar(Scalar64::BitReplicate),
        "s_quadmask_b64" => return scalar(Scalar64::QuadMask),
        "v_lshlrev_b64" => return Some(WideOp::VecShift64(196)),
        "v_lshrrev_b64" => return Some(WideOp::VecShift64(194)),
        "v_ashrrev_i64" => return Some(WideOp::VecShift64(195)),
        "v_mad_u64_u32" => return Some(WideOp::Mad64 { signed: false }),
        "v_mad_i64_i32" => return Some(WideOp::Mad64 { signed: true }),
        _ => {}
    }
    let (exec, rest) = if let Some(rest) = name.strip_prefix("v_cmpx_") {
        (true, rest)
    } else {
        (false, name.strip_prefix("v_cmp_")?)
    };
    let (pred, ty) = rest.split_once('_')?;
    let signed = match ty {
        "i64" => true,
        "u64" => false,
        _ => return None,
    };
    let pred = match pred {
        "f" => Cmp64::False,
        "lt" => Cmp64::Lt,
        "eq" => Cmp64::Eq,
        "le" => Cmp64::Le,
        "gt" => Cmp64::Gt,
        "ne" => Cmp64::Ne,
        "ge" => Cmp64::Ge,
        "t" => Cmp64::True,
        _ => return None,
    };
    Some(WideOp::Cmp64 { pred, signed, exec })
}

/// Whether `name` belongs to the carry / 64-bit family.
pub(super) fn is_wide_op(name: &str) -> bool {
    wide_op(name).is_some()
}

/// The 64-bit value of an inline integer constant (sign-extended to 64 bits,
/// as the ISA defines for 64-bit integer operands), as `(lo, hi)`. Float
/// inline constants and 32-bit literals have no single 64-bit integer
/// meaning here and are refused by the lowering.
pub(super) fn inline_int64(operand: &Operand) -> Option<(u32, u32)> {
    let lo = match *operand {
        Operand::Const(code @ 128..=192) => u32::from(code) - 128,
        Operand::Const(code @ 193..=208) => (-(i32::from(code) - 192)) as u32,
        Operand::Scalar {
            code: crate::gfx10::NULL,
            ..
        } => return Some((0, 0)),
        _ => return None,
    };
    Some((lo, ((lo as i32) >> 31) as u32))
}

/// Whether a family instruction carries a modifier its lowering does not
/// implement. VOP3B `v_{add,sub,subrev}_co[_ci]_u32` support `clamp`
/// (unsigned saturation preserving the true carry/borrow); VOP2
/// `v_{add,sub,subrev}_co_ci_u32` also support SDWA (`src_sel`/`sext`/
/// `dst_sel`/`dst_unused`/`clamp`); every other modifier and all modifiers on
/// the rest of the family are refused by name. VOP2 carry-in DPP with no invalid
/// modifiers falls through to `"valu dpp"`.
pub(super) fn wide_unsupported_modifier(inst: &Inst) -> bool {
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    let op = wide_op(inst.name());
    let clamp_ok = matches!(op, Some(WideOp::Carry { .. } | WideOp::Mad64 { .. }));
    let is_vop2_carry_in = matches!(op, Some(WideOp::Carry { carry_in: true, .. }))
        && inst.machine.encoding == crate::gfx10::Encoding::Vop2;
    if v.dpp.is_some() {
        // VOP2 carry-in DPP with no invalid modifiers routes to "valu dpp";
        // any invalid modifier or non-VOP2 DPP stays "valu modifier".
        return !is_vop2_carry_in
            || v.sdwa.is_some()
            || v.abs != 0
            || v.neg != 0
            || v.neg_hi != 0
            || v.opsel != 0
            || v.opsel_hi != 0
            || v.clamp
            || v.omod != 0;
    }
    if let Some(sdwa) = v.sdwa {
        if !is_vop2_carry_in {
            return true;
        }
        if v.abs != 0
            || v.neg != 0
            || v.neg_hi != 0
            || v.opsel != 0
            || v.opsel_hi != 0
            || v.omod != 0
        {
            return true;
        }
        if sdwa.dst_sel > 6 || sdwa.dst_unused > 2 || sdwa.src_sel[0] > 6 || sdwa.src_sel[1] > 6 {
            return true;
        }
        if sdwa.sext >> 2 != 0 {
            return true;
        }
        return v
            .src
            .iter()
            .take(2)
            .any(|s| matches!(s, Operand::Literal(_)));
    }
    v.abs != 0
        || v.neg != 0
        || v.neg_hi != 0
        || v.opsel != 0
        || v.opsel_hi != 0
        || (v.clamp && !clamp_ok)
        || v.omod != 0
}

/// The constants a family instruction's lowering uses, registered by the
/// literal pre-pass. Only called when [`is_wide_op`] is true.
pub(super) fn wide_literals(
    inst: &Inst,
    u32s: &mut Vec<u32>,
    _f32s: &mut Vec<u32>,
    u64s: &mut Vec<u64>,
) {
    let Some(op) = wide_op(inst.name()) else {
        return;
    };
    let sources = super::operands(inst);
    match op {
        WideOp::Carry { carry_in, .. } => {
            for source in sources.iter().take(2) {
                if let Some(bits) = super::inline_bits(source) {
                    u32s.push(bits);
                }
            }
            if carry_in && let Some(source) = sources.get(2) {
                if let Some((lo, hi)) = inline_int64(source) {
                    u32s.extend([lo, hi]);
                } else if let Some(bits) = super::inline_bits(source) {
                    u32s.push(bits);
                }
            }
        }
        WideOp::Cmp64 { .. } => {
            for source in sources.iter().take(2) {
                if let Some((lo, hi)) = inline_int64(source) {
                    u32s.extend([lo, hi]);
                }
            }
        }
        WideOp::Scalar(op) => {
            if let Some((lo, hi)) = sources.first().and_then(inline_int64) {
                u32s.extend([lo, hi]);
            }
            if let Some(bits) = sources.get(1).and_then(super::inline_bits) {
                u32s.push(bits);
            }
            match op {
                Scalar64::Shift(_) => {
                    u32s.push(63);
                    u64s.push(32);
                }
                Scalar64::Bfm => {
                    // The bfm's first operand is a 32-bit width.
                    if let Some(bits) = sources.first().and_then(super::inline_bits) {
                        u32s.push(bits);
                    }
                    u32s.push(63);
                    u64s.extend([1, 32]);
                }
                Scalar64::Bfe { .. } => {
                    u32s.extend([1, 16, 63, 64, 0x7F]);
                    u64s.extend([0, 32]);
                }
                Scalar64::Bcnt0 | Scalar64::Bcnt1 => {}
                Scalar64::Ff0 | Scalar64::Ff1 | Scalar64::Flbit { .. } => {
                    u32s.extend([31, 32, 63]);
                }
                Scalar64::BitReplicate => {
                    if let Some(bits) = sources.first().and_then(super::inline_bits) {
                        u32s.push(bits);
                    }
                    u32s.extend([
                        1,
                        2,
                        4,
                        8,
                        16,
                        0xFFFF,
                        0x00FF_00FF,
                        0x0F0F_0F0F,
                        0x3333_3333,
                        0x5555_5555,
                    ]);
                }
                Scalar64::QuadMask => {
                    u32s.extend([
                        1,
                        2,
                        3,
                        6,
                        8,
                        12,
                        0xFF,
                        0x1111_1111,
                        0x0303_0303,
                        0x000F_000F,
                    ]);
                }
            }
        }
        WideOp::VecShift64(_) => {
            if let Some(bits) = sources.first().and_then(super::inline_bits) {
                u32s.push(bits);
            }
            if let Some((lo, hi)) = sources.get(1).and_then(inline_int64) {
                u32s.extend([lo, hi]);
            }
            u32s.push(63);
            u64s.push(32);
        }
        WideOp::Mad64 { signed } => {
            for source in sources.iter().take(2) {
                if let Some(bits) = super::inline_bits(source) {
                    u32s.push(bits);
                }
            }
            if let Some((lo, hi)) = sources.get(2).and_then(inline_int64) {
                u32s.extend([lo, hi]);
            }
            u64s.push(32);
            if signed {
                u64s.push(0);
                if matches!(&inst.fields, Fields::Valu(v) if v.clamp) {
                    u64s.extend([0x8000_0000_0000_0000, 0x7FFF_FFFF_FFFF_FFFF]);
                }
            } else if matches!(&inst.fields, Fields::Valu(v) if v.clamp) {
                u64s.push(u64::MAX);
            }
        }
    }
}

/// The type a family instruction writes into `reg`: the carry or borrow
/// mask is one boolean per invocation, every data dword is `u32`.
pub(super) fn wide_result_type(name: &str, reg: Reg) -> Ty {
    match wide_op(name) {
        Some(WideOp::Carry { .. } | WideOp::Mad64 { .. }) if matches!(reg, Reg::S(_)) => Ty::Bool,
        Some(WideOp::Cmp64 { .. }) => Ty::Bool,
        Some(WideOp::Scalar(
            Scalar64::Shift(_) | Scalar64::Bfm | Scalar64::BitReplicate | Scalar64::QuadMask,
        )) if super::is_exec_reg(reg) => Ty::Bool,
        _ if reg == Reg::Scc => Ty::Bool,
        _ => Ty::U32,
    }
}

/// The bit-scan opcodes whose source may be a wave mask, which needs a
/// ballot (a wave decision) to read as a whole-wave value.
pub(super) fn is_mask_bitscan(name: &str) -> bool {
    matches!(
        wide_op(name),
        Some(WideOp::Scalar(
            Scalar64::Bcnt0
                | Scalar64::Bcnt1
                | Scalar64::Ff0
                | Scalar64::Ff1
                | Scalar64::Flbit { .. }
                | Scalar64::QuadMask
        ))
    )
}

/// The vector carry / borrow opcodes (and VOP3B 64-bit MADs), whose SDST is
/// a lane mask.
pub(super) fn is_carry_op(name: &str) -> bool {
    matches!(
        wide_op(name),
        Some(WideOp::Carry { .. } | WideOp::Mad64 { .. })
    )
}
