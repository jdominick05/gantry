//! Prefill seed matching and symbolic lane/DPP helpers.

use super::super::half_live::static_const_u32;
use super::super::inline_bits;
use super::analysis::{exec_reads, is_exec_mov, is_exec_not, last_exec_writes, pair_canon_eq};
use super::types::{ReduceInput, ReduceOp};
use crate::gfx10::{Dpp, Fields, NULL, Operand, Valu};
use crate::ir::{Inst, Program, Reg, Value};
use std::collections::HashMap;

pub(super) struct PrefillSeed {
    pub(super) prefill_start_ii: usize,
    pub(super) active_exec_lo: Value,
    pub(super) active_exec_hi: Option<Value>,
    pub(super) not_ii: usize,
    pub(super) v_acc_seed: Value,
    pub(super) v_x: Value,
    pub(super) id: u32,
    pub(super) exec_restored: bool,
    pub(super) exempt_exec: Vec<Value>,
}

/// Match `set.inactive`-style pre-fill immediately before `save_ii`:
/// - `not_ii`: `s_not_b{32,64} exec, exec`
/// - `mov_ii`: `v_mov_b32 v_acc, ID` (reads `old_dst = v_x`)
/// - optional `restore_ii = save_ii - 1`: `s_not_b{32,64} exec, exec` OR `s_mov_b{32,64} exec, s_active`
pub(super) fn match_prefill_before(
    program: &Program,
    block: &crate::ir::Block,
    save_ii: usize,
    const_u32: &HashMap<Value, u32>,
    canon: &HashMap<Value, Value>,
) -> Option<PrefillSeed> {
    if save_ii < 2 {
        return None;
    }
    let check_layout =
        |not_ii: usize, mov_ii: usize, restore_ii: Option<usize>| -> Option<PrefillSeed> {
            let not_inst = &block.insts[not_ii];
            if !is_exec_not(program, not_inst) {
                return None;
            }
            let (active_lo, active_hi) = exec_reads(program, not_inst)?;
            let mov_inst = &block.insts[mov_ii];
            if mov_inst.name() != "v_mov_b32" {
                return None;
            }
            let Fields::Valu(v) = &mov_inst.fields else {
                return None;
            };
            if !valu_has_no_mods(v) || v.dpp.is_some() || v.src.len() != 1 {
                return None;
            }
            let Some(Operand::Vector {
                reg: dst_reg,
                dwords: 1,
            }) = v.dst
            else {
                return None;
            };
            let id = static_const_u32(mov_inst, &v.src[0], const_u32, false)?;
            let v_x = mov_inst.read(Reg::V(dst_reg))?;
            let v_acc_seed = mov_inst.write(Reg::V(dst_reg))?;

            let mut exempt_exec = Vec::new();
            let (not_lo, not_hi) = last_exec_writes(not_inst);
            if let Some(lo) = not_lo {
                exempt_exec.push(lo);
            }
            if let Some(hi) = not_hi {
                exempt_exec.push(hi);
            }

            let exec_restored = if let Some(rii) = restore_ii {
                let r_inst = &block.insts[rii];
                if is_exec_not(program, r_inst) {
                    let (r_lo, r_hi) = last_exec_writes(r_inst);
                    if let Some(lo) = r_lo {
                        exempt_exec.push(lo);
                    }
                    if let Some(hi) = r_hi {
                        exempt_exec.push(hi);
                    }
                    true
                } else if let Some(src_pair) = is_exec_mov(program, r_inst) {
                    if !pair_canon_eq(canon, src_pair, (active_lo, active_hi)) {
                        return None;
                    }
                    let (r_lo, r_hi) = last_exec_writes(r_inst);
                    if let Some(lo) = r_lo {
                        exempt_exec.push(lo);
                    }
                    if let Some(hi) = r_hi {
                        exempt_exec.push(hi);
                    }
                    true
                } else {
                    return None;
                }
            } else {
                false
            };

            Some(PrefillSeed {
                prefill_start_ii: not_ii,
                active_exec_lo: active_lo,
                active_exec_hi: active_hi,
                not_ii,
                v_acc_seed,
                v_x,
                id,
                exec_restored,
                exempt_exec,
            })
        };

    if save_ii >= 3
        && let Some(p) = check_layout(save_ii - 3, save_ii - 2, Some(save_ii - 1))
    {
        return Some(p);
    }
    check_layout(save_ii - 2, save_ii - 1, None)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LaneSym {
    Poison,
    Const(u32),
    Bits {
        op: Option<ReduceOp>,
        input: ReduceInput,
        bits: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ScalarSym {
    Const(u32),
    Bits {
        op: Option<ReduceOp>,
        input: ReduceInput,
        bits: u64,
    },
}

#[derive(Clone, Copy)]
pub(super) struct LaneVec(pub(super) [LaneSym; 64]);

impl LaneVec {
    pub(super) fn poison() -> Self {
        Self([LaneSym::Poison; 64])
    }

    pub(super) fn splat(sym: LaneSym) -> Self {
        Self([sym; 64])
    }
}

pub(super) fn combine_lane_sym(a: LaneSym, b: LaneSym, op: ReduceOp) -> Option<LaneSym> {
    match (a, b) {
        (LaneSym::Poison, _) | (_, LaneSym::Poison) => None,
        (
            LaneSym::Bits {
                op: oa,
                input: ia,
                bits: ba,
            },
            LaneSym::Bits {
                op: ob,
                input: ib,
                bits: bb,
            },
        ) => {
            if ia == ib && (oa.is_none() || oa == Some(op)) && (ob.is_none() || ob == Some(op)) {
                Some(LaneSym::Bits {
                    op: Some(op),
                    input: ia,
                    bits: ba | bb,
                })
            } else {
                None
            }
        }
        (LaneSym::Bits { op: o, input, bits }, LaneSym::Const(c))
        | (LaneSym::Const(c), LaneSym::Bits { op: o, input, bits }) => {
            if (o.is_none() || o == Some(op)) && c == op.identity() {
                Some(LaneSym::Bits {
                    op: Some(op),
                    input,
                    bits,
                })
            } else {
                None
            }
        }
        (LaneSym::Const(c1), LaneSym::Const(c2)) => Some(LaneSym::Const(op.eval(c1, c2))),
    }
}

pub(super) fn lane_to_scalar(sym: LaneSym) -> Option<ScalarSym> {
    match sym {
        LaneSym::Poison => None,
        LaneSym::Const(c) => Some(ScalarSym::Const(c)),
        LaneSym::Bits { op, input, bits } => Some(ScalarSym::Bits { op, input, bits }),
    }
}

pub(super) fn scalar_to_lane(sym: ScalarSym) -> LaneSym {
    match sym {
        ScalarSym::Const(c) => LaneSym::Const(c),
        ScalarSym::Bits { op, input, bits } => LaneSym::Bits { op, input, bits },
    }
}

/// Exact DPP16 source lane index `0..width` for destination `lane` (`None` = OOB).
/// Supports RDNA2 DPP16 controls only (matching `emit_stage/wave.rs::dpp16`).
pub(super) fn dpp16_src_lane(ctrl: u16, lane: usize) -> Option<usize> {
    let row = lane & !15;
    let in_row = lane & 15;
    match ctrl {
        0x000..=0x0FF => {
            let q = lane & 3;
            let sel = usize::from((ctrl >> (2 * q)) & 3);
            Some((lane & !3) | sel)
        }
        0x101..=0x10F => {
            let n = usize::from(ctrl & 0xF);
            (in_row + n < 16).then_some(row | (in_row + n))
        }
        0x111..=0x11F => {
            let n = usize::from(ctrl & 0xF);
            (in_row >= n).then(|| row | (in_row - n))
        }
        0x121..=0x12F => {
            let n = usize::from(ctrl & 0xF);
            Some(row | ((in_row + 16 - n) & 15))
        }
        0x140 => Some(row | (in_row ^ 15)),
        0x141 => Some(row | (in_row ^ 7)),
        0x150..=0x15F => {
            let n = usize::from(ctrl & 0xF);
            Some(row | n)
        }
        0x160..=0x16F => {
            let n = usize::from(ctrl & 0xF);
            Some(row | (in_row ^ n))
        }
        _ => None,
    }
}

pub(super) fn dpp16_supported(ctrl: u16) -> bool {
    matches!(
        ctrl,
        0x000..=0x0FF | 0x101..=0x10F | 0x111..=0x11F | 0x121..=0x12F | 0x140..=0x141 | 0x150..=0x16F
    )
}

pub(super) fn apply_dpp_read(
    src_lanes: &LaneVec,
    old_dst: &LaneVec,
    dpp: Dpp,
    width: usize,
) -> Option<LaneVec> {
    let mut out = LaneVec::poison();
    match dpp {
        Dpp::Lanes { sel, .. } => {
            for l in 0..width {
                let sub = ((sel >> (3 * (l & 7))) & 7) as usize;
                let k = (l & !7) | sub;
                out.0[l] = src_lanes.0[k];
            }
            Some(out)
        }
        Dpp::Row {
            ctrl,
            row_mask,
            bank_mask,
            bound_ctrl,
            ..
        } => {
            if !dpp16_supported(ctrl) {
                return None;
            }
            for l in 0..width {
                let row = l >> 4;
                let bank = (l >> 2) & 3;
                let en = ((row_mask >> row) & 1 != 0) && ((bank_mask >> bank) & 1 != 0);
                if !en {
                    out.0[l] = old_dst.0[l];
                } else if let Some(k) = dpp16_src_lane(ctrl, l) {
                    out.0[l] = src_lanes.0[k];
                } else if bound_ctrl {
                    out.0[l] = LaneSym::Const(0);
                } else {
                    out.0[l] = old_dst.0[l];
                }
            }
            Some(out)
        }
    }
}

pub(super) fn static_permlane_sel(
    inst: &Inst,
    op: Operand,
    const_u32: &HashMap<Value, u32>,
    scalar_syms: &HashMap<Value, ScalarSym>,
) -> Option<u32> {
    match op {
        Operand::Scalar { code, .. } if code == NULL => Some(0),
        Operand::Scalar { code, dwords: 1 } => inst.read(Reg::S(code)).and_then(|v| {
            const_u32
                .get(&v)
                .copied()
                .or_else(|| match scalar_syms.get(&v) {
                    Some(&ScalarSym::Const(c)) => Some(c),
                    _ => None,
                })
        }),
        _ => inline_bits(&op),
    }
}

pub(super) fn valu_has_no_mods(v: &Valu) -> bool {
    v.sdwa.is_none()
        && v.abs == 0
        && v.neg == 0
        && v.neg_hi == 0
        && !v.clamp
        && v.omod == 0
        && v.opsel == 0
        && v.opsel_hi == 0
}

pub(super) fn is_nop_or_waitcnt(name: &str) -> bool {
    name == "s_nop" || name == "v_nop" || name.starts_with("s_waitcnt")
}
