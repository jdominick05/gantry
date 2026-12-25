use super::super::local_consts::const_operand;
use super::super::{PcRelPlan, PcVal};
use crate::gfx10::Operand;
use crate::ir::{Inst, Value};
use std::collections::HashMap;

impl PcRelPlan {
    fn step_lo_delta(
        plan: &Self,
        lo: PcVal,
        k: u32,
        scaled64: Option<u64>,
        is_sub: bool,
    ) -> (PcVal, Option<u32>) {
        let PcVal::PcLo {
            exact_lo,
            base_delta,
            has_dyn,
            island,
        } = lo
        else {
            return (PcVal::Bottom, None);
        };
        let delta64 = scaled64.unwrap_or_else(|| u64::from(k));
        if !has_dyn && let Some(a) = exact_lo {
            let (new_lo, carry) = if is_sub {
                (a.wrapping_sub(k), u32::from(k > a))
            } else {
                let sum64 = u64::from(a) + delta64;
                (sum64 as u32, u32::from(sum64 >= (1u64 << 32)))
            };
            return (
                PcVal::PcLo {
                    exact_lo: Some(new_lo),
                    base_delta: Some(i64::from(new_lo)),
                    has_dyn: false,
                    island: plan.island_of(new_lo),
                },
                Some(carry),
            );
        }
        let (new_base, neg_adjust) = if delta64 <= i32::MAX as u64 {
            (
                base_delta.and_then(|b| {
                    if is_sub {
                        b.checked_sub(delta64 as i64)
                    } else {
                        b.checked_add(delta64 as i64)
                    }
                }),
                is_sub,
            )
        } else if !is_sub && scaled64.is_none() {
            // Two's-complement negative 32-bit addend (e.g. `s_add_u32 lo, lo, -4`
            // paired with `s_addc_u32 hi, hi, -1`).
            (
                base_delta.and_then(|b| b.checked_add(i64::from(k as i32))),
                true,
            )
        } else {
            (None, false)
        };
        let new_island = match new_base {
            Some(b) => u32::try_from(b)
                .ok()
                .and_then(|addr| plan.island_of(addr))
                .or_else(|| if neg_adjust { island } else { None }),
            None if base_delta.is_none() => island,
            None => None,
        };
        (
            PcVal::PcLo {
                exact_lo: None,
                base_delta: new_base,
                has_dyn: true,
                island: new_island,
            },
            None,
        )
    }

    pub(super) fn step_lo(
        plan: &Self,
        inst: &Inst,
        addend: Operand,
        const_u32: &HashMap<Value, u32>,
        lo: PcVal,
        is_sub: bool,
    ) -> (PcVal, Option<u32>) {
        let PcVal::PcLo {
            base_delta, island, ..
        } = lo
        else {
            return (PcVal::Bottom, None);
        };
        if let Some(k) = const_operand(inst, addend, const_u32) {
            return Self::step_lo_delta(plan, lo, k, None, is_sub);
        }
        let base_island = base_delta
            .and_then(|b| u32::try_from(b).ok())
            .and_then(|a| plan.island_of(a))
            .or(island);
        (
            PcVal::PcLo {
                exact_lo: None,
                base_delta,
                has_dyn: true,
                island: base_island,
            },
            None,
        )
    }

    pub(super) fn step_lshl_add_lo(
        plan: &Self,
        inst: &Inst,
        scaled: Operand,
        const_u32: &HashMap<Value, u32>,
        lo: PcVal,
        shift: u32,
    ) -> (PcVal, Option<u32>) {
        let PcVal::PcLo {
            base_delta, island, ..
        } = lo
        else {
            return (PcVal::Bottom, None);
        };
        if let Some(c) = const_operand(inst, scaled, const_u32) {
            let scaled64 = u64::from(c) << shift;
            return Self::step_lo_delta(plan, lo, scaled64 as u32, Some(scaled64), false);
        }
        let base_island = base_delta
            .and_then(|b| u32::try_from(b).ok())
            .and_then(|a| plan.island_of(a))
            .or(island);
        (
            PcVal::PcLo {
                exact_lo: None,
                base_delta,
                has_dyn: true,
                island: base_island,
            },
            None,
        )
    }

    pub(super) fn step_hi(
        inst: &Inst,
        addend: Operand,
        const_u32: &HashMap<Value, u32>,
        exact_hi: Option<u32>,
        carry_in: Option<u32>,
        is_sub: bool,
    ) -> PcVal {
        if let (Some(h), Some(k), Some(c)) =
            (exact_hi, const_operand(inst, addend, const_u32), carry_in)
        {
            let new_hi = if is_sub {
                h.wrapping_sub(k).wrapping_sub(c)
            } else {
                h.wrapping_add(k).wrapping_add(c)
            };
            PcVal::PcHi {
                exact_hi: Some(new_hi),
                vsharp_flags: false,
            }
        } else {
            PcVal::PcHi {
                exact_hi: None,
                vsharp_flags: false,
            }
        }
    }

    pub(super) fn step_signed_lo(plan: &Self, lo: PcVal, delta: i64) -> PcVal {
        let PcVal::PcLo {
            exact_lo,
            base_delta,
            has_dyn,
            island,
        } = lo
        else {
            return PcVal::Bottom;
        };
        if !has_dyn && let Some(a) = exact_lo {
            let sum = i64::from(a) + delta;
            if sum < 0 || sum > i64::from(u32::MAX) {
                return PcVal::Bottom;
            }
            let new_lo = sum as u32;
            return PcVal::PcLo {
                exact_lo: Some(new_lo),
                base_delta: Some(sum),
                has_dyn: false,
                island: plan.island_of(new_lo),
            };
        }
        if let Some(b) = base_delta {
            let sum = b + delta;
            if sum < 0 || sum > i64::from(u32::MAX) {
                return PcVal::Bottom;
            }
            return PcVal::PcLo {
                exact_lo: None,
                base_delta: Some(sum),
                has_dyn: true,
                island: plan.island_of(sum as u32),
            };
        }
        PcVal::PcLo {
            exact_lo: None,
            base_delta: None,
            has_dyn: true,
            island,
        }
    }

    pub(super) fn step_signed_op(
        plan: &Self,
        inst: &Inst,
        addend: Operand,
        const_u32: &HashMap<Value, u32>,
        lo: PcVal,
        is_sub: bool,
    ) -> PcVal {
        let Some(k) = const_operand(inst, addend, const_u32) else {
            return PcVal::Bottom;
        };
        let delta = i64::from(k as i32);
        Self::step_signed_lo(plan, lo, if is_sub { -delta } else { delta })
    }

    pub(super) fn step_nc_lo(plan: &Self, lo: PcVal, k: u32, is_sub: bool) -> PcVal {
        let PcVal::PcLo {
            exact_lo: Some(a),
            has_dyn: false,
            ..
        } = lo
        else {
            return PcVal::Bottom;
        };
        let new_lo = if is_sub {
            a.checked_sub(k)
        } else {
            a.checked_add(k)
        };
        let Some(new_lo) = new_lo else {
            return PcVal::Bottom;
        };
        PcVal::PcLo {
            exact_lo: Some(new_lo),
            base_delta: Some(i64::from(new_lo)),
            has_dyn: false,
            island: plan.island_of(new_lo),
        }
    }
}
