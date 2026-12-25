//! Core helper-lane faithfulness state types (`HalfFaithful` and `HelperFaithful`).

use super::super::super::wqm::WqmState;
use super::super::exec_classes::last_write;
use crate::ir::{Program, Reg, Value};
use std::collections::{HashMap, HashSet};

/// Per-half helper-lane faithfulness bitmask (`LO = 1, HI = 2, FULL = 3`).
/// A value's half is faithful when EFEM's translation and RDNA 2 hardware
/// hold the exact same 16 bits on every lane of every launched 2x2 quad
/// (covered AND initial helper).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub(in crate::spirv) struct HalfFaithful(u8);

impl HalfFaithful {
    pub(in crate::spirv) const NONE: Self = Self(0);
    pub(in crate::spirv) const LO: Self = Self(1);
    pub(in crate::spirv) const HI: Self = Self(2);
    pub(in crate::spirv) const FULL: Self = Self(3);

    pub(in crate::spirv) fn contains(self, need: Self) -> bool {
        (self.0 & need.0) == need.0
    }

    pub(in crate::spirv) fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub(in crate::spirv) fn is_full(self) -> bool {
        self.0 == Self::FULL.0
    }

    pub(in crate::spirv) fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub(in crate::spirv) fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    pub(in crate::spirv) fn complement(self) -> Self {
        Self((!self.0) & Self::FULL.0)
    }

    pub(in crate::spirv) fn from_high(high: bool) -> Self {
        if high { Self::HI } else { Self::LO }
    }

    pub(in crate::spirv) fn from_lo_hi(lo: bool, hi: bool) -> Self {
        Self(u8::from(lo) | (u8::from(hi) << 1))
    }

    pub(in crate::spirv) fn from_half_mask(mask: super::super::super::half_live::HalfMask) -> Self {
        Self(mask.raw())
    }

    pub(in crate::spirv) fn to_half_mask(self) -> super::super::super::half_live::HalfMask {
        super::super::super::half_live::HalfMask::from_lo_hi(
            self.contains(Self::LO),
            self.contains(Self::HI),
        )
    }
}

/// Coupled helper-lane faithfulness state computed for `Stage::Fragment`:
/// - `values`: per-value globally faithful `HalfFaithful` bits (`LO`, `HI`, `FULL`);
/// - `masks`: boolean mask SSA values whose per-lane bit on all 4 quad lanes
///   (covered and initial helper) in EFEM matches hardware bit-for-bit;
/// - `scoped_lo` / `scoped_hi`: widest faithful mask `M` (when not globally
///   faithful) on which `v`'s LO / HI 16-bit half matches hardware bit-for-bit;
/// - `wqm_sources`: `LaneBool` `s_wqm` destination -> source mask (`src <= dst`).
#[derive(Clone, Debug, Default)]
pub(in crate::spirv) struct HelperFaithful {
    pub(in crate::spirv) values: HashMap<Value, HalfFaithful>,
    pub(in crate::spirv) masks: HashSet<Value>,
    pub(in crate::spirv) scoped_lo: HashMap<Value, Value>,
    pub(in crate::spirv) scoped_hi: HashMap<Value, Value>,
    pub(in crate::spirv) wqm_sources: HashMap<Value, Value>,
    pub(in crate::spirv) canonical_mask: HashMap<Value, Value>,
    pub(in crate::spirv) entry_exec_canon: Vec<Option<Value>>,
    /// Post-loop faithfulness grants from waterfall-loop partition invariants:
    /// `v_next -> (loop_blocks, scope_opt, halves)` valid outside `loop_blocks`.
    pub(in crate::spirv) waterfall_grants: HashMap<Value, (HashSet<usize>, Option<Value>, HalfFaithful)>,
}

impl HelperFaithful {
    pub(in crate::spirv) fn get(&self, value: Value) -> HalfFaithful {
        self.values
            .get(&value)
            .copied()
            .unwrap_or(HalfFaithful::NONE)
    }

    pub(in crate::spirv) fn get_at(&self, value: Value, bi: usize) -> HalfFaithful {
        let mut out = self.get(value);
        if let Some((loop_blocks, None, halves)) = self.waterfall_grants.get(&value)
            && !loop_blocks.contains(&bi)
        {
            out = out.union(*halves);
        }
        out
    }

    pub(in crate::spirv) fn has(&self, value: Value, need: HalfFaithful) -> bool {
        self.get(value).contains(need)
    }

    pub(in crate::spirv) fn has_at(&self, value: Value, need: HalfFaithful, bi: usize) -> bool {
        self.get_at(value, bi).contains(need)
    }

    pub(in crate::spirv) fn is_full(&self, value: Value) -> bool {
        self.get(value).is_full()
    }

    pub(in crate::spirv) fn is_full_at(&self, value: Value, bi: usize) -> bool {
        self.get_at(value, bi).is_full()
    }

    pub(in crate::spirv) fn is_mask(&self, value: Value) -> bool {
        self.masks.contains(&value)
    }

    pub(in crate::spirv) fn full_values(&self) -> HashSet<Value> {
        self.values
            .iter()
            .filter_map(|(&v, &bits)| bits.is_full().then_some(v))
            .collect()
    }

    pub(in crate::spirv) fn mask_sub_of(&self, x: Value, target: Value, wqm: &WqmState) -> bool {
        if wqm.sub_of(x, target) {
            return true;
        }
        let mut cur = target;
        for _ in 0..8 {
            let Some(&src) = self.wqm_sources.get(&cur) else {
                break;
            };
            if wqm.sub_of(x, src) {
                return true;
            }
            cur = src;
        }
        false
    }

    pub(in crate::spirv) fn scoped_of(&self, half: HalfFaithful, value: Value) -> Option<Value> {
        if half == HalfFaithful::LO {
            self.scoped_lo.get(&value).copied()
        } else if half == HalfFaithful::HI {
            self.scoped_hi.get(&value).copied()
        } else {
            None
        }
    }

    pub(in crate::spirv) fn waterfall_grant_scope(
        &self,
        half: HalfFaithful,
        value: Value,
        bi: usize,
    ) -> Option<Value> {
        if let Some((loop_blocks, Some(scope), halves)) = self.waterfall_grants.get(&value)
            && !loop_blocks.contains(&bi)
            && halves.contains(half)
        {
            return Some(*scope);
        }
        None
    }

    pub(in crate::spirv) fn scoped_of_at(
        &self,
        half: HalfFaithful,
        value: Value,
        bi: usize,
        wqm: &WqmState,
    ) -> Option<Value> {
        match (
            self.scoped_of(half, value),
            self.waterfall_grant_scope(half, value, bi),
        ) {
            (Some(s), Some(ws)) => {
                if self.mask_sub_of(s, ws, wqm) {
                    Some(ws)
                } else {
                    Some(s)
                }
            }
            (Some(s), None) => Some(s),
            (None, ws) => ws,
        }
    }

    pub(in crate::spirv) fn is_faithful_on(
        &self,
        value: Value,
        need: HalfFaithful,
        req_mask: Value,
        wqm: &WqmState,
    ) -> bool {
        let lo_ok = !need.contains(HalfFaithful::LO)
            || self.has(value, HalfFaithful::LO)
            || self
                .scoped_lo
                .get(&value)
                .is_some_and(|&scope_m| self.mask_sub_of(req_mask, scope_m, wqm));
        let hi_ok = !need.contains(HalfFaithful::HI)
            || self.has(value, HalfFaithful::HI)
            || self
                .scoped_hi
                .get(&value)
                .is_some_and(|&scope_m| self.mask_sub_of(req_mask, scope_m, wqm));
        lo_ok && hi_ok
    }

    pub(in crate::spirv) fn is_faithful_on_at(
        &self,
        value: Value,
        need: HalfFaithful,
        req_mask: Value,
        wqm: &WqmState,
        bi: usize,
    ) -> bool {
        let half_ok = |half: HalfFaithful| -> bool {
            !need.contains(half)
                || self.has_at(value, half, bi)
                || self
                    .scoped_of(half, value)
                    .is_some_and(|scope_m| self.mask_sub_of(req_mask, scope_m, wqm))
                || self
                    .waterfall_grant_scope(half, value, bi)
                    .is_some_and(|scope_m| self.mask_sub_of(req_mask, scope_m, wqm))
        };
        half_ok(HalfFaithful::LO) && half_ok(HalfFaithful::HI)
    }

    pub(in crate::spirv) fn faithful_halves_on(
        &self,
        value: Value,
        req_mask: Option<Value>,
        wqm: &WqmState,
    ) -> HalfFaithful {
        let mut out = self.get(value);
        if let Some(m) = req_mask {
            if !out.contains(HalfFaithful::LO)
                && self
                    .scoped_lo
                    .get(&value)
                    .is_some_and(|&s| self.mask_sub_of(m, s, wqm))
            {
                out = out.union(HalfFaithful::LO);
            }
            if !out.contains(HalfFaithful::HI)
                && self
                    .scoped_hi
                    .get(&value)
                    .is_some_and(|&s| self.mask_sub_of(m, s, wqm))
            {
                out = out.union(HalfFaithful::HI);
            }
        }
        out
    }

    pub(in crate::spirv) fn faithful_halves_on_at(
        &self,
        value: Value,
        req_mask: Option<Value>,
        wqm: &WqmState,
        bi: usize,
    ) -> HalfFaithful {
        let mut out = self.get_at(value, bi);
        if let Some(m) = req_mask {
            for half in [HalfFaithful::LO, HalfFaithful::HI] {
                if !out.contains(half)
                    && (self
                        .scoped_of(half, value)
                        .is_some_and(|s| self.mask_sub_of(m, s, wqm))
                        || self
                            .waterfall_grant_scope(half, value, bi)
                            .is_some_and(|s| self.mask_sub_of(m, s, wqm)))
                {
                    out = out.union(half);
                }
            }
        }
        out
    }

    pub(in crate::spirv) fn enclosing_quad_uniform_on(
        &self,
        value: Value,
        need: HalfFaithful,
        exec_mask: Value,
        wqm: &WqmState,
    ) -> bool {
        self.has(value, need)
            || wqm.quad_uniform.iter().any(|&q| {
                self.is_mask(q)
                    && self.mask_sub_of(exec_mask, q, wqm)
                    && self.is_faithful_on(value, need, q, wqm)
            })
    }

    pub(in crate::spirv) fn enclosing_quad_uniform_on_at(
        &self,
        value: Value,
        need: HalfFaithful,
        exec_mask: Value,
        wqm: &WqmState,
        bi: usize,
    ) -> bool {
        self.has_at(value, need, bi)
            || wqm.quad_uniform.iter().any(|&q| {
                self.is_mask(q)
                    && self.mask_sub_of(exec_mask, q, wqm)
                    && self.is_faithful_on_at(value, need, q, wqm, bi)
            })
    }

    pub(in crate::spirv::helper_lane) fn exec_scope_key(
        &self,
        program: &Program,
        wqm: &WqmState,
        raw_ev: Value,
    ) -> Value {
        let c = self.canonical_mask.get(&raw_ev).copied().unwrap_or(raw_ev);
        if !program.wave64 || wqm.sub_of(raw_ev, c) {
            c
        } else {
            raw_ev
        }
    }

    pub(in crate::spirv) fn exec_scope_at(
        &self,
        program: &Program,
        wqm: &WqmState,
        bi: usize,
        ii: usize,
    ) -> Option<Value> {
        let exec_lo = Reg::S(crate::ir::EXEC);
        let block = &program.blocks[bi];
        let raw = block.insts[ii]
            .read(exec_lo)
            .or_else(|| {
                block.insts[..ii]
                    .iter()
                    .rev()
                    .find_map(|prev| last_write(prev, exec_lo))
            })
            .or_else(|| {
                block
                    .phis
                    .iter()
                    .find(|p| p.reg == exec_lo)
                    .map(|p| p.value)
            });
        raw.map(|ev| self.exec_scope_key(program, wqm, ev))
            .or_else(|| self.entry_exec_canon.get(bi).copied().flatten())
    }
}
