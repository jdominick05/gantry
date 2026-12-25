use super::exec::cur_exec_of_inst_wave64;
use super::{PcRelPlan, PcVal};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, Program, Reg, Value};

impl PcRelPlan {
    pub(in crate::spirv) fn validate_static_load(
        &self,
        program: &Program,
        lo: u32,
        hi: u32,
        imm: i32,
        dwords: usize,
    ) -> Result<usize, &'static str> {
        let base64 = (u64::from(hi) << 32) | u64::from(lo & !3);
        let addr64 = base64.wrapping_add(i64::from(imm & !3) as u64);
        let access = 4 * dwords as u64;
        let code_len = program.code.len() as u64;
        if addr64 < code_len {
            let start = addr64 as usize;
            let end = addr64.saturating_add(access).min(code_len) as usize;
            if self.overlaps_code(start, end) {
                return Err("rodata aliases code");
            }
        }
        if (addr64 as i64) < 0 || addr64.checked_add(access).is_none_or(|end| end > code_len) {
            return Err("rodata out of bounds");
        }
        Ok(addr64 as usize)
    }

    pub(in crate::spirv) fn resolve_dynamic_island(
        &self,
        exact_lo: Option<u32>,
        exact_hi: Option<u32>,
        base_delta: Option<i64>,
        island: Option<(u32, u32)>,
        imm: i32,
    ) -> Result<(u32, u32), &'static str> {
        if let (Some(lo), Some(hi)) = (exact_lo, exact_hi) {
            let base64 = (u64::from(hi) << 32) | u64::from(lo & !3);
            if let Ok(b32) = u32::try_from(base64)
                && let Some(isl) = self.island_of(b32)
            {
                return Ok(isl);
            }
            let addr64 = base64.wrapping_add(i64::from(imm & !3) as u64);
            if let Ok(a32) = u32::try_from(addr64) {
                if let Some(isl) = self.island_of(a32) {
                    return Ok(isl);
                }
                let a = a32 as usize;
                if self.overlaps_code(a, a.saturating_add(4)) {
                    return Err("rodata aliases code");
                }
            }
            if let Ok(b32) = u32::try_from(base64)
                && self.overlaps_code(b32 as usize, (b32 as usize).saturating_add(4))
            {
                return Err("rodata aliases code");
            }
            return Err("rodata out of bounds");
        }
        if let Some(hi) = exact_hi
            && hi != 0
        {
            return Err("rodata out of bounds");
        }
        if let Some(isl) = island {
            return Ok(isl);
        }
        if let Some(b) = base_delta
            && imm != 0
            && let Ok(a32) = u32::try_from(b + i64::from(imm))
            && let Some(isl) = self.island_of(a32)
        {
            return Ok(isl);
        }
        Err("rodata base not constant")
    }

    pub(in crate::spirv) fn smem_error(
        &self,
        program: &Program,
        inst: &Inst,
        base: u8,
        dwords: usize,
    ) -> &'static str {
        let lo = inst.read(Reg::S(base)).and_then(|v| self.get(v));
        let hi = inst.read(Reg::S(base + 1)).and_then(|v| self.get(v));
        match (lo, hi) {
            (
                Some(PcVal::PcLo {
                    exact_lo,
                    base_delta,
                    island,
                    ..
                }),
                Some(PcVal::PcHi {
                    exact_hi,
                    vsharp_flags: false,
                }),
            ) => {
                let Fields::Smem {
                    offset: imm,
                    soffset,
                    ..
                } = &inst.fields
                else {
                    return "pc pointer read as data";
                };
                let soffset_is_null =
                    matches!(soffset, Operand::Scalar { code, .. } if *code == NULL);
                if soffset_is_null && let (Some(lo), Some(hi)) = (exact_lo, exact_hi) {
                    match self.validate_static_load(program, lo, hi, *imm, dwords) {
                        Ok(_) => unreachable!("validated load missing from plan"),
                        Err(what) => what,
                    }
                } else {
                    match self.resolve_dynamic_island(
                        exact_lo,
                        exact_hi,
                        base_delta,
                        island,
                        *imm & !3,
                    ) {
                        Ok(_) => unreachable!("validated dynamic island missing from plan"),
                        Err(what) => what,
                    }
                }
            }
            (
                Some(PcVal::PcLo { .. }),
                Some(PcVal::PcHi {
                    vsharp_flags: true, ..
                }),
            ) => "pc pointer arithmetic",
            (Some(PcVal::PcLo { .. }), None) => "rodata base not constant",
            _ => "pc pointer read as data",
        }
    }

    pub(in crate::spirv) fn vsharp_error(&self, inst: &Inst, base: u8, imm: i32) -> &'static str {
        let lo = inst.read(Reg::S(base)).and_then(|v| self.get(v));
        let hi = inst.read(Reg::S(base + 1)).and_then(|v| self.get(v));
        match (lo, hi) {
            (
                Some(PcVal::PcLo {
                    exact_lo,
                    base_delta,
                    island,
                    ..
                }),
                Some(PcVal::PcHi { exact_hi, .. }),
            ) => match self.resolve_dynamic_island(exact_lo, exact_hi, base_delta, island, imm) {
                Ok(_) => unreachable!("validated vsharp island missing from plan"),
                Err(what) => what,
            },
            (Some(PcVal::PcLo { .. }), None) | (None, Some(PcVal::PcHi { .. })) => {
                "rodata base not constant"
            }
            _ => "pc pointer read as data",
        }
    }

    pub(in crate::spirv) fn global_error(&self, inst: &Inst, uses_exec: bool) -> &'static str {
        let Fields::Flat {
            addr,
            saddr: Some(Operand::Scalar { code: saddr, .. }),
            offset: imm,
            ..
        } = &inst.fields
        else {
            return "pc pointer read as data";
        };
        let (lo, hi, exec_ok) = if *saddr != NULL {
            (
                inst.read(Reg::S(*saddr)).and_then(|v| self.get(v)),
                inst.read(Reg::S(*saddr + 1)).and_then(|v| self.get(v)),
                true,
            )
        } else if let Some(Operand::Vector { reg, dwords: 2 }) = *addr {
            let lo_v = inst.read(Reg::V(reg));
            let hi_v = inst.read(Reg::V(reg + 1));
            let cur_exec = uses_exec
                .then(|| cur_exec_of_inst_wave64(self.wave64, inst))
                .flatten();
            let exec_match = |v: Option<Value>| {
                v.and_then(|val| self.vgpr_write_exec.get(&val).copied())
                    .is_none_or(|we| {
                        uses_exec && cur_exec.is_some_and(|ce| self.exec_dominates(we, ce))
                    })
            };
            (
                lo_v.and_then(|v| self.get(v)),
                hi_v.and_then(|v| self.get(v)),
                exec_match(lo_v) && exec_match(hi_v),
            )
        } else {
            return "pc pointer read as data";
        };
        if !exec_ok {
            return "rodata base not constant";
        }
        match (lo, hi) {
            (
                Some(PcVal::PcLo {
                    exact_lo,
                    base_delta,
                    island,
                    ..
                }),
                Some(PcVal::PcHi {
                    exact_hi,
                    vsharp_flags: false,
                }),
            ) => match self.resolve_dynamic_island(
                exact_lo,
                exact_hi,
                base_delta,
                island,
                i32::from(*imm),
            ) {
                Ok(_) => unreachable!("validated global island missing from plan"),
                Err(what) => what,
            },
            (
                Some(PcVal::PcLo { .. }),
                Some(PcVal::PcHi {
                    vsharp_flags: true, ..
                }),
            ) => "pc pointer arithmetic",
            (Some(PcVal::PcLo { .. }), None) | (None, Some(PcVal::PcHi { .. })) => {
                "rodata base not constant"
            }
            _ => "pc pointer read as data",
        }
    }
}
