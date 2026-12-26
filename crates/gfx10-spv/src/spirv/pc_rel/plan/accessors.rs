use super::super::exec::{ExecState, exec_dominates_with};
use super::super::{PcRelPlan, PcVal, SmemPcLoad};
use crate::gfx10::{NULL, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use crate::spirv::memory_helpers::{GlobalOp, MubufOp, parse_global};
use crate::spirv::typed_buffer::mubuf_op;
use std::collections::HashMap;

pub(in crate::spirv) fn smem_load_dwords(name: &str) -> Option<usize> {
    match name {
        "s_load_dword" => Some(1),
        "s_load_dwordx2" => Some(2),
        "s_load_dwordx4" => Some(4),
        "s_load_dwordx8" => Some(8),
        "s_load_dwordx16" => Some(16),
        _ => None,
    }
}

impl PcRelPlan {
    pub(in crate::spirv) fn is_empty(&self) -> bool {
        self.values.is_empty() && self.mixed_phis.is_empty()
    }

    pub(in crate::spirv) fn get(&self, value: Value) -> Option<PcVal> {
        self.values.get(&value).copied()
    }

    pub(in crate::spirv) fn is_pc(&self, value: Value) -> bool {
        self.values.contains_key(&value)
    }

    pub(in crate::spirv) fn is_mixed_phi(&self, value: Value) -> bool {
        self.mixed_phis.contains(&value)
    }

    pub(in crate::spirv) fn rodata_span(&self) -> Option<(u32, u32)> {
        self.rodata_span
    }

    pub(in crate::spirv) fn rodata_dwords(&self) -> u32 {
        match self.rodata_span {
            Some((lo, hi)) => (hi - lo).div_ceil(4),
            None => 0,
        }
    }

    pub(in crate::spirv) fn smem_load(&self, site: (usize, usize)) -> Option<&SmemPcLoad> {
        self.smem_loads.get(&site)
    }

    pub(in crate::spirv) fn sbuf_island(&self, site: (usize, usize)) -> Option<(u32, u32)> {
        self.sbuf_loads.get(&site).copied()
    }

    pub(in crate::spirv) fn mubuf_island(&self, site: (usize, usize)) -> Option<(u32, u32)> {
        self.mubuf_loads.get(&site).copied()
    }

    pub(in crate::spirv) fn global_island(&self, site: (usize, usize)) -> Option<(u32, u32)> {
        self.global_loads.get(&site).copied()
    }

    pub(in crate::spirv) fn is_rodata_mem_load(&self, site: (usize, usize)) -> bool {
        self.mubuf_loads.contains_key(&site) || self.global_loads.contains_key(&site)
    }

    pub(in crate::spirv) fn is_used_vgpr_pc(&self, value: Value) -> bool {
        self.used_vgpr_pc.contains(&value)
    }

    pub(in crate::spirv) fn is_guarded_rfl(&self, site: (usize, usize)) -> bool {
        self.guarded_rfl_sites.contains(&site)
    }

    pub(in crate::spirv) fn dead_pc_old_dst(&self) -> &HashMap<(usize, usize, u8), Option<Value>> {
        &self.dead_pc_old_dst
    }

    pub(in crate::spirv) fn dead_pc_old_dst_repl(
        &self,
        site: (usize, usize),
        reg: u8,
    ) -> Option<Option<Value>> {
        self.dead_pc_old_dst.get(&(site.0, site.1, reg)).copied()
    }

    pub(in crate::spirv) fn is_dead_pc_old_dst(&self, site: (usize, usize), reg: u8) -> bool {
        self.dead_pc_old_dst.contains_key(&(site.0, site.1, reg))
    }

    pub(in crate::spirv) fn disjoint_mixed_phis(&self) -> &HashMap<Value, HashMap<Value, Value>> {
        &self.disjoint_mixed_phis
    }

    pub(in crate::spirv) fn is_disjoint_mixed_phi(&self, value: Value) -> bool {
        self.disjoint_mixed_phis.contains_key(&value)
    }

    pub(in crate::spirv) fn mixed_phi_arg(&self, phi_value: Value, arg: Value) -> Value {
        self.disjoint_mixed_phis
            .get(&phi_value)
            .and_then(|m| m.get(&arg).copied())
            .unwrap_or(arg)
    }

    pub(in crate::spirv) fn all_pc_reads_dead_old_dst(
        &self,
        program: &Program,
        site: (usize, usize),
        inst: &Inst,
    ) -> bool {
        if self.dead_pc_old_dst.is_empty() {
            return false;
        }
        let op_reads = crate::ir::operand_reads(program, inst);
        inst.reads.iter().all(|&(reg, val)| {
            (!self.is_pc(val) && !self.is_mixed_phi(val))
                || matches!(
                    reg,
                    Reg::V(r) if !op_reads.contains(&reg) && self.is_dead_pc_old_dst(site, r)
                )
        })
    }

    pub(in crate::spirv::pc_rel) fn exec_dominates(&self, written: ExecState, cur: ExecState) -> bool {
        exec_dominates_with(&self.exec_sub_of, &self.exec_alias, written, cur)
    }

    pub(in crate::spirv) fn is_pc_smem_base(&self, inst: &Inst, base: u8) -> bool {
        if self.values.is_empty() {
            return false;
        }
        inst.read(Reg::S(base)).is_some_and(|v| self.is_pc(v))
            || inst.read(Reg::S(base + 1)).is_some_and(|v| self.is_pc(v))
    }

    pub(in crate::spirv) fn is_pc_global_addr(&self, inst: &Inst, saddr: u8, addr: Option<&Operand>) -> bool {
        if self.values.is_empty() {
            return false;
        }
        if saddr != NULL {
            self.is_pc_smem_base(inst, saddr)
        } else {
            matches!(addr, Some(Operand::Vector { reg, dwords }) if (0..*dwords).any(|i| {
                inst.read(Reg::V(reg + i)).is_some_and(|v| self.is_pc(v))
            }))
        }
    }

    /// Collect all `u32` and `u64` constants required by `s_getpc_b64`, static
    /// folded `.rodata` loads, and dynamic `.rodata` bounds/table emission.
    pub(in crate::spirv) fn collect_literals(
        &self,
        program: &Program,
        u32_bits: &mut Vec<u32>,
        u64_bits: &mut Vec<u64>,
    ) {
        if self.is_empty() {
            return;
        }
        for block in &program.blocks {
            for inst in &block.insts {
                if inst.name() == "s_getpc_b64"
                    && let Ok(pc4) = u32::try_from(inst.machine.offset + 4)
                {
                    u32_bits.push(pc4);
                }
            }
        }
        for load in self.smem_loads.values() {
            match *load {
                SmemPcLoad::Static { addr, dwords } => {
                    for i in 0..dwords {
                        let off = addr + 4 * i;
                        let word = u32::from_le_bytes(
                            program.code[off..off + 4]
                                .try_into()
                                .expect("validated rodata dword"),
                        );
                        u32_bits.push(word);
                    }
                }
                SmemPcLoad::Dynamic {
                    island: (ilo, ihi),
                    dwords,
                    imm,
                } => {
                    u64_bits.push(u64::from(ilo));
                    u64_bits.push(u64::from(ihi));
                    let aligned_imm = imm & !3;
                    if aligned_imm != 0 {
                        u64_bits.push(i64::from(aligned_imm) as u64);
                    }
                    for i in 0..dwords {
                        u64_bits.push(4 * i as u64);
                        u64_bits.push(4 * i as u64 + 4);
                    }
                }
            }
        }
        for &(ilo, ihi) in self.sbuf_loads.values() {
            u64_bits.extend([u64::from(ilo), u64::from(ihi), 4]);
            u32_bits.push(4);
        }
        for (&(bi, ii), &(ilo, ihi)) in &self.mubuf_loads {
            u64_bits.extend([u64::from(ilo), u64::from(ihi), 4]);
            u32_bits.push(4);
            let inst = &program.blocks[bi].insts[ii];
            if let Some(MubufOp::LoadSubword(k) | MubufOp::LoadSubwordD16 { kind: k, .. }) =
                mubuf_op(inst)
            {
                u32_bits.extend([0, 1, 3, 8, 16, 24, 0xFF, 0xFFFF]);
                u64_bits.extend([u64::from(k.bytes()), 0xFFFF_FFFF_FFFF_FFFC]);
            }
        }
        for (&(bi, ii), &(ilo, ihi)) in &self.global_loads {
            u64_bits.extend([u64::from(ilo), u64::from(ihi), 4]);
            u32_bits.push(4);
            let inst = &program.blocks[bi].insts[ii];
            if let Some(GlobalOp::LoadSubword(k)) = parse_global(inst.name()) {
                u32_bits.extend([0, 1, 3, 8, 16, 24, 0xFF, 0xFFFF]);
                u64_bits.extend([u64::from(k.bytes()), 0xFFFF_FFFF_FFFF_FFFC]);
            }
        }
        if let Some((min_ilo, max_ihi)) = self.rodata_span {
            u32_bits.push((max_ihi - min_ilo).div_ceil(4));
            u32_bits.extend(self.rodata_words(program));
            u64_bits.push(2);
            u64_bits.push(u64::from(min_ilo));
        }
    }

    /// The `u32` words covering the trimmed dynamic `.rodata` span
    /// `[min_ilo, max_ihi)`, zeroing any bytes belonging to decoded
    /// instruction intervals between separate islands.
    pub(in crate::spirv) fn rodata_words(&self, program: &Program) -> Vec<u32> {
        let Some((min_ilo, max_ihi)) = self.rodata_span else {
            return Vec::new();
        };
        let dwords = (max_ihi - min_ilo).div_ceil(4) as usize;
        let code_len = program.code.len();
        let mut words = Vec::with_capacity(dwords);
        for i in 0..dwords {
            let byte_off = min_ilo as usize + 4 * i;
            let end = (byte_off + 4).min(max_ihi as usize).min(code_len);
            if self.overlaps_code(byte_off, end) {
                words.push(0);
            } else {
                let mut raw = [0u8; 4];
                for (k, dst) in raw.iter_mut().enumerate() {
                    let pos = byte_off + k;
                    if pos < end {
                        *dst = program.code[pos];
                    }
                }
                words.push(u32::from_le_bytes(raw));
            }
        }
        words
    }

    pub(in crate::spirv::pc_rel) fn island_of(&self, addr: u32) -> Option<(u32, u32)> {
        let idx = self.islands.partition_point(|&(lo, _)| lo <= addr);
        let (lo, hi) = idx
            .checked_sub(1)
            .and_then(|i| self.islands.get(i).copied())?;
        (addr >= lo && addr < hi).then_some((lo, hi))
    }

    pub(in crate::spirv::pc_rel) fn overlaps_code(&self, start: usize, end: usize) -> bool {
        if start >= end {
            return false;
        }
        let idx = self.code_intervals.partition_point(|&(cs, _)| cs < end);
        self.code_intervals[..idx].iter().any(|&(_, ce)| ce > start)
    }
}
