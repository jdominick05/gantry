use super::exec::{
    ExecDom, ExecState, build_exec_dom, canon_exec, canon_exec_state, compute_exec_sub_of,
    compute_nonempty_exec, cur_exec_of_inst, exec_dominates_with,
};
use super::local_consts::{
    analyze_local_consts_and_low16_zero, compute_dead_pc_old_dst, const_operand, is_mask_op,
    is_ordinary_scalar_reg, is_ordinary_scalar_val, is_vgpr_pc_op, operand_any_pc, operand_pc_val,
    operand_value, scalar_val,
};
use super::{MAX_RODATA_DWORDS, PcRelPlan, PcVal, SmemPcLoad};
use crate::ShaderError;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use crate::spirv::alu_spec::Ty;
use crate::spirv::emit_stage::valu_plain_no_mods;
use crate::spirv::exec::UnlaunchedMaskState;
use crate::spirv::memory_helpers::{GlobalOp, MubufOp, parse_global};
use crate::spirv::typed_buffer::{mubuf_op, typed_access};
use crate::spirv::{is_exec_reg, is_vcc_reg, operands};
use std::collections::{HashMap, HashSet};

fn meet_pc(a: PcVal, b: PcVal) -> PcVal {
    match (a, b) {
        (PcVal::Top, x) | (x, PcVal::Top) => x,
        (
            PcVal::PcLo {
                exact_lo: ea,
                base_delta: ba,
                has_dyn: da,
                island: ia,
            },
            PcVal::PcLo {
                exact_lo: eb,
                base_delta: bb,
                has_dyn: db,
                island: ib,
            },
        ) => {
            let exact_lo = if ea == eb { ea } else { None };
            let base_delta = if ba == bb { ba } else { None };
            PcVal::PcLo {
                exact_lo,
                base_delta,
                has_dyn: da || db || exact_lo.is_none(),
                island: if ia == ib { ia } else { None },
            }
        }
        (
            PcVal::PcHi {
                exact_hi: ha,
                vsharp_flags: va,
            },
            PcVal::PcHi {
                exact_hi: hb,
                vsharp_flags: vb,
            },
        ) => PcVal::PcHi {
            exact_hi: if ha == hb { ha } else { None },
            vsharp_flags: va || vb,
        },
        _ => PcVal::Bottom,
    }
}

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

    pub(super) fn exec_dominates(&self, written: ExecState, cur: ExecState) -> bool {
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

    pub(super) fn island_of(&self, addr: u32) -> Option<(u32, u32)> {
        let idx = self.islands.partition_point(|&(lo, _)| lo <= addr);
        let (lo, hi) = idx
            .checked_sub(1)
            .and_then(|i| self.islands.get(i).copied())?;
        (addr >= lo && addr < hi).then_some((lo, hi))
    }

    pub(super) fn overlaps_code(&self, start: usize, end: usize) -> bool {
        if start >= end {
            return false;
        }
        let idx = self.code_intervals.partition_point(|&(cs, _)| cs < end);
        self.code_intervals[..idx].iter().any(|&(_, ce)| ce > start)
    }

    pub(in crate::spirv) fn build(
        program: &Program,
        const_u32: &HashMap<Value, u32>,
        types: &HashMap<Value, Ty>,
        entry_preheader: bool,
        uses_exec: bool,
        all_active: &HashSet<Value>,
        hi_all_active: &HashSet<Value>,
        unlaunched_masks: &UnlaunchedMaskState,
    ) -> Result<Self, ShaderError> {
        let has_getpc = program
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| i.name() == "s_getpc_b64");
        if !has_getpc {
            return Ok(Self::default());
        }

        let code_intervals = if !program.code_intervals.is_empty() {
            program.code_intervals.clone()
        } else {
            let mut raw_intervals: Vec<(usize, usize)> = program
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .map(|inst| {
                    let start = inst.machine.offset;
                    (start, start + 4 * inst.machine.words.len())
                })
                .collect();
            raw_intervals.sort_unstable();
            let mut merged: Vec<(usize, usize)> = Vec::new();
            for (start, end) in raw_intervals {
                if let Some(last) = merged.last_mut()
                    && start <= last.1
                {
                    last.1 = last.1.max(end);
                } else {
                    merged.push((start, end));
                }
            }
            merged
        };

        let code_len = program.code.len();
        let mut islands = Vec::new();
        let mut cursor = 0usize;
        for &(cs, ce) in &code_intervals {
            if cursor < cs
                && cs <= code_len
                && let (Ok(lo), Ok(hi)) = (u32::try_from(cursor), u32::try_from(cs))
            {
                islands.push((lo, hi));
            }
            cursor = cursor.max(ce);
        }
        if cursor < code_len
            && let (Ok(lo), Ok(hi)) = (u32::try_from(cursor), u32::try_from(code_len))
        {
            islands.push((lo, hi));
        }

        let mut exec_dom = build_exec_dom(program, uses_exec, entry_preheader);
        let nonempty_exec = compute_nonempty_exec(
            program,
            uses_exec,
            all_active,
            hi_all_active,
            &exec_dom.alias,
            unlaunched_masks,
        );
        let (local_const_u32, low16_zero) = analyze_local_consts_and_low16_zero(
            program,
            const_u32,
            types,
            entry_preheader,
            uses_exec,
            all_active,
            hi_all_active,
        );
        let const_u32 = &local_const_u32;

        let mut plan = Self {
            wave64: program.wave64,
            code_intervals,
            islands,
            values: HashMap::new(),
            mixed_phis: HashSet::new(),
            used_vgpr_pc: HashSet::new(),
            dead_pc_old_dst: HashMap::new(),
            disjoint_mixed_phis: HashMap::new(),
            vgpr_write_exec: HashMap::new(),
            exec_sub_of: HashMap::new(),
            exec_alias: exec_dom.alias.clone(),
            smem_loads: HashMap::new(),
            sbuf_loads: HashMap::new(),
            mubuf_loads: HashMap::new(),
            global_loads: HashMap::new(),
            rodata_span: None,
        };

        let mut state: HashMap<Value, PcVal> = HashMap::new();
        let mut scc_carry: HashMap<Value, Option<u32>> = HashMap::new();
        let mut vec_carry: HashMap<Value, Option<(u32, Option<ExecState>)>> = HashMap::new();
        let mut vgpr_exec: HashMap<Value, Option<ExecState>> = HashMap::new();

        for block in &program.blocks {
            for phi in &block.phis {
                state.insert(phi.value, PcVal::Top);
            }
            for inst in &block.insts {
                let name = inst.name();
                if name == "s_getpc_b64" {
                    if let [(Reg::S(d0), v0), (Reg::S(d1), v1)] = inst.writes.as_slice()
                        && !is_vcc_reg(Reg::S(*d0))
                        && !is_vcc_reg(Reg::S(*d1))
                        && is_ordinary_scalar_reg(Reg::S(*d0))
                        && is_ordinary_scalar_reg(Reg::S(*d1))
                        && let Ok(pc4) = u32::try_from(inst.machine.offset + 4)
                    {
                        state.insert(
                            *v0,
                            PcVal::PcLo {
                                exact_lo: Some(pc4),
                                base_delta: Some(i64::from(pc4)),
                                has_dyn: false,
                                island: plan.island_of(pc4),
                            },
                        );
                        state.insert(
                            *v1,
                            PcVal::PcHi {
                                exact_hi: Some(0),
                                vsharp_flags: false,
                            },
                        );
                    }
                    continue;
                }
                if matches!(
                    name,
                    "s_mov_b32"
                        | "s_mov_b64"
                        | "s_or_b32"
                        | "s_and_b32"
                        | "s_andn2_b32"
                        | "s_bitset0_b32"
                        | "s_bitset1_b32"
                        | "s_add_u32"
                        | "s_sub_u32"
                        | "s_addc_u32"
                        | "s_subb_u32"
                        | "s_add_i32"
                        | "s_sub_i32"
                        | "s_addk_i32"
                        | "s_lshl1_add_u32"
                        | "s_lshl2_add_u32"
                        | "s_lshl3_add_u32"
                        | "s_lshl4_add_u32"
                        | "s_cselect_b32"
                        | "s_cselect_b64"
                        | "v_readfirstlane_b32"
                ) {
                    if name == "v_readfirstlane_b32" && !valu_plain_no_mods(inst) {
                        continue;
                    }
                    for &(reg, val) in &inst.writes {
                        if is_ordinary_scalar_val(reg, val, types) {
                            state.insert(val, PcVal::Top);
                        }
                    }
                } else if is_vgpr_pc_op(name) && valu_plain_no_mods(inst) {
                    for &(reg, val) in &inst.writes {
                        if matches!(reg, Reg::V(_)) {
                            state.insert(val, PcVal::Top);
                        }
                    }
                }
            }
        }

        let state_of = |st: &HashMap<Value, PcVal>, val: Value| -> PcVal {
            st.get(&val).copied().unwrap_or(PcVal::Bottom)
        };

        let is_state_all_active = |es: ExecState| {
            all_active.contains(&es.lo) && es.hi.is_none_or(|h| hi_all_active.contains(&h))
        };
        let merge_vgpr_write = |inst: &Inst,
                                computed: PcVal,
                                src_exec: Option<ExecState>,
                                exec_dom: &mut ExecDom|
         -> (PcVal, Option<ExecState>) {
            let cur_exec = uses_exec
                .then(|| cur_exec_of_inst(program, inst))
                .flatten()
                .filter(|es| !is_state_all_active(*es));
            if let Some(se) = src_exec
                && !cur_exec.is_some_and(|ce| exec_dom.exec_dominates(se, ce))
            {
                return (PcVal::Bottom, None);
            }
            if matches!(computed, PcVal::Bottom) {
                return (PcVal::Bottom, None);
            }
            (computed, cur_exec)
        };

        let mut changed = true;
        while changed {
            changed = false;
            for (bi, block) in program.blocks.iter().enumerate() {
                for phi in &block.phis {
                    let mut next = PcVal::Top;
                    let mut phi_exec: Option<Option<ExecState>> = None;
                    let mut exec_conflict = false;
                    if entry_preheader
                        && bi == 0
                        && let Some((_, entry_arg)) =
                            program.inputs.iter().find(|(reg, _)| *reg == phi.reg)
                    {
                        let arg_pc = state_of(&state, *entry_arg);
                        next = meet_pc(next, arg_pc);
                        if matches!(arg_pc, PcVal::PcLo { .. } | PcVal::PcHi { .. }) {
                            let ae = vgpr_exec
                                .get(entry_arg)
                                .copied()
                                .flatten()
                                .map(|es| canon_exec_state(&exec_dom.alias, es));
                            match phi_exec {
                                None => phi_exec = Some(ae),
                                Some(prev) if prev == ae => {}
                                Some(_) => exec_conflict = true,
                            }
                        }
                    }
                    for &arg in &phi.args {
                        if arg != phi.value {
                            let arg_pc = state_of(&state, arg);
                            next = meet_pc(next, arg_pc);
                            if matches!(arg_pc, PcVal::PcLo { .. } | PcVal::PcHi { .. }) {
                                let ae = vgpr_exec
                                    .get(&arg)
                                    .copied()
                                    .flatten()
                                    .map(|es| canon_exec_state(&exec_dom.alias, es));
                                match phi_exec {
                                    None => phi_exec = Some(ae),
                                    Some(prev) if prev == ae => {}
                                    Some(_) => exec_conflict = true,
                                }
                            }
                        }
                    }
                    if exec_conflict {
                        next = PcVal::Bottom;
                        phi_exec = None;
                    }
                    let next_vgpr_exec = phi_exec.flatten();
                    if state_of(&state, phi.value) != next {
                        state.insert(phi.value, next);
                        changed = true;
                    }
                    if matches!(next, PcVal::PcLo { .. } | PcVal::PcHi { .. })
                        && vgpr_exec.get(&phi.value).copied().flatten() != next_vgpr_exec
                    {
                        vgpr_exec.insert(phi.value, next_vgpr_exec);
                        changed = true;
                    }
                }
                for inst in &block.insts {
                    let cur_exec_of = |inst: &Inst| -> Option<ExecState> {
                        uses_exec
                            .then(|| cur_exec_of_inst(program, inst))
                            .flatten()
                            .filter(|es| !is_state_all_active(*es))
                    };
                    let scalar_dst = |inst: &Inst| -> Option<Value> {
                        inst.writes
                            .iter()
                            .copied()
                            .find(|(r, _)| *r != Reg::Scc)
                            .filter(|&(r, v)| is_ordinary_scalar_val(r, v, types))
                            .map(|(_, v)| v)
                    };
                    let vgpr_dst = |inst: &Inst| -> Option<Value> {
                        valu_plain_no_mods(inst)
                            .then(|| {
                                inst.writes
                                    .iter()
                                    .find(|(r, _)| matches!(r, Reg::V(_)))
                                    .map(|&(_, v)| v)
                            })
                            .flatten()
                    };
                    let apply_vgpr = |inst: &Inst,
                                      dst_val: Value,
                                      computed: PcVal,
                                      src_exec: Option<ExecState>,
                                      state: &mut HashMap<Value, PcVal>,
                                      vgpr_exec: &mut HashMap<Value, Option<ExecState>>,
                                      exec_dom: &mut ExecDom,
                                      changed: &mut bool| {
                        let (next, next_exec) =
                            merge_vgpr_write(inst, computed, src_exec, exec_dom);
                        if state_of(state, dst_val) != next {
                            state.insert(dst_val, next);
                            *changed = true;
                        }
                        if vgpr_exec.get(&dst_val).copied().flatten() != next_exec {
                            vgpr_exec.insert(dst_val, next_exec);
                            *changed = true;
                        }
                    };
                    let set_scalar = |dst_val: Value,
                                      next: PcVal,
                                      state: &mut HashMap<Value, PcVal>,
                                      changed: &mut bool| {
                        if state_of(state, dst_val) != next {
                            state.insert(dst_val, next);
                            *changed = true;
                        }
                    };
                    let record_scc = |inst: &Inst,
                                      carry: Option<u32>,
                                      scc_carry: &mut HashMap<Value, Option<u32>>,
                                      changed: &mut bool| {
                        if let Some(&(_, scc_val)) =
                            inst.writes.iter().find(|(r, _)| *r == Reg::Scc)
                            && scc_carry.get(&scc_val).copied() != Some(carry)
                        {
                            scc_carry.insert(scc_val, carry);
                            *changed = true;
                        }
                    };
                    let name = inst.name();
                    match name {
                        "s_mov_b32" => {
                            let [(Reg::S(dst), dst_val)] = inst.writes.as_slice() else {
                                continue;
                            };
                            if !is_ordinary_scalar_val(Reg::S(*dst), *dst_val, types) {
                                continue;
                            }
                            let next = operands(inst)
                                .first()
                                .copied()
                                .and_then(|op| scalar_val(inst, op))
                                .map_or(PcVal::Bottom, |v| state_of(&state, v));
                            set_scalar(*dst_val, next, &mut state, &mut changed);
                        }
                        "s_mov_b64" | "s_cselect_b64" => {
                            let mut it =
                                inst.writes.iter().copied().filter(|(r, _)| *r != Reg::Scc);
                            let (Some((r0, d0)), Some((r1, d1)), None) =
                                (it.next(), it.next(), it.next())
                            else {
                                continue;
                            };
                            if !is_ordinary_scalar_val(r0, d0, types)
                                || !is_ordinary_scalar_val(r1, d1, types)
                            {
                                continue;
                            }
                            let sources = operands(inst);
                            let read_pair = |op: Operand| -> Option<(PcVal, PcVal)> {
                                if name == "s_cselect_b64" && is_mask_op(inst, op, types) {
                                    return None;
                                }
                                let Operand::Scalar { code, dwords: 2 } = op else {
                                    return None;
                                };
                                (code != NULL).then(|| {
                                    (
                                        inst.read(Reg::S(code))
                                            .map_or(PcVal::Bottom, |v| state_of(&state, v)),
                                        inst.read(Reg::S(code + 1))
                                            .map_or(PcVal::Bottom, |v| state_of(&state, v)),
                                    )
                                })
                            };
                            let (n0, n1) = if name == "s_mov_b64" {
                                sources
                                    .first()
                                    .copied()
                                    .and_then(read_pair)
                                    .unwrap_or((PcVal::Bottom, PcVal::Bottom))
                            } else if let (Some(a), Some(b)) = (
                                sources.first().copied().and_then(read_pair),
                                sources.get(1).copied().and_then(read_pair),
                            ) {
                                (meet_pc(a.0, b.0), meet_pc(a.1, b.1))
                            } else {
                                (PcVal::Bottom, PcVal::Bottom)
                            };
                            set_scalar(d0, n0, &mut state, &mut changed);
                            set_scalar(d1, n1, &mut state, &mut changed);
                        }
                        "s_or_b32" | "s_and_b32" | "s_andn2_b32" => {
                            let (Some(dst_val), sources) = (scalar_dst(inst), operands(inst))
                            else {
                                continue;
                            };
                            if sources.len() < 2 {
                                continue;
                            }
                            let step_flags = |hi: PcVal, other: Operand| -> PcVal {
                                let PcVal::PcHi {
                                    exact_hi,
                                    vsharp_flags: flags,
                                } = hi
                                else {
                                    return if matches!(hi, PcVal::Top) {
                                        PcVal::Top
                                    } else {
                                        PcVal::Bottom
                                    };
                                };
                                match name {
                                    "s_or_b32" => {
                                        if let Some(k) = const_operand(inst, other, const_u32) {
                                            if (k & 0xFFFF) != 0 {
                                                PcVal::Bottom
                                            } else if flags || (k >> 16) != 0 {
                                                PcVal::PcHi {
                                                    exact_hi: exact_hi.map(|h| h & 0xFFFF),
                                                    vsharp_flags: true,
                                                }
                                            } else {
                                                PcVal::PcHi {
                                                    exact_hi,
                                                    vsharp_flags: false,
                                                }
                                            }
                                        } else if !is_mask_op(inst, other, types)
                                            && scalar_val(inst, other)
                                                .is_some_and(|v| low16_zero.contains(&v))
                                        {
                                            PcVal::PcHi {
                                                exact_hi: exact_hi.map(|h| h & 0xFFFF),
                                                vsharp_flags: true,
                                            }
                                        } else {
                                            PcVal::Bottom
                                        }
                                    }
                                    "s_and_b32" => const_operand(inst, other, const_u32)
                                        .filter(|k| (k & 0xFFFF) == 0xFFFF)
                                        .map_or(PcVal::Bottom, |k| {
                                            let new_flags = flags && (k >> 16) != 0;
                                            PcVal::PcHi {
                                                exact_hi: if flags {
                                                    exact_hi.map(|h| h & 0xFFFF)
                                                } else {
                                                    exact_hi.map(|h| h & k)
                                                },
                                                vsharp_flags: new_flags,
                                            }
                                        }),
                                    _ => {
                                        if let Some(k) = const_operand(inst, other, const_u32) {
                                            if (k & 0xFFFF) != 0 {
                                                PcVal::Bottom
                                            } else {
                                                let new_flags = flags && (k >> 16) != 0xFFFF;
                                                PcVal::PcHi {
                                                    exact_hi: if flags {
                                                        exact_hi.map(|h| h & 0xFFFF)
                                                    } else {
                                                        exact_hi.map(|h| h & !k)
                                                    },
                                                    vsharp_flags: new_flags,
                                                }
                                            }
                                        } else if !is_mask_op(inst, other, types)
                                            && scalar_val(inst, other)
                                                .is_some_and(|v| low16_zero.contains(&v))
                                        {
                                            PcVal::PcHi {
                                                exact_hi: if flags {
                                                    exact_hi.map(|h| h & 0xFFFF)
                                                } else {
                                                    exact_hi.filter(|&h| (h >> 16) == 0)
                                                },
                                                vsharp_flags: flags,
                                            }
                                        } else {
                                            PcVal::Bottom
                                        }
                                    }
                                }
                            };
                            let (s0, s1) = (sources[0], sources[1]);
                            let p0 = scalar_val(inst, s0).map(|v| state_of(&state, v));
                            let p1 = scalar_val(inst, s1).map(|v| state_of(&state, v));
                            let next = match (p0, p1) {
                                (
                                    Some(hi @ (PcVal::Top | PcVal::PcHi { .. })),
                                    None | Some(PcVal::Bottom),
                                ) => step_flags(hi, s1),
                                (
                                    None | Some(PcVal::Bottom),
                                    Some(hi @ (PcVal::Top | PcVal::PcHi { .. })),
                                ) if name != "s_andn2_b32" => step_flags(hi, s0),
                                _ => PcVal::Bottom,
                            };
                            set_scalar(dst_val, next, &mut state, &mut changed);
                        }
                        "s_bitset0_b32" | "s_bitset1_b32" => {
                            let Some(dst_val) = scalar_dst(inst) else {
                                continue;
                            };
                            let Fields::Sop {
                                dst: Some(dst_op), ..
                            } = &inst.fields
                            else {
                                continue;
                            };
                            let Some(bit_op) = operands(inst).first().copied() else {
                                continue;
                            };
                            let old_pc = scalar_val(inst, *dst_op)
                                .map_or(PcVal::Bottom, |v| state_of(&state, v));
                            let bit_pc = scalar_val(inst, bit_op).map(|v| state_of(&state, v));
                            let next = match (old_pc, bit_pc) {
                                (PcVal::Top, None | Some(PcVal::Bottom)) => PcVal::Top,
                                (
                                    PcVal::PcHi {
                                        exact_hi,
                                        vsharp_flags,
                                    },
                                    None | Some(PcVal::Bottom),
                                ) if !is_mask_op(inst, bit_op, types) => {
                                    if let Some(bit) = const_operand(inst, bit_op, const_u32)
                                        && (bit & 31) >= 16
                                    {
                                        let new_flags = name == "s_bitset1_b32" || vsharp_flags;
                                        PcVal::PcHi {
                                            exact_hi: if vsharp_flags || name == "s_bitset1_b32" {
                                                exact_hi.map(|h| h & 0xFFFF)
                                            } else {
                                                exact_hi.map(|h| h & !(1u32 << (bit & 31)))
                                            },
                                            vsharp_flags: new_flags,
                                        }
                                    } else {
                                        PcVal::Bottom
                                    }
                                }
                                _ => PcVal::Bottom,
                            };
                            set_scalar(dst_val, next, &mut state, &mut changed);
                        }
                        "s_add_u32" | "s_sub_u32" => {
                            let (Some(dst_val), sources) = (scalar_dst(inst), operands(inst))
                            else {
                                continue;
                            };
                            if sources.len() < 2 {
                                continue;
                            }
                            let is_sub = name == "s_sub_u32";
                            let (s0, s1) = (sources[0], sources[1]);
                            let p0 = scalar_val(inst, s0).map(|v| state_of(&state, v));
                            let p1 = scalar_val(inst, s1).map(|v| state_of(&state, v));
                            let (next, carry) = match (p0, p1) {
                                (Some(PcVal::Top), _) | (_, Some(PcVal::Top)) => (PcVal::Top, None),
                                (Some(lo @ PcVal::PcLo { .. }), None | Some(PcVal::Bottom)) => {
                                    Self::step_lo(&plan, inst, s1, const_u32, lo, is_sub)
                                }
                                (None | Some(PcVal::Bottom), Some(lo @ PcVal::PcLo { .. }))
                                    if !is_sub =>
                                {
                                    Self::step_lo(&plan, inst, s0, const_u32, lo, false)
                                }
                                _ => (PcVal::Bottom, None),
                            };
                            set_scalar(dst_val, next, &mut state, &mut changed);
                            record_scc(inst, carry, &mut scc_carry, &mut changed);
                        }
                        "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32"
                        | "s_lshl4_add_u32" => {
                            let (Some(dst_val), sources) = (scalar_dst(inst), operands(inst))
                            else {
                                continue;
                            };
                            if sources.len() < 2 {
                                continue;
                            }
                            let shift = match name {
                                "s_lshl1_add_u32" => 1,
                                "s_lshl2_add_u32" => 2,
                                "s_lshl3_add_u32" => 3,
                                _ => 4,
                            };
                            let (s0, s1) = (sources[0], sources[1]);
                            let p0 = scalar_val(inst, s0).map(|v| state_of(&state, v));
                            let p1 = scalar_val(inst, s1).map(|v| state_of(&state, v));
                            let (next, carry) = match (p0, p1) {
                                (Some(PcVal::Top), _) | (_, Some(PcVal::Top)) => (PcVal::Top, None),
                                (None | Some(PcVal::Bottom), Some(lo @ PcVal::PcLo { .. }))
                                    if !is_mask_op(inst, s0, types) =>
                                {
                                    Self::step_lshl_add_lo(&plan, inst, s0, const_u32, lo, shift)
                                }
                                _ => (PcVal::Bottom, None),
                            };
                            set_scalar(dst_val, next, &mut state, &mut changed);
                            record_scc(inst, carry, &mut scc_carry, &mut changed);
                        }
                        "s_addc_u32" | "s_subb_u32" => {
                            let (Some(dst_val), sources) = (scalar_dst(inst), operands(inst))
                            else {
                                continue;
                            };
                            if sources.len() < 2 {
                                continue;
                            }
                            let is_sub = name == "s_subb_u32";
                            let (s0, s1) = (sources[0], sources[1]);
                            let p0 = scalar_val(inst, s0).map(|v| state_of(&state, v));
                            let p1 = scalar_val(inst, s1).map(|v| state_of(&state, v));
                            let carry_in = inst
                                .read(Reg::Scc)
                                .and_then(|s| scc_carry.get(&s).copied().flatten());
                            let next = match (p0, p1) {
                                (Some(PcVal::Top), _) | (_, Some(PcVal::Top)) => PcVal::Top,
                                (
                                    Some(PcVal::PcHi {
                                        exact_hi,
                                        vsharp_flags: false,
                                    }),
                                    None | Some(PcVal::Bottom),
                                ) => Self::step_hi(inst, s1, const_u32, exact_hi, carry_in, is_sub),
                                (
                                    None | Some(PcVal::Bottom),
                                    Some(PcVal::PcHi {
                                        exact_hi,
                                        vsharp_flags: false,
                                    }),
                                ) if !is_sub => {
                                    Self::step_hi(inst, s0, const_u32, exact_hi, carry_in, false)
                                }
                                _ => PcVal::Bottom,
                            };
                            set_scalar(dst_val, next, &mut state, &mut changed);
                        }
                        "s_add_i32" | "s_sub_i32" => {
                            let (Some(dst_val), sources) = (scalar_dst(inst), operands(inst))
                            else {
                                continue;
                            };
                            if sources.len() < 2 {
                                continue;
                            }
                            let is_sub = name == "s_sub_i32";
                            let (s0, s1) = (sources[0], sources[1]);
                            let p0 = scalar_val(inst, s0).map(|v| state_of(&state, v));
                            let p1 = scalar_val(inst, s1).map(|v| state_of(&state, v));
                            let next = match (p0, p1) {
                                (Some(PcVal::Top), _) | (_, Some(PcVal::Top)) => PcVal::Top,
                                (Some(lo @ PcVal::PcLo { .. }), None | Some(PcVal::Bottom)) => {
                                    Self::step_signed_op(&plan, inst, s1, const_u32, lo, is_sub)
                                }
                                (None | Some(PcVal::Bottom), Some(lo @ PcVal::PcLo { .. }))
                                    if !is_sub =>
                                {
                                    Self::step_signed_op(&plan, inst, s0, const_u32, lo, false)
                                }
                                _ => PcVal::Bottom,
                            };
                            set_scalar(dst_val, next, &mut state, &mut changed);
                        }
                        "s_addk_i32" => {
                            let Some(dst_val) = scalar_dst(inst) else {
                                continue;
                            };
                            let Fields::Sop {
                                dst: Some(dst_op),
                                imm: Some(imm),
                                ..
                            } = &inst.fields
                            else {
                                continue;
                            };
                            let old_pc = scalar_val(inst, *dst_op)
                                .map_or(PcVal::Bottom, |v| state_of(&state, v));
                            let next = match old_pc {
                                PcVal::Top => PcVal::Top,
                                lo @ PcVal::PcLo { .. } => {
                                    Self::step_signed_lo(&plan, lo, i64::from(*imm as i16))
                                }
                                _ => PcVal::Bottom,
                            };
                            set_scalar(dst_val, next, &mut state, &mut changed);
                        }
                        "s_cselect_b32" => {
                            let (Some(dst_val), sources) = (scalar_dst(inst), operands(inst))
                            else {
                                continue;
                            };
                            if sources.len() < 2 {
                                continue;
                            }
                            let read_pc = |op: Operand| {
                                scalar_val(inst, op)
                                    .filter(|_| !is_mask_op(inst, op, types))
                                    .map_or(PcVal::Bottom, |v| state_of(&state, v))
                            };
                            let next = meet_pc(read_pc(sources[0]), read_pc(sources[1]));
                            set_scalar(dst_val, next, &mut state, &mut changed);
                        }
                        "v_readfirstlane_b32" => {
                            if !valu_plain_no_mods(inst) {
                                continue;
                            }
                            let [(reg, dst_val)] = inst.writes.as_slice() else {
                                continue;
                            };
                            if !is_ordinary_scalar_val(*reg, *dst_val, types) {
                                continue;
                            }
                            let Some(src) = operands(inst).first().copied() else {
                                continue;
                            };
                            let cur_exec = cur_exec_of(inst);
                            let src_exec = operand_value(inst, src)
                                .and_then(|v| vgpr_exec.get(&v).copied().flatten());
                            let exec_ok = match (src_exec, cur_exec) {
                                (None, _) => true,
                                (Some(se), Some(ce)) => {
                                    exec_dom.exec_dominates(se, ce)
                                        && (is_state_all_active(ce)
                                            || nonempty_exec[bi]
                                                .contains(&canon_exec_state(&exec_dom.alias, ce)))
                                }
                                (Some(_), None) => false,
                            };
                            let next = if exec_ok
                                && !is_mask_op(inst, src, types)
                                && let Some(pc) = operand_pc_val(inst, src, &state)
                            {
                                pc
                            } else {
                                PcVal::Bottom
                            };
                            set_scalar(*dst_val, next, &mut state, &mut changed);
                        }
                        "v_mov_b32" => {
                            let (Some(dst_val), Some(src)) =
                                (vgpr_dst(inst), operands(inst).first().copied())
                            else {
                                continue;
                            };
                            let (computed, src_exec) = if !is_mask_op(inst, src, types)
                                && let Some(pc) = operand_pc_val(inst, src, &state)
                            {
                                (
                                    pc,
                                    operand_value(inst, src)
                                        .and_then(|v| vgpr_exec.get(&v).copied().flatten()),
                                )
                            } else {
                                (PcVal::Bottom, None)
                            };
                            apply_vgpr(
                                inst,
                                dst_val,
                                computed,
                                src_exec,
                                &mut state,
                                &mut vgpr_exec,
                                &mut exec_dom,
                                &mut changed,
                            );
                        }
                        "v_cndmask_b32" => {
                            let (Some(dst_val), sources) = (vgpr_dst(inst), operands(inst)) else {
                                continue;
                            };
                            if sources.len() < 3 {
                                continue;
                            }
                            let cur_exec = cur_exec_of(inst);
                            let mask_is_pc = operand_any_pc(inst, sources[2], &state);
                            let exec_ok = [sources[0], sources[1]]
                                .into_iter()
                                .filter_map(|op| {
                                    operand_value(inst, op)
                                        .and_then(|v| vgpr_exec.get(&v).copied().flatten())
                                })
                                .all(|se| {
                                    cur_exec.is_some_and(|ce| exec_dom.exec_dominates(se, ce))
                                });
                            let computed = if !mask_is_pc
                                && exec_ok
                                && !is_mask_op(inst, sources[0], types)
                                && !is_mask_op(inst, sources[1], types)
                                && let (Some(p0), Some(p1)) = (
                                    operand_pc_val(inst, sources[0], &state),
                                    operand_pc_val(inst, sources[1], &state),
                                ) {
                                meet_pc(p0, p1)
                            } else {
                                PcVal::Bottom
                            };
                            apply_vgpr(
                                inst,
                                dst_val,
                                computed,
                                None,
                                &mut state,
                                &mut vgpr_exec,
                                &mut exec_dom,
                                &mut changed,
                            );
                        }
                        "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" => {
                            let (Some(dst_val), sources) = (vgpr_dst(inst), operands(inst)) else {
                                continue;
                            };
                            if sources.len() < 2 {
                                continue;
                            }
                            let (s0, s1) = (sources[0], sources[1]);
                            let p0 = operand_pc_val(inst, s0, &state);
                            let p1 = operand_pc_val(inst, s1, &state);
                            let is_sub = name != "v_add_co_u32";
                            let is_rev = name == "v_subrev_co_u32";
                            let (computed, carry, src_exec) = match (p0, p1) {
                                (Some(PcVal::Top), _) | (_, Some(PcVal::Top)) => {
                                    (PcVal::Top, None, None)
                                }
                                (Some(lo @ PcVal::PcLo { .. }), None | Some(PcVal::Bottom))
                                    if !is_rev && !is_mask_op(inst, s1, types) =>
                                {
                                    let (pc, c) =
                                        Self::step_lo(&plan, inst, s1, const_u32, lo, is_sub);
                                    let se = operand_value(inst, s0)
                                        .and_then(|v| vgpr_exec.get(&v).copied().flatten());
                                    (pc, c, se)
                                }
                                (None | Some(PcVal::Bottom), Some(lo @ PcVal::PcLo { .. }))
                                    if (!is_sub || is_rev) && !is_mask_op(inst, s0, types) =>
                                {
                                    let (pc, c) =
                                        Self::step_lo(&plan, inst, s0, const_u32, lo, is_sub);
                                    let se = operand_value(inst, s1)
                                        .and_then(|v| vgpr_exec.get(&v).copied().flatten());
                                    (pc, c, se)
                                }
                                _ => (PcVal::Bottom, None, None),
                            };
                            apply_vgpr(
                                inst,
                                dst_val,
                                computed,
                                src_exec,
                                &mut state,
                                &mut vgpr_exec,
                                &mut exec_dom,
                                &mut changed,
                            );
                            let carry_rec = carry.map(|c| (c, cur_exec_of(inst)));
                            for &(reg, carry_val) in &inst.writes {
                                if matches!(reg, Reg::S(_))
                                    && reg != Reg::Scc
                                    && vec_carry.get(&carry_val).copied() != Some(carry_rec)
                                {
                                    vec_carry.insert(carry_val, carry_rec);
                                    changed = true;
                                }
                            }
                        }
                        "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => {
                            let (Some(dst_val), sources) = (vgpr_dst(inst), operands(inst)) else {
                                continue;
                            };
                            if sources.len() < 2 {
                                continue;
                            }
                            let (s0, s1) = (sources[0], sources[1]);
                            let p0 = operand_pc_val(inst, s0, &state);
                            let p1 = operand_pc_val(inst, s1, &state);
                            let is_sub = name != "v_add_co_ci_u32";
                            let is_rev = name == "v_subrev_co_ci_u32";
                            let cur_exec = cur_exec_of(inst);
                            let carry_is_pc = sources.get(2).copied().map_or_else(
                                || operand_any_pc(inst, Operand::Const(251), &state),
                                |c_op| operand_any_pc(inst, c_op, &state),
                            );
                            let read_carry = |v: Value| {
                                vec_carry
                                    .get(&v)
                                    .copied()
                                    .flatten()
                                    .filter(|&(_, carry_exec)| {
                                        carry_exec.is_none_or(|ce| {
                                            cur_exec.is_some_and(|e| exec_dom.exec_dominates(ce, e))
                                        })
                                    })
                                    .map(|(c, _)| c)
                            };
                            let carry_in = match sources.get(2).copied() {
                                Some(Operand::Scalar { code, .. }) if code != NULL => {
                                    inst.read(Reg::S(code)).and_then(read_carry)
                                }
                                Some(Operand::Const(251)) | None => {
                                    inst.read(Reg::S(crate::ir::VCC)).and_then(read_carry)
                                }
                                _ => None,
                            };
                            let (computed, src_exec) = if carry_is_pc {
                                (PcVal::Bottom, None)
                            } else {
                                match (p0, p1) {
                                    (Some(PcVal::Top), _) | (_, Some(PcVal::Top)) => {
                                        (PcVal::Top, None)
                                    }
                                    (
                                        Some(PcVal::PcHi {
                                            exact_hi,
                                            vsharp_flags: false,
                                        }),
                                        None | Some(PcVal::Bottom),
                                    ) if !is_rev && !is_mask_op(inst, s1, types) => (
                                        Self::step_hi(
                                            inst, s1, const_u32, exact_hi, carry_in, is_sub,
                                        ),
                                        operand_value(inst, s0)
                                            .and_then(|v| vgpr_exec.get(&v).copied().flatten()),
                                    ),
                                    (
                                        None | Some(PcVal::Bottom),
                                        Some(PcVal::PcHi {
                                            exact_hi,
                                            vsharp_flags: false,
                                        }),
                                    ) if (!is_sub || is_rev) && !is_mask_op(inst, s0, types) => (
                                        Self::step_hi(
                                            inst, s0, const_u32, exact_hi, carry_in, is_sub,
                                        ),
                                        operand_value(inst, s1)
                                            .and_then(|v| vgpr_exec.get(&v).copied().flatten()),
                                    ),
                                    _ => (PcVal::Bottom, None),
                                }
                            };
                            apply_vgpr(
                                inst,
                                dst_val,
                                computed,
                                src_exec,
                                &mut state,
                                &mut vgpr_exec,
                                &mut exec_dom,
                                &mut changed,
                            );
                        }
                        "v_add_nc_u32" | "v_sub_nc_u32" | "v_subrev_nc_u32" => {
                            let (Some(dst_val), sources) = (vgpr_dst(inst), operands(inst)) else {
                                continue;
                            };
                            if sources.len() < 2 {
                                continue;
                            }
                            let (s0, s1) = (sources[0], sources[1]);
                            let p0 = operand_pc_val(inst, s0, &state);
                            let p1 = operand_pc_val(inst, s1, &state);
                            let is_sub = name != "v_add_nc_u32";
                            let is_rev = name == "v_subrev_nc_u32";
                            let (computed, src_exec) = match (p0, p1) {
                                (Some(PcVal::Top), _) | (_, Some(PcVal::Top)) => (PcVal::Top, None),
                                (Some(lo @ PcVal::PcLo { .. }), None | Some(PcVal::Bottom))
                                    if !is_rev && !is_mask_op(inst, s1, types) =>
                                {
                                    (
                                        const_operand(inst, s1, const_u32)
                                            .map_or(PcVal::Bottom, |k| {
                                                Self::step_nc_lo(&plan, lo, k, is_sub)
                                            }),
                                        operand_value(inst, s0)
                                            .and_then(|v| vgpr_exec.get(&v).copied().flatten()),
                                    )
                                }
                                (None | Some(PcVal::Bottom), Some(lo @ PcVal::PcLo { .. }))
                                    if (!is_sub || is_rev) && !is_mask_op(inst, s0, types) =>
                                {
                                    (
                                        const_operand(inst, s0, const_u32)
                                            .map_or(PcVal::Bottom, |k| {
                                                Self::step_nc_lo(&plan, lo, k, is_sub)
                                            }),
                                        operand_value(inst, s1)
                                            .and_then(|v| vgpr_exec.get(&v).copied().flatten()),
                                    )
                                }
                                _ => (PcVal::Bottom, None),
                            };
                            apply_vgpr(
                                inst,
                                dst_val,
                                computed,
                                src_exec,
                                &mut state,
                                &mut vgpr_exec,
                                &mut exec_dom,
                                &mut changed,
                            );
                        }
                        "v_lshl_add_u32" => {
                            let (Some(dst_val), sources) = (vgpr_dst(inst), operands(inst)) else {
                                continue;
                            };
                            if sources.len() < 3 {
                                continue;
                            }
                            let p0 = operand_pc_val(inst, sources[0], &state);
                            let p1 = operand_pc_val(inst, sources[1], &state);
                            let p2 = operand_pc_val(inst, sources[2], &state);
                            let (computed, src_exec) = match (p0, p1, p2) {
                                (Some(PcVal::Top), _, _)
                                | (_, Some(PcVal::Top), _)
                                | (_, _, Some(PcVal::Top)) => (PcVal::Top, None),
                                (
                                    None | Some(PcVal::Bottom),
                                    None | Some(PcVal::Bottom),
                                    Some(lo @ PcVal::PcLo { .. }),
                                ) if !is_mask_op(inst, sources[0], types)
                                    && !is_mask_op(inst, sources[1], types) =>
                                {
                                    let pc = match (
                                        const_operand(inst, sources[0], const_u32),
                                        const_operand(inst, sources[1], const_u32),
                                    ) {
                                        (Some(c0), Some(c1)) => Self::step_nc_lo(
                                            &plan,
                                            lo,
                                            c0.wrapping_shl(c1 & 31),
                                            false,
                                        ),
                                        _ => PcVal::Bottom,
                                    };
                                    (
                                        pc,
                                        operand_value(inst, sources[2])
                                            .and_then(|v| vgpr_exec.get(&v).copied().flatten()),
                                    )
                                }
                                (
                                    Some(lo @ PcVal::PcLo { .. }),
                                    None | Some(PcVal::Bottom),
                                    None | Some(PcVal::Bottom),
                                ) if !is_mask_op(inst, sources[1], types)
                                    && !is_mask_op(inst, sources[2], types) =>
                                {
                                    let pc = match (
                                        const_operand(inst, sources[1], const_u32),
                                        const_operand(inst, sources[2], const_u32),
                                    ) {
                                        (Some(c1), Some(c2)) if (c1 & 31) == 0 => {
                                            Self::step_nc_lo(&plan, lo, c2, false)
                                        }
                                        _ => PcVal::Bottom,
                                    };
                                    (
                                        pc,
                                        operand_value(inst, sources[0])
                                            .and_then(|v| vgpr_exec.get(&v).copied().flatten()),
                                    )
                                }
                                _ => (PcVal::Bottom, None),
                            };
                            apply_vgpr(
                                inst,
                                dst_val,
                                computed,
                                src_exec,
                                &mut state,
                                &mut vgpr_exec,
                                &mut exec_dom,
                                &mut changed,
                            );
                        }
                        _ => {}
                    }
                }
            }
        }

        plan.values = state
            .into_iter()
            .filter(|&(_, v)| matches!(v, PcVal::PcLo { .. } | PcVal::PcHi { .. }))
            .collect();
        plan.vgpr_write_exec = vgpr_exec
            .into_iter()
            .filter_map(|(k, v)| v.filter(|_| plan.values.contains_key(&k)).map(|ev| (k, ev)))
            .collect();
        for es in plan.vgpr_write_exec.values() {
            let wl = canon_exec(&exec_dom.alias, es.lo);
            let defs = &exec_dom.defs;
            let alias = &exec_dom.alias;
            let def_block = &exec_dom.def_block;
            let dom = &exec_dom.dom;
            exec_dom
                .cache
                .entry(wl)
                .or_insert_with(|| compute_exec_sub_of(defs, alias, def_block, dom, wl));
            if let Some(wh) = es.hi {
                let whc = canon_exec(&exec_dom.alias, wh);
                exec_dom
                    .cache
                    .entry(whc)
                    .or_insert_with(|| compute_exec_sub_of(defs, alias, def_block, dom, whc));
            }
        }

        for (bi, block) in program.blocks.iter().enumerate() {
            for phi in &block.phis {
                if plan.values.contains_key(&phi.value) {
                    continue;
                }
                let entry_has_pc = entry_preheader
                    && bi == 0
                    && program
                        .inputs
                        .iter()
                        .any(|(reg, arg)| *reg == phi.reg && plan.values.contains_key(arg));
                if entry_has_pc || phi.args.iter().any(|arg| plan.values.contains_key(arg)) {
                    plan.mixed_phis.insert(phi.value);
                }
            }
        }

        // Track VGPR PcVals that actually reach a valid consumer (global_load
        // address or non-copy instruction that will emit a specific refusal), so
        // dead VGPR copies like `v_mov_b32 v0, s4; s_endpgm` refuse as
        // `"pc pointer read as data"`.
        let mut used_vgpr_pc = HashSet::new();
        for block in &program.blocks {
            for inst in &block.insts {
                let name = inst.name();
                if is_vgpr_pc_op(name)
                    && valu_plain_no_mods(inst)
                    && inst
                        .writes
                        .iter()
                        .any(|&(r, v)| matches!(r, Reg::V(_)) && plan.values.contains_key(&v))
                {
                    continue;
                }
                for &(reg, val) in &inst.reads {
                    if matches!(reg, Reg::V(_)) && plan.values.contains_key(&val) {
                        used_vgpr_pc.insert(val);
                    }
                }
            }
        }
        loop {
            let mut u_changed = false;
            for block in &program.blocks {
                for phi in &block.phis {
                    if matches!(phi.reg, Reg::V(_)) && used_vgpr_pc.contains(&phi.value) {
                        for &arg in &phi.args {
                            if plan.values.contains_key(&arg) {
                                u_changed |= used_vgpr_pc.insert(arg);
                            }
                        }
                    }
                }
                for inst in &block.insts {
                    let name = inst.name();
                    if is_vgpr_pc_op(name)
                        && valu_plain_no_mods(inst)
                        && let Some(&(_, dst_val)) =
                            inst.writes.iter().find(|(r, _)| matches!(r, Reg::V(_)))
                        && used_vgpr_pc.contains(&dst_val)
                    {
                        for &(reg, val) in &inst.reads {
                            if matches!(reg, Reg::V(_)) && plan.values.contains_key(&val) {
                                u_changed |= used_vgpr_pc.insert(val);
                            }
                        }
                    }
                }
            }
            if !u_changed {
                break;
            }
        }
        plan.used_vgpr_pc = used_vgpr_pc;

        let mut min_ilo = u32::MAX;
        let mut max_ihi = 0u32;
        let mut first_dyn_offset = None;
        let mut record_island = |isl: (u32, u32), offset: usize| {
            first_dyn_offset.get_or_insert(offset);
            min_ilo = min_ilo.min(isl.0);
            max_ihi = max_ihi.max(isl.1);
        };

        for (bi, block) in program.blocks.iter().enumerate() {
            for (ii, inst) in block.insts.iter().enumerate() {
                let name = inst.name();
                if let Some(dwords) = smem_load_dwords(name) {
                    if inst.writes.iter().any(|&(reg, _)| is_exec_reg(reg)) {
                        continue;
                    }
                    let Fields::Smem {
                        base,
                        offset: imm,
                        soffset,
                        ..
                    } = &inst.fields
                    else {
                        continue;
                    };
                    let Operand::Scalar { code: base, .. } = *base else {
                        continue;
                    };
                    let (Some(lo_val), Some(hi_val)) = (
                        inst.read(Reg::S(base)).and_then(|v| plan.get(v)),
                        inst.read(Reg::S(base + 1)).and_then(|v| plan.get(v)),
                    ) else {
                        continue;
                    };
                    let (
                        PcVal::PcLo {
                            exact_lo,
                            base_delta,
                            island,
                            ..
                        },
                        PcVal::PcHi {
                            exact_hi,
                            vsharp_flags: false,
                        },
                    ) = (lo_val, hi_val)
                    else {
                        continue;
                    };
                    let soffset_is_null =
                        matches!(soffset, Operand::Scalar { code, .. } if *code == NULL);
                    if soffset_is_null && let (Some(lo), Some(hi)) = (exact_lo, exact_hi) {
                        if let Ok(addr) = plan.validate_static_load(program, lo, hi, *imm, dwords) {
                            plan.smem_loads
                                .insert((bi, ii), SmemPcLoad::Static { addr, dwords });
                        }
                    } else if let Ok(isl) = plan.resolve_dynamic_island(
                        exact_lo,
                        exact_hi,
                        base_delta,
                        island,
                        *imm & !3,
                    ) {
                        record_island(isl, inst.machine.offset);
                        plan.smem_loads.insert(
                            (bi, ii),
                            SmemPcLoad::Dynamic {
                                island: isl,
                                dwords,
                                imm: *imm,
                            },
                        );
                    }
                } else if crate::spirv::buffer_load_dwords(name) != 0 {
                    if inst.writes.iter().any(|&(reg, _)| is_exec_reg(reg)) {
                        continue;
                    }
                    let Fields::Smem {
                        base, offset: imm, ..
                    } = &inst.fields
                    else {
                        continue;
                    };
                    let Operand::Scalar { code: base, .. } = *base else {
                        continue;
                    };
                    let (Some(lo_val), Some(hi_val)) = (
                        inst.read(Reg::S(base)).and_then(|v| plan.get(v)),
                        inst.read(Reg::S(base + 1)).and_then(|v| plan.get(v)),
                    ) else {
                        continue;
                    };
                    let (
                        PcVal::PcLo {
                            exact_lo,
                            base_delta,
                            island,
                            ..
                        },
                        PcVal::PcHi { exact_hi, .. },
                    ) = (lo_val, hi_val)
                    else {
                        continue;
                    };
                    if let Ok(isl) =
                        plan.resolve_dynamic_island(exact_lo, exact_hi, base_delta, island, *imm)
                    {
                        record_island(isl, inst.machine.offset);
                        plan.sbuf_loads.insert((bi, ii), isl);
                    }
                } else if let Some(op) = mubuf_op(inst)
                    && typed_access(inst).is_none()
                    && matches!(
                        op,
                        MubufOp::LoadDwords(_)
                            | MubufOp::LoadSubword(_)
                            | MubufOp::LoadSubwordD16 { .. }
                    )
                {
                    let Fields::Buffer {
                        rsrc: Operand::Scalar { code: rsrc, .. },
                        offset: imm,
                        lds: false,
                        tfe: false,
                        cache,
                        ..
                    } = &inst.fields
                    else {
                        continue;
                    };
                    if cache.slc {
                        continue;
                    }
                    let (Some(lo_val), Some(hi_val)) = (
                        inst.read(Reg::S(*rsrc)).and_then(|v| plan.get(v)),
                        inst.read(Reg::S(*rsrc + 1)).and_then(|v| plan.get(v)),
                    ) else {
                        continue;
                    };
                    let (
                        PcVal::PcLo {
                            exact_lo,
                            base_delta,
                            island,
                            ..
                        },
                        PcVal::PcHi { exact_hi, .. },
                    ) = (lo_val, hi_val)
                    else {
                        continue;
                    };
                    if let Ok(isl) = plan.resolve_dynamic_island(
                        exact_lo,
                        exact_hi,
                        base_delta,
                        island,
                        i32::from(*imm),
                    ) {
                        record_island(isl, inst.machine.offset);
                        plan.mubuf_loads.insert((bi, ii), isl);
                    }
                } else if let Some(op) = parse_global(name)
                    && matches!(op, GlobalOp::LoadDwords(_) | GlobalOp::LoadSubword(_))
                {
                    let Fields::Flat {
                        addr,
                        saddr: Some(Operand::Scalar { code: saddr, .. }),
                        offset: imm,
                        lds: false,
                        cache,
                        ..
                    } = &inst.fields
                    else {
                        continue;
                    };
                    if cache.slc {
                        continue;
                    }
                    let (pc_pair, exec_ok) = if *saddr != NULL {
                        let off_is_pc = matches!(
                            addr,
                            Some(Operand::Vector { reg, dwords }) if (0..*dwords).any(|k| {
                                inst.read(Reg::V(reg + k)).is_some_and(|v| plan.is_pc(v))
                            })
                        );
                        if off_is_pc {
                            continue;
                        }
                        (
                            (
                                inst.read(Reg::S(*saddr)).and_then(|v| plan.get(v)),
                                inst.read(Reg::S(*saddr + 1)).and_then(|v| plan.get(v)),
                            ),
                            true,
                        )
                    } else if let Some(Operand::Vector { reg, dwords: 2 }) = *addr {
                        let lo_v = inst.read(Reg::V(reg));
                        let hi_v = inst.read(Reg::V(reg + 1));
                        let cur_exec = uses_exec.then(|| cur_exec_of_inst(program, inst)).flatten();
                        let mut exec_match = |v: Option<Value>| {
                            v.and_then(|val| plan.vgpr_write_exec.get(&val).copied())
                                .is_none_or(|we| {
                                    uses_exec
                                        && cur_exec
                                            .is_some_and(|ce| exec_dom.exec_dominates(we, ce))
                                })
                        };
                        (
                            (
                                lo_v.and_then(|v| plan.get(v)),
                                hi_v.and_then(|v| plan.get(v)),
                            ),
                            exec_match(lo_v) && exec_match(hi_v),
                        )
                    } else {
                        continue;
                    };
                    if !exec_ok {
                        continue;
                    }
                    if let (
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
                    ) = pc_pair
                        && let Ok(isl) = plan.resolve_dynamic_island(
                            exact_lo,
                            exact_hi,
                            base_delta,
                            island,
                            i32::from(*imm),
                        )
                    {
                        record_island(isl, inst.machine.offset);
                        plan.global_loads.insert((bi, ii), isl);
                    }
                }
            }
        }
        if let Some(offset) = first_dyn_offset {
            let dwords = (max_ihi - min_ilo).div_ceil(4);
            if dwords > MAX_RODATA_DWORDS {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "rodata table too large",
                });
            }
            plan.rodata_span = Some((min_ilo, max_ihi));
        }

        let (dead_pc_old_dst, disjoint_mixed_phis) = compute_dead_pc_old_dst(
            program,
            types,
            uses_exec,
            all_active,
            hi_all_active,
            &nonempty_exec,
            &plan,
            &mut exec_dom,
        );
        plan.dead_pc_old_dst = dead_pc_old_dst;
        plan.disjoint_mixed_phis = disjoint_mixed_phis;
        plan.exec_sub_of = exec_dom.cache;

        Ok(plan)
    }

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

    fn step_lo(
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

    fn step_lshl_add_lo(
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

    fn step_hi(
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

    fn step_signed_lo(plan: &Self, lo: PcVal, delta: i64) -> PcVal {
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

    fn step_signed_op(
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

    fn step_nc_lo(plan: &Self, lo: PcVal, k: u32, is_sub: bool) -> PcVal {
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
