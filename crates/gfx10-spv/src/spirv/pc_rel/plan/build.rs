use super::super::exec::{
    ExecDom, ExecState, build_exec_dom, canon_exec, canon_exec_state, compute_exec_sub_of,
    compute_nonempty_exec, cur_exec_of_inst,
};
use super::super::local_consts::{
    analyze_local_consts_and_low16_zero, compute_dead_pc_old_dst, const_operand, is_mask_op,
    is_ordinary_scalar_reg, is_ordinary_scalar_val, is_vgpr_pc_op, operand_any_pc, operand_pc_val,
    operand_value, scalar_val,
};
use super::super::{MAX_RODATA_DWORDS, PcRelPlan, PcVal, SmemPcLoad};
use super::smem_load_dwords;
use crate::ShaderError;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, M0, Program, Reg, Value};
use crate::spirv::alu_spec::Ty;
use crate::spirv::emit_stage::valu_plain_no_mods;
use crate::spirv::exec::{ExecKnownNonZero, UnlaunchedMaskState};
use crate::spirv::memory_helpers::{GlobalOp, MubufOp, parse_global};
use crate::spirv::typed_buffer::{mubuf_op, typed_access};
use crate::spirv::{is_exec_reg, is_vcc_reg, operands};
use std::collections::{HashMap, HashSet, VecDeque};

fn strip_exact(pc: PcVal) -> PcVal {
    match pc {
        PcVal::PcLo {
            base_delta, island, ..
        } => PcVal::PcLo {
            exact_lo: None,
            base_delta,
            has_dyn: true,
            island,
        },
        PcVal::PcHi { vsharp_flags, .. } => PcVal::PcHi {
            exact_hi: None,
            vsharp_flags,
        },
        other => other,
    }
}

fn is_dynamic_pc_val(pc: PcVal) -> bool {
    matches!(
        pc,
        PcVal::PcLo {
            exact_lo: None,
            has_dyn: true,
            ..
        } | PcVal::PcHi { exact_hi: None, .. }
    )
}

fn is_scalar_pc_prop_op(name: &str) -> bool {
    matches!(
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
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum GuardedUseKind {
    Pc,
    PcCarry,
    LoadedData,
}

#[allow(clippy::too_many_arguments)]
fn validate_guarded_rfl_site(
    program: &Program,
    types: &HashMap<Value, Ty>,
    plan: &PcRelPlan,
    state: &HashMap<Value, PcVal>,
    vgpr_exec: &HashMap<Value, Option<ExecState>>,
    inst_uses: &HashMap<Value, Vec<(usize, usize, Reg)>>,
    phi_uses: &HashMap<Value, Vec<(usize, usize)>>,
    exec_dom: &mut ExecDom,
    uses_exec: bool,
    rfl_dst: Value,
    ce: ExecState,
) -> bool {
    if !uses_exec {
        return false;
    }
    let Some(dst_pc) = state.get(&rfl_dst).copied() else {
        return false;
    };
    if !is_dynamic_pc_val(dst_pc) {
        return false;
    }
    let exec_ok = |uinst: &Inst, exec_dom: &mut ExecDom| -> bool {
        cur_exec_of_inst(program, uinst).is_some_and(|ue| exec_dom.exec_dominates(ce, ue))
    };
    let check_island_pair = |lo_val: Option<PcVal>, hi_val: Option<PcVal>, imm: i32| -> bool {
        let (
            Some(PcVal::PcLo {
                exact_lo,
                base_delta,
                island,
                ..
            }),
            Some(PcVal::PcHi {
                exact_hi,
                vsharp_flags,
            }),
        ) = (lo_val, hi_val)
        else {
            return false;
        };
        !vsharp_flags
            && plan
                .resolve_dynamic_island(exact_lo, exact_hi, base_delta, island, imm)
                .is_ok()
    };
    let mut queue = VecDeque::new();
    let mut seen = HashSet::new();
    let mut saw_obs_sink = false;
    seen.insert((rfl_dst, GuardedUseKind::Pc));
    queue.push_back((rfl_dst, GuardedUseKind::Pc));

    while let Some((v, kind)) = queue.pop_front() {
        if let Some(pus) = phi_uses.get(&v) {
            for &(phi_bi, phi_idx) in pus {
                let phi = &program.blocks[phi_bi].phis[phi_idx];
                if is_exec_reg(phi.reg)
                    || is_vcc_reg(phi.reg)
                    || phi.reg == Reg::Scc
                    || phi.reg == Reg::S(M0)
                {
                    return false;
                }
                if types.get(&phi.value).copied().unwrap_or(Ty::U32) == Ty::Bool {
                    return false;
                }
                match kind {
                    GuardedUseKind::PcCarry => return false,
                    GuardedUseKind::Pc => {
                        let Some(ppc) = state.get(&phi.value).copied() else {
                            return false;
                        };
                        if !is_dynamic_pc_val(ppc) {
                            return false;
                        }
                        if matches!(phi.reg, Reg::V(_)) {
                            let Some(pe) = vgpr_exec.get(&phi.value).copied().flatten() else {
                                return false;
                            };
                            if !exec_dom.exec_dominates(ce, pe) {
                                return false;
                            }
                        }
                        if seen.insert((phi.value, GuardedUseKind::Pc)) {
                            queue.push_back((phi.value, GuardedUseKind::Pc));
                        }
                    }
                    GuardedUseKind::LoadedData => {
                        if seen.insert((phi.value, GuardedUseKind::LoadedData)) {
                            queue.push_back((phi.value, GuardedUseKind::LoadedData));
                        }
                    }
                }
            }
        }
        let Some(ius) = inst_uses.get(&v) else {
            continue;
        };
        for &(ubi, uii, ureg) in ius {
            let uinst = &program.blocks[ubi].insts[uii];
            let uname = uinst.name();
            if uname == "s_setpc_b64"
                || uname == "v_writelane_b32"
                || uname.starts_with("s_cbranch_")
                || uinst
                    .writes
                    .iter()
                    .any(|&(r, _)| is_exec_reg(r) || r == Reg::S(M0))
            {
                return false;
            }
            match kind {
                GuardedUseKind::PcCarry => {
                    if ureg != Reg::Scc
                        || !matches!(uname, "s_addc_u32" | "s_subb_u32")
                        || uinst.writes.iter().any(|&(r, _)| r == Reg::S(M0))
                    {
                        return false;
                    }
                    let Some(&(_, dst_val)) = uinst.writes.iter().find(|(r, _)| *r != Reg::Scc)
                    else {
                        return false;
                    };
                    if !matches!(
                        state.get(&dst_val).copied(),
                        Some(PcVal::PcHi { exact_hi: None, .. })
                    ) {
                        return false;
                    }
                    if seen.insert((dst_val, GuardedUseKind::Pc)) {
                        queue.push_back((dst_val, GuardedUseKind::Pc));
                    }
                }
                GuardedUseKind::Pc => {
                    if is_exec_reg(ureg) || is_vcc_reg(ureg) || ureg == Reg::Scc || ureg == Reg::S(M0)
                    {
                        return false;
                    }
                    if is_scalar_pc_prop_op(uname) {
                        let v_is_lo = matches!(state.get(&v).copied(), Some(PcVal::PcLo { .. }));
                        let same_kind = |pc: PcVal| {
                            if v_is_lo {
                                matches!(pc, PcVal::PcLo { .. })
                            } else {
                                matches!(pc, PcVal::PcHi { .. })
                            }
                        };
                        let writes_dyn_same = uinst
                            .writes
                            .iter()
                            .filter(|(r, _)| *r != Reg::Scc)
                            .any(|&(_, wv)| {
                                state
                                    .get(&wv)
                                    .copied()
                                    .is_some_and(|wpc| same_kind(wpc) && is_dynamic_pc_val(wpc))
                            });
                        if !writes_dyn_same {
                            return false;
                        }
                        for &(wr, wv) in &uinst.writes {
                            if wr == Reg::Scc {
                                if seen.insert((wv, GuardedUseKind::PcCarry)) {
                                    queue.push_back((wv, GuardedUseKind::PcCarry));
                                }
                            } else if let Some(wpc) = state.get(&wv).copied()
                                && same_kind(wpc)
                            {
                                if !is_dynamic_pc_val(wpc) {
                                    return false;
                                }
                                if seen.insert((wv, GuardedUseKind::Pc)) {
                                    queue.push_back((wv, GuardedUseKind::Pc));
                                }
                            }
                        }
                    } else if is_vgpr_pc_op(uname) && valu_plain_no_mods(uinst) {
                        if !exec_ok(uinst, exec_dom) {
                            return false;
                        }
                        let Some(&(_, dst_val)) =
                            uinst.writes.iter().find(|(r, _)| matches!(r, Reg::V(_)))
                        else {
                            return false;
                        };
                        if !state
                            .get(&dst_val)
                            .copied()
                            .is_some_and(is_dynamic_pc_val)
                        {
                            return false;
                        }
                        if seen.insert((dst_val, GuardedUseKind::Pc)) {
                            queue.push_back((dst_val, GuardedUseKind::Pc));
                        }
                    } else if uname == "v_readfirstlane_b32" && valu_plain_no_mods(uinst) {
                        if !exec_ok(uinst, exec_dom) {
                            return false;
                        }
                        let [(wr, wv)] = uinst.writes.as_slice() else {
                            return false;
                        };
                        if !is_ordinary_scalar_val(*wr, *wv, types)
                            || !state.get(wv).copied().is_some_and(is_dynamic_pc_val)
                        {
                            return false;
                        }
                        if seen.insert((*wv, GuardedUseKind::Pc)) {
                            queue.push_back((*wv, GuardedUseKind::Pc));
                        }
                    } else if smem_load_dwords(uname).is_some() {
                        let Fields::Smem {
                            base: Operand::Scalar { code: base, .. },
                            offset: imm,
                            ..
                        } = &uinst.fields
                        else {
                            return false;
                        };
                        if ureg != Reg::S(*base) && ureg != Reg::S(*base + 1) {
                            return false;
                        }
                        let lo_val = uinst.read(Reg::S(*base)).and_then(|val| state.get(&val).copied());
                        let hi_val = uinst
                            .read(Reg::S(*base + 1))
                            .and_then(|val| state.get(&val).copied());
                        if !matches!(
                            lo_val,
                            Some(PcVal::PcLo {
                                exact_lo: None,
                                has_dyn: true,
                                ..
                            })
                        ) && !matches!(hi_val, Some(PcVal::PcHi { exact_hi: None, .. }))
                        {
                            return false;
                        }
                        if !check_island_pair(lo_val, hi_val, *imm & !3) {
                            return false;
                        }
                        for &(_, wv) in &uinst.writes {
                            if seen.insert((wv, GuardedUseKind::LoadedData)) {
                                queue.push_back((wv, GuardedUseKind::LoadedData));
                            }
                        }
                    } else if crate::spirv::buffer_load_dwords(uname) != 0 {
                        let Fields::Smem {
                            base: Operand::Scalar { code: base, .. },
                            offset: imm,
                            ..
                        } = &uinst.fields
                        else {
                            return false;
                        };
                        if ureg != Reg::S(*base) && ureg != Reg::S(*base + 1) {
                            return false;
                        }
                        let lo_val = uinst.read(Reg::S(*base)).and_then(|val| state.get(&val).copied());
                        let hi_val = uinst
                            .read(Reg::S(*base + 1))
                            .and_then(|val| state.get(&val).copied());
                        let (Some(PcVal::PcLo {
                            exact_lo,
                            base_delta,
                            island,
                            ..
                        }), Some(PcVal::PcHi { exact_hi, .. })) = (lo_val, hi_val)
                        else {
                            return false;
                        };
                        if plan
                            .resolve_dynamic_island(exact_lo, exact_hi, base_delta, island, *imm)
                            .is_err()
                        {
                            return false;
                        }
                        for &(_, wv) in &uinst.writes {
                            if seen.insert((wv, GuardedUseKind::LoadedData)) {
                                queue.push_back((wv, GuardedUseKind::LoadedData));
                            }
                        }
                    } else if let Some(op) = mubuf_op(uinst)
                        && typed_access(uinst).is_none()
                        && matches!(
                            op,
                            MubufOp::LoadDwords(_)
                                | MubufOp::LoadSubword(_)
                                | MubufOp::LoadSubwordD16 { .. }
                        )
                    {
                        if !exec_ok(uinst, exec_dom) {
                            return false;
                        }
                        let Fields::Buffer {
                            rsrc: Operand::Scalar { code: rsrc, .. },
                            offset: imm,
                            lds: false,
                            tfe: false,
                            cache,
                            ..
                        } = &uinst.fields
                        else {
                            return false;
                        };
                        if cache.slc || (ureg != Reg::S(*rsrc) && ureg != Reg::S(*rsrc + 1)) {
                            return false;
                        }
                        let lo_val = uinst
                            .read(Reg::S(*rsrc))
                            .and_then(|val| state.get(&val).copied());
                        let hi_val = uinst
                            .read(Reg::S(*rsrc + 1))
                            .and_then(|val| state.get(&val).copied());
                        let (Some(PcVal::PcLo {
                            exact_lo,
                            base_delta,
                            island,
                            ..
                        }), Some(PcVal::PcHi { exact_hi, .. })) = (lo_val, hi_val)
                        else {
                            return false;
                        };
                        if plan
                            .resolve_dynamic_island(
                                exact_lo,
                                exact_hi,
                                base_delta,
                                island,
                                i32::from(*imm),
                            )
                            .is_err()
                        {
                            return false;
                        }
                        saw_obs_sink = true;
                        for &(_, wv) in &uinst.writes {
                            if seen.insert((wv, GuardedUseKind::LoadedData)) {
                                queue.push_back((wv, GuardedUseKind::LoadedData));
                            }
                        }
                    } else if let Some(op) = parse_global(uname)
                        && matches!(op, GlobalOp::LoadDwords(_) | GlobalOp::LoadSubword(_))
                    {
                        if !exec_ok(uinst, exec_dom) {
                            return false;
                        }
                        let Fields::Flat {
                            addr,
                            saddr: Some(Operand::Scalar { code: saddr, .. }),
                            offset: imm,
                            lds: false,
                            cache,
                            ..
                        } = &uinst.fields
                        else {
                            return false;
                        };
                        if cache.slc {
                            return false;
                        }
                        let (lo_val, hi_val, reg_ok) = if *saddr != NULL {
                            (
                                uinst
                                    .read(Reg::S(*saddr))
                                    .and_then(|val| state.get(&val).copied()),
                                uinst
                                    .read(Reg::S(*saddr + 1))
                                    .and_then(|val| state.get(&val).copied()),
                                ureg == Reg::S(*saddr) || ureg == Reg::S(*saddr + 1),
                            )
                        } else if let Some(Operand::Vector { reg, dwords: 2 }) = *addr {
                            (
                                uinst
                                    .read(Reg::V(reg))
                                    .and_then(|val| state.get(&val).copied()),
                                uinst
                                    .read(Reg::V(reg + 1))
                                    .and_then(|val| state.get(&val).copied()),
                                ureg == Reg::V(reg) || ureg == Reg::V(reg + 1),
                            )
                        } else {
                            return false;
                        };
                        if !reg_ok || !check_island_pair(lo_val, hi_val, i32::from(*imm)) {
                            return false;
                        }
                        saw_obs_sink = true;
                        for &(_, wv) in &uinst.writes {
                            if seen.insert((wv, GuardedUseKind::LoadedData)) {
                                queue.push_back((wv, GuardedUseKind::LoadedData));
                            }
                        }
                    } else {
                        return false;
                    }
                }
                GuardedUseKind::LoadedData => {
                    if let Some(ue) = cur_exec_of_inst(program, uinst) {
                        if !exec_dom.exec_dominates(ce, ue) {
                            return false;
                        }
                        saw_obs_sink = true;
                        // Vector instructions writing scalars (e.g. v_cmp_* or
                        // v_readfirstlane_b32) may feed branches or EXEC ops.
                        for &(wr, wv) in &uinst.writes {
                            if matches!(wr, Reg::S(_) | Reg::Scc)
                                && seen.insert((wv, GuardedUseKind::LoadedData))
                            {
                                queue.push_back((wv, GuardedUseKind::LoadedData));
                            }
                        }
                    } else if matches!(uinst.fields, Fields::Sop { .. }) {
                        // Pure scalar ALU/copy/compare: propagate to all scalar
                        // outputs (including SCC, so any branch/EXEC use fails).
                        for &(_, wv) in &uinst.writes {
                            if seen.insert((wv, GuardedUseKind::LoadedData)) {
                                queue.push_back((wv, GuardedUseKind::LoadedData));
                            }
                        }
                    } else {
                        // Non-dynamic/non-PC scalar memory, branch, sendmsg, or
                        // unguarded export.
                        return false;
                    }
                }
            }
        }
    }
    saw_obs_sink
}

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

impl PcRelPlan {
    pub(in crate::spirv) fn build(
        program: &Program,
        const_u32: &HashMap<Value, u32>,
        types: &HashMap<Value, Ty>,
        entry_preheader: bool,
        uses_exec: bool,
        all_active: &HashSet<Value>,
        hi_all_active: &HashSet<Value>,
        unlaunched_masks: &UnlaunchedMaskState,
        exec_known_nonzero: &ExecKnownNonZero,
        uninit_entry_sgprs: &HashSet<Value>,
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
            guarded_rfl_sites: HashSet::new(),
            vgpr_write_exec: HashMap::new(),
            exec_sub_of: HashMap::new(),
            exec_alias: exec_dom.alias.clone(),
            smem_loads: HashMap::new(),
            sbuf_loads: HashMap::new(),
            mubuf_loads: HashMap::new(),
            global_loads: HashMap::new(),
            rodata_span: None,
        };

        let mut inst_uses: HashMap<Value, Vec<(usize, usize, Reg)>> = HashMap::new();
        let mut phi_uses: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
        for (bi, block) in program.blocks.iter().enumerate() {
            for (pi, phi) in block.phis.iter().enumerate() {
                for &arg in &phi.args {
                    phi_uses.entry(arg).or_default().push((bi, pi));
                }
            }
            for (ii, inst) in block.insts.iter().enumerate() {
                for &(reg, val) in &inst.reads {
                    inst_uses.entry(val).or_default().push((bi, ii, reg));
                }
            }
        }

        let mut rejected_guarded_rfl: HashSet<(usize, usize)> = HashSet::new();
        let (state, vgpr_exec, guarded_rfl_sites) = loop {
            let mut state: HashMap<Value, PcVal> = HashMap::new();
            let mut scc_carry: HashMap<Value, Option<u32>> = HashMap::new();
            let mut vec_carry: HashMap<Value, Option<(u32, Option<ExecState>)>> = HashMap::new();
            let mut vgpr_exec: HashMap<Value, Option<ExecState>> = HashMap::new();
            let mut guarded_rfl_candidates: HashMap<(usize, usize), (Value, ExecState)> =
                HashMap::new();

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
                    let is_scalar_u32_ordinary_phi =
                        matches!(phi.reg, Reg::S(code) if code < crate::ir::VCC)
                            && types.get(&phi.value).copied().unwrap_or(Ty::U32) == Ty::U32;
                    let mut next = PcVal::Top;
                    let mut phi_exec: Option<Option<ExecState>> = None;
                    let mut exec_conflict = false;
                    let mut saw_uninit = false;
                    let mut saw_pc = false;
                    let mut saw_top = false;
                    let mut saw_other_non_pc = false;
                    let mut join_arm = |arg: Value,
                                        next: &mut PcVal,
                                        phi_exec: &mut Option<Option<ExecState>>,
                                        exec_conflict: &mut bool| {
                        let arg_pc = state_of(&state, arg);
                        if is_scalar_u32_ordinary_phi
                            && arg_pc == PcVal::Bottom
                            && uninit_entry_sgprs.contains(&arg)
                        {
                            saw_uninit = true;
                            return;
                        }
                        match arg_pc {
                            PcVal::Top => saw_top = true,
                            PcVal::PcLo { .. } | PcVal::PcHi { .. } => saw_pc = true,
                            PcVal::Bottom => saw_other_non_pc = true,
                        }
                        *next = meet_pc(*next, arg_pc);
                        if matches!(arg_pc, PcVal::PcLo { .. } | PcVal::PcHi { .. }) {
                            let ae = vgpr_exec
                                .get(&arg)
                                .copied()
                                .flatten()
                                .map(|es| canon_exec_state(&exec_dom.alias, es));
                            match *phi_exec {
                                None => *phi_exec = Some(ae),
                                Some(prev) if prev == ae => {}
                                Some(_) => *exec_conflict = true,
                            }
                        }
                    };
                    if entry_preheader
                        && bi == 0
                        && let Some((_, entry_arg)) =
                            program.inputs.iter().find(|(reg, _)| *reg == phi.reg)
                    {
                        join_arm(*entry_arg, &mut next, &mut phi_exec, &mut exec_conflict);
                    }
                    for &arg in &phi.args {
                        if arg != phi.value {
                            join_arm(arg, &mut next, &mut phi_exec, &mut exec_conflict);
                        }
                    }
                    if is_scalar_u32_ordinary_phi && saw_uninit && !saw_other_non_pc {
                        if saw_pc {
                            next = strip_exact(next);
                        } else if !saw_top {
                            next = PcVal::Bottom;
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
                for (ii, inst) in block.insts.iter().enumerate() {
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
                            let (exec_ok, try_guarded_exec) = match (src_exec, cur_exec) {
                                (None, _) => (true, None),
                                (Some(se), Some(ce)) => {
                                    if !exec_dom.exec_dominates(se, ce) {
                                        (false, None)
                                    } else if is_state_all_active(ce)
                                        || nonempty_exec.is_nonempty_at(
                                            bi,
                                            ii,
                                            canon_exec_state(&exec_dom.alias, ce),
                                        )
                                        || exec_known_nonzero.is_nonzero_at(bi, ii)
                                    {
                                        (true, None)
                                    } else {
                                        (false, Some(ce))
                                    }
                                }
                                (Some(_), None) => (false, None),
                            };
                            let next = if exec_ok
                                && !is_mask_op(inst, src, types)
                                && let Some(pc) = operand_pc_val(inst, src, &state)
                            {
                                guarded_rfl_candidates.remove(&(bi, ii));
                                pc
                            } else if let Some(ce) = try_guarded_exec
                                && !rejected_guarded_rfl.contains(&(bi, ii))
                                && !is_mask_op(inst, src, types)
                                && let Some(pc) = operand_pc_val(inst, src, &state)
                            {
                                match pc {
                                    PcVal::PcLo { .. } | PcVal::PcHi { .. } => {
                                        guarded_rfl_candidates.insert((bi, ii), (*dst_val, ce));
                                        strip_exact(pc)
                                    }
                                    PcVal::Top => {
                                        guarded_rfl_candidates.remove(&(bi, ii));
                                        PcVal::Top
                                    }
                                    PcVal::Bottom => {
                                        guarded_rfl_candidates.remove(&(bi, ii));
                                        PcVal::Bottom
                                    }
                                }
                            } else {
                                guarded_rfl_candidates.remove(&(bi, ii));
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
                            let raw_cur_exec =
                                uses_exec.then(|| cur_exec_of_inst(program, inst)).flatten();
                            let cur_all_active =
                                !uses_exec || raw_cur_exec.is_some_and(is_state_all_active);
                            let cur_narrowed = raw_cur_exec.filter(|es| !is_state_all_active(*es));
                            let mask_is_pc = operand_any_pc(inst, sources[2], &state);
                            let se0 = operand_value(inst, sources[0])
                                .and_then(|v| vgpr_exec.get(&v).copied().flatten());
                            let se1 = operand_value(inst, sources[1])
                                .and_then(|v| vgpr_exec.get(&v).copied().flatten());
                            let compat_exec: Option<Option<ExecState>> =
                                if let Some(ce) = cur_narrowed {
                                    (se0.is_none_or(|se| exec_dom.exec_dominates(se, ce))
                                        && se1.is_none_or(|se| exec_dom.exec_dominates(se, ce)))
                                    .then_some(Some(ce))
                                } else if cur_all_active {
                                    match (se0, se1) {
                                        (None, None) => Some(None),
                                        (Some(e), None) | (None, Some(e)) => {
                                            Some(Some(canon_exec_state(&exec_dom.alias, e)))
                                        }
                                        (Some(e0), Some(e1)) => {
                                            let c0 = canon_exec_state(&exec_dom.alias, e0);
                                            let c1 = canon_exec_state(&exec_dom.alias, e1);
                                            if c0 == c1 {
                                                Some(Some(c0))
                                            } else {
                                                let d01 = exec_dom.exec_dominates(c0, c1);
                                                let d10 = exec_dom.exec_dominates(c1, c0);
                                                match (d01, d10) {
                                                    (true, true) => {
                                                        let k0 = (c0.lo.0, c0.hi.map(|h| h.0));
                                                        let k1 = (c1.lo.0, c1.hi.map(|h| h.0));
                                                        Some(Some(if k0 <= k1 { c0 } else { c1 }))
                                                    }
                                                    (true, false) => Some(Some(c1)),
                                                    (false, true) => Some(Some(c0)),
                                                    (false, false) => None,
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    None
                                };
                            let (next, next_exec) = if !mask_is_pc
                                && let Some(dst_exec) = compat_exec
                                && !is_mask_op(inst, sources[0], types)
                                && !is_mask_op(inst, sources[1], types)
                                && let (Some(p0), Some(p1)) = (
                                    operand_pc_val(inst, sources[0], &state),
                                    operand_pc_val(inst, sources[1], &state),
                                ) {
                                let met = meet_pc(p0, p1);
                                match met {
                                    PcVal::Top => (PcVal::Top, None),
                                    PcVal::PcLo {
                                        exact_lo,
                                        base_delta,
                                        island,
                                        ..
                                    } if island.is_some()
                                        || exact_lo.is_some()
                                        || base_delta.is_some() =>
                                    {
                                        (met, dst_exec)
                                    }
                                    PcVal::PcHi { .. } => (met, dst_exec),
                                    _ => (PcVal::Bottom, None),
                                }
                            } else {
                                (PcVal::Bottom, None)
                            };
                            if state_of(&state, dst_val) != next {
                                state.insert(dst_val, next);
                                changed = true;
                            }
                            if vgpr_exec.get(&dst_val).copied().flatten() != next_exec {
                                vgpr_exec.insert(dst_val, next_exec);
                                changed = true;
                            }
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

            let mut any_rejected = false;
            let mut validated_guarded = HashSet::new();
            for (&site, &(rfl_dst, ce)) in &guarded_rfl_candidates {
                if validate_guarded_rfl_site(
                    program,
                    types,
                    &plan,
                    &state,
                    &vgpr_exec,
                    &inst_uses,
                    &phi_uses,
                    &mut exec_dom,
                    uses_exec,
                    rfl_dst,
                    ce,
                ) {
                    validated_guarded.insert(site);
                } else {
                    rejected_guarded_rfl.insert(site);
                    any_rejected = true;
                }
            }
            if !any_rejected {
                break (state, vgpr_exec, validated_guarded);
            }
        };

        plan.values = state
            .into_iter()
            .filter(|&(_, v)| matches!(v, PcVal::PcLo { .. } | PcVal::PcHi { .. }))
            .collect();
        plan.guarded_rfl_sites = guarded_rfl_sites;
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

        let mut mixed_changed = true;
        while mixed_changed {
            mixed_changed = false;
            for (bi, block) in program.blocks.iter().enumerate() {
                for phi in &block.phis {
                    if plan.values.contains_key(&phi.value) || plan.mixed_phis.contains(&phi.value)
                    {
                        continue;
                    }
                    let entry_has_pc = entry_preheader
                        && bi == 0
                        && program
                            .inputs
                            .iter()
                            .any(|(reg, arg)| *reg == phi.reg && plan.values.contains_key(arg));
                    if entry_has_pc
                        || phi.args.iter().any(|arg| {
                            *arg != phi.value
                                && (plan.values.contains_key(arg) || plan.mixed_phis.contains(arg))
                        })
                    {
                        mixed_changed |= plan.mixed_phis.insert(phi.value);
                    }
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
            exec_known_nonzero,
            &plan,
            &mut exec_dom,
        );
        plan.dead_pc_old_dst = dead_pc_old_dst;
        plan.disjoint_mixed_phis = disjoint_mixed_phis;
        plan.exec_sub_of = exec_dom.cache;

        Ok(plan)
    }
}
