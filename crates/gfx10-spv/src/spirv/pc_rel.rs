//! Clean-room PC-relative analysis (`s_getpc_b64`, `s_setpc_b64`, and `.rodata`
//! scalar, V# buffer, and vector global memory loads).
//!
//! Tracks `s_getpc_b64` pointer pairs `(PcLo, PcHi)` across scalar/vector
//! copies, uniform phis, conditional selects, `v_readfirstlane_b32`, V#
//! high-word stride/flag packing (`s_or_b32`/`s_and_b32`/`s_andn2_b32`/
//! `s_bitset{0,1}_b32` preserving `[15:0]`), and 64-bit/non-wrapping offset
//! arithmetic (`s_add_u32`/`s_sub_u32`/`s_lshl{1..4}_add_u32` + `s_addc_u32`/
//! `s_subb_u32`, non-wrapping `s_add_i32`/`s_sub_i32`/`s_addk_i32`,
//! `v_{add,sub,subrev}_co[_ci]_u32`, and constant non-wrapping
//! `v_{add,sub,subrev}_nc_u32`/`v_lshl_add_u32`), enforces strict read-only /
//! non-code-aliasing / pointer-isolation invariants, and plans either
//! constant-folded static `.rodata` reads or a single trimmed
//! `StorageClass::Private` constant array for dynamic `.rodata` reads.

use super::alu_spec::{Ty, alu_spec};
use super::emit_stage::{is_permlane, valu_plain_no_mods};
use super::exec::{dpp_of, reads_old_destination_reg};
use super::memory_helpers::{
    GlobalOp, MubufOp, ScratchOp, is_ds_wave_shuffle, parse_global, parse_scratch,
};
use super::typed_buffer::{mubuf_op, typed_access};
use super::{MimgOp, inline_bits, is_exec_reg, is_vcc_reg, operands, parse_mimg};
use crate::ShaderError;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, M0, Program, Reg, Value};
use std::collections::{HashMap, HashSet, VecDeque};

/// Maximum dynamic `.rodata` table size in dwords (SPIR-V 1.6 limits single
/// `OpConstantComposite` instruction word count to 65535).
pub(super) const MAX_RODATA_DWORDS: u32 = 16384;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PcVal {
    Top,
    PcLo {
        exact_lo: Option<u32>,
        base_delta: Option<i64>,
        has_dyn: bool,
        island: Option<(u32, u32)>,
    },
    PcHi {
        exact_hi: Option<u32>,
        vsharp_flags: bool,
    },
    Bottom,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum SmemPcLoad {
    Static {
        addr: usize,
        dwords: usize,
    },
    Dynamic {
        island: (u32, u32),
        dwords: usize,
        imm: i32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ExecState {
    lo: Value,
    hi: Option<Value>,
}

fn cur_exec_of_inst_wave64(wave64: bool, inst: &Inst) -> Option<ExecState> {
    let lo = inst.read(Reg::S(crate::ir::EXEC))?;
    let hi = if wave64 {
        Some(inst.read(Reg::S(crate::ir::EXEC + 1))?)
    } else {
        None
    };
    Some(ExecState { lo, hi })
}

fn cur_exec_of_inst(program: &Program, inst: &Inst) -> Option<ExecState> {
    cur_exec_of_inst_wave64(program.wave64, inst)
}

#[derive(Default)]
pub(super) struct PcRelPlan {
    wave64: bool,
    code_intervals: Vec<(usize, usize)>,
    islands: Vec<(u32, u32)>,
    values: HashMap<Value, PcVal>,
    mixed_phis: HashSet<Value>,
    used_vgpr_pc: HashSet<Value>,
    dead_pc_old_dst: HashSet<(usize, usize, u8)>,
    vgpr_write_exec: HashMap<Value, ExecState>,
    exec_sub_of: HashMap<Value, HashSet<Value>>,
    exec_alias: HashMap<Value, Value>,
    smem_loads: HashMap<(usize, usize), SmemPcLoad>,
    sbuf_loads: HashMap<(usize, usize), (u32, u32)>,
    mubuf_loads: HashMap<(usize, usize), (u32, u32)>,
    global_loads: HashMap<(usize, usize), (u32, u32)>,
    rodata_span: Option<(u32, u32)>,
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

fn scalar_val(inst: &Inst, op: Operand) -> Option<Value> {
    match op {
        Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
        _ => None,
    }
}

fn operand_pc_val(inst: &Inst, op: Operand, state: &HashMap<Value, PcVal>) -> Option<PcVal> {
    let val = match op {
        Operand::Scalar { code, dwords: 1 } if code != NULL => inst.read(Reg::S(code))?,
        Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg))?,
        _ => return None,
    };
    Some(state.get(&val).copied().unwrap_or(PcVal::Bottom))
}

fn operand_any_pc(inst: &Inst, op: Operand, state: &HashMap<Value, PcVal>) -> bool {
    let is_pc_val = |v: Value| {
        matches!(
            state.get(&v).copied(),
            Some(PcVal::Top | PcVal::PcLo { .. } | PcVal::PcHi { .. })
        )
    };
    match op {
        Operand::Scalar { code, dwords } if code != NULL => {
            (0..dwords).any(|i| inst.read(Reg::S(code + i)).is_some_and(is_pc_val))
        }
        Operand::Const(251) => {
            (0..2).any(|i| inst.read(Reg::S(crate::ir::VCC + i)).is_some_and(is_pc_val))
        }
        Operand::Vector { reg, dwords } => {
            (0..dwords).any(|i| inst.read(Reg::V(reg + i)).is_some_and(is_pc_val))
        }
        _ => false,
    }
}

fn operand_value(inst: &Inst, op: Operand) -> Option<Value> {
    match op {
        Operand::Scalar { code, dwords: 1 } if code != NULL => inst.read(Reg::S(code)),
        Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)),
        _ => None,
    }
}

fn is_mask_op(inst: &Inst, op: Operand, types: &HashMap<Value, Ty>) -> bool {
    match op {
        Operand::Const(251 | 252) => true,
        Operand::Scalar { code, dwords } => (0..dwords).any(|i| {
            let reg = Reg::S(code + i);
            is_exec_reg(reg)
                || inst.read(reg).and_then(|v| types.get(&v).copied()) == Some(Ty::Bool)
        }),
        _ => false,
    }
}

fn const_operand(inst: &Inst, op: Operand, const_u32: &HashMap<Value, u32>) -> Option<u32> {
    inline_bits(&op).or_else(|| match op {
        Operand::Scalar { code, dwords: 1 } if code != NULL => inst
            .read(Reg::S(code))
            .and_then(|v| const_u32.get(&v).copied()),
        Operand::Vector { reg, dwords: 1 } => inst
            .read(Reg::V(reg))
            .and_then(|v| const_u32.get(&v).copied()),
        _ => None,
    })
}

fn is_ordinary_scalar_reg(reg: Reg) -> bool {
    matches!(reg, Reg::S(code) if !is_exec_reg(reg) && code != M0)
}

fn is_ordinary_scalar_val(reg: Reg, val: Value, types: &HashMap<Value, Ty>) -> bool {
    is_ordinary_scalar_reg(reg) && types.get(&val).copied().unwrap_or(Ty::U32) != Ty::Bool
}

fn is_vgpr_pc_op(name: &str) -> bool {
    matches!(
        name,
        "v_mov_b32"
            | "v_add_co_u32"
            | "v_add_co_ci_u32"
            | "v_sub_co_u32"
            | "v_subrev_co_u32"
            | "v_sub_co_ci_u32"
            | "v_subrev_co_ci_u32"
            | "v_add_nc_u32"
            | "v_sub_nc_u32"
            | "v_subrev_nc_u32"
            | "v_lshl_add_u32"
            | "v_cndmask_b32"
    )
}

fn canon_exec(exec_alias: &HashMap<Value, Value>, mut v: Value) -> Value {
    for _ in 0..32 {
        match exec_alias.get(&v) {
            Some(&next) if next != v => v = next,
            _ => break,
        }
    }
    v
}

fn canon_exec_state(exec_alias: &HashMap<Value, Value>, es: ExecState) -> ExecState {
    ExecState {
        lo: canon_exec(exec_alias, es.lo),
        hi: es.hi.map(|h| canon_exec(exec_alias, h)),
    }
}

#[derive(Clone, Debug)]
enum ExecDef {
    Zero,
    And(Vec<Value>),
    All {
        phi_bi: Option<usize>,
        args: Vec<Value>,
    },
}

#[derive(Clone, Copy)]
enum HalfSrc {
    Zero,
    Val(Value),
    Other,
}

fn half_src(inst: &Inst, op: Operand, i: usize) -> HalfSrc {
    if inline_bits(&op) == Some(0)
        || matches!(op, Operand::Literal(0))
        || matches!(op, Operand::Scalar { code, .. } if code == NULL)
    {
        return HalfSrc::Zero;
    }
    if let Operand::Literal(bits) = op {
        return if i == 0 && bits == 0 {
            HalfSrc::Zero
        } else if i == 1 {
            HalfSrc::Zero
        } else {
            HalfSrc::Other
        };
    }
    if let Some((lo, hi)) = super::wide::inline_int64(&op) {
        let bits = if i == 0 { lo } else { hi };
        return if bits == 0 {
            HalfSrc::Zero
        } else {
            HalfSrc::Other
        };
    }
    if let Operand::Scalar { code, dwords } = op
        && code != NULL
        && (i == 0 || dwords == 2)
    {
        return inst
            .read(Reg::S(code + i as u8))
            .map_or(HalfSrc::Other, HalfSrc::Val);
    }
    HalfSrc::Other
}

struct ExecDom {
    defs: HashMap<Value, ExecDef>,
    alias: HashMap<Value, Value>,
    def_block: HashMap<Value, Option<usize>>,
    dom: Vec<Vec<bool>>,
    cache: HashMap<Value, HashSet<Value>>,
}

fn compute_exec_sub_of(
    defs: &HashMap<Value, ExecDef>,
    alias: &HashMap<Value, Value>,
    def_block: &HashMap<Value, Option<usize>>,
    dom: &[Vec<bool>],
    target: Value,
) -> HashSet<Value> {
    let target_canon = canon_exec(alias, target);
    let target_def_block = def_block.get(&target_canon).copied().flatten();
    let strictly_dom = |phi_bi: usize| -> bool {
        match target_def_block {
            None => true,
            Some(db) => {
                db != phi_bi && phi_bi < dom.len() && db < dom[phi_bi].len() && dom[phi_bi][db]
            }
        }
    };
    let mut in_sub: HashSet<Value> = HashSet::new();
    in_sub.insert(target);
    in_sub.insert(target_canon);
    for &v in defs.keys() {
        in_sub.insert(v);
    }
    for &v in alias.keys() {
        in_sub.insert(v);
    }
    loop {
        let prev = in_sub.clone();
        in_sub.retain(|&v| {
            if v == target || v == target_canon {
                return true;
            }
            if let Some(&orig) = alias.get(&v) {
                return prev.contains(&orig);
            }
            match defs.get(&v) {
                Some(ExecDef::Zero) => true,
                Some(ExecDef::And(parents)) => parents.iter().any(|p| prev.contains(p)),
                Some(ExecDef::All { phi_bi, args }) => {
                    phi_bi.is_none_or(strictly_dom)
                        && !args.is_empty()
                        && args.iter().all(|a| prev.contains(a))
                }
                None => false,
            }
        });
        if in_sub.len() == prev.len() {
            break;
        }
    }
    in_sub
}

impl ExecDom {
    fn dword_dominates(&mut self, written: Value, cur: Value) -> bool {
        if written == cur {
            return true;
        }
        let wt = canon_exec(&self.alias, written);
        let ct = canon_exec(&self.alias, cur);
        if wt == ct {
            return true;
        }
        let defs = &self.defs;
        let alias = &self.alias;
        let def_block = &self.def_block;
        let dom = &self.dom;
        self.cache
            .entry(wt)
            .or_insert_with(|| compute_exec_sub_of(defs, alias, def_block, dom, wt))
            .contains(&ct)
    }

    fn exec_dominates(&mut self, written: ExecState, cur: ExecState) -> bool {
        self.dword_dominates(written.lo, cur.lo)
            && match (written.hi, cur.hi) {
                (None, None) => true,
                (Some(wh), Some(ch)) => self.dword_dominates(wh, ch),
                _ => false,
            }
    }
}

fn dword_dominates_with(
    exec_sub_of: &HashMap<Value, HashSet<Value>>,
    exec_alias: &HashMap<Value, Value>,
    written: Value,
    cur: Value,
) -> bool {
    if written == cur {
        return true;
    }
    let wt = canon_exec(exec_alias, written);
    let ct = canon_exec(exec_alias, cur);
    wt == ct || exec_sub_of.get(&wt).is_some_and(|sub| sub.contains(&ct))
}

fn exec_dominates_with(
    exec_sub_of: &HashMap<Value, HashSet<Value>>,
    exec_alias: &HashMap<Value, Value>,
    written: ExecState,
    cur: ExecState,
) -> bool {
    dword_dominates_with(exec_sub_of, exec_alias, written.lo, cur.lo)
        && match (written.hi, cur.hi) {
            (None, None) => true,
            (Some(wh), Some(ch)) => dword_dominates_with(exec_sub_of, exec_alias, wh, ch),
            _ => false,
        }
}

fn compute_nonempty_exec(
    program: &Program,
    uses_exec: bool,
    all_active: &HashSet<Value>,
    hi_all_active: &HashSet<Value>,
    exec_alias: &HashMap<Value, Value>,
) -> Vec<HashSet<ExecState>> {
    let mut in_sets: Vec<Option<HashSet<ExecState>>> = vec![None; program.blocks.len()];
    if !uses_exec || program.blocks.is_empty() {
        return vec![HashSet::new(); program.blocks.len()];
    }
    let mut entry_set = HashSet::new();
    if let Some(&(_, lo_in)) = program
        .inputs
        .iter()
        .find(|&&(r, _)| r == Reg::S(crate::ir::EXEC))
        && all_active.contains(&lo_in)
    {
        if program.wave64 {
            if let Some(&(_, hi_in)) = program
                .inputs
                .iter()
                .find(|&&(r, _)| r == Reg::S(crate::ir::EXEC + 1))
                && hi_all_active.contains(&hi_in)
            {
                entry_set.insert(canon_exec_state(
                    exec_alias,
                    ExecState {
                        lo: lo_in,
                        hi: Some(hi_in),
                    },
                ));
            }
        } else {
            entry_set.insert(canon_exec_state(
                exec_alias,
                ExecState {
                    lo: lo_in,
                    hi: None,
                },
            ));
        }
    }
    in_sets[0] = Some(entry_set);
    let exec_lo = Reg::S(crate::ir::EXEC);
    let exec_hi = Reg::S(crate::ir::EXEC + 1);
    let state_all_active = |lo: Value, hi: Option<Value>| {
        all_active.contains(&lo) && hi.is_none_or(|hv| hi_all_active.contains(&hv))
    };
    let mut changed = true;
    while changed {
        changed = false;
        for (bi, block) in program.blocks.iter().enumerate() {
            let Some(mut out_set) = in_sets[bi].clone() else {
                continue;
            };
            let phi_lo = block.phis.iter().find(|p| p.reg == exec_lo);
            let phi_hi = program
                .wave64
                .then(|| block.phis.iter().find(|p| p.reg == exec_hi))
                .flatten();
            if let Some(pl) = phi_lo
                && !pl.args.is_empty()
            {
                let phi_state = ExecState {
                    lo: pl.value,
                    hi: phi_hi.map(|p| p.value),
                };
                let ok = if let Some(ph) = phi_hi {
                    pl.args.len() == ph.args.len()
                        && pl.args.iter().zip(&ph.args).all(|(&al, &ah)| {
                            (al == pl.value && ah == ph.value)
                                || state_all_active(al, Some(ah))
                                || out_set.contains(&canon_exec_state(
                                    exec_alias,
                                    ExecState {
                                        lo: al,
                                        hi: Some(ah),
                                    },
                                ))
                        })
                } else if !program.wave64 {
                    pl.args.iter().all(|&a| {
                        a == pl.value
                            || all_active.contains(&a)
                            || out_set.contains(&canon_exec_state(
                                exec_alias,
                                ExecState { lo: a, hi: None },
                            ))
                    })
                } else {
                    false
                };
                if ok {
                    out_set.insert(canon_exec_state(exec_alias, phi_state));
                }
            }
            let merge_edge =
                |succ: usize,
                 edge_set: &HashSet<ExecState>,
                 sets: &mut [Option<HashSet<ExecState>>]| {
                    let Some(existing) = sets[succ].as_mut() else {
                        sets[succ] = Some(edge_set.clone());
                        return true;
                    };
                    let before = existing.len();
                    existing.retain(|v| edge_set.contains(v));
                    existing.len() != before
                };
            match block.exit {
                crate::ir::Exit::Jump(succ) => {
                    changed |= merge_edge(succ, &out_set, &mut in_sets);
                }
                crate::ir::Exit::Branch { taken, not_taken } => {
                    let last = block.insts.last();
                    if let Some(inst) = last
                        && matches!(inst.name(), "s_cbranch_execz" | "s_cbranch_execnz")
                        && let Some(es) = cur_exec_of_inst(program, inst)
                    {
                        let ce = canon_exec_state(exec_alias, es);
                        let mut nz_set = out_set.clone();
                        nz_set.insert(ce);
                        let mut z_set = out_set;
                        z_set.remove(&ce);
                        if inst.name() == "s_cbranch_execz" {
                            changed |= merge_edge(taken, &z_set, &mut in_sets);
                            changed |= merge_edge(not_taken, &nz_set, &mut in_sets);
                        } else {
                            changed |= merge_edge(taken, &nz_set, &mut in_sets);
                            changed |= merge_edge(not_taken, &z_set, &mut in_sets);
                        }
                    } else {
                        changed |= merge_edge(taken, &out_set, &mut in_sets);
                        changed |= merge_edge(not_taken, &out_set, &mut in_sets);
                    }
                }
                crate::ir::Exit::End | crate::ir::Exit::Indirect => {}
            }
        }
    }
    in_sets.into_iter().map(|s| s.unwrap_or_default()).collect()
}

fn build_exec_dom(program: &Program, uses_exec: bool, entry_preheader: bool) -> ExecDom {
    let mut defs: HashMap<Value, ExecDef> = HashMap::new();
    let mut alias: HashMap<Value, Value> = HashMap::new();
    let mut def_block: HashMap<Value, Option<usize>> = HashMap::new();
    let dom = compute_dominators(program);
    if !uses_exec {
        return ExecDom {
            defs,
            alias,
            def_block,
            dom,
            cache: HashMap::new(),
        };
    }
    for &(_, val) in &program.inputs {
        def_block.insert(val, None);
    }
    let exec_lo = Reg::S(crate::ir::EXEC);
    let exec_hi = Reg::S(crate::ir::EXEC + 1);
    for (bi, block) in program.blocks.iter().enumerate() {
        for phi in &block.phis {
            def_block.insert(phi.value, Some(bi));
            if !matches!(phi.reg, Reg::S(_)) {
                continue;
            }
            let mut args: Vec<Value> = phi
                .args
                .iter()
                .copied()
                .filter(|&a| a != phi.value)
                .collect();
            if entry_preheader && bi == 0 {
                if let Some(&(_, entry_arg)) =
                    program.inputs.iter().find(|(reg, _)| *reg == phi.reg)
                {
                    args.push(entry_arg);
                } else {
                    continue;
                }
            }
            if !args.is_empty() {
                defs.insert(
                    phi.value,
                    ExecDef::All {
                        phi_bi: Some(bi),
                        args,
                    },
                );
            }
        }
        for inst in &block.insts {
            for &(_, val) in &inst.writes {
                def_block.insert(val, Some(bi));
            }
            let name = inst.name();
            let ops = operands(inst);
            if matches!(name, "s_mov_b32" | "s_mov_b64")
                && let Some(&src) = ops.first()
            {
                let writes: Vec<(Reg, Value)> = inst
                    .writes
                    .iter()
                    .copied()
                    .filter(|&(reg, _)| matches!(reg, Reg::S(_)) && reg != Reg::Scc)
                    .collect();
                for (i, (_, dst_val)) in writes.into_iter().enumerate() {
                    match half_src(inst, src, i) {
                        HalfSrc::Zero => {
                            defs.insert(dst_val, ExecDef::Zero);
                        }
                        HalfSrc::Val(sv) => {
                            alias.insert(dst_val, sv);
                        }
                        HalfSrc::Other => {}
                    }
                }
                continue;
            }
            if name == "s_movk_i32"
                && let Fields::Sop { imm: Some(0), .. } = &inst.fields
                && let Some(&(_, dst_val)) = inst
                    .writes
                    .iter()
                    .find(|&&(reg, _)| matches!(reg, Reg::S(_)) && reg != Reg::Scc)
            {
                defs.insert(dst_val, ExecDef::Zero);
                continue;
            }
            if let Some((op, is_b32)) = crate::spirv::exec::saveexec_op(name)
                && (!is_b32 || !program.wave64)
            {
                let old_lo = inst.read(exec_lo);
                let old_hi = (program.wave64 && !is_b32)
                    .then(|| inst.read(exec_hi))
                    .flatten();
                let new_lo = inst.write(exec_lo);
                let new_hi = (program.wave64 && !is_b32)
                    .then(|| inst.write(exec_hi))
                    .flatten();
                let src = ops.first().copied();
                let record_saveexec =
                    |i: usize,
                     new_v: Option<Value>,
                     old_v: Option<Value>,
                     defs: &mut HashMap<Value, ExecDef>| {
                        let Some(nv) = new_v else { return };
                        let s = src.map_or(HalfSrc::Other, |op| half_src(inst, op, i));
                        match op {
                            crate::spirv::exec::SaveExecOp::And => {
                                if matches!(s, HalfSrc::Zero) {
                                    defs.insert(nv, ExecDef::Zero);
                                } else {
                                    let mut ps = Vec::new();
                                    if let Some(ov) = old_v {
                                        ps.push(ov);
                                    }
                                    if let HalfSrc::Val(sv) = s {
                                        ps.push(sv);
                                    }
                                    if !ps.is_empty() {
                                        defs.insert(nv, ExecDef::And(ps));
                                    }
                                }
                            }
                            crate::spirv::exec::SaveExecOp::AndN1 => {
                                if let Some(ov) = old_v {
                                    defs.insert(nv, ExecDef::And(vec![ov]));
                                }
                            }
                            crate::spirv::exec::SaveExecOp::AndN2 => match s {
                                HalfSrc::Zero => {
                                    defs.insert(nv, ExecDef::Zero);
                                }
                                HalfSrc::Val(sv) => {
                                    defs.insert(nv, ExecDef::And(vec![sv]));
                                }
                                HalfSrc::Other => {}
                            },
                            crate::spirv::exec::SaveExecOp::Or
                            | crate::spirv::exec::SaveExecOp::Xor => {
                                if let Some(ov) = old_v {
                                    match s {
                                        HalfSrc::Zero => {
                                            defs.insert(
                                                nv,
                                                ExecDef::All {
                                                    phi_bi: None,
                                                    args: vec![ov],
                                                },
                                            );
                                        }
                                        HalfSrc::Val(sv) => {
                                            defs.insert(
                                                nv,
                                                ExecDef::All {
                                                    phi_bi: None,
                                                    args: vec![sv, ov],
                                                },
                                            );
                                        }
                                        HalfSrc::Other => {}
                                    }
                                }
                            }
                            _ => {}
                        }
                    };
                record_saveexec(0, new_lo, old_lo, &mut defs);
                if program.wave64 && !is_b32 {
                    record_saveexec(1, new_hi, old_hi, &mut defs);
                }
                let mut saved = inst
                    .writes
                    .iter()
                    .copied()
                    .filter(|&(reg, _)| !is_exec_reg(reg) && reg != Reg::Scc);
                if let (Some((_, sv_lo)), Some(ol)) = (saved.next(), old_lo) {
                    alias.insert(sv_lo, ol);
                }
                if program.wave64
                    && !is_b32
                    && let (Some((_, sv_hi)), Some(oh)) = (saved.next(), old_hi)
                {
                    alias.insert(sv_hi, oh);
                }
                continue;
            }
            if matches!(
                name,
                "s_andn1_wrexec_b32"
                    | "s_andn1_wrexec_b64"
                    | "s_andn2_wrexec_b32"
                    | "s_andn2_wrexec_b64"
            ) && (!name.ends_with("_b32") || !program.wave64)
            {
                let is_b32 = name.ends_with("_b32");
                let is_andn1 = name.starts_with("s_andn1_");
                let old_lo = inst.read(exec_lo);
                let old_hi = (program.wave64 && !is_b32)
                    .then(|| inst.read(exec_hi))
                    .flatten();
                let src = ops.first().copied();
                let record_wrexec =
                    |i: usize, dst_val: Value, defs: &mut HashMap<Value, ExecDef>| {
                        if is_andn1 {
                            if let Some(ov) = if i == 0 { old_lo } else { old_hi } {
                                defs.insert(dst_val, ExecDef::And(vec![ov]));
                            }
                        } else if let Some(op) = src {
                            match half_src(inst, op, i) {
                                HalfSrc::Zero => {
                                    defs.insert(dst_val, ExecDef::Zero);
                                }
                                HalfSrc::Val(sv) => {
                                    defs.insert(dst_val, ExecDef::And(vec![sv]));
                                }
                                HalfSrc::Other => {}
                            }
                        }
                    };
                if let Some(nl) = inst.write(exec_lo) {
                    record_wrexec(0, nl, &mut defs);
                }
                if program.wave64
                    && !is_b32
                    && let Some(nh) = inst.write(exec_hi)
                {
                    record_wrexec(1, nh, &mut defs);
                }
                let mut saved = inst
                    .writes
                    .iter()
                    .copied()
                    .filter(|&(reg, _)| !is_exec_reg(reg) && reg != Reg::Scc);
                if let Some((_, sv_lo)) = saved.next() {
                    record_wrexec(0, sv_lo, &mut defs);
                }
                if program.wave64
                    && !is_b32
                    && let Some((_, sv_hi)) = saved.next()
                {
                    record_wrexec(1, sv_hi, &mut defs);
                }
                continue;
            }
            if matches!(
                name,
                "s_and_b32"
                    | "s_and_b64"
                    | "s_andn2_b32"
                    | "s_andn2_b64"
                    | "s_or_b32"
                    | "s_or_b64"
                    | "s_xor_b32"
                    | "s_xor_b64"
                    | "s_cselect_b32"
                    | "s_cselect_b64"
            ) && ops.len() >= 2
            {
                let writes: Vec<(Reg, Value)> = inst
                    .writes
                    .iter()
                    .copied()
                    .filter(|&(reg, _)| matches!(reg, Reg::S(_)) && reg != Reg::Scc)
                    .collect();
                for (i, (_, dst_val)) in writes.into_iter().enumerate() {
                    let s0 = half_src(inst, ops[0], i);
                    let s1 = half_src(inst, ops[1], i);
                    match name {
                        "s_and_b32" | "s_and_b64" => {
                            if matches!(s0, HalfSrc::Zero) || matches!(s1, HalfSrc::Zero) {
                                defs.insert(dst_val, ExecDef::Zero);
                            } else {
                                let mut ps = Vec::new();
                                if let HalfSrc::Val(v0) = s0 {
                                    ps.push(v0);
                                }
                                if let HalfSrc::Val(v1) = s1 {
                                    ps.push(v1);
                                }
                                if !ps.is_empty() {
                                    defs.insert(dst_val, ExecDef::And(ps));
                                }
                            }
                        }
                        "s_andn2_b32" | "s_andn2_b64" => match s0 {
                            HalfSrc::Zero => {
                                defs.insert(dst_val, ExecDef::Zero);
                            }
                            HalfSrc::Val(v0) => {
                                defs.insert(dst_val, ExecDef::And(vec![v0]));
                            }
                            HalfSrc::Other => {}
                        },
                        _ => match (s0, s1) {
                            (HalfSrc::Zero, HalfSrc::Zero) => {
                                defs.insert(dst_val, ExecDef::Zero);
                            }
                            (HalfSrc::Zero, HalfSrc::Val(v)) | (HalfSrc::Val(v), HalfSrc::Zero) => {
                                defs.insert(
                                    dst_val,
                                    ExecDef::All {
                                        phi_bi: None,
                                        args: vec![v],
                                    },
                                );
                            }
                            (HalfSrc::Val(v0), HalfSrc::Val(v1)) => {
                                defs.insert(
                                    dst_val,
                                    ExecDef::All {
                                        phi_bi: None,
                                        args: vec![v0, v1],
                                    },
                                );
                            }
                            _ => {}
                        },
                    }
                }
                continue;
            }
            if name.starts_with("v_cmpx_") {
                if let (Some(ol), Some(nl)) = (inst.read(exec_lo), inst.write(exec_lo)) {
                    defs.insert(nl, ExecDef::And(vec![ol]));
                }
                if program.wave64
                    && let (Some(oh), Some(nh)) = (inst.read(exec_hi), inst.write(exec_hi))
                {
                    defs.insert(nh, ExecDef::And(vec![oh]));
                }
            }
        }
    }
    ExecDom {
        defs,
        alias,
        def_block,
        dom,
        cache: HashMap::new(),
    }
}

fn analyze_local_consts_and_low16_zero(
    program: &Program,
    base_const_u32: &HashMap<Value, u32>,
    types: &HashMap<Value, Ty>,
    entry_preheader: bool,
    uses_exec: bool,
    all_active: &HashSet<Value>,
    hi_all_active: &HashSet<Value>,
) -> (HashMap<Value, u32>, HashSet<Value>) {
    let mut consts = base_const_u32.clone();
    let mut low16_zero: HashSet<Value> = consts
        .iter()
        .filter(|&(_, &v)| (v & 0xFFFF) == 0)
        .map(|(&k, _)| k)
        .collect();
    let c_op = |inst: &Inst, op: Operand, c: &HashMap<Value, u32>| -> Option<u32> {
        (!is_mask_op(inst, op, types))
            .then(|| const_operand(inst, op, c))
            .flatten()
    };
    let lz_op = |inst: &Inst, op: Operand, c: &HashMap<Value, u32>, lz: &HashSet<Value>| -> bool {
        if let Some(k) = const_operand(inst, op, c) {
            return (k & 0xFFFF) == 0;
        }
        !is_mask_op(inst, op, types) && scalar_val(inst, op).is_some_and(|v| lz.contains(&v))
    };
    let mut changed = true;
    while changed {
        changed = false;
        for (bi, block) in program.blocks.iter().enumerate() {
            for phi in &block.phis {
                if !is_ordinary_scalar_val(phi.reg, phi.value, types) {
                    continue;
                }
                let mut args: Vec<Value> = phi
                    .args
                    .iter()
                    .copied()
                    .filter(|&a| a != phi.value)
                    .collect();
                if entry_preheader
                    && bi == 0
                    && let Some(&(_, entry_arg)) =
                        program.inputs.iter().find(|(reg, _)| *reg == phi.reg)
                {
                    args.push(entry_arg);
                }
                if args.is_empty() {
                    continue;
                }
                if let Some(&first_c) = consts.get(&args[0])
                    && args.iter().all(|a| consts.get(a) == Some(&first_c))
                    && consts.insert(phi.value, first_c) != Some(first_c)
                {
                    changed = true;
                    if (first_c & 0xFFFF) == 0 {
                        low16_zero.insert(phi.value);
                    }
                } else if args.iter().all(|a| {
                    low16_zero.contains(a) || consts.get(a).is_some_and(|k| (k & 0xFFFF) == 0)
                }) {
                    changed |= low16_zero.insert(phi.value);
                }
            }
            for inst in &block.insts {
                let name = inst.name();
                if name == "v_mov_b32"
                    && valu_plain_no_mods(inst)
                    && let [(Reg::V(_), dst_val)] = inst.writes.as_slice()
                    && super::exec::exec_is_all_active(
                        program,
                        inst,
                        uses_exec,
                        all_active,
                        hi_all_active,
                    )
                    && let Some(src) = operands(inst).first().copied()
                {
                    if let Some(k) = c_op(inst, src, &consts)
                        && consts.insert(*dst_val, k) != Some(k)
                    {
                        changed = true;
                    }
                    continue;
                }
                if matches!(
                    name,
                    "v_lshlrev_b32"
                        | "v_lshrrev_b32"
                        | "v_add_nc_u32"
                        | "v_sub_nc_u32"
                        | "v_subrev_nc_u32"
                        | "v_and_b32"
                        | "v_or_b32"
                        | "v_xor_b32"
                        | "v_lshl_add_u32"
                ) && valu_plain_no_mods(inst)
                    && let [(Reg::V(_), dst_val)] = inst.writes.as_slice()
                    && super::exec::exec_is_all_active(
                        program,
                        inst,
                        uses_exec,
                        all_active,
                        hi_all_active,
                    )
                {
                    let sources = operands(inst);
                    let computed = match name {
                        "v_lshl_add_u32" if sources.len() >= 3 => c_op(inst, sources[0], &consts)
                            .zip(c_op(inst, sources[1], &consts))
                            .zip(c_op(inst, sources[2], &consts))
                            .map(|((a, b), c)| a.wrapping_shl(b & 31).wrapping_add(c)),
                        _ if sources.len() >= 2 => c_op(inst, sources[0], &consts)
                            .zip(c_op(inst, sources[1], &consts))
                            .and_then(|(a, b)| match name {
                                "v_lshlrev_b32" => Some(b.wrapping_shl(a & 31)),
                                "v_lshrrev_b32" => Some(b.wrapping_shr(a & 31)),
                                "v_add_nc_u32" => Some(a.wrapping_add(b)),
                                "v_sub_nc_u32" => Some(a.wrapping_sub(b)),
                                "v_subrev_nc_u32" => Some(b.wrapping_sub(a)),
                                "v_and_b32" => Some(a & b),
                                "v_or_b32" => Some(a | b),
                                "v_xor_b32" => Some(a ^ b),
                                _ => None,
                            }),
                        _ => None,
                    };
                    if let Some(k) = computed
                        && consts.insert(*dst_val, k) != Some(k)
                    {
                        changed = true;
                    }
                    continue;
                }
                fn record_const(
                    consts: &mut HashMap<Value, u32>,
                    low16_zero: &mut HashSet<Value>,
                    changed: &mut bool,
                    dv: Value,
                    k: u32,
                ) {
                    if consts.insert(dv, k) != Some(k) {
                        *changed = true;
                    }
                    if (k & 0xFFFF) == 0 {
                        *changed |= low16_zero.insert(dv);
                    }
                }
                if name == "s_mov_b64" {
                    let data: Vec<(Reg, Value)> = inst
                        .writes
                        .iter()
                        .copied()
                        .filter(|(reg, _)| *reg != Reg::Scc)
                        .collect();
                    if data.len() == 2
                        && data
                            .iter()
                            .all(|&(r, v)| is_ordinary_scalar_val(r, v, types))
                        && let Some(src) = operands(inst).first().copied()
                        && !is_mask_op(inst, src, types)
                    {
                        match src {
                            Operand::Literal(bits) => {
                                record_const(
                                    &mut consts,
                                    &mut low16_zero,
                                    &mut changed,
                                    data[0].1,
                                    bits,
                                );
                                record_const(
                                    &mut consts,
                                    &mut low16_zero,
                                    &mut changed,
                                    data[1].1,
                                    0,
                                );
                            }
                            Operand::Scalar { code: NULL, .. } => {
                                record_const(
                                    &mut consts,
                                    &mut low16_zero,
                                    &mut changed,
                                    data[0].1,
                                    0,
                                );
                                record_const(
                                    &mut consts,
                                    &mut low16_zero,
                                    &mut changed,
                                    data[1].1,
                                    0,
                                );
                            }
                            Operand::Scalar { code, dwords: 2 } => {
                                for (i, &(_, dv)) in data.iter().enumerate() {
                                    if let Some(sv) = inst.read(Reg::S(code + i as u8)) {
                                        if let Some(&k) = consts.get(&sv) {
                                            record_const(
                                                &mut consts,
                                                &mut low16_zero,
                                                &mut changed,
                                                dv,
                                                k,
                                            );
                                        } else if low16_zero.contains(&sv) {
                                            changed |= low16_zero.insert(dv);
                                        }
                                    }
                                }
                            }
                            _ if super::wide::inline_int64(&src).is_some() => {
                                let (lo, hi) = super::wide::inline_int64(&src).expect("checked");
                                record_const(
                                    &mut consts,
                                    &mut low16_zero,
                                    &mut changed,
                                    data[0].1,
                                    lo,
                                );
                                record_const(
                                    &mut consts,
                                    &mut low16_zero,
                                    &mut changed,
                                    data[1].1,
                                    hi,
                                );
                            }
                            _ => {}
                        }
                    }
                    continue;
                }
                let Some(&(reg, dst_val)) = inst.writes.iter().find(|&&(r, _)| r != Reg::Scc)
                else {
                    continue;
                };
                if !is_ordinary_scalar_val(reg, dst_val, types) {
                    continue;
                }
                let sources = operands(inst);
                match name {
                    "v_readfirstlane_b32" if valu_plain_no_mods(inst) && !sources.is_empty() => {
                        if let Some(k) = c_op(inst, sources[0], &consts) {
                            record_const(&mut consts, &mut low16_zero, &mut changed, dst_val, k);
                        }
                    }
                    "s_mov_b32" if !sources.is_empty() => {
                        if let Some(k) = c_op(inst, sources[0], &consts) {
                            record_const(&mut consts, &mut low16_zero, &mut changed, dst_val, k);
                        } else if lz_op(inst, sources[0], &consts, &low16_zero) {
                            changed |= low16_zero.insert(dst_val);
                        }
                    }
                    "s_movk_i32" => {
                        if let Fields::Sop { imm: Some(imm), .. } = &inst.fields {
                            record_const(
                                &mut consts,
                                &mut low16_zero,
                                &mut changed,
                                dst_val,
                                i32::from(*imm as i16) as u32,
                            );
                        }
                    }
                    "s_addk_i32" => {
                        if let Fields::Sop {
                            dst: Some(d),
                            imm: Some(imm),
                            ..
                        } = &inst.fields
                            && let Some(old) = const_operand(inst, *d, &consts)
                        {
                            record_const(
                                &mut consts,
                                &mut low16_zero,
                                &mut changed,
                                dst_val,
                                old.wrapping_add(i32::from(*imm as i16) as u32),
                            );
                        }
                    }
                    "s_bitset0_b32" | "s_bitset1_b32" if !sources.is_empty() => {
                        if let Fields::Sop { dst: Some(d), .. } = &inst.fields
                            && let Some(bit) = c_op(inst, sources[0], &consts)
                        {
                            let bit = bit & 31;
                            if let Some(old) = const_operand(inst, *d, &consts) {
                                let k = if name == "s_bitset1_b32" {
                                    old | (1u32 << bit)
                                } else {
                                    old & !(1u32 << bit)
                                };
                                record_const(
                                    &mut consts,
                                    &mut low16_zero,
                                    &mut changed,
                                    dst_val,
                                    k,
                                );
                            } else if lz_op(inst, *d, &consts, &low16_zero)
                                && (name == "s_bitset0_b32" || bit >= 16)
                            {
                                changed |= low16_zero.insert(dst_val);
                            }
                        }
                    }
                    _ if sources.len() >= 2 => {
                        let c0 = c_op(inst, sources[0], &consts);
                        let c1 = c_op(inst, sources[1], &consts);
                        let same_val = scalar_val(inst, sources[0])
                            .zip(scalar_val(inst, sources[1]))
                            .is_some_and(|(v0, v1)| v0 == v1);
                        let folded = match (c0, c1) {
                            (Some(a), Some(b)) => match name {
                                "s_bfm_b32" => Some(
                                    ((1u32.wrapping_shl(a & 31)).wrapping_sub(1))
                                        .wrapping_shl(b & 31),
                                ),
                                "s_lshl_b32" => Some(a.wrapping_shl(b & 31)),
                                "s_lshr_b32" => Some(a.wrapping_shr(b & 31)),
                                "s_ashr_i32" => Some(((a as i32).wrapping_shr(b & 31)) as u32),
                                "s_add_u32" | "s_add_i32" => Some(a.wrapping_add(b)),
                                "s_sub_u32" | "s_sub_i32" => Some(a.wrapping_sub(b)),
                                "s_mul_i32" => Some(a.wrapping_mul(b)),
                                "s_lshl1_add_u32" => Some(a.wrapping_shl(1).wrapping_add(b)),
                                "s_lshl2_add_u32" => Some(a.wrapping_shl(2).wrapping_add(b)),
                                "s_lshl3_add_u32" => Some(a.wrapping_shl(3).wrapping_add(b)),
                                "s_lshl4_add_u32" => Some(a.wrapping_shl(4).wrapping_add(b)),
                                "s_and_b32" => Some(a & b),
                                "s_andn2_b32" => Some(a & !b),
                                "s_or_b32" => Some(a | b),
                                "s_xor_b32" => Some(a ^ b),
                                "s_cselect_b32" if a == b => Some(a),
                                _ => None,
                            },
                            _ => match name {
                                "s_and_b32" | "s_mul_i32" if c0 == Some(0) || c1 == Some(0) => {
                                    Some(0)
                                }
                                "s_andn2_b32"
                                    if c0 == Some(0) || c1 == Some(u32::MAX) || same_val =>
                                {
                                    Some(0)
                                }
                                "s_xor_b32" | "s_sub_u32" | "s_sub_i32" if same_val => Some(0),
                                _ => None,
                            },
                        };
                        if let Some(k) = folded {
                            record_const(&mut consts, &mut low16_zero, &mut changed, dst_val, k);
                            continue;
                        }
                        let lz0 = lz_op(inst, sources[0], &consts, &low16_zero);
                        let lz1 = lz_op(inst, sources[1], &consts, &low16_zero);
                        let keeps_lz = match name {
                            "s_bfm_b32" | "s_lshl_b32" => c1.is_some_and(|b| (b & 31) >= 16),
                            "s_and_b32" => lz0 || lz1,
                            "s_andn2_b32" => lz0 || c1.is_some_and(|k| (k & 0xFFFF) == 0xFFFF),
                            "s_or_b32" | "s_xor_b32" | "s_cselect_b32" => lz0 && lz1,
                            _ => false,
                        };
                        if keeps_lz {
                            changed |= low16_zero.insert(dst_val);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    (consts, low16_zero)
}

fn compute_dominators(program: &Program) -> Vec<Vec<bool>> {
    let n = program.blocks.len();
    if n == 0 {
        return Vec::new();
    }
    let mut preds = vec![Vec::new(); n];
    let mut succs = vec![Vec::new(); n];
    for (bi, block) in program.blocks.iter().enumerate() {
        match block.exit {
            crate::ir::Exit::Jump(t) => {
                if t < n {
                    succs[bi].push(t);
                    preds[t].push(bi);
                }
            }
            crate::ir::Exit::Branch { taken, not_taken } => {
                if taken < n {
                    succs[bi].push(taken);
                    preds[taken].push(bi);
                }
                if not_taken < n {
                    succs[bi].push(not_taken);
                    preds[not_taken].push(bi);
                }
            }
            crate::ir::Exit::End | crate::ir::Exit::Indirect => {}
        }
    }
    let mut reachable = vec![false; n];
    let mut stack = vec![0usize];
    reachable[0] = true;
    while let Some(bi) = stack.pop() {
        for &s in &succs[bi] {
            if !reachable[s] {
                reachable[s] = true;
                stack.push(s);
            }
        }
    }
    let mut dom = vec![vec![true; n]; n];
    for (bi, row) in dom.iter_mut().enumerate() {
        if bi == 0 || !reachable[bi] || preds[bi].is_empty() {
            row.fill(false);
            row[bi] = true;
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for bi in 1..n {
            if !reachable[bi] || preds[bi].is_empty() {
                continue;
            }
            let mut next = vec![true; n];
            for &p in &preds[bi] {
                if !reachable[p] {
                    continue;
                }
                for d in 0..n {
                    next[d] &= dom[p][d];
                }
            }
            next[bi] = true;
            if next != dom[bi] {
                dom[bi] = next;
                changed = true;
            }
        }
    }
    dom
}

fn is_cross_lane_reader(inst: &Inst) -> bool {
    let name = inst.name();
    dpp_of(inst).is_some()
        || is_ds_wave_shuffle(name)
        || is_permlane(name)
        || matches!(
            name,
            "v_readfirstlane_b32"
                | "v_readlane_b32"
                | "v_writelane_b32"
                | "v_mbcnt_lo_u32_b32"
                | "v_mbcnt_hi_u32_b32"
                | "v_movrels_b32"
                | "v_movreld_b32"
                | "v_movrelsd_b32"
                | "v_movrelsd_2_b32"
                | "v_swap_b32"
                | "v_swaprel_b32"
        )
        || parse_mimg(name).is_some_and(|op| {
            matches!(op, MimgOp::GetLod) || matches!(op, MimgOp::Sample(m) if m.is_implicit_lod())
        })
}

fn is_unbased_global_load(inst: &Inst) -> bool {
    matches!(
        parse_global(inst.name()),
        Some(GlobalOp::LoadDwords(_) | GlobalOp::LoadSubword(_))
    ) && matches!(
        inst.fields,
        Fields::Flat {
            saddr: Some(Operand::Scalar { code, .. }),
            ..
        } if code == NULL
    )
}

fn eligible_dead_old_dst_inst(inst: &Inst, reg: u8) -> bool {
    let name = inst.name();
    if is_cross_lane_reader(inst) || reads_old_destination_reg(inst, reg) {
        return false;
    }
    if matches!(inst.fields, Fields::Vintrp { .. })
        || name.starts_with("v_interp_")
        || name.starts_with("v_dot")
        || matches!(
            name,
            "v_fmac_f32" | "v_mac_f32" | "v_mac_legacy_f32" | "v_fmac_f16" | "v_pk_fmac_f16"
        )
    {
        return false;
    }
    if matches!(
        parse_global(name),
        Some(GlobalOp::LoadDwords(_) | GlobalOp::LoadSubword(_) | GlobalOp::Atomic(_))
    ) {
        return true;
    }
    if typed_access(inst).is_none()
        && matches!(
            mubuf_op(inst),
            Some(MubufOp::LoadDwords(_) | MubufOp::LoadSubword(_) | MubufOp::Atomic(_))
        )
    {
        return true;
    }
    if matches!(
        parse_scratch(name),
        Some(ScratchOp::LoadDwords(_) | ScratchOp::LoadSubword(_))
    ) {
        return true;
    }
    matches!(
        name,
        "v_mov_b32"
            | "v_cndmask_b32"
            | "v_fma_mix_f32"
            | "v_fma_mixlo_f16"
            | "v_fma_mixhi_f16"
            | "v_add_co_u32"
            | "v_add_co_ci_u32"
            | "v_sub_co_u32"
            | "v_subrev_co_u32"
            | "v_sub_co_ci_u32"
            | "v_subrev_co_ci_u32"
    ) || alu_spec(name).is_some()
}

fn compute_dead_pc_old_dst(
    program: &Program,
    uses_exec: bool,
    all_active: &HashSet<Value>,
    hi_all_active: &HashSet<Value>,
    nonempty_exec: &[HashSet<ExecState>],
    plan: &PcRelPlan,
    exec_dom: &mut ExecDom,
) -> HashSet<(usize, usize, u8)> {
    let mut out = HashSet::new();
    if plan.values.is_empty() && plan.mixed_phis.is_empty() {
        return out;
    }
    let exec_reg = Reg::S(crate::ir::EXEC);
    let dom = compute_dominators(program);
    let mut def_block: HashMap<Value, Option<usize>> = HashMap::new();
    for &(_, val) in &program.inputs {
        def_block.insert(val, None);
    }
    let mut phi_uses: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
    let mut inst_uses: HashMap<Value, Vec<(usize, usize, Reg)>> = HashMap::new();
    let mut op_reads: Vec<Vec<Vec<Reg>>> = Vec::with_capacity(program.blocks.len());
    for (bi, block) in program.blocks.iter().enumerate() {
        for (pi, phi) in block.phis.iter().enumerate() {
            def_block.insert(phi.value, Some(bi));
            for &arg in &phi.args {
                if arg != phi.value {
                    phi_uses.entry(arg).or_default().push((bi, pi));
                }
            }
        }
        let mut block_reads = Vec::with_capacity(block.insts.len());
        for (ii, inst) in block.insts.iter().enumerate() {
            for &(_, val) in &inst.writes {
                def_block.insert(val, Some(bi));
            }
            for &(reg, val) in &inst.reads {
                if matches!(reg, Reg::V(_)) {
                    inst_uses.entry(val).or_default().push((bi, ii, reg));
                }
            }
            block_reads.push(crate::ir::operand_reads(program, inst));
        }
        op_reads.push(block_reads);
    }

    let dword_strictly_dominates_block = |val: Value, phi_bi: usize| -> bool {
        let canon = canon_exec(&plan.exec_alias, val);
        match def_block.get(&canon).copied() {
            Some(None) => true,
            Some(Some(def_bi)) => def_bi != phi_bi && dom[phi_bi][def_bi],
            None => false,
        }
    };
    let exec_strictly_dominates_block = |write_exec: ExecState, phi_bi: usize| -> bool {
        dword_strictly_dominates_block(write_exec.lo, phi_bi)
            && write_exec
                .hi
                .is_none_or(|wh| dword_strictly_dominates_block(wh, phi_bi))
    };

    let mut dead_outside = |root: Value,
                            write_exec: ExecState,
                            old_val: Value,
                            site: (usize, usize, u8)|
     -> bool {
        if !uses_exec {
            return true;
        }
        if all_active.contains(&write_exec.lo)
            && write_exec.hi.is_none_or(|h| hi_all_active.contains(&h))
        {
            return true;
        }
        let old_only_used_here = phi_uses.get(&old_val).is_none_or(Vec::is_empty)
            && inst_uses.get(&old_val).is_some_and(|ius| {
                ius.iter()
                    .all(|&(ubi, uii, ureg)| ubi == site.0 && uii == site.1 && ureg == Reg::V(site.2))
            });
        let mut queue = VecDeque::new();
        let mut seen = HashSet::new();
        seen.insert(root);
        queue.push_back(root);
        while let Some(v) = queue.pop_front() {
            if let Some(pus) = phi_uses.get(&v) {
                for &(phi_bi, phi_idx) in pus {
                    let phi = &program.blocks[phi_bi].phis[phi_idx];
                    if old_only_used_here && phi.value == old_val {
                        continue;
                    }
                    if !matches!(phi.reg, Reg::V(_))
                        || plan.mixed_phis.contains(&phi.value)
                        || !exec_strictly_dominates_block(write_exec, phi_bi)
                    {
                        return false;
                    }
                    if seen.insert(phi.value) {
                        queue.push_back(phi.value);
                    }
                }
            }
            if let Some(ius) = inst_uses.get(&v) {
                for &(bi, ii, reg) in ius {
                    let inst = &program.blocks[bi].insts[ii];
                    let Some(use_exec) = cur_exec_of_inst(program, inst) else {
                        return false;
                    };
                    if !exec_dom.exec_dominates(write_exec, use_exec) {
                        return false;
                    }
                    if is_cross_lane_reader(inst) {
                        let use_all_active = all_active.contains(&use_exec.lo)
                            && use_exec.hi.is_none_or(|h| hi_all_active.contains(&h));
                        if !(inst.name() == "v_readfirstlane_b32"
                            && (use_all_active
                                || nonempty_exec[bi]
                                    .contains(&canon_exec_state(&plan.exec_alias, use_exec))))
                        {
                            return false;
                        }
                    }
                    for &(wreg, dst2) in &inst.writes {
                        if wreg == reg && seen.insert(dst2) {
                            queue.push_back(dst2);
                        }
                    }
                }
            }
        }
        true
    };

    let _ = exec_reg;
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            let write_exec = if uses_exec {
                let Some(es) = cur_exec_of_inst(program, inst) else {
                    continue;
                };
                es
            } else {
                ExecState {
                    lo: Value(0),
                    hi: None,
                }
            };
            for &(reg, dst_val) in &inst.writes {
                let Reg::V(r) = reg else {
                    continue;
                };
                let Some(old) = inst.read(reg) else {
                    continue;
                };
                if !plan.is_pc(old) && !plan.is_mixed_phi(old) {
                    continue;
                }
                if !eligible_dead_old_dst_inst(inst, r) {
                    continue;
                }
                if op_reads[bi][ii].contains(&reg) && !is_unbased_global_load(inst) {
                    continue;
                }
                if dead_outside(dst_val, write_exec, old, (bi, ii, r)) {
                    out.insert((bi, ii, r));
                }
            }
        }
    }
    out
}

pub(super) fn smem_load_dwords(name: &str) -> Option<usize> {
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
    pub(super) fn is_empty(&self) -> bool {
        self.values.is_empty() && self.mixed_phis.is_empty()
    }

    pub(super) fn get(&self, value: Value) -> Option<PcVal> {
        self.values.get(&value).copied()
    }

    pub(super) fn is_pc(&self, value: Value) -> bool {
        self.values.contains_key(&value)
    }

    pub(super) fn is_mixed_phi(&self, value: Value) -> bool {
        self.mixed_phis.contains(&value)
    }

    pub(super) fn rodata_span(&self) -> Option<(u32, u32)> {
        self.rodata_span
    }

    pub(super) fn rodata_dwords(&self) -> u32 {
        match self.rodata_span {
            Some((lo, hi)) => (hi - lo).div_ceil(4),
            None => 0,
        }
    }

    pub(super) fn smem_load(&self, site: (usize, usize)) -> Option<&SmemPcLoad> {
        self.smem_loads.get(&site)
    }

    pub(super) fn sbuf_island(&self, site: (usize, usize)) -> Option<(u32, u32)> {
        self.sbuf_loads.get(&site).copied()
    }

    pub(super) fn mubuf_island(&self, site: (usize, usize)) -> Option<(u32, u32)> {
        self.mubuf_loads.get(&site).copied()
    }

    pub(super) fn global_island(&self, site: (usize, usize)) -> Option<(u32, u32)> {
        self.global_loads.get(&site).copied()
    }

    pub(super) fn is_rodata_mem_load(&self, site: (usize, usize)) -> bool {
        self.mubuf_loads.contains_key(&site) || self.global_loads.contains_key(&site)
    }

    pub(super) fn is_used_vgpr_pc(&self, value: Value) -> bool {
        self.used_vgpr_pc.contains(&value)
    }

    pub(super) fn dead_pc_old_dst(&self) -> &HashSet<(usize, usize, u8)> {
        &self.dead_pc_old_dst
    }

    pub(super) fn is_dead_pc_old_dst(&self, site: (usize, usize), reg: u8) -> bool {
        self.dead_pc_old_dst.contains(&(site.0, site.1, reg))
    }

    pub(super) fn all_pc_reads_dead_old_dst(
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

    fn exec_dominates(&self, written: ExecState, cur: ExecState) -> bool {
        exec_dominates_with(&self.exec_sub_of, &self.exec_alias, written, cur)
    }

    pub(super) fn is_pc_smem_base(&self, inst: &Inst, base: u8) -> bool {
        if self.values.is_empty() {
            return false;
        }
        inst.read(Reg::S(base)).is_some_and(|v| self.is_pc(v))
            || inst.read(Reg::S(base + 1)).is_some_and(|v| self.is_pc(v))
    }

    pub(super) fn is_pc_global_addr(&self, inst: &Inst, saddr: u8, addr: Option<&Operand>) -> bool {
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
    pub(super) fn collect_literals(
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
    pub(super) fn rodata_words(&self, program: &Program) -> Vec<u32> {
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

    fn island_of(&self, addr: u32) -> Option<(u32, u32)> {
        let idx = self.islands.partition_point(|&(lo, _)| lo <= addr);
        let (lo, hi) = idx
            .checked_sub(1)
            .and_then(|i| self.islands.get(i).copied())?;
        (addr >= lo && addr < hi).then_some((lo, hi))
    }

    fn overlaps_code(&self, start: usize, end: usize) -> bool {
        if start >= end {
            return false;
        }
        let idx = self.code_intervals.partition_point(|&(cs, _)| cs < end);
        self.code_intervals[..idx].iter().any(|&(_, ce)| ce > start)
    }

    pub(super) fn build(
        program: &Program,
        const_u32: &HashMap<Value, u32>,
        types: &HashMap<Value, Ty>,
        entry_preheader: bool,
        uses_exec: bool,
        all_active: &HashSet<Value>,
        hi_all_active: &HashSet<Value>,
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
            dead_pc_old_dst: HashSet::new(),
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
                } else if super::buffer_load_dwords(name) != 0 {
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
                                        && cur_exec.is_some_and(|ce| exec_dom.exec_dominates(we, ce))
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

        plan.dead_pc_old_dst = compute_dead_pc_old_dst(
            program,
            uses_exec,
            all_active,
            hi_all_active,
            &nonempty_exec,
            &plan,
            &mut exec_dom,
        );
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

    pub(super) fn validate_static_load(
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

    pub(super) fn resolve_dynamic_island(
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

    pub(super) fn smem_error(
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

    pub(super) fn vsharp_error(&self, inst: &Inst, base: u8, imm: i32) -> &'static str {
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

    pub(super) fn global_error(&self, inst: &Inst, uses_exec: bool) -> &'static str {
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
