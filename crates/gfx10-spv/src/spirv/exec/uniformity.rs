use super::alu_spec::Ty;
use super::helper_lane::HelperUniform;
use super::is_exec_reg;
use super::queries::{SaveExecOp, saveexec_op, scalar_operand_value};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use std::collections::{HashMap, HashSet};

/// The values that can differ between the lanes of one wave (RFC 0013 section
/// 11.4). Every other value is wave-uniform: an SGPR holds one value for the
/// whole wave, so only what a lane computed can make it differ.
///
/// A value is lane-varying when it is a VGPR (or a VGPR input), a lane mask
/// (`EXEC`, `VCC`, an ordinary `Ty::Bool` mask dword or its `mask_high` high
/// half), anything a vector instruction wrote to an SGPR other than
/// `v_readfirstlane_b32` and `v_readlane_b32` with a uniform lane select, a
/// scalar result with a lane-varying operand (except wave-uniform `Reg::Scc`,
/// mask-to-integer bit scans/popcounts, and `Ty::U32` ballot materializations
/// whose SPIR-V emission produces one wave-uniform `u32`), or a phi with a
/// lane-varying argument (except a `Ty::Bool` / `mask_high` arm balloted into a
/// `Ty::U32` ordinary-SGPR phi).
pub(in crate::spirv) fn lane_varying_values(
    program: &Program,
    types: &HashMap<Value, Ty>,
    mask_high: &HashSet<Value>,
) -> HashSet<Value> {
    let is_mask_value = |reg: Reg, value: Value| -> bool {
        is_exec_reg(reg)
            || (reg != Reg::Scc
                && (types.get(&value).copied() == Some(Ty::Bool) || mask_high.contains(&value)))
    };
    let mut varying = HashSet::new();
    for &(reg, value) in &program.inputs {
        if matches!(reg, Reg::V(_)) || is_mask_value(reg, value) {
            varying.insert(value);
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for block in &program.blocks {
            for phi in &block.phis {
                if phi.reg == Reg::Scc || varying.contains(&phi.value) {
                    continue;
                }
                let ballot_arm_phi = matches!(phi.reg, Reg::S(code) if code < crate::ir::VCC)
                    && types.get(&phi.value).copied() != Some(Ty::Bool)
                    && !mask_high.contains(&phi.value);
                let arg_varying = phi.args.iter().any(|&arg| {
                    varying.contains(&arg)
                        && !(ballot_arm_phi
                            && (types.get(&arg).copied() == Some(Ty::Bool)
                                || mask_high.contains(&arg)))
                });
                if matches!(phi.reg, Reg::V(_)) || is_mask_value(phi.reg, phi.value) || arg_varying
                {
                    varying.insert(phi.value);
                    changed = true;
                }
            }
            for inst in &block.insts {
                let name = inst.name();
                let scalar_family = matches!(
                    inst.fields,
                    Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }
                );
                let lane_select_only = matches!(name, "v_readfirstlane_b32" | "v_readlane_b32");
                let mask_to_u32 = matches!(
                    name,
                    "s_bcnt1_i32_b32"
                        | "s_bcnt1_i32_b64"
                        | "s_ff1_i32_b32"
                        | "s_ff1_i32_b64"
                        | "s_flbit_i32_b32"
                        | "s_flbit_i32_b64"
                        | "s_flbit_i32_i64"
                        | "s_mov_b32"
                        | "s_cselect_b32"
                        | "s_cselect_b64"
                        | "s_and_b32"
                        | "s_or_b32"
                        | "s_xor_b32"
                        | "s_andn2_b32"
                        | "s_orn2_b32"
                        | "s_nand_b32"
                        | "s_nor_b32"
                        | "s_xnor_b32"
                        | "s_not_b32"
                        | "s_and_b64"
                        | "s_or_b64"
                        | "s_xor_b64"
                        | "s_andn2_b64"
                        | "s_orn2_b64"
                        | "s_nand_b64"
                        | "s_nor_b64"
                        | "s_xnor_b64"
                );
                for &(reg, value) in &inst.writes {
                    if reg == Reg::Scc || varying.contains(&value) {
                        continue;
                    }
                    let u32_scalar_dst = matches!(reg, Reg::S(_))
                        && !is_exec_reg(reg)
                        && types.get(&value).copied() != Some(Ty::Bool)
                        && !mask_high.contains(&value);
                    let operand_varying = inst.reads.iter().any(|&(r, v)| {
                        if lane_select_only && (matches!(r, Reg::V(_)) || is_exec_reg(r)) {
                            return false;
                        }
                        if mask_to_u32 && u32_scalar_dst && is_mask_value(r, v) {
                            return false;
                        }
                        varying.contains(&v)
                    });
                    let lane_value = matches!(reg, Reg::V(_))
                        || is_mask_value(reg, value)
                        || !(scalar_family || lane_select_only)
                        || operand_varying;
                    if lane_value && varying.insert(value) {
                        changed = true;
                    }
                }
            }
        }
    }
    varying
}

/// Scalar SSA values tainted by `v_readfirstlane_b32` / `v_readlane_b32`,
/// which can depend on helper lanes under WQM when Vulkan excludes helpers.
pub(in crate::spirv) fn readlane_tainted_values(
    program: &Program,
    is_helper_off: impl Fn(Value) -> bool,
) -> HashSet<Value> {
    let empty = HashSet::new();
    readlane_tainted_values_impl(program, is_helper_off, true, &empty)
}

pub(in crate::spirv) fn readlane_tainted_values_excluding(
    program: &Program,
    is_helper_off: impl Fn(Value) -> bool,
    exempt_sites: &HashSet<(usize, usize)>,
) -> HashSet<Value> {
    readlane_tainted_values_impl(program, is_helper_off, true, exempt_sites)
}

/// Scalar SSA values tainted only by `v_readlane_b32` (for coupled
/// `v_readfirstlane_b32` precision inside `helper_lane.rs`).
pub(in crate::spirv) fn readlane_only_tainted_values_excluding(
    program: &Program,
    is_helper_off: impl Fn(Value) -> bool,
    exempt_sites: &HashSet<(usize, usize)>,
) -> HashSet<Value> {
    readlane_tainted_values_impl(program, is_helper_off, false, exempt_sites)
}

fn readlane_tainted_values_impl(
    program: &Program,
    is_helper_off: impl Fn(Value) -> bool,
    include_readfirstlane: bool,
    exempt_sites: &HashSet<(usize, usize)>,
) -> HashSet<Value> {
    let mut tainted: HashSet<Value> = HashSet::new();
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            if exempt_sites.contains(&(bi, ii)) {
                continue;
            }
            if inst.name() == "v_readlane_b32"
                || (include_readfirstlane && inst.name() == "v_readfirstlane_b32")
            {
                for &(_, written) in &inst.writes {
                    tainted.insert(written);
                }
            }
        }
    }
    let exec_lo = Reg::S(crate::ir::EXEC);
    let exec_hi = Reg::S(crate::ir::EXEC + 1);
    let is_exec_reg_read = |r: Reg| r == exec_lo || (program.wave64 && r == exec_hi);
    let has_untainted_helper_off = |inst: &Inst, op: &Operand, tainted: &HashSet<Value>| {
        scalar_operand_value(inst, op).is_some_and(|v| is_helper_off(v) && !tainted.contains(&v))
    };
    let op_is_explicit_exec = |op: &Operand| {
        matches!(*op, Operand::Const(252))
            || matches!(*op, Operand::Scalar { code, .. } if is_exec_reg(Reg::S(code)))
    };
    loop {
        let mut changed = false;
        for block in &program.blocks {
            for phi in &block.phis {
                if !tainted.contains(&phi.value) && phi.args.iter().any(|a| tainted.contains(a)) {
                    tainted.insert(phi.value);
                    changed = true;
                }
            }
            for inst in &block.insts {
                let name = inst.name();
                if matches!(name, "s_and_b32" | "s_and_b64")
                    && let Fields::Sop { src, .. } = &inst.fields
                    && src
                        .iter()
                        .take(2)
                        .any(|op| has_untainted_helper_off(inst, op, &tainted))
                {
                    continue;
                }
                if matches!(name, "s_andn2_b32" | "s_andn2_b64")
                    && let Fields::Sop { src, .. } = &inst.fields
                    && src
                        .first()
                        .is_some_and(|op| has_untainted_helper_off(inst, op, &tainted))
                {
                    continue;
                }
                if let Some((op, _)) = saveexec_op(name)
                    && let Fields::Sop { src, .. } = &inst.fields
                {
                    let old_exec_tainted = inst
                        .reads
                        .iter()
                        .any(|&(r, v)| is_exec_reg_read(r) && tainted.contains(&v));
                    let old_exec_helper_off = inst
                        .read(exec_lo)
                        .is_some_and(|v| is_helper_off(v) && !tainted.contains(&v));
                    let src0_tainted = src
                        .first()
                        .and_then(|op| scalar_operand_value(inst, op))
                        .is_some_and(|v| tainted.contains(&v));
                    let src0_helper_off = src
                        .first()
                        .is_some_and(|op| has_untainted_helper_off(inst, op, &tainted));
                    let new_exec_tainted = match op {
                        SaveExecOp::And => {
                            (old_exec_tainted || src0_tainted)
                                && !(old_exec_helper_off || src0_helper_off)
                        }
                        SaveExecOp::AndN1 => {
                            (old_exec_tainted || src0_tainted) && !old_exec_helper_off
                        }
                        SaveExecOp::AndN2 => (old_exec_tainted || src0_tainted) && !src0_helper_off,
                        _ => old_exec_tainted || src0_tainted,
                    };
                    for &(r, written) in &inst.writes {
                        if is_exec_reg(r) {
                            if new_exec_tainted && !is_helper_off(written) {
                                changed |= tainted.insert(written);
                            }
                        } else if old_exec_tainted && !is_helper_off(written) {
                            changed |= tainted.insert(written);
                        }
                    }
                    continue;
                }
                let has_explicit_exec_op = match &inst.fields {
                    Fields::Sop { src, .. } => src.iter().any(op_is_explicit_exec),
                    Fields::Valu(v) => v.src.iter().any(op_is_explicit_exec),
                    _ => false,
                };
                let non_implicit_tainted = inst.reads.iter().any(|&(r, v)| {
                    tainted.contains(&v) && (!is_exec_reg_read(r) || has_explicit_exec_op)
                });
                let any_tainted =
                    non_implicit_tainted || inst.reads.iter().any(|&(_, v)| tainted.contains(&v));
                if any_tainted {
                    for &(_, written) in &inst.writes {
                        if non_implicit_tainted || !is_helper_off(written) {
                            changed |= tainted.insert(written);
                        }
                    }
                }
            }
        }
        if !changed {
            return tainted;
        }
    }
}

/// Resolve a pure `v_mov_b32 v, K` instruction whose source is a wave-uniform
/// constant or dominating wave-uniform SGPR (never a VGPR or modifier form).
pub(in crate::spirv) fn uniform_mov_k(
    inst: &Inst,
    const_u32: &HashMap<Value, u32>,
    is_uniform_sgpr: &dyn Fn(Value) -> bool,
) -> Option<HelperUniform> {
    if inst.name() != "v_mov_b32" || super::valu_unsupported_modifier(inst) {
        return None;
    }
    let Fields::Valu(v) = &inst.fields else {
        return None;
    };
    if v.sdwa.is_some()
        || v.dpp.is_some()
        || v.abs != 0
        || v.neg != 0
        || v.clamp
        || v.omod != 0
        || (v.opsel & 0xF) != 0
    {
        return None;
    }
    match v.src.first().copied()? {
        Operand::Scalar { code, .. } if code == NULL => Some(HelperUniform::Const(0)),
        Operand::Scalar { code, dwords: 1 } => inst.read(Reg::S(code)).and_then(|sv| {
            if let Some(&bits) = const_u32.get(&sv) {
                Some(HelperUniform::Const(bits))
            } else if is_uniform_sgpr(sv) {
                Some(HelperUniform::Value(sv))
            } else {
                None
            }
        }),
        op => super::inline_bits(&op).map(HelperUniform::Const),
    }
}

pub(in crate::spirv) fn canonical_scalar_map(program: &Program) -> HashMap<Value, Value> {
    let mut canon: HashMap<Value, Value> = HashMap::new();
    for &(_, v) in &program.inputs {
        canon.insert(v, v);
    }
    for block in &program.blocks {
        for phi in &block.phis {
            canon.insert(phi.value, phi.value);
        }
        for inst in &block.insts {
            for &(_, w) in &inst.writes {
                canon.insert(w, w);
            }
        }
    }
    loop {
        let mut changed = false;
        for block in &program.blocks {
            for phi in &block.phis {
                if !phi.args.is_empty() {
                    let first = phi.args[0];
                    let root0 = canon.get(&first).copied().unwrap_or(first);
                    let all_same = phi
                        .args
                        .iter()
                        .all(|&a| a == phi.value || canon.get(&a).copied().unwrap_or(a) == root0);
                    if all_same && canon.get(&phi.value).copied() != Some(root0) {
                        canon.insert(phi.value, root0);
                        changed = true;
                    }
                }
            }
            for inst in &block.insts {
                let name = inst.name();
                let Fields::Sop { src, .. } = &inst.fields else {
                    continue;
                };
                match name {
                    "s_mov_b32" | "s_mov_b64" => {
                        let is_b32 = name == "s_mov_b32";
                        let src_pair = match src.first().copied() {
                            Some(Operand::Scalar { code, dwords }) => {
                                let lo = inst.read(Reg::S(code));
                                let hi = if !is_b32 && dwords == 2 {
                                    code.checked_add(1).and_then(|c| inst.read(Reg::S(c)))
                                } else {
                                    None
                                };
                                (lo, hi)
                            }
                            Some(Operand::Const(251)) => (
                                inst.read(Reg::S(crate::ir::VCC)),
                                (!is_b32)
                                    .then(|| inst.read(Reg::S(crate::ir::VCC + 1)))
                                    .flatten(),
                            ),
                            Some(Operand::Const(252)) => (
                                inst.read(Reg::S(crate::ir::EXEC)),
                                (!is_b32)
                                    .then(|| inst.read(Reg::S(crate::ir::EXEC + 1)))
                                    .flatten(),
                            ),
                            _ => (None, None),
                        };
                        let dst_regs: Vec<(Reg, Value)> = inst
                            .writes
                            .iter()
                            .copied()
                            .filter(|(r, _)| *r != Reg::Scc)
                            .collect();
                        if let (Some(lo), Some(&(_, w_lo))) = (src_pair.0, dst_regs.first()) {
                            let r_lo = canon.get(&lo).copied().unwrap_or(lo);
                            if canon.get(&w_lo).copied() != Some(r_lo) {
                                canon.insert(w_lo, r_lo);
                                changed = true;
                            }
                        }
                        if let (Some(hi), Some(&(_, w_hi))) = (src_pair.1, dst_regs.get(1)) {
                            let r_hi = canon.get(&hi).copied().unwrap_or(hi);
                            if canon.get(&w_hi).copied() != Some(r_hi) {
                                canon.insert(w_hi, r_hi);
                                changed = true;
                            }
                        }
                    }
                    name if saveexec_op(name).is_some() => {
                        let saved: Vec<(Reg, Value)> = inst
                            .writes
                            .iter()
                            .copied()
                            .filter(|(r, _)| *r != Reg::Scc && !is_exec_reg(*r))
                            .collect();
                        if let Some(exec_lo) = inst.read(Reg::S(crate::ir::EXEC))
                            && let Some(&(_, w_lo)) = saved.first()
                        {
                            let r_lo = canon.get(&exec_lo).copied().unwrap_or(exec_lo);
                            if canon.get(&w_lo).copied() != Some(r_lo) {
                                canon.insert(w_lo, r_lo);
                                changed = true;
                            }
                        }
                        if program.wave64
                            && let Some(exec_hi) = inst.read(Reg::S(crate::ir::EXEC + 1))
                            && let Some(&(_, w_hi)) = saved.get(1)
                        {
                            let r_hi = canon.get(&exec_hi).copied().unwrap_or(exec_hi);
                            if canon.get(&w_hi).copied() != Some(r_hi) {
                                canon.insert(w_hi, r_hi);
                                changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            return canon;
        }
    }
}
