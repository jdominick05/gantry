//! Mask-writer helpers, wave64 pair_hi pairing, and constant-zero /
//! constant-all-ones mask analysis.

use super::{is_exec_masked_mask_writer, is_exec_reg, is_zero_op, pruned_greatest_fixpoint};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use std::collections::{HashMap, HashSet};

fn is_all_ones_op(src: &[Operand], i: usize) -> bool {
    matches!(src.get(i), Some(Operand::Const(193)))
}

pub(super) fn is_all_ones_mask_op(src: &[Operand], i: usize, wave64: bool) -> bool {
    is_all_ones_op(src, i) || (!wave64 && matches!(src.get(i), Some(Operand::Literal(u32::MAX))))
}

pub(super) fn write_pairs(inst: &Inst) -> Vec<(Reg, Value, Option<Value>)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < inst.writes.len() {
        let (r, v) = inst.writes[i];
        if r == Reg::Scc {
            i += 1;
            continue;
        }
        let hi = match (r, inst.writes.get(i + 1)) {
            (Reg::S(c), Some(&(Reg::S(c2), v2))) if c2 == c + 1 => {
                i += 2;
                Some(v2)
            }
            _ => {
                i += 1;
                None
            }
        };
        out.push((r, v, hi));
    }
    out
}

pub(super) fn low_mask_write_allowed(reg: Reg, wave64: bool) -> bool {
    match reg {
        Reg::S(c) if !wave64 && (c == crate::ir::EXEC + 1 || c == crate::ir::VCC + 1) => false,
        Reg::S(_) => true,
        _ => false,
    }
}

/// Reads the low mask dword `Value` of explicit SOP operand `i`, enforcing
/// wave64 pair matching (`pair_hi`) and wave32 `!mask_high` / non-high-reg
/// invariants.
pub(super) fn mask_src_value(
    inst: &Inst,
    src: &[Operand],
    i: usize,
    wave64: bool,
    is_b32: bool,
    mask_high: &HashSet<Value>,
    pair_hi: &HashMap<Value, Value>,
) -> Option<Value> {
    let &Operand::Scalar { code, dwords } = src.get(i)? else {
        return None;
    };
    if is_b32 {
        if wave64 || dwords != 1 || code == crate::ir::EXEC + 1 || code == crate::ir::VCC + 1 {
            return None;
        }
        let v = inst.read(Reg::S(code))?;
        (!mask_high.contains(&v)).then_some(v)
    } else {
        if dwords != 2 {
            return None;
        }
        let lo = inst.read(Reg::S(code))?;
        if wave64 {
            let hi = code.checked_add(1).and_then(|c| inst.read(Reg::S(c)))?;
            (pair_hi.get(&lo) == Some(&hi)).then_some(lo)
        } else {
            (!mask_high.contains(&lo)).then_some(lo)
        }
    }
}

pub(super) fn mask_exec_in(
    inst: &Inst,
    wave64: bool,
    pair_hi: &HashMap<Value, Value>,
) -> Option<Value> {
    let lo = inst.read(Reg::S(crate::ir::EXEC))?;
    if wave64 {
        let hi = inst.read(Reg::S(crate::ir::EXEC + 1))?;
        (pair_hi.get(&lo) == Some(&hi)).then_some(lo)
    } else {
        Some(lo)
    }
}

pub(super) fn push_low_writes(
    inst: &Inst,
    wave64: bool,
    pair_hi: Option<&HashMap<Value, Value>>,
    out: &mut Vec<Value>,
) {
    for (r, w, _) in write_pairs(inst) {
        if low_mask_write_allowed(r, wave64)
            && pair_hi.is_none_or(|ph| !wave64 || ph.contains_key(&w))
        {
            out.push(w);
        }
    }
}

pub(super) fn push_saveexec_writes(
    inst: &Inst,
    wave64: bool,
    pair_hi: Option<&HashMap<Value, Value>>,
    exec_ok: bool,
    saved_ok: bool,
    out: &mut Vec<Value>,
) {
    for (r, w, _) in write_pairs(inst) {
        if !low_mask_write_allowed(r, wave64)
            || pair_hi.is_some_and(|ph| wave64 && !ph.contains_key(&w))
        {
            continue;
        }
        if (is_exec_reg(r) && exec_ok) || (!is_exec_reg(r) && saved_ok) {
            out.push(w);
        }
    }
}

pub(super) fn is_b32_sop(name: &str) -> bool {
    name.ends_with("_b32")
}

pub(super) fn is_modeled_mask_sop(name: &str, wave64: bool) -> bool {
    let b32_ok = !wave64;
    if let Some((_, is_b32)) = super::exec::saveexec_op(name) {
        return !is_b32 || b32_ok;
    }
    match name {
        "s_mov_b64" | "s_not_b64" | "s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64"
        | "s_orn2_b64" | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64" | "s_cselect_b64"
        | "s_wqm_b64" | "s_andn1_wrexec_b64" | "s_andn2_wrexec_b64" => true,
        "s_mov_b32" | "s_not_b32" | "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32"
        | "s_orn2_b32" | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32" | "s_cselect_b32"
        | "s_wqm_b32" | "s_andn1_wrexec_b32" | "s_andn2_wrexec_b32" => b32_ok,
        _ => false,
    }
}

/// For `program.wave64`, computes valid 64-bit mask `(lo, hi)` pairs via a
/// closed pruned greatest fixpoint so mismatched/partial upper-dword writes or
/// seedless phi cycles can never pass as a valid 64-bit mask pair.
pub(super) fn compute_pair_hi(program: &Program, ep: bool) -> HashMap<Value, Value> {
    if !program.wave64 {
        return HashMap::new();
    }
    let mut seeds = HashMap::new();
    if let (Some(&(_, lo)), Some(&(_, hi))) = (
        program
            .inputs
            .iter()
            .find(|(r, _)| *r == Reg::S(crate::ir::EXEC)),
        program
            .inputs
            .iter()
            .find(|(r, _)| *r == Reg::S(crate::ir::EXEC + 1)),
    ) {
        seeds.insert(lo, hi);
    }

    let entry_pair = |reg: Reg, map: &HashMap<Value, Value>| -> Option<(Value, Value)> {
        let Reg::S(c) = reg else {
            return None;
        };
        let lo = program
            .inputs
            .iter()
            .find(|(r, _)| *r == Reg::S(c))
            .map(|&(_, v)| v)?;
        let hi = program
            .inputs
            .iter()
            .find(|(r, _)| *r == Reg::S(c + 1))
            .map(|&(_, v)| v)?;
        (map.get(&lo) == Some(&hi)).then_some((lo, hi))
    };

    // Collect candidate phi pairs `(p_lo, p_hi)` for `(Reg::S(c), Reg::S(c + 1))`.
    let mut phi_pairs: Vec<(usize, &crate::ir::Phi, &crate::ir::Phi)> = Vec::new();
    for (bi, block) in program.blocks.iter().enumerate() {
        for p_lo in &block.phis {
            let Reg::S(c) = p_lo.reg else {
                continue;
            };
            if c == crate::ir::M0 {
                continue;
            }
            let Some(hi_reg) = c.checked_add(1).map(Reg::S) else {
                continue;
            };
            let Some(p_hi) = block.phis.iter().find(|p| p.reg == hi_reg) else {
                continue;
            };
            if p_lo.args.len() != p_hi.args.len() {
                continue;
            }
            if !p_lo.args.is_empty() || (ep && bi == 0 && entry_pair(p_lo.reg, &seeds).is_some()) {
                phi_pairs.push((bi, p_lo, p_hi));
            }
        }
    }

    let mut active_phis: HashSet<(Value, Value)> = phi_pairs
        .iter()
        .map(|&(_, lo, hi)| (lo.value, hi.value))
        .collect();

    let phi_all =
        |bi: usize, p_lo: &crate::ir::Phi, p_hi: &crate::ir::Phi, map: &HashMap<Value, Value>| {
            (!(ep && bi == 0) || entry_pair(p_lo.reg, map).is_some())
                && !p_lo.args.is_empty()
                && p_lo.args.iter().zip(&p_hi.args).all(|(&a_lo, &a_hi)| {
                    (a_lo == p_lo.value && a_hi == p_hi.value) || map.get(&a_lo) == Some(&a_hi)
                })
        };

    let step_inst =
        |inst: &Inst, premise: &HashMap<Value, Value>, out: &mut Vec<(Value, Value)>| {
            let name = inst.name();
            if is_exec_masked_mask_writer(inst) {
                let exec_ok = inst
                    .read(Reg::S(crate::ir::EXEC))
                    .zip(inst.read(Reg::S(crate::ir::EXEC + 1)))
                    .is_some_and(|(lo, hi)| premise.get(&lo) == Some(&hi));
                if exec_ok {
                    for (r, lo, hi) in write_pairs(inst) {
                        if matches!(r, Reg::S(_))
                            && let Some(hi) = hi
                        {
                            out.push((lo, hi));
                        }
                    }
                }
                return;
            }
            let Fields::Sop { src, .. } = &inst.fields else {
                return;
            };
            if !is_modeled_mask_sop(name, true) {
                return;
            }
            let op_ok = |i: usize| -> bool {
                if is_zero_op(src, i) || is_all_ones_op(src, i) {
                    return true;
                }
                let Some(&Operand::Scalar { code, dwords: 2 }) = src.get(i) else {
                    return false;
                };
                inst.read(Reg::S(code))
                    .zip(code.checked_add(1).and_then(|c| inst.read(Reg::S(c))))
                    .is_some_and(|(lo, hi)| premise.get(&lo) == Some(&hi))
            };
            let exec_ok = inst
                .read(Reg::S(crate::ir::EXEC))
                .zip(inst.read(Reg::S(crate::ir::EXEC + 1)))
                .is_some_and(|(lo, hi)| premise.get(&lo) == Some(&hi));
            match name {
                "s_mov_b64" | "s_not_b64" | "s_wqm_b64" => {
                    if op_ok(0) {
                        for (r, lo, hi) in write_pairs(inst) {
                            if matches!(r, Reg::S(_))
                                && let Some(hi) = hi
                            {
                                out.push((lo, hi));
                            }
                        }
                    }
                }
                "s_and_b64" => {
                    if is_zero_op(src, 0) || is_zero_op(src, 1) || (op_ok(0) && op_ok(1)) {
                        for (r, lo, hi) in write_pairs(inst) {
                            if matches!(r, Reg::S(_))
                                && let Some(hi) = hi
                            {
                                out.push((lo, hi));
                            }
                        }
                    }
                }
                "s_or_b64" => {
                    if is_all_ones_op(src, 0) || is_all_ones_op(src, 1) || (op_ok(0) && op_ok(1)) {
                        for (r, lo, hi) in write_pairs(inst) {
                            if matches!(r, Reg::S(_))
                                && let Some(hi) = hi
                            {
                                out.push((lo, hi));
                            }
                        }
                    }
                }
                "s_andn2_b64" => {
                    if is_zero_op(src, 0) || is_all_ones_op(src, 1) || (op_ok(0) && op_ok(1)) {
                        for (r, lo, hi) in write_pairs(inst) {
                            if matches!(r, Reg::S(_))
                                && let Some(hi) = hi
                            {
                                out.push((lo, hi));
                            }
                        }
                    }
                }
                "s_orn2_b64" => {
                    if is_all_ones_op(src, 0) || is_zero_op(src, 1) || (op_ok(0) && op_ok(1)) {
                        for (r, lo, hi) in write_pairs(inst) {
                            if matches!(r, Reg::S(_))
                                && let Some(hi) = hi
                            {
                                out.push((lo, hi));
                            }
                        }
                    }
                }
                "s_nand_b64" => {
                    if is_zero_op(src, 0) || is_zero_op(src, 1) || (op_ok(0) && op_ok(1)) {
                        for (r, lo, hi) in write_pairs(inst) {
                            if matches!(r, Reg::S(_))
                                && let Some(hi) = hi
                            {
                                out.push((lo, hi));
                            }
                        }
                    }
                }
                "s_nor_b64" => {
                    if is_all_ones_op(src, 0) || is_all_ones_op(src, 1) || (op_ok(0) && op_ok(1)) {
                        for (r, lo, hi) in write_pairs(inst) {
                            if matches!(r, Reg::S(_))
                                && let Some(hi) = hi
                            {
                                out.push((lo, hi));
                            }
                        }
                    }
                }
                "s_xor_b64" | "s_xnor_b64" | "s_cselect_b64" => {
                    if op_ok(0) && op_ok(1) {
                        for (r, lo, hi) in write_pairs(inst) {
                            if matches!(r, Reg::S(_))
                                && let Some(hi) = hi
                            {
                                out.push((lo, hi));
                            }
                        }
                    }
                }
                _ if matches!(super::exec::saveexec_op(name), Some((_, false))) => {
                    let (op, _) = super::exec::saveexec_op(name).expect("checked above");
                    let exec_new_ok = (exec_ok && op_ok(0))
                        || match op {
                            super::exec::SaveExecOp::And
                            | super::exec::SaveExecOp::AndN2
                            | super::exec::SaveExecOp::Nand
                            | super::exec::SaveExecOp::OrN1 => is_zero_op(src, 0),
                            super::exec::SaveExecOp::Or
                            | super::exec::SaveExecOp::OrN2
                            | super::exec::SaveExecOp::Nor
                            | super::exec::SaveExecOp::AndN1 => is_all_ones_op(src, 0),
                            super::exec::SaveExecOp::Xor | super::exec::SaveExecOp::Xnor => false,
                        };
                    for (r, lo, hi) in write_pairs(inst) {
                        if let Some(hi) = hi {
                            if is_exec_reg(r) {
                                if exec_new_ok {
                                    out.push((lo, hi));
                                }
                            } else if exec_ok {
                                out.push((lo, hi));
                            }
                        }
                    }
                }
                "s_andn1_wrexec_b64" => {
                    let ok = is_all_ones_op(src, 0) || (exec_ok && op_ok(0));
                    if ok {
                        for (r, lo, hi) in write_pairs(inst) {
                            if matches!(r, Reg::S(_))
                                && let Some(hi) = hi
                            {
                                out.push((lo, hi));
                            }
                        }
                    }
                }
                "s_andn2_wrexec_b64" => {
                    let ok = is_zero_op(src, 0) || (exec_ok && op_ok(0));
                    if ok {
                        for (r, lo, hi) in write_pairs(inst) {
                            if matches!(r, Reg::S(_))
                                && let Some(hi) = hi
                            {
                                out.push((lo, hi));
                            }
                        }
                    }
                }
                _ => {}
            }
        };

    let mut map = HashMap::new();
    let mut reached = HashMap::new();
    let mut out = Vec::new();
    loop {
        map.clear();
        map.extend(seeds.iter().map(|(&k, &v)| (k, v)));
        map.extend(active_phis.iter().copied());
        while {
            let mut ch = false;
            for &(bi, p_lo, p_hi) in &phi_pairs {
                if active_phis.contains(&(p_lo.value, p_hi.value)) && phi_all(bi, p_lo, p_hi, &map)
                {
                    ch |= map.insert(p_lo.value, p_hi.value) != Some(p_hi.value);
                }
            }
            for block in &program.blocks {
                for inst in &block.insts {
                    out.clear();
                    step_inst(inst, &map, &mut out);
                    for (lo, hi) in out.drain(..) {
                        ch |= map.insert(lo, hi) != Some(hi);
                    }
                }
            }
            ch
        } {}

        reached.clear();
        reached.extend(seeds.iter().map(|(&k, &v)| (k, v)));
        while {
            let mut ch = false;
            for &(bi, p_lo, p_hi) in &phi_pairs {
                let key = (p_lo.value, p_hi.value);
                if active_phis.contains(&key)
                    && map.get(&p_lo.value) == Some(&p_hi.value)
                    && ((ep && bi == 0 && entry_pair(p_lo.reg, &reached).is_some())
                        || p_lo
                            .args
                            .iter()
                            .zip(&p_hi.args)
                            .any(|(&a_lo, &a_hi)| reached.get(&a_lo) == Some(&a_hi)))
                {
                    ch |= reached.insert(p_lo.value, p_hi.value) != Some(p_hi.value);
                }
            }
            for block in &program.blocks {
                for inst in &block.insts {
                    out.clear();
                    step_inst(inst, &reached, &mut out);
                    for (lo, hi) in out.drain(..) {
                        if map.get(&lo) == Some(&hi) {
                            ch |= reached.insert(lo, hi) != Some(hi);
                        }
                    }
                }
            }
            ch
        } {}

        let mut pruned = false;
        for &(bi, p_lo, p_hi) in &phi_pairs {
            let key = (p_lo.value, p_hi.value);
            if active_phis.contains(&key)
                && (reached.get(&p_lo.value) != Some(&p_hi.value) || !phi_all(bi, p_lo, p_hi, &map))
            {
                pruned |= active_phis.remove(&key);
            }
        }
        if !pruned {
            return map;
        }
    }
}

pub(super) fn compute_const_zeros(
    program: &Program,
    ep: bool,
    mask_high: &HashSet<Value>,
    pair_hi: &HashMap<Value, Value>,
) -> HashSet<Value> {
    let wave64 = program.wave64;
    let empty_seeds = HashSet::new();
    let mut set = pruned_greatest_fixpoint(program, ep, &empty_seeds, |inst, premise, out| {
        let name = inst.name();
        if is_exec_masked_mask_writer(inst) {
            if mask_exec_in(inst, wave64, pair_hi).is_some_and(|v| premise.contains(&v)) {
                push_low_writes(inst, wave64, None, out);
            }
            return;
        }
        let Fields::Sop { src, .. } = &inst.fields else {
            return;
        };
        if !is_modeled_mask_sop(name, wave64) {
            return;
        }
        let b32 = is_b32_sop(name);
        let src_val = |i: usize| mask_src_value(inst, src, i, wave64, b32, mask_high, pair_hi);
        let is_z =
            |i: usize| is_zero_op(src, i) || src_val(i).is_some_and(|v| premise.contains(&v));
        match name {
            "s_mov_b32" | "s_mov_b64" | "s_wqm_b32" | "s_wqm_b64" if is_z(0) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_not_b32" | "s_not_b64" if is_all_ones_mask_op(src, 0, wave64) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_and_b32" | "s_and_b64" if is_z(0) || is_z(1) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_andn2_b32" | "s_andn2_b64" if is_z(0) || is_all_ones_mask_op(src, 1, wave64) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_or_b32" | "s_or_b64" | "s_cselect_b32" | "s_cselect_b64" if is_z(0) && is_z(1) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_nand_b32" | "s_nand_b64"
                if is_all_ones_mask_op(src, 0, wave64) && is_all_ones_mask_op(src, 1, wave64) =>
            {
                push_low_writes(inst, wave64, None, out);
            }
            "s_nor_b32" | "s_nor_b64"
                if is_all_ones_mask_op(src, 0, wave64) || is_all_ones_mask_op(src, 1, wave64) =>
            {
                push_low_writes(inst, wave64, None, out);
            }
            "s_xnor_b32" | "s_xnor_b64"
                if (is_all_ones_mask_op(src, 0, wave64) && is_z(1))
                    || (is_z(0) && is_all_ones_mask_op(src, 1, wave64)) =>
            {
                push_low_writes(inst, wave64, None, out);
            }
            "s_xor_b32" | "s_xor_b64"
                if (is_z(0) && is_z(1))
                    || (is_all_ones_mask_op(src, 0, wave64)
                        && is_all_ones_mask_op(src, 1, wave64))
                    || src_val(0).zip(src_val(1)).is_some_and(|(a, b)| a == b) =>
            {
                push_low_writes(inst, wave64, None, out);
            }
            _ if super::exec::saveexec_op(name).is_some() => {
                let (op, _) = super::exec::saveexec_op(name).expect("checked above");
                let exec_z =
                    mask_exec_in(inst, wave64, pair_hi).is_some_and(|v| premise.contains(&v));
                let exec_new_z = match op {
                    super::exec::SaveExecOp::And => exec_z || is_z(0),
                    super::exec::SaveExecOp::Or | super::exec::SaveExecOp::Xor => exec_z && is_z(0),
                    super::exec::SaveExecOp::AndN2 => is_z(0),
                    super::exec::SaveExecOp::Nor => is_all_ones_mask_op(src, 0, wave64),
                    super::exec::SaveExecOp::Xnor => exec_z && is_all_ones_mask_op(src, 0, wave64),
                    super::exec::SaveExecOp::AndN1 => exec_z || is_all_ones_mask_op(src, 0, wave64),
                    super::exec::SaveExecOp::OrN2
                    | super::exec::SaveExecOp::Nand
                    | super::exec::SaveExecOp::OrN1 => false,
                };
                push_saveexec_writes(inst, wave64, None, exec_new_z, exec_z, out);
            }
            "s_andn1_wrexec_b32" | "s_andn1_wrexec_b64"
                if mask_exec_in(inst, wave64, pair_hi).is_some_and(|v| premise.contains(&v))
                    || is_all_ones_mask_op(src, 0, wave64) =>
            {
                push_low_writes(inst, wave64, None, out);
            }
            "s_andn2_wrexec_b32" | "s_andn2_wrexec_b64" if is_z(0) => {
                push_low_writes(inst, wave64, None, out);
            }
            _ => {}
        }
    });
    if wave64 {
        set.retain(|v| pair_hi.contains_key(v));
    }
    set
}

pub(super) fn compute_const_all_ones(
    program: &Program,
    ep: bool,
    const_zeros: &HashSet<Value>,
    mask_high: &HashSet<Value>,
    pair_hi: &HashMap<Value, Value>,
) -> HashSet<Value> {
    let wave64 = program.wave64;
    let empty_seeds = HashSet::new();
    let mut set = pruned_greatest_fixpoint(program, ep, &empty_seeds, |inst, premise, out| {
        let Fields::Sop { src, .. } = &inst.fields else {
            return;
        };
        let name = inst.name();
        if !is_modeled_mask_sop(name, wave64) {
            return;
        }
        let b32 = is_b32_sop(name);
        let src_val = |i: usize| mask_src_value(inst, src, i, wave64, b32, mask_high, pair_hi);
        let is_z =
            |i: usize| is_zero_op(src, i) || src_val(i).is_some_and(|v| const_zeros.contains(&v));
        let is_ones = |i: usize| {
            is_all_ones_mask_op(src, i, wave64) || src_val(i).is_some_and(|v| premise.contains(&v))
        };
        match name {
            "s_mov_b32" | "s_mov_b64" | "s_wqm_b32" | "s_wqm_b64" if is_ones(0) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_not_b32" | "s_not_b64" if is_z(0) => push_low_writes(inst, wave64, None, out),
            "s_and_b32" | "s_and_b64" | "s_cselect_b32" | "s_cselect_b64"
                if is_ones(0) && is_ones(1) =>
            {
                push_low_writes(inst, wave64, None, out);
            }
            "s_or_b32" | "s_or_b64" if is_ones(0) || is_ones(1) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_andn2_b32" | "s_andn2_b64" if is_ones(0) && is_z(1) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_orn2_b32" | "s_orn2_b64" if is_ones(0) || is_z(1) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_xor_b32" | "s_xor_b64" if (is_ones(0) && is_z(1)) || (is_z(0) && is_ones(1)) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_nand_b32" | "s_nand_b64" if is_z(0) || is_z(1) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_nor_b32" | "s_nor_b64" if is_z(0) && is_z(1) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_xnor_b32" | "s_xnor_b64"
                if (is_z(0) && is_z(1))
                    || (is_ones(0) && is_ones(1))
                    || src_val(0).zip(src_val(1)).is_some_and(|(a, b)| a == b) =>
            {
                push_low_writes(inst, wave64, None, out);
            }
            _ if super::exec::saveexec_op(name).is_some() => {
                let (op, _) = super::exec::saveexec_op(name).expect("checked above");
                let eo = mask_exec_in(inst, wave64, pair_hi).is_some_and(|v| premise.contains(&v));
                let ez =
                    mask_exec_in(inst, wave64, pair_hi).is_some_and(|v| const_zeros.contains(&v));
                let s0_z = is_z(0);
                let s0_1 = is_ones(0);
                let exec_new_ones = match op {
                    super::exec::SaveExecOp::And => eo && s0_1,
                    super::exec::SaveExecOp::Or => eo || s0_1,
                    super::exec::SaveExecOp::Xor => (eo && s0_z) || (ez && s0_1),
                    super::exec::SaveExecOp::AndN2 => s0_1 && ez,
                    super::exec::SaveExecOp::OrN2 => s0_1 || ez,
                    super::exec::SaveExecOp::Nand => s0_z || ez,
                    super::exec::SaveExecOp::Nor => s0_z && ez,
                    super::exec::SaveExecOp::Xnor => (eo && s0_1) || (ez && s0_z),
                    super::exec::SaveExecOp::AndN1 => s0_z && eo,
                    super::exec::SaveExecOp::OrN1 => s0_z || eo,
                };
                push_saveexec_writes(inst, wave64, None, exec_new_ones, eo, out);
            }
            "s_andn1_wrexec_b32" | "s_andn1_wrexec_b64"
                if mask_exec_in(inst, wave64, pair_hi).is_some_and(|v| premise.contains(&v))
                    && is_z(0) =>
            {
                push_low_writes(inst, wave64, None, out);
            }
            "s_andn2_wrexec_b32" | "s_andn2_wrexec_b64"
                if is_ones(0)
                    && mask_exec_in(inst, wave64, pair_hi)
                        .is_some_and(|v| const_zeros.contains(&v)) =>
            {
                push_low_writes(inst, wave64, None, out);
            }
            _ => {}
        }
    });
    if wave64 {
        set.retain(|v| pair_hi.contains_key(v));
    }
    set
}
