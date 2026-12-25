use super::*;

pub(in crate::spirv) fn valu_plain_no_mods(inst: &Inst) -> bool {
    match &inst.fields {
        Fields::Valu(v) => {
            v.sdwa.is_none()
                && v.dpp.is_none()
                && v.abs == 0
                && v.neg == 0
                && !v.clamp
                && v.omod == 0
                && v.opsel == 0
                && v.opsel_hi == 0
                && v.neg_hi == 0
        }
        _ => true,
    }
}

/// Augments `wqm.all_active` with `saveexec` saved masks and restored
/// `EXEC` / saved-mask values (`s_mov_b64`, `s_or_b64`, `s_and_b64`, and `_b32`
/// forms), returning `(lo, hi)` where `lo` holds all-ones low mask dwords
/// (excluding `mask_high`, `EXEC + 1`, and `VCC + 1`) and `hi` (populated only
/// in `wave64`) holds all-ones high mask dwords (`EXEC_HI` and high pair
/// dwords). Kept separate from `wqm.all_active` so `record_exp` / `exp_inst`
/// demote lowering stays untouched.
pub(in crate::spirv::emit_stage) fn augment_all_active(
    program: &Program,
    base: &std::collections::HashSet<Value>,
    mask_high: &std::collections::HashSet<Value>,
    entry_preheader: bool,
) -> (
    std::collections::HashSet<Value>,
    std::collections::HashSet<Value>,
) {
    let exec_lo = Reg::S(crate::ir::EXEC);
    let exec_hi = Reg::S(crate::ir::EXEC + 1);
    let vcc_hi = Reg::S(crate::ir::VCC + 1);
    let is_high_reg = |reg: Reg| reg == exec_hi || reg == vcc_hi;
    let mut high_values = mask_high.clone();
    for &(reg, val) in &program.inputs {
        if is_high_reg(reg) {
            high_values.insert(val);
        }
    }
    for block in &program.blocks {
        for phi in &block.phis {
            if is_high_reg(phi.reg) {
                high_values.insert(phi.value);
            }
        }
        for inst in &block.insts {
            for &(reg, val) in &inst.writes {
                if is_high_reg(reg) {
                    high_values.insert(val);
                }
            }
        }
    }
    let mut all_active: std::collections::HashSet<Value> = base
        .iter()
        .copied()
        .filter(|v| !high_values.contains(v))
        .collect();
    let mut hi_all_active: std::collections::HashSet<Value> = if program.wave64 {
        base.iter()
            .copied()
            .filter(|v| high_values.contains(v))
            .collect()
    } else {
        std::collections::HashSet::new()
    };
    while {
        let mut changed = false;
        for (bi, block) in program.blocks.iter().enumerate() {
            for phi in &block.phis {
                let entry_in_lo = entry_preheader
                    && bi == 0
                    && program
                        .inputs
                        .iter()
                        .any(|(r, v)| *r == phi.reg && all_active.contains(v));
                if matches!(phi.reg, Reg::S(c) if c != crate::ir::M0)
                    && phi.reg != Reg::Scc
                    && !is_high_reg(phi.reg)
                    && !high_values.contains(&phi.value)
                    && (!entry_preheader || bi != 0 || entry_in_lo)
                    && !phi.args.is_empty()
                    && phi.args.iter().all(|a| {
                        *a == phi.value || (!high_values.contains(a) && all_active.contains(a))
                    })
                {
                    changed |= all_active.insert(phi.value);
                }
                if program.wave64
                    && matches!(phi.reg, Reg::S(c) if c != crate::ir::M0)
                    && phi.reg != Reg::Scc
                    && (is_high_reg(phi.reg) || high_values.contains(&phi.value))
                {
                    let entry_in_hi = entry_preheader
                        && bi == 0
                        && program
                            .inputs
                            .iter()
                            .any(|(r, v)| *r == phi.reg && hi_all_active.contains(v));
                    if (!entry_preheader || bi != 0 || entry_in_hi)
                        && !phi.args.is_empty()
                        && phi
                            .args
                            .iter()
                            .all(|a| *a == phi.value || hi_all_active.contains(a))
                    {
                        changed |= hi_all_active.insert(phi.value);
                    }
                }
            }
        }
        for inst in program.blocks.iter().flat_map(|b| &b.insts) {
            let name = inst.name();
            let src = match &inst.fields {
                Fields::Sop { src, .. } => src,
                _ => continue,
            };
            let in_set = |set: &std::collections::HashSet<Value>, op: &Operand| match *op {
                Operand::Scalar { code, .. } => {
                    let reg = Reg::S(code);
                    !is_high_reg(reg)
                        && inst
                            .read(reg)
                            .is_some_and(|v| !high_values.contains(&v) && set.contains(&v))
                }
                _ => false,
            };
            let in_lo_mask =
                |set: &std::collections::HashSet<Value>, op: &Operand, is_b32: bool| {
                    in_set(set, op)
                        || matches!(*op, Operand::Const(193))
                        || (is_b32 && matches!(*op, Operand::Literal(u32::MAX)))
                };
            let in_hi =
                |hi: &std::collections::HashSet<Value>, op: &Operand, is_b32: bool| -> bool {
                    match *op {
                        Operand::Const(193) => true,
                        Operand::Literal(u32::MAX) => is_b32,
                        Operand::Scalar { code, dwords: 2 } => {
                            inst.read(Reg::S(code + 1)).is_some_and(|v| hi.contains(&v))
                        }
                        Operand::Scalar { code, dwords: 1 } => {
                            inst.read(Reg::S(code)).is_some_and(|v| hi.contains(&v))
                        }
                        _ => false,
                    }
                };
            let insert_low_saved = |set: &mut std::collections::HashSet<Value>| -> bool {
                inst.writes
                    .iter()
                    .find(|&&(reg, _)| !is_exec_reg(reg) && reg != Reg::Scc)
                    .is_some_and(|&(reg, val)| {
                        !is_high_reg(reg) && !high_values.contains(&val) && set.insert(val)
                    })
            };
            let insert_high_saved = |set: &mut std::collections::HashSet<Value>| -> bool {
                inst.writes
                    .iter()
                    .filter(|&&(reg, _)| !is_exec_reg(reg) && reg != Reg::Scc)
                    .nth(1)
                    .is_some_and(|&(_, val)| set.insert(val))
            };
            let insert_low_dst = |set: &mut std::collections::HashSet<Value>| -> bool {
                inst.writes
                    .iter()
                    .find(|&&(reg, _)| reg != Reg::Scc)
                    .is_some_and(|&(reg, val)| {
                        !is_high_reg(reg) && !high_values.contains(&val) && set.insert(val)
                    })
            };
            let insert_high_dst = |set: &mut std::collections::HashSet<Value>| -> bool {
                let mut writes = inst.writes.iter().filter(|&&(reg, _)| reg != Reg::Scc);
                let first = writes.next();
                let second = writes.next();
                if let Some(&(_, val)) = second {
                    set.insert(val)
                } else if let Some(&(reg, val)) = first
                    && (reg == exec_hi || high_values.contains(&val))
                {
                    set.insert(val)
                } else {
                    false
                }
            };
            if let Some((op, is_b32)) = crate::spirv::exec::saveexec_op(name)
                && (!is_b32 || !program.wave64)
            {
                let old_lo = inst.read(exec_lo).is_some_and(|v| all_active.contains(&v));
                let old_hi = !program.wave64
                    || inst
                        .read(exec_hi)
                        .is_some_and(|v| hi_all_active.contains(&v));
                let old_all = old_lo && old_hi;
                if old_all {
                    changed |= insert_low_saved(&mut all_active);
                    if program.wave64 && !is_b32 {
                        changed |= insert_high_saved(&mut hi_all_active);
                    }
                }
                let src_all = src.first().is_some_and(|s| {
                    in_lo_mask(&all_active, s, is_b32)
                        && (!program.wave64 || is_b32 || in_hi(&hi_all_active, s, false))
                });
                let new_exec_all = match op {
                    crate::spirv::exec::SaveExecOp::Or => old_all || src_all,
                    crate::spirv::exec::SaveExecOp::And => old_all && src_all,
                    crate::spirv::exec::SaveExecOp::OrN2 => src_all,
                    crate::spirv::exec::SaveExecOp::Xor
                    | crate::spirv::exec::SaveExecOp::AndN2
                    | crate::spirv::exec::SaveExecOp::Nand
                    | crate::spirv::exec::SaveExecOp::Nor
                    | crate::spirv::exec::SaveExecOp::Xnor
                    | crate::spirv::exec::SaveExecOp::AndN1
                    | crate::spirv::exec::SaveExecOp::OrN1 => false,
                };
                if new_exec_all {
                    for &(reg, val) in &inst.writes {
                        if reg == exec_lo && !high_values.contains(&val) {
                            changed |= all_active.insert(val);
                        } else if program.wave64 && !is_b32 && reg == exec_hi {
                            changed |= hi_all_active.insert(val);
                        }
                    }
                }
                continue;
            }
            match name {
                "s_mov_b64" => {
                    if src.first().is_some_and(|s| in_set(&all_active, s)) {
                        changed |= insert_low_dst(&mut all_active);
                    }
                    if program.wave64
                        && src.first().is_some_and(|s| in_hi(&hi_all_active, s, false))
                    {
                        changed |= insert_high_dst(&mut hi_all_active);
                    }
                }
                "s_mov_b32" => {
                    let writes_exec_lo = inst.writes.iter().any(|&(r, _)| r == exec_lo);
                    if (!program.wave64 || writes_exec_lo)
                        && src.first().is_some_and(|s| {
                            in_set(&all_active, s)
                                || (writes_exec_lo
                                    && matches!(
                                        *s,
                                        Operand::Const(193) | Operand::Literal(u32::MAX)
                                    ))
                        })
                    {
                        changed |= insert_low_dst(&mut all_active);
                    }
                    if program.wave64 && src.first().is_some_and(|s| in_hi(&hi_all_active, s, true))
                    {
                        changed |= insert_high_dst(&mut hi_all_active);
                    }
                }
                "s_or_b64" => {
                    if src.iter().any(|s| in_set(&all_active, s)) {
                        changed |= insert_low_dst(&mut all_active);
                    }
                    if program.wave64 && src.iter().any(|s| in_hi(&hi_all_active, s, false)) {
                        changed |= insert_high_dst(&mut hi_all_active);
                    }
                }
                "s_or_b32" => {
                    let writes_exec_lo = inst.writes.iter().any(|&(r, _)| r == exec_lo);
                    if (!program.wave64 || writes_exec_lo)
                        && src.iter().any(|s| {
                            in_set(&all_active, s)
                                || (writes_exec_lo
                                    && matches!(
                                        *s,
                                        Operand::Const(193) | Operand::Literal(u32::MAX)
                                    ))
                        })
                    {
                        changed |= insert_low_dst(&mut all_active);
                    }
                    if program.wave64 && src.iter().any(|s| in_hi(&hi_all_active, s, true)) {
                        changed |= insert_high_dst(&mut hi_all_active);
                    }
                }
                "s_and_b64" => {
                    if src.len() >= 2 && src[..2].iter().all(|s| in_set(&all_active, s)) {
                        changed |= insert_low_dst(&mut all_active);
                    }
                    if program.wave64
                        && src.len() >= 2
                        && src[..2].iter().all(|s| in_hi(&hi_all_active, s, false))
                    {
                        changed |= insert_high_dst(&mut hi_all_active);
                    }
                }
                "s_and_b32" => {
                    let writes_exec_lo = inst.writes.iter().any(|&(r, _)| r == exec_lo);
                    if (!program.wave64 || writes_exec_lo)
                        && src.len() >= 2
                        && src[..2].iter().all(|s| {
                            in_set(&all_active, s)
                                || (writes_exec_lo
                                    && matches!(
                                        *s,
                                        Operand::Const(193) | Operand::Literal(u32::MAX)
                                    ))
                        })
                    {
                        changed |= insert_low_dst(&mut all_active);
                    }
                    if program.wave64
                        && src.len() >= 2
                        && src[..2].iter().all(|s| in_hi(&hi_all_active, s, true))
                    {
                        changed |= insert_high_dst(&mut hi_all_active);
                    }
                }
                _ => {}
            }
        }
        changed
    } {}
    (all_active, hi_all_active)
}

pub(super) fn analyze_exec_all_active(
    program: &Program,
    entry_preheader: bool,
    uses_exec: bool,
    is_graphics: bool,
) -> std::collections::HashSet<Value> {
    let mut all_active = std::collections::HashSet::new();
    if !uses_exec {
        return all_active;
    }
    let is_plain_scalar_phi =
        |reg: Reg| matches!(reg, Reg::S(c) if !is_vcc_reg(Reg::S(c)) && c != crate::ir::M0);
    for &(reg, val) in &program.inputs {
        if is_exec_reg(reg) {
            all_active.insert(val);
        }
    }
    for block in &program.blocks {
        for phi in &block.phis {
            if is_plain_scalar_phi(phi.reg) {
                all_active.insert(phi.value);
            }
        }
        for inst in &block.insts {
            let name = inst.name();
            if let Some((op, is_b32)) = crate::spirv::exec::saveexec_op(name)
                && (!is_b32 || !program.wave64)
            {
                for &(reg, val) in &inst.writes {
                    if reg == Reg::Scc {
                        continue;
                    }
                    let seed = if is_exec_reg(reg) {
                        matches!(
                            op,
                            crate::spirv::exec::SaveExecOp::Or
                                | crate::spirv::exec::SaveExecOp::OrN2
                        )
                    } else {
                        true
                    };
                    if seed {
                        all_active.insert(val);
                    }
                }
            } else if matches!(name, "s_mov_b64" | "s_or_b64") {
                for &(reg, val) in &inst.writes {
                    if reg != Reg::Scc {
                        all_active.insert(val);
                    }
                }
            }
        }
    }

    // An integer pair source (#379) is not all-active however uniform its
    // dword is: bit `lane` of it varies by lane. Only a boolean (mask)
    // dword can carry the all-active property into an `s_mov_b64`/`s_or_b64`
    // result.
    let mask_high = mask_high_values(program, is_graphics);
    let types = value_types(
        program,
        &std::collections::HashSet::new(),
        is_graphics,
        &mask_high,
    );
    let scalar_all_active =
        |active: &std::collections::HashSet<Value>, inst: &Inst, op: Operand| -> bool {
            match op {
                Operand::Scalar { code, dwords } => {
                    let lo_ok = inst
                        .read(Reg::S(code))
                        .is_some_and(|v| active.contains(&v) && types.get(&v) == Some(&Ty::Bool));
                    let hi_ok = dwords < 2
                        || !program.wave64
                        || inst.read(Reg::S(code + 1)).is_some_and(|v| {
                            active.contains(&v) && types.get(&v) == Some(&Ty::Bool)
                        });
                    lo_ok && hi_ok
                }
                _ => false,
            }
        };

    loop {
        let mut changed = false;
        for block in &program.blocks {
            let is_entry = entry_preheader && std::ptr::eq(block, &program.blocks[0]);
            for phi in &block.phis {
                if !all_active.contains(&phi.value) {
                    continue;
                }
                let entry_ok = !is_entry
                    || program
                        .inputs
                        .iter()
                        .find(|(reg, _)| *reg == phi.reg)
                        .is_some_and(|&(_, val)| all_active.contains(&val));
                if !entry_ok || phi.args.iter().any(|a| !all_active.contains(a)) {
                    all_active.remove(&phi.value);
                    changed = true;
                }
            }
            for inst in &block.insts {
                let name = inst.name();
                if let Some((op, is_b32)) = crate::spirv::exec::saveexec_op(name)
                    && (!is_b32 || !program.wave64)
                {
                    let old_ok = inst
                        .read(Reg::S(crate::ir::EXEC))
                        .is_some_and(|v| all_active.contains(&v))
                        && (!program.wave64
                            || inst
                                .read(Reg::S(crate::ir::EXEC + 1))
                                .is_some_and(|v| all_active.contains(&v)));
                    let src_ok = operands(inst)
                        .first()
                        .is_some_and(|&s| scalar_all_active(&all_active, inst, s));
                    for &(reg, val) in &inst.writes {
                        if reg == Reg::Scc {
                            continue;
                        }
                        let keep = if is_exec_reg(reg) {
                            match op {
                                crate::spirv::exec::SaveExecOp::Or => old_ok || src_ok,
                                crate::spirv::exec::SaveExecOp::OrN2 => src_ok,
                                _ => false,
                            }
                        } else {
                            old_ok
                        };
                        if !keep && all_active.remove(&val) {
                            changed = true;
                        }
                    }
                    continue;
                }
                match name {
                    "s_mov_b64" => {
                        let srcs = operands(inst);
                        let src_ok = srcs
                            .first()
                            .is_some_and(|&s| scalar_all_active(&all_active, inst, s));
                        let lo_src_ok = srcs.first().is_some_and(|&s| match s {
                            Operand::Scalar { code, .. } => {
                                inst.read(Reg::S(code)).is_some_and(|v| {
                                    all_active.contains(&v) && types.get(&v) == Some(&Ty::Bool)
                                })
                            }
                            _ => false,
                        });
                        for (idx, &(reg, val)) in inst
                            .writes
                            .iter()
                            .filter(|&&(r, _)| r != Reg::Scc)
                            .enumerate()
                        {
                            let keep = if program.wave64 {
                                if idx == 0 { lo_src_ok } else { src_ok }
                            } else {
                                src_ok
                            };
                            let _ = reg;
                            if !keep && all_active.remove(&val) {
                                changed = true;
                            }
                        }
                    }
                    "s_or_b64" => {
                        let srcs = operands(inst);
                        let src_ok = srcs.len() >= 2
                            && (scalar_all_active(&all_active, inst, srcs[0])
                                || scalar_all_active(&all_active, inst, srcs[1]));
                        if !src_ok {
                            for &(reg, val) in &inst.writes {
                                if reg != Reg::Scc && all_active.remove(&val) {
                                    changed = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }
    all_active
}
