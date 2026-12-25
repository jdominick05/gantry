//! Mesh control-flow, join, wave-info, and EXEC/thread-index proofs.
use super::*;

/// Whether every path from the entry block to the end of the program passes
/// through `block` (RFC 0014 section 5.9): an `s_barrier` there is reached by
/// every wave of a group of several, whichever way a wave-index test sends
/// each of them. A program with no end has no path to leave through `block`.
pub(super) fn on_every_path(program: &Program, block: usize) -> bool {
    let mut seen = vec![false; program.blocks.len()];
    let mut stack = vec![0];
    seen[0] = true;
    while let Some(b) = stack.pop() {
        if b == block {
            continue;
        }
        let next = match program.blocks[b].exit {
            Exit::End | Exit::Indirect => return false,
            Exit::Jump(t) => [Some(t), None],
            Exit::Branch { taken, not_taken } => [Some(taken), Some(not_taken)],
        };
        for t in next.into_iter().flatten() {
            if !seen[t] {
                seen[t] = true;
                stack.push(t);
            }
        }
    }
    true
}

/// Whether a `v_mbcnt` counts below a mask other than the all-ones constant:
/// the lane index is the only lane-local use (section 5.2), a real mask is a
/// whole-wave decision.
pub(in crate::spirv::emit_stage) fn mbcnt_reads_a_mask(program: &Program) -> bool {
    program
        .blocks
        .iter()
        .flat_map(|block| &block.insts)
        .filter(|inst| matches!(inst.name(), "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32"))
        .any(|inst| operands(inst).first().and_then(inline_bits) != Some(u32::MAX))
}

/// Section 5.4's accepted multi-wave shape, and its join block. The entry block
/// ends in `s_cbranch_scc0/1` on an `s_cmp_eq/lg_u32` of the wave index (bits
/// 27:24 of the wave info) with a constant `c` below the wave count; one
/// successor holds the send and falls into the other, which is the join and
/// has no other predecessor; the send is reached exactly when the wave index
/// is `c`. Anything else (a range or inequality, an unconditional send, a send
/// after a divergent region or in a loop) is `mesh alloc request placement`.
pub(super) fn check_join(
    program: &Program,
    wave_info: Option<Value>,
    send: usize,
    waves: u32,
    offset: usize,
) -> Result<usize, ShaderError> {
    const PLACEMENT: &str = "mesh alloc request placement";
    let entry = &program.blocks[0];
    let Exit::Branch { taken, not_taken } = entry.exit else {
        return err(offset, PLACEMENT);
    };
    let join = if send == taken && send != not_taken {
        not_taken
    } else if send == not_taken && send != taken {
        taken
    } else {
        return err(offset, PLACEMENT);
    };
    let mut join_preds = program.blocks[join].preds.clone();
    join_preds.sort_unstable();
    if send == 0
        || join == 0
        || program.blocks[send].exit != Exit::Jump(join)
        || program.blocks[send].preds != [0]
        || join_preds != [0, send]
    {
        return err(offset, PLACEMENT);
    }
    let (Some(wave_info), Some(branch)) = (wave_info, entry.insts.last()) else {
        return err(offset, PLACEMENT);
    };
    let branch_on_one = match branch.name() {
        "s_cbranch_scc1" => true,
        "s_cbranch_scc0" => false,
        _ => return err(offset, PLACEMENT),
    };
    let Some(scc) = branch.read(Reg::Scc) else {
        return err(offset, PLACEMENT);
    };
    let Some(cmp) = entry.insts.iter().find(|i| i.write(Reg::Scc) == Some(scc)) else {
        return err(offset, PLACEMENT);
    };
    let equal = match cmp.name() {
        "s_cmp_eq_u32" => true,
        "s_cmp_lg_u32" => false,
        _ => return err(offset, PLACEMENT),
    };
    // One operand is the wave index register, the other an inline constant.
    let ops = operands(cmp);
    let (reg, c) = match ops {
        [a, b] => match (inline_bits(a), inline_bits(b)) {
            (None, Some(c)) => (a, c),
            (Some(c), None) => (b, c),
            _ => return err(offset, PLACEMENT),
        },
        _ => return err(offset, PLACEMENT),
    };
    let Operand::Scalar { code, .. } = reg else {
        return err(offset, PLACEMENT);
    };
    let Some(index) = cmp.read(Reg::S(*code)) else {
        return err(offset, PLACEMENT);
    };
    let Some(extract) = entry.insts.iter().find(|i| {
        i.writes
            .iter()
            .any(|&(r, v)| matches!(r, Reg::S(_)) && v == index)
    }) else {
        return err(offset, PLACEMENT);
    };
    if !extract.reads.iter().any(|&(_, v)| v == wave_info) {
        return err(offset, PLACEMENT);
    }
    let literal = |n: usize| operands(extract).get(n).and_then(inline_bits);
    let index_is = match extract.name() {
        "s_bfe_u32" if literal(1) == Some(24 | 4 << 16) => Some(c),
        "s_and_b32"
            if operands(extract)
                .iter()
                .filter_map(inline_bits)
                .any(|m| m == 0x0F00_0000) =>
        {
            (c & 0x00FF_FFFF == 0).then_some(c >> 24)
        }
        _ => None,
    };
    if !index_is.is_some_and(|c| c < waves) {
        return err(offset, PLACEMENT);
    }
    // The send must be where the wave index equals `c`.
    let scc_when_equal = equal;
    let scc_into_send = if send == taken {
        branch_on_one
    } else {
        !branch_on_one
    };
    if scc_into_send != scc_when_equal {
        return err(offset, PLACEMENT);
    }
    Ok(join)
}

/// The late form's facts (#362): its join block, the elected thread index
/// and the arm primitive site, if any.
pub(super) struct LateJoin {
    pub(super) join: usize,
    pub(super) elected: u32,
    pub(super) arm_prim: Option<(usize, usize)>,
    /// The B-form arm block (#378): `Some(B)` when the send block ends in
    /// the wave-uniform branch to `B` and the join.
    pub(super) arm_block: Option<usize>,
    /// The B form's one arm barrier site, dropped at emission (#378).
    pub(super) arm_barrier: Option<(usize, usize)>,
}

/// Block dominators by reachability from block 0: `doms[b][a]` when every
/// path from the entry to `b` passes `a` (`a` dominates `b`).
fn dominators(program: &Program) -> Vec<Vec<bool>> {
    let n = program.blocks.len();
    let mut reachable = vec![false; n];
    if n > 0 {
        reachable[0] = true;
        let mut stack = vec![0];
        while let Some(b) = stack.pop() {
            for t in program.blocks[b].exit.successors() {
                if t < n && !reachable[t] {
                    reachable[t] = true;
                    stack.push(t);
                }
            }
        }
    }
    let mut doms = vec![vec![false; n]; n];
    for b in 0..n {
        if reachable[b] {
            doms[b].iter_mut().for_each(|d| *d = true);
        } else {
            doms[b][b] = true;
        }
    }
    if n > 0 && reachable[0] {
        doms[0]
            .iter_mut()
            .enumerate()
            .for_each(|(a, d)| *d = a == 0);
    }
    loop {
        let mut changed = false;
        for b in 1..n {
            if !reachable[b] {
                continue;
            }
            let preds: Vec<usize> = program.blocks[b]
                .preds
                .iter()
                .copied()
                .filter(|&p| reachable[p])
                .collect();
            if preds.is_empty() {
                continue;
            }
            let mut next = vec![true; n];
            for p in &preds {
                for a in 0..n {
                    next[a] &= doms[*p][a];
                }
            }
            next[b] = true;
            if next != doms[b] {
                doms[b] = next;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    doms
}

fn dominates(doms: &[Vec<bool>], a: usize, b: usize) -> bool {
    doms.get(b).and_then(|d| d.get(a)).copied().unwrap_or(false)
}

fn operand_reg(op: &Operand) -> Option<Reg> {
    match op {
        Operand::Scalar { code, .. } => Some(Reg::S(*code)),
        Operand::Vector { reg, .. } => Some(Reg::V(*reg)),
        _ => None,
    }
}

fn operand_value(inst: &Inst, op: &Operand) -> Option<Value> {
    inst.read(operand_reg(op)?)
}

/// The unique instruction defining `value`, if one instruction does (a phi,
/// an input or a hand-built duplicate is none of its callers' business).
fn def_inst_of(program: &Program, value: Value) -> Option<(usize, usize)> {
    if program
        .blocks
        .iter()
        .any(|b| b.phis.iter().any(|p| p.value == value))
    {
        return None;
    }
    let mut found = None;
    for (b, block) in program.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.writes.iter().any(|&(_, v)| v == value) {
                if found.is_some() {
                    return None;
                }
                found = Some((b, i));
            }
        }
    }
    found
}

/// The defining instruction of `value` when it dominates the use at
/// (`use_block`, `use_inst`) (strictly before it in the same block).
fn def_dominating(
    program: &Program,
    doms: &[Vec<bool>],
    value: Value,
    use_block: usize,
    use_inst: usize,
) -> Option<(usize, usize)> {
    let (b, i) = def_inst_of(program, value)?;
    if dominates(doms, b, use_block) && (b != use_block || i < use_inst) {
        Some((b, i))
    } else {
        None
    }
}

fn exec_is_full(program: &Program, value: Value, hi: bool) -> bool {
    exec_is_full_rec(program, value, hi, &mut std::collections::HashSet::new())
}

fn inst_exec_is_full(program: &Program, inst: &Inst) -> bool {
    inst.read(Reg::S(crate::ir::EXEC))
        .is_none_or(|v| exec_is_full(program, v, false))
        && (!program.wave64
            || inst
                .read(Reg::S(crate::ir::EXEC + 1))
                .is_none_or(|v| exec_is_full(program, v, true)))
}

/// Whether `value`, read as a lane mask half (`hi == false` for lanes `0..31`,
/// `hi == true` for wave64 lanes `32..63`), is true for every lane on every
/// path reaching its uses: the entry EXEC half, a phi of such values, a
/// `saveexec`'s saved copy of one, a scalar `s_mov_b64` / `s_mov_b32` of one or
/// of inline `-1` (`0xFFFFFFFF`), or a mask `and`/`or` of them.
fn exec_is_full_rec(
    program: &Program,
    value: Value,
    hi: bool,
    path: &mut std::collections::HashSet<(Value, bool)>,
) -> bool {
    if hi && !program.wave64 {
        return false;
    }
    if !path.insert((value, hi)) {
        return false;
    }
    let out = exec_is_full_inner(program, value, hi, path);
    path.remove(&(value, hi));
    out
}

fn exec_is_full_inner(
    program: &Program,
    value: Value,
    hi: bool,
    path: &mut std::collections::HashSet<(Value, bool)>,
) -> bool {
    let exec_lo = Reg::S(crate::ir::EXEC);
    let exec_hi = Reg::S(crate::ir::EXEC + 1);
    let exec_half = if hi { exec_hi } else { exec_lo };
    if program
        .inputs
        .iter()
        .any(|&(r, v)| r == exec_half && v == value)
    {
        return true;
    }
    if let Some(phi) = program
        .blocks
        .iter()
        .flat_map(|b| &b.phis)
        .find(|p| p.value == value)
    {
        return phi
            .args
            .iter()
            .all(|&arg| exec_is_full_rec(program, arg, hi, path));
    }
    let Some((b, i)) = def_inst_of(program, value) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    let full = |v: Option<Value>, hi: bool, path: &mut std::collections::HashSet<(Value, bool)>| {
        v.is_some_and(|v| exec_is_full_rec(program, v, hi, path))
    };
    let op_half_val = |op: &Operand, want_hi: bool| -> Option<Value> {
        match *op {
            Operand::Scalar { code, dwords } => {
                if want_hi && dwords < 2 {
                    None
                } else {
                    inst.read(Reg::S(code + u8::from(want_hi)))
                }
            }
            _ => None,
        }
    };
    let op_half_full = |op: &Operand,
                        want_hi: bool,
                        path: &mut std::collections::HashSet<(Value, bool)>|
     -> bool {
        match *op {
            Operand::Const(193) => true,
            Operand::Literal(u32::MAX) => !matches!(inst.name(), s if s.ends_with("_b64")),
            _ => full(op_half_val(op, want_hi), want_hi, path),
        }
    };
    let non_scc_writes: Vec<(Reg, Value)> = inst
        .writes
        .iter()
        .copied()
        .filter(|&(r, _)| r != Reg::Scc)
        .collect();
    let is_target_dst = if !hi {
        non_scc_writes
            .first()
            .is_some_and(|&(r, v)| v == value && r != exec_hi && r != Reg::S(crate::ir::VCC + 1))
    } else {
        inst.write(exec_hi) == Some(value)
            || non_scc_writes.get(1).is_some_and(|&(_, v)| v == value)
    };
    if let Some((op, is_b32)) = crate::spirv::exec::saveexec_op(inst.name())
        && (!is_b32 || !program.wave64)
    {
        if hi && is_b32 {
            return false;
        }
        let saved_writes: Vec<(Reg, Value)> = inst
            .writes
            .iter()
            .copied()
            .filter(|&(r, _)| !is_exec_reg(r) && r != Reg::Scc)
            .collect();
        let is_saved = if hi {
            saved_writes.get(1).is_some_and(|&(_, v)| v == value)
        } else {
            saved_writes.first().is_some_and(|&(_, v)| v == value)
        };
        if inst.write(exec_half) == Some(value) {
            let old_ok = full(inst.read(exec_half), hi, path);
            let src_ok = operands(inst)
                .first()
                .is_some_and(|op| op_half_full(op, hi, path));
            return match op {
                crate::spirv::exec::SaveExecOp::And => old_ok && src_ok,
                crate::spirv::exec::SaveExecOp::Or => old_ok || src_ok,
                crate::spirv::exec::SaveExecOp::OrN2 => src_ok,
                _ => false,
            };
        } else if is_saved {
            return full(inst.read(exec_half), hi, path);
        } else {
            return false;
        }
    }
    match inst.name() {
        "s_mov_b64" => {
            is_target_dst
                && operands(inst)
                    .first()
                    .is_some_and(|op| op_half_full(op, hi, path))
        }
        "s_mov_b32" => {
            (!program.wave64 || !hi || inst.write(exec_hi) == Some(value))
                && (!hi || !program.wave64 || inst.write(exec_hi) == Some(value))
                && (is_target_dst || (program.wave64 && !hi && inst.write(exec_lo) == Some(value)))
                && operands(inst).first().is_some_and(|op| match *op {
                    Operand::Const(193) | Operand::Literal(u32::MAX) => true,
                    Operand::Scalar { code, dwords: 1 } => {
                        full(inst.read(Reg::S(code)), false, path)
                    }
                    _ => false,
                })
        }
        "s_and_b64" => {
            inst.write(exec_half) == Some(value)
                && operands(inst).len() >= 2
                && op_half_full(&operands(inst)[0], hi, path)
                && op_half_full(&operands(inst)[1], hi, path)
        }
        "s_and_b32" => {
            (!program.wave64 || inst.write(exec_half) == Some(value))
                && inst.write(exec_half) == Some(value)
                && operands(inst).len() >= 2
                && operands(inst)[..2].iter().all(|op| match *op {
                    Operand::Const(193) | Operand::Literal(u32::MAX) => true,
                    Operand::Scalar { code, dwords: 1 } => {
                        full(inst.read(Reg::S(code)), false, path)
                    }
                    _ => false,
                })
        }
        "s_or_b64" => {
            inst.write(exec_half) == Some(value)
                && operands(inst).len() >= 2
                && (op_half_full(&operands(inst)[0], hi, path)
                    || op_half_full(&operands(inst)[1], hi, path))
        }
        "s_or_b32" => {
            (!program.wave64 || inst.write(exec_half) == Some(value))
                && inst.write(exec_half) == Some(value)
                && operands(inst).len() >= 2
                && operands(inst)[..2].iter().any(|op| match *op {
                    Operand::Const(193) | Operand::Literal(u32::MAX) => true,
                    Operand::Scalar { code, dwords: 1 } => {
                        full(inst.read(Reg::S(code)), false, path)
                    }
                    _ => false,
                })
        }
        _ => false,
    }
}

/// Whether the EXEC in force at a vector instruction is true for every lane
/// (or the program does not model EXEC there, which is entry's true).
fn vgpr_exec_full(program: &Program, inst: &Inst) -> bool {
    inst_exec_is_full(program, inst)
}

/// Whether a VALU instruction carries no modifier that could change the
/// value its operands name: no SDWA or DPP form, no neg/abs, no clamp or
/// omod, no opsel. The election proof reads raw operand values, so a
/// modified instruction elsewhere in the chain (an SDWA byte select on
/// the wave base, say) would prove a different thread index than the one
/// computed. Scalar instructions carry none of these.
fn unmodified_valu(inst: &Inst) -> bool {
    match &inst.fields {
        Fields::Valu(v) => {
            v.sdwa.is_none()
                && v.dpp.is_none()
                && v.neg == 0
                && v.abs == 0
                && v.neg_hi == 0
                && v.opsel == 0
                && v.opsel_hi == 0
                && !v.clamp
                && v.omod == 0
        }
        _ => true,
    }
}

fn is_zero_value(program: &Program, value: Value) -> bool {
    let Some((b, i)) = def_inst_of(program, value) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    // A vector move under a narrowed EXEC leaves masked lanes with their
    // old register value, so only a scalar move (uniform, unmasked) or a
    // vector move under a proven-full EXEC proves every lane zero.
    let exec_ok = inst.name() == "s_mov_b32" || vgpr_exec_full(program, inst);
    exec_ok
        && unmodified_valu(inst)
        && matches!(inst.name(), "v_mov_b32" | "s_mov_b32")
        && operands(inst)
            .first()
            .and_then(inline_bits)
            .is_some_and(|bits| bits == 0)
}

/// A `v_mbcnt` addend the lane index adds: an inline zero, or a register
/// value proven zero.
fn addend_is_zero(program: &Program, inst: &Inst, op: &Operand) -> bool {
    if inline_bits(op).is_some_and(|bits| bits == 0) {
        return true;
    }
    operand_value(inst, op).is_some_and(|v| is_zero_value(program, v))
}

/// Whether `value` is the lane index within its wave: `v_mbcnt_lo` with the
/// all-ones mask and a zero addend, then `v_mbcnt_hi` of it in wave64, each
/// executed under a full EXEC so masked-off lanes cannot keep a stale value
/// that happens to compare equal later.
fn lane_value(
    program: &Program,
    doms: &[Vec<bool>],
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    if !path.insert(value) {
        return false;
    }
    let out = lane_value_inner(program, doms, value, use_block, use_inst, path);
    path.remove(&value);
    out
}

fn lane_value_inner(
    program: &Program,
    doms: &[Vec<bool>],
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    let Some((b, i)) = def_dominating(program, doms, value, use_block, use_inst) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    if !vgpr_exec_full(program, inst) || !unmodified_valu(inst) {
        return false;
    }
    let ops = operands(inst);
    if ops.len() < 2 || inline_bits(&ops[0]) != Some(u32::MAX) {
        return false;
    }
    match inst.name() {
        // In wave64 the low count alone is 32 for every lane from 32 up,
        // not the lane index; only the high count completing it is.
        "v_mbcnt_lo_u32_b32" => !program.wave64 && addend_is_zero(program, inst, &ops[1]),
        "v_mbcnt_hi_u32_b32" => {
            program.wave64
                && operand_value(inst, &ops[1])
                    .is_some_and(|v| lane_lo_value(program, doms, v, b, i, path))
        }
        _ => false,
    }
}

/// Whether `value` is the low-half count of the lane idiom (`v_mbcnt_lo`
/// with the all-ones mask and a zero addend): in wave64 only an
/// intermediate the high count has completed, never the lane itself.
fn lane_lo_value(
    program: &Program,
    doms: &[Vec<bool>],
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    if !path.insert(value) {
        return false;
    }
    let out = lane_lo_inner(program, doms, value, use_block, use_inst);
    path.remove(&value);
    out
}

fn lane_lo_inner(
    program: &Program,
    doms: &[Vec<bool>],
    value: Value,
    use_block: usize,
    use_inst: usize,
) -> bool {
    let Some((b, i)) = def_dominating(program, doms, value, use_block, use_inst) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    if !vgpr_exec_full(program, inst) || !unmodified_valu(inst) {
        return false;
    }
    let ops = operands(inst);
    inst.name() == "v_mbcnt_lo_u32_b32"
        && ops.len() >= 2
        && inline_bits(&ops[0]) == Some(u32::MAX)
        && addend_is_zero(program, inst, &ops[1])
}

/// Whether `value` is the wave index (`s3[27:24]`), as a scalar: a
/// bit-field extract of those bits. (The masked field shifted down by
/// `24 - log2 W` is the wave *base*, accepted in `scalar_base_value`.)
fn scalar_wave_value(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    if !path.insert(value) {
        return false;
    }
    let out = scalar_wave_inner(
        program, doms, wave_info, wave, value, use_block, use_inst, path,
    );
    path.remove(&value);
    out
}

fn scalar_wave_inner(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    _wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
    _path: &mut std::collections::HashSet<Value>,
) -> bool {
    let Some((b, i)) = def_dominating(program, doms, value, use_block, use_inst) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    let ops = operands(inst);
    if ops.len() < 2 {
        return false;
    }
    inst.name() == "s_bfe_u32"
        && operand_value(inst, &ops[0]) == Some(wave_info)
        && inline_bits(&ops[1]) == Some(24 | 4 << 16)
}

fn scalar_masked_wave(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    if !path.insert(value) {
        return false;
    }
    let out = scalar_masked_inner(program, doms, wave_info, value, use_block, use_inst, path);
    path.remove(&value);
    out
}

fn scalar_masked_inner(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    value: Value,
    use_block: usize,
    use_inst: usize,
    _path: &mut std::collections::HashSet<Value>,
) -> bool {
    let Some((b, i)) = def_dominating(program, doms, value, use_block, use_inst) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    let ops = operands(inst);
    inst.name() == "s_and_b32"
        && ops.len() >= 2
        && ((operand_value(inst, &ops[0]) == Some(wave_info)
            && inline_bits(&ops[1]) == Some(0x0F00_0000))
            || (operand_value(inst, &ops[1]) == Some(wave_info)
                && inline_bits(&ops[0]) == Some(0x0F00_0000)))
}

/// Whether `value` is `wave_index << log2 W` as a scalar: the index shifted
/// left, or the masked field (`wave << 24`) shifted down by `24 - log2 W`,
/// which is the same base value.
fn scalar_base_value(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    if !path.insert(value) {
        return false;
    }
    let out = scalar_base_inner(
        program, doms, wave_info, wave, value, use_block, use_inst, path,
    );
    path.remove(&value);
    out
}

fn scalar_base_inner(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    let Some((b, i)) = def_dominating(program, doms, value, use_block, use_inst) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    let ops = operands(inst);
    if ops.len() < 2 {
        return false;
    }
    match inst.name() {
        "s_lshl_b32" => {
            inline_bits(&ops[1]) == Some(wave.trailing_zeros())
                && operand_value(inst, &ops[0]).is_some_and(|v| {
                    scalar_wave_value(program, doms, wave_info, wave, v, b, i, path)
                })
        }
        "s_lshr_b32" => {
            inline_bits(&ops[1]) == Some(24 - wave.trailing_zeros())
                && operand_value(inst, &ops[0])
                    .is_some_and(|v| scalar_masked_wave(program, doms, wave_info, v, b, i, path))
        }
        _ => false,
    }
}

/// Whether `value` is the wave index as a vector: a copy of the scalar
/// index. (The masked field shifted down is the base, in
/// `vector_base_value`.)
fn vector_wave_value(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    if !path.insert(value) {
        return false;
    }
    let out = vector_wave_inner(
        program, doms, wave_info, wave, value, use_block, use_inst, path,
    );
    path.remove(&value);
    out
}

fn vector_wave_inner(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    let Some((b, i)) = def_dominating(program, doms, value, use_block, use_inst) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    if !vgpr_exec_full(program, inst) || !unmodified_valu(inst) {
        return false;
    }
    let ops = operands(inst);
    if ops.is_empty() {
        return false;
    }
    inst.name() == "v_mov_b32"
        && operand_value(inst, &ops[0])
            .is_some_and(|v| scalar_wave_value(program, doms, wave_info, wave, v, b, i, path))
}

fn vector_masked_wave(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    if !path.insert(value) {
        return false;
    }
    let out = vector_masked_inner(program, doms, wave_info, value, use_block, use_inst, path);
    path.remove(&value);
    out
}

fn vector_masked_inner(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    let Some((b, i)) = def_dominating(program, doms, value, use_block, use_inst) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    if !vgpr_exec_full(program, inst) || !unmodified_valu(inst) {
        return false;
    }
    inst.name() == "v_mov_b32"
        && operands(inst)
            .first()
            .and_then(|op| operand_value(inst, op))
            .is_some_and(|v| scalar_masked_wave(program, doms, wave_info, v, b, i, path))
}

/// Whether `value` is `wave_index * W` as a vector: the scalar base copied,
/// the vector index shifted left, or the masked field shifted down by
/// `24 - log2 W` (the same base value).
fn vector_base_value(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    if !path.insert(value) {
        return false;
    }
    let out = vector_base_inner(
        program, doms, wave_info, wave, value, use_block, use_inst, path,
    );
    path.remove(&value);
    out
}

fn vector_base_inner(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    let Some((b, i)) = def_dominating(program, doms, value, use_block, use_inst) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    if !vgpr_exec_full(program, inst) || !unmodified_valu(inst) {
        return false;
    }
    let ops = operands(inst);
    if ops.is_empty() {
        return false;
    }
    match inst.name() {
        "v_mov_b32" => operand_value(inst, &ops[0])
            .is_some_and(|v| scalar_base_value(program, doms, wave_info, wave, v, b, i, path)),
        "v_lshlrev_b32" => {
            ops.len() >= 2
                && inline_bits(&ops[0]) == Some(wave.trailing_zeros())
                && operand_value(inst, &ops[1]).is_some_and(|v| {
                    vector_wave_value(program, doms, wave_info, wave, v, b, i, path)
                })
        }
        "v_lshrrev_b32" => {
            ops.len() >= 2
                && inline_bits(&ops[0]) == Some(24 - wave.trailing_zeros())
                && operand_value(inst, &ops[1])
                    .is_some_and(|v| vector_masked_wave(program, doms, wave_info, v, b, i, path))
        }
        _ => false,
    }
}

/// Whether `value` is the thread index: the lane within the wave plus the
/// wave index shifted left by `log2 W`, in either order, every vector step
/// under a full EXEC and every definition dominating its use.
fn thread_index_value(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
) -> bool {
    thread_index_rec(
        program,
        doms,
        wave_info,
        wave,
        value,
        use_block,
        use_inst,
        &mut std::collections::HashSet::new(),
    )
}

fn thread_index_rec(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    if !path.insert(value) {
        return false;
    }
    let out = thread_index_inner(
        program, doms, wave_info, wave, value, use_block, use_inst, path,
    );
    path.remove(&value);
    out
}

fn thread_index_inner(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    let Some((b, i)) = def_dominating(program, doms, value, use_block, use_inst) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    if !vgpr_exec_full(program, inst) || !unmodified_valu(inst) {
        return false;
    }
    let ops = operands(inst);
    // The wave index as `v_lshl_add_u32`'s shifted source (#378 section
    // 3.1): the extracted index as a scalar, a VGPR copy of it, or either
    // plus a proven-zero addend. A masked field or any other sum is not
    // the extracted index and proves nothing here.
    let wave_index =
        |v: Value, ub: usize, ui: usize, path: &mut std::collections::HashSet<Value>| {
            scalar_wave_value(program, doms, wave_info, wave, v, ub, ui, path)
                || vector_wave_value(program, doms, wave_info, wave, v, ub, ui, path)
                || zero_added_wave(program, doms, wave_info, wave, v, ub, ui, path)
        };
    match inst.name() {
        "v_add_nc_u32" | "v_add_u32" => {
            if ops.len() < 2 {
                return false;
            }
            let (Some(a), Some(c)) = (operand_value(inst, &ops[0]), operand_value(inst, &ops[1]))
            else {
                return false;
            };
            let lane_first = lane_value(program, doms, a, b, i, path)
                && vector_base_value(program, doms, wave_info, wave, c, b, i, path);
            let base_first = vector_base_value(program, doms, wave_info, wave, a, b, i, path)
                && lane_value(program, doms, c, b, i, path);
            lane_first || base_first
        }
        // `D = (S0 << S1) + S2`: `S1` is the constant `log2 W`, `S0` the
        // extracted wave index and `S2` the lane (#378 section 3.1). The
        // opcode already lowers in `alu_spec`; this is a proof extension.
        "v_lshl_add_u32" => {
            ops.len() >= 3
                && inline_bits(&ops[1]) == Some(wave.trailing_zeros())
                && operand_value(inst, &ops[0]).is_some_and(|v| wave_index(v, b, i, path))
                && operand_value(inst, &ops[2])
                    .is_some_and(|v| lane_value(program, doms, v, b, i, path))
        }
        // `D = (S0 + S1) << S2`: only with `S2 = 0`, where the two addends
        // are the wave base and the lane exactly as in `v_add_nc_u32`.
        "v_add_lshl_u32" => {
            if ops.len() < 3 || inline_bits(&ops[2]) != Some(0) {
                return false;
            }
            let (Some(a), Some(c)) = (operand_value(inst, &ops[0]), operand_value(inst, &ops[1]))
            else {
                return false;
            };
            let lane_first = lane_value(program, doms, a, b, i, path)
                && vector_base_value(program, doms, wave_info, wave, c, b, i, path);
            let base_first = vector_base_value(program, doms, wave_info, wave, a, b, i, path)
                && lane_value(program, doms, c, b, i, path);
            lane_first || base_first
        }
        _ => false,
    }
}

/// Whether `value` is the extracted wave index plus a proven-zero addend
/// (`#378` section 1's bfe+add arm): a vector add under a full EXEC, with
/// no value-changing modifier, of the scalar or vector wave index and an
/// addend `is_zero_value` proves zero. Never a weaker proof.
fn zero_added_wave(
    program: &Program,
    doms: &[Vec<bool>],
    wave_info: Value,
    wave: u32,
    value: Value,
    use_block: usize,
    use_inst: usize,
    path: &mut std::collections::HashSet<Value>,
) -> bool {
    let Some((b, i)) = def_dominating(program, doms, value, use_block, use_inst) else {
        return false;
    };
    let inst = &program.blocks[b].insts[i];
    if !matches!(inst.name(), "v_add_nc_u32" | "v_add_u32")
        || !vgpr_exec_full(program, inst)
        || !unmodified_valu(inst)
    {
        return false;
    }
    let ops = operands(inst);
    if ops.len() < 2 {
        return false;
    }
    let wave_at = |op: &Operand, path: &mut std::collections::HashSet<Value>| {
        operand_value(inst, op).is_some_and(|v| {
            scalar_wave_value(program, doms, wave_info, wave, v, b, i, path)
                || vector_wave_value(program, doms, wave_info, wave, v, b, i, path)
        })
    };
    (wave_at(&ops[0], path) && addend_is_zero(program, inst, &ops[1]))
        || (wave_at(&ops[1], path) && addend_is_zero(program, inst, &ops[0]))
}

/// Section 5.4's late join form (#362), and its join block. The guard block
/// `G` (the send block's only predecessor) ends in `s_cbranch_execz/execnz`
/// to the send block `S` and the join `J`; `J` has exactly those two
/// predecessors and `S` jumps to `J`, none of them in a loop. The EXEC the
/// branch tests is `old & (thread_index == c)` from a `v_cmpx_eq_u32`, or
/// that compare into a mask and an `s_and_saveexec` of it, where the thread
/// index is the lane plus the wave field shifted left by `log2 W` and the
/// EXEC before the compare is true for every lane. Then the compare holds
/// for exactly the one lane with thread index `c`, so the ballot is
/// non-empty in exactly that lane's wave: that wave alone reaches `S` and
/// publishes the counts, and every other wave reaches `J` directly. A lane
/// predicate, a range, a constant no thread has, an EXEC not proven full
/// and every other placement is `mesh alloc request placement`; an export
/// not past the join (other than the arm's, below) is
/// `mesh export before alloc request`, and an arm export that is not the
/// channel-less position export or the one single-dword primitive export
/// is `mesh arm export`.
pub(super) fn check_late_join(
    program: &Program,
    wave_info: Option<Value>,
    send: usize,
    send_inst: usize,
    waves: u32,
    wave: u32,
    group_size: u32,
    offset: usize,
    in_loop_body: &[bool],
) -> Result<LateJoin, ShaderError> {
    const PLACEMENT: &str = "mesh alloc request placement";
    let Some(wave_info) = wave_info else {
        return err(offset, PLACEMENT);
    };
    let [guard] = program.blocks[send].preds.as_slice() else {
        return err(offset, PLACEMENT);
    };
    let guard = *guard;
    if guard == send || guard >= program.blocks.len() {
        return err(offset, PLACEMENT);
    }
    let Exit::Branch { taken, not_taken } = program.blocks[guard].exit else {
        return err(offset, PLACEMENT);
    };
    let branch_pos = program.blocks[guard]
        .insts
        .iter()
        .rposition(|i| i.name().starts_with("s_cbranch_"));
    let Some(branch_pos) = branch_pos else {
        return err(offset, PLACEMENT);
    };
    let branch = &program.blocks[guard].insts[branch_pos];
    // The non-empty EXEC path must be the send, the empty path the join.
    let join = match branch.name() {
        "s_cbranch_execz" if not_taken == send && taken != send => taken,
        "s_cbranch_execnz" if taken == send && not_taken != send => not_taken,
        _ => return err(offset, PLACEMENT),
    };
    let mut want_preds = vec![guard, send];
    want_preds.sort_unstable();
    let mut join_preds = if join < program.blocks.len() {
        program.blocks[join].preds.clone()
    } else {
        Vec::new()
    };
    join_preds.sort_unstable();
    // The join must lie on every path: a prefix guard on the wave index
    // that lets whole waves skip `G`..`J` would run the join's barrier and
    // counts set in only some waves (non-uniform control flow, which
    // `OpSetMeshOutputsEXT` forbids), so it is the same placement refusal
    // `mesh barrier placement` uses for a barrier.
    //
    // #378's B form is taken exactly when the send block `S` ends in a
    // wave-uniform branch: one target is the join `J`, the other is the
    // arm block `B`, whose only predecessor is `S` and which jumps to `J`.
    // Every new condition of the B form lives in this branch (design
    // section 3.2's scoping rule): #362's send-block form below is
    // untouched, so its modules stay word-identical.
    let exec_reg = Reg::S(crate::ir::EXEC);
    let (mut arm_block, mut arm_barrier) = (None, None);
    if matches!(program.blocks[send].exit, Exit::Branch { .. }) {
        const BARRIER: &str = "mesh barrier placement";
        let Exit::Branch { taken, not_taken } = program.blocks[send].exit else {
            return err(offset, PLACEMENT);
        };
        let send_branch_pos = program.blocks[send]
            .insts
            .iter()
            .rposition(|i| i.name().starts_with("s_cbranch_"));
        let Some(send_branch_pos) = send_branch_pos else {
            return err(offset, PLACEMENT);
        };
        let send_branch = &program.blocks[send].insts[send_branch_pos];
        if !matches!(
            send_branch.name(),
            "s_cbranch_vccnz" | "s_cbranch_vccz" | "s_cbranch_scc0" | "s_cbranch_scc1"
        ) {
            return err(offset, PLACEMENT);
        }
        let b_block = if taken == join && not_taken != join {
            not_taken
        } else if not_taken == join && taken != join {
            taken
        } else {
            return err(offset, PLACEMENT);
        };
        let mut b_preds = if b_block < program.blocks.len() {
            program.blocks[b_block].preds.clone()
        } else {
            Vec::new()
        };
        b_preds.sort_unstable();
        let mut want_b_preds = vec![guard, send, b_block];
        want_b_preds.sort_unstable();
        if join == 0
            || join == guard
            || join == send
            || join >= program.blocks.len()
            || b_block == 0
            || b_block == guard
            || b_block == send
            || b_block == join
            || b_block >= program.blocks.len()
        {
            return err(offset, PLACEMENT);
        }
        let b_barriers: Vec<(usize, usize)> = program.blocks[b_block]
            .insts
            .iter()
            .enumerate()
            .filter(|(_, i)| i.name() == "s_barrier")
            .map(|(ii, i)| (ii, i.machine.offset))
            .collect();
        // An arm barrier in a loop is `mesh barrier placement` however
        // the loop is shaped (design section 4).
        if let Some(&(_, b_off)) = b_barriers.first()
            && in_loop_body.get(b_block).copied().unwrap_or(true)
        {
            return err(b_off, BARRIER);
        }
        if b_preds != [send]
            || program.blocks[b_block].exit != Exit::Jump(join)
            || join_preds != want_b_preds
            || !on_every_path(program, join)
        {
            return err(offset, PLACEMENT);
        }
        // S writes no EXEC: the elected lane's mask is then the branch
        // EXEC throughout the arm, and the stores in S and B are guarded
        // literally by `thread == c`, never by "the block EXEC". An EXEC
        // write in B is refused after the export scan below, so an arm
        // export under a restored EXEC keeps #362's `mesh arm export`
        // name; the deferred B-write check is gated on the arm block
        // exactly like every other B-form condition.
        if program.blocks[send]
            .insts
            .iter()
            .any(|i| i.writes.iter().any(|&(r, _)| r == exec_reg))
        {
            return err(offset, PLACEMENT);
        }
        // The join holds the program's own barrier, which stays a normal
        // uniform barrier; without it the dropped arm barrier has no
        // rendezvous to be subsumed by.
        if !program.blocks[join]
            .insts
            .iter()
            .any(|i| i.name() == "s_barrier")
        {
            return err(offset, BARRIER);
        }
        if let Some(inst) = program.blocks[send]
            .insts
            .iter()
            .find(|i| i.name() == "s_barrier")
        {
            return err(inst.machine.offset, BARRIER);
        }
        if b_barriers.len() > 1 {
            return err(b_barriers[1].1, BARRIER);
        }
        if b_barriers.first().is_some() {
            // No LDS/GDS and no buffer/flat/image access reachable from
            // `G` (design section 3.3): the dropped barrier's only
            // remaining difference from the join barrier is the
            // terminated-wave wait after J, observable only through
            // cross-wave memory reachable from `G`.
            if let Some(mem_off) = memory_access_reachable_from(program, guard) {
                return err(mem_off, BARRIER);
            }
        }
        if in_loop_body.get(guard).copied().unwrap_or(true)
            || in_loop_body.get(send).copied().unwrap_or(true)
            || in_loop_body.get(b_block).copied().unwrap_or(true)
            || in_loop_body.get(join).copied().unwrap_or(true)
        {
            return err(offset, PLACEMENT);
        }
        arm_block = Some(b_block);
        arm_barrier = b_barriers.first().map(|&(ii, _)| (b_block, ii));
    } else if join == 0
        || join == guard
        || join == send
        || join >= program.blocks.len()
        || program.blocks[send].exit != Exit::Jump(join)
        || join_preds != want_preds
        || in_loop_body.get(guard).copied().unwrap_or(true)
        || in_loop_body.get(send).copied().unwrap_or(true)
        || in_loop_body.get(join).copied().unwrap_or(true)
        || !on_every_path(program, join)
    {
        return err(offset, PLACEMENT);
    }
    let doms = dominators(program);
    let exec_reg = Reg::S(crate::ir::EXEC);
    let Some(branch_exec) = branch.read(exec_reg) else {
        return err(offset, PLACEMENT);
    };
    let Some((def_b, def_i)) = def_dominating(program, &doms, branch_exec, guard, branch_pos)
    else {
        return err(offset, PLACEMENT);
    };
    let def = &program.blocks[def_b].insts[def_i];
    // The compare feeding the branch EXEC, and the EXEC before it, whose
    // elected lane must be active for the ballot to be non-empty there.
    let (cmp_b, cmp_i, cmp_exec_inst) = match def.name() {
        "v_cmpx_eq_u32" => (def_b, def_i, def),
        "s_and_saveexec_b32" | "s_and_saveexec_b64" => {
            let ops = operands(def);
            let Some(mask_value) = ops.first().and_then(|op| operand_value(def, op)) else {
                return err(offset, PLACEMENT);
            };
            let Some((mb, mi)) = def_dominating(program, &doms, mask_value, def_b, def_i) else {
                return err(offset, PLACEMENT);
            };
            let mask_def = &program.blocks[mb].insts[mi];
            if !matches!(mask_def.name(), "v_cmp_eq_u32" | "v_cmpx_eq_u32") {
                return err(offset, PLACEMENT);
            }
            let cmp_old = mask_def.read(exec_reg);
            let save_old = def.read(exec_reg);
            let same_exec = save_old == cmp_old
                && (!program.wave64
                    || def.read(Reg::S(crate::ir::EXEC + 1))
                        == mask_def.read(Reg::S(crate::ir::EXEC + 1)));
            if !same_exec && !inst_exec_is_full(program, def) {
                return err(offset, PLACEMENT);
            }
            (mb, mi, mask_def)
        }
        _ => return err(offset, PLACEMENT),
    };
    if !inst_exec_is_full(program, cmp_exec_inst) {
        return err(offset, PLACEMENT);
    }
    let cmp = &program.blocks[cmp_b].insts[cmp_i];
    if !unmodified_valu(cmp) {
        return err(offset, PLACEMENT);
    }
    let ops = operands(cmp);
    if ops.len() < 2 {
        return err(offset, PLACEMENT);
    }
    let elected =
        [(0usize, 1usize), (1usize, 0usize)]
            .iter()
            .find_map(|&(value_idx, const_idx)| {
                let c = inline_bits(&ops[const_idx])?;
                if !matches!(ops[value_idx], Operand::Vector { .. }) {
                    return None;
                }
                let value = operand_value(cmp, &ops[value_idx])?;
                thread_index_value(program, &doms, wave_info, wave, value, cmp_b, cmp_i)
                    .then_some(c)
            });
    let Some(elected) = elected else {
        return err(offset, PLACEMENT);
    };
    if elected >= group_size || elected / wave >= waves {
        return err(offset, PLACEMENT);
    }
    // Exports: past the join, or the arm between the send and the join. A
    // channel-less position export stores nothing and is dropped; the one
    // single-dword primitive export is snapshotted and replayed at the join
    // under `thread == elected`. Any other arm export is refused by name.
    let mut arm_prim = None;
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            if inst.name() != "exp" {
                continue;
            }
            // #378's third relaxation: in the B form the arm block `B`
            // holds arm exports too. A primitive export in `S` of that
            // branching shape is refused (its snapshot slot is written in
            // `S` before the branch); a channel-less position export
            // there still stores nothing and is dropped.
            let in_send_arm = bi == send && ii > send_inst;
            let in_b_arm = arm_block == Some(bi);
            if in_send_arm || in_b_arm {
                let Fields::Exp { target, src, .. } = inst.fields else {
                    return err(inst.machine.offset, "exp");
                };
                let enabled = src.map(|s| s.is_some());
                match target {
                    12 if enabled == [false; 4] => {}
                    20 if arm_prim.is_none() && !(in_send_arm && arm_block.is_some()) => {
                        arm_prim = Some((bi, ii))
                    }
                    _ => return err(inst.machine.offset, "mesh arm export"),
                }
                continue;
            }
            if !dominates(&doms, join, bi) {
                return err(inst.machine.offset, "mesh export before alloc request");
            }
        }
    }
    // The snapshot is guarded by the EXEC in force at the arm primitive, so
    // that EXEC must be the branch's value: an EXEC write in the send block
    // (a restore, say) would let every lane of the elected wave store to
    // the one snapshot word, and which word survived would be a race.
    if let Some((bi, ii)) = arm_prim {
        let inst = &program.blocks[bi].insts[ii];
        if inst.read(exec_reg) != Some(branch_exec) {
            return err(inst.machine.offset, "mesh arm export");
        }
    }
    // #378 (B form only, gated on the arm block): B writes no EXEC either.
    // Deferred past the arm-export check above so a primitive exported
    // under a restored EXEC in B is `mesh arm export` (above), while an
    // EXEC write in B anywhere else is `mesh alloc request placement`.
    if let Some(b_block) = arm_block
        && program.blocks[b_block]
            .insts
            .iter()
            .any(|i| i.writes.iter().any(|&(r, _)| r == exec_reg))
    {
        return err(offset, PLACEMENT);
    }
    Ok(LateJoin {
        join,
        elected,
        arm_prim,
        arm_block,
        arm_barrier,
    })
}

/// Whether `name` is an LDS/GDS access or a buffer/flat/image load,
/// store or atomic (#378 section 3.3's reachable-from-`G` scope).
fn is_cross_wave_memory(name: &str) -> bool {
    name != "ds_nop"
        && (name.starts_with("ds_")
            || name.starts_with("gds_")
            || name.starts_with("buffer_")
            || name.starts_with("flat_")
            || name.starts_with("global_")
            || name.starts_with("image_")
            || name.starts_with("tbuffer_")
            || name.starts_with("s_buffer_load")
            || name.starts_with("s_load_")
            || name.starts_with("scratch_")
            || name.starts_with("s_scratch_")
            || name.starts_with("s_atomic_"))
}

/// The offset of the first cross-wave memory access in any block
/// reachable from `from` (inclusive), if one exists.
fn memory_access_reachable_from(program: &Program, from: usize) -> Option<usize> {
    let mut seen = vec![false; program.blocks.len()];
    let mut stack = vec![from];
    seen[from] = true;
    while let Some(b) = stack.pop() {
        for inst in &program.blocks[b].insts {
            if is_cross_wave_memory(inst.name()) {
                return Some(inst.machine.offset);
            }
        }
        for t in program.blocks[b].exit.successors() {
            if t < program.blocks.len() && !seen[t] {
                seen[t] = true;
                stack.push(t);
            }
        }
    }
    None
}

/// `s3` is `{TGsize, WaveInSubgroup[27:24], GSWaveID, GSPrimCount, ESVertCount}`
/// (RFC 0014 section 3), and the guide does not say what its other fields hold
/// for a mesh dispatch: only a bit-field extract of bits 27:24, or a mask of
/// exactly those bits, is accepted (section 5.2, `mesh wave info field`).
pub(super) fn check_wave_info_use(inst: &Inst) -> Result<(), ShaderError> {
    let ops = operands(inst);
    let literal = |o: Option<&Operand>| o.and_then(inline_bits);
    let ok = match inst.name() {
        "s_bfe_u32" => literal(ops.get(1)) == Some(24 | 4 << 16),
        "s_and_b32" => ops
            .iter()
            .filter_map(|o| inline_bits(o))
            .any(|m| m == 0x0F00_0000),
        _ => false,
    };
    if ok {
        Ok(())
    } else {
        err(inst.machine.offset, "mesh wave info field")
    }
}
