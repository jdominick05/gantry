//! `glc` and `dlc` loads in a loop that may wait on what they read.
//!
//! Buffer, global and scalar loads found here are emitted as Device-scope
//! acquire `OpAtomicLoad`s so other invocations' writes become visible and a
//! driver cannot hoist or reuse the first value across iterations. Image loads
//! and loads into LDS in such a loop stay refused.

use std::collections::{HashMap, HashSet};

use crate::ShaderError;
use crate::gfx10::{Dpp, Fields, Operand};

use super::cfg::{idoms, reverse_postorder};
use super::effects::operand_reads;
use super::types::{EXEC, Exit, Inst, Program, Reg, Value};

fn refusal(offset: usize) -> ShaderError {
    ShaderError::Unsupported {
        offset,
        what: "coherent load in a wait loop",
    }
}

fn is_coherent_load(inst: &Inst) -> bool {
    let (Fields::Buffer { cache, .. }
    | Fields::Image { cache, .. }
    | Fields::Flat { cache, .. }
    | Fields::Smem { cache, .. }) = &inst.fields
    else {
        return false;
    };
    let name = inst.name();
    (cache.glc || cache.dlc)
        && !name.starts_with("scratch_")
        && !name.contains("atomic")
        && (name.contains("_load")
            || name.starts_with("image_sample")
            || name.starts_with("image_gather"))
}

fn is_image_load(inst: &Inst) -> bool {
    matches!(inst.fields, Fields::Image { .. })
}

/// A load into LDS: what it read is in memory and in no register.
fn loads_into_lds(inst: &Inst) -> bool {
    matches!(
        inst.fields,
        Fields::Buffer { lds: true, .. } | Fields::Flat { lds: true, .. }
    )
}

/// A store, an atomic or an LDS write, also by a load into LDS. A loop can wait
/// on what it puts there by loading it back.
fn writes_memory(inst: &Inst) -> bool {
    let name = inst.name();
    loads_into_lds(inst)
        || name.contains("_store")
        || name.contains("_atomic")
        || (name.starts_with("ds_")
            && !name.starts_with("ds_read")
            && !name.starts_with("ds_swizzle")
            && name != "ds_nop")
}

/// The values `inst` uses, `exec` included.
fn operand_values(program: &Program, inst: &Inst) -> Vec<Value> {
    operand_reads(program, inst)
        .into_iter()
        .filter_map(|reg| inst.read(reg))
        .collect()
}

/// Whether `program` ever writes `EXEC`. If it does not, every vector write
/// updates all observable lanes (unless the instruction itself is partial).
fn program_modifies_exec(program: &Program) -> bool {
    program.blocks.iter().flat_map(|b| &b.insts).any(|inst| {
        inst.writes
            .iter()
            .any(|(r, _)| *r == Reg::S(EXEC) || *r == Reg::S(EXEC + 1))
    })
}

/// Scalar values provably equal to all launched lanes (`entry EXEC` or `-1`),
/// used to tell when a modified `EXEC` is still full or has been restored.
fn all_active_exec(program: &Program) -> HashSet<Value> {
    let mut set = HashSet::new();
    for &(reg, value) in &program.inputs {
        if reg == Reg::S(EXEC) || (program.wave64 && reg == Reg::S(EXEC + 1)) {
            set.insert(value);
        }
    }
    let is_all_32 = |inst: &Inst, op: &Operand, set: &HashSet<Value>| match op {
        Operand::Const(193) | Operand::Literal(u32::MAX) => true,
        Operand::Scalar { code, .. } => inst.read(Reg::S(*code)).is_some_and(|v| set.contains(&v)),
        _ => false,
    };
    let is_all_64 = |inst: &Inst, op: &Operand, set: &HashSet<Value>| match op {
        Operand::Const(193) => (true, true),
        Operand::Scalar { code, dwords: 2 } => {
            let lo = inst.read(Reg::S(*code)).is_some_and(|v| set.contains(&v));
            let hi = code
                .checked_add(1)
                .and_then(|h| inst.read(Reg::S(h)))
                .is_some_and(|v| set.contains(&v));
            (lo, hi)
        }
        _ => (false, false),
    };
    let insert_reg = |inst: &Inst, reg: Reg, set: &mut HashSet<Value>| -> bool {
        let mut inserted = false;
        for &(r, v) in &inst.writes {
            if r == reg {
                inserted |= set.insert(v);
            }
        }
        inserted
    };
    let mut changed = true;
    while changed {
        changed = false;
        for (bi, block) in program.blocks.iter().enumerate() {
            for phi in &block.phis {
                let entry_ok = match program.entry_edge(bi, phi.reg) {
                    None => true,
                    Some(Some(v)) => set.contains(&v),
                    Some(None) => false,
                };
                if entry_ok
                    && !phi.args.is_empty()
                    && phi
                        .args
                        .iter()
                        .all(|a| *a == phi.value || set.contains(a))
                {
                    changed |= set.insert(phi.value);
                }
            }
            for inst in &block.insts {
                let Fields::Sop { dst, src, .. } = &inst.fields else {
                    continue;
                };
                let name = inst.name();
                match name {
                    "s_mov_b32" | "s_wqm_b32" => {
                        if src.first().is_some_and(|op| is_all_32(inst, op, &set))
                            && let Some(Operand::Scalar { code, .. }) = dst
                        {
                            changed |= insert_reg(inst, Reg::S(*code), &mut set);
                        }
                    }
                    "s_mov_b64" | "s_wqm_b64" => {
                        let (lo, hi) = src
                            .first()
                            .map_or((false, false), |op| is_all_64(inst, op, &set));
                        if let Some(Operand::Scalar { code, dwords: 2 }) = dst {
                            if lo {
                                changed |= insert_reg(inst, Reg::S(*code), &mut set);
                            }
                            if hi && let Some(h) = code.checked_add(1) {
                                changed |= insert_reg(inst, Reg::S(h), &mut set);
                            }
                        }
                    }
                    "s_or_b32" => {
                        if src.iter().any(|op| is_all_32(inst, op, &set))
                            && let Some(Operand::Scalar { code, .. }) = dst
                        {
                            changed |= insert_reg(inst, Reg::S(*code), &mut set);
                        }
                    }
                    "s_or_b64" => {
                        let (lo0, hi0) = src
                            .first()
                            .map_or((false, false), |op| is_all_64(inst, op, &set));
                        let (lo1, hi1) = src
                            .get(1)
                            .map_or((false, false), |op| is_all_64(inst, op, &set));
                        if let Some(Operand::Scalar { code, dwords: 2 }) = dst {
                            if lo0 || lo1 {
                                changed |= insert_reg(inst, Reg::S(*code), &mut set);
                            }
                            if (hi0 || hi1) && let Some(h) = code.checked_add(1) {
                                changed |= insert_reg(inst, Reg::S(h), &mut set);
                            }
                        }
                    }
                    "s_and_b32" => {
                        if src.len() >= 2
                            && is_all_32(inst, &src[0], &set)
                            && is_all_32(inst, &src[1], &set)
                            && let Some(Operand::Scalar { code, .. }) = dst
                        {
                            changed |= insert_reg(inst, Reg::S(*code), &mut set);
                        }
                    }
                    "s_and_b64" => {
                        let (lo0, hi0) = src
                            .first()
                            .map_or((false, false), |op| is_all_64(inst, op, &set));
                        let (lo1, hi1) = src
                            .get(1)
                            .map_or((false, false), |op| is_all_64(inst, op, &set));
                        if let Some(Operand::Scalar { code, dwords: 2 }) = dst {
                            if lo0 && lo1 {
                                changed |= insert_reg(inst, Reg::S(*code), &mut set);
                            }
                            if hi0 && hi1 && let Some(h) = code.checked_add(1) {
                                changed |= insert_reg(inst, Reg::S(h), &mut set);
                            }
                        }
                    }
                    _ if name.contains("saveexec") && name.ends_with("_b32") => {
                        let old_lo = inst.read(Reg::S(EXEC)).is_some_and(|v| set.contains(&v));
                        let src_lo = src.first().is_some_and(|op| is_all_32(inst, op, &set));
                        if old_lo
                            && let Some(Operand::Scalar { code, .. }) = dst
                            && *code != EXEC
                        {
                            changed |= insert_reg(inst, Reg::S(*code), &mut set);
                        }
                        let new_lo = match name {
                            "s_or_saveexec_b32" => old_lo || src_lo,
                            "s_and_saveexec_b32" => old_lo && src_lo,
                            "s_orn2_saveexec_b32" => src_lo,
                            _ => false,
                        };
                        if new_lo {
                            changed |= insert_reg(inst, Reg::S(EXEC), &mut set);
                        }
                    }
                    _ if name.contains("saveexec") && name.ends_with("_b64") => {
                        let old_lo = inst.read(Reg::S(EXEC)).is_some_and(|v| set.contains(&v));
                        let old_hi = inst
                            .read(Reg::S(EXEC + 1))
                            .is_some_and(|v| set.contains(&v));
                        let (src_lo, src_hi) = src
                            .first()
                            .map_or((false, false), |op| is_all_64(inst, op, &set));
                        if let Some(Operand::Scalar { code, dwords: 2 }) = dst
                            && *code != EXEC
                        {
                            if old_lo {
                                changed |= insert_reg(inst, Reg::S(*code), &mut set);
                            }
                            if old_hi && let Some(h) = code.checked_add(1) {
                                changed |= insert_reg(inst, Reg::S(h), &mut set);
                            }
                        }
                        let (new_lo, new_hi) = match name {
                            "s_or_saveexec_b64" => (old_lo || src_lo, old_hi || src_hi),
                            "s_and_saveexec_b64" => (old_lo && src_lo, old_hi && src_hi),
                            "s_orn2_saveexec_b64" => (src_lo, src_hi),
                            _ => (false, false),
                        };
                        if new_lo {
                            changed |= insert_reg(inst, Reg::S(EXEC), &mut set);
                        }
                        if new_hi {
                            changed |= insert_reg(inst, Reg::S(EXEC + 1), &mut set);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    set
}

/// Whether writing VGPR `reg` in `inst` can preserve any lane or bit of its
/// previous value (or accumulates into it): narrowed `EXEC`, SDWA with
/// `UNUSED_PRESERVE`, DPP with a partial mask or non-`bound_ctrl`, 16-bit
/// loads and 16-bit results that keep the other half, `v_writelane_b32`,
/// `v_permlane*` with `bound_ctrl = 0`, M0-relative writes, and accumulators.
///
/// Scalar partial writes (`s_bitset*`, `s_cmov*`, `s_addk_i32`, `s_mulk_i32`)
/// already list their destination in [`operand_reads`].
fn keeps_old_vgpr(
    program: &Program,
    inst: &Inst,
    reg: u8,
    modifies_exec: bool,
    all_active: &HashSet<Value>,
) -> bool {
    if modifies_exec {
        let lo_all = inst
            .read(Reg::S(EXEC))
            .is_some_and(|v| all_active.contains(&v));
        let hi_all = !program.wave64
            || inst
                .read(Reg::S(EXEC + 1))
                .is_some_and(|v| all_active.contains(&v));
        if !(lo_all && hi_all) {
            return true;
        }
    }
    let name = inst.name();
    if let Fields::Valu(v) = &inst.fields {
        if v.sdwa
            .is_some_and(|s| s.dst_sel != 6 && s.dst_unused == 2)
        {
            return true;
        }
        match v.dpp {
            Some(Dpp::Lanes { .. }) => return true,
            Some(Dpp::Row {
                row_mask,
                bank_mask,
                bound_ctrl,
                ..
            }) => {
                let rows: u8 = if program.wave64 { 0xF } else { 0x3 };
                if !(bound_ctrl && (row_mask & rows) == rows && bank_mask == 0xF) {
                    return true;
                }
            }
            None => {}
        }
        if matches!(name, "v_permlane16_b32" | "v_permlanex16_b32") && (v.opsel & 3) == 0 {
            return true;
        }
    }
    if matches!(
        name,
        "v_writelane_b32"
            | "v_movreld_b32"
            | "v_movrelsd_b32"
            | "v_movrelsd_2_b32"
            | "v_swaprel_b32"
            | "v_fmac_f32"
            | "v_fmac_legacy_f32"
            | "v_mac_f32"
            | "v_fmac_f16"
            | "v_pk_fmac_f16"
            | "v_dot2c_f32_f16"
            | "v_dot2c_i32_i16"
            | "v_dot4c_i32_i8"
            | "v_dot8c_i32_i4"
            | "v_cvt_f16_f32"
            | "v_interp_p2_f32"
            | "v_interp_p2_f16"
            | "v_fma_mixlo_f16"
            | "v_fma_mixhi_f16"
            | "v_sat_pk_u8_i16"
    ) {
        return true;
    }
    if name.contains("_d16") && !name.contains("_store") {
        let extra = match &inst.fields {
            Fields::Buffer { tfe, .. } => usize::from(*tfe),
            _ => 0,
        };
        let payload = &inst.writes[..inst.writes.len().saturating_sub(extra)];
        if name.ends_with("_d16_xy") || name.ends_with("_d16_xyzw") {
            return false;
        }
        if name.ends_with("_d16_xyz") {
            return payload.last().is_some_and(|&(r, _)| r == Reg::V(reg));
        }
        return payload.iter().any(|&(r, _)| r == Reg::V(reg));
    }
    if let Fields::Image {
        d16: true,
        dmask,
        tfe,
        lwe,
        ..
    } = &inst.fields
        && !name.contains("_store")
        && !name.starts_with("image_gather4")
        && name != "image_msaa_load"
        && dmask.count_ones() % 2 == 1
    {
        let extra = usize::from(*tfe || *lwe);
        let payload = &inst.writes[..inst.writes.len().saturating_sub(extra)];
        if payload.last().is_some_and(|&(r, _)| r == Reg::V(reg)) {
            return true;
        }
    }
    matches!(inst.fields, Fields::Valu(_))
        && (name.ends_with("_f16")
            || name.ends_with("_i16")
            || name.ends_with("_u16")
            || name.ends_with("_b16"))
        && !(name.starts_with("v_pk_")
            || name.starts_with("v_cmp")
            || name.starts_with("v_cvt_pk")
            || name.starts_with("v_mad_u32_")
            || name.starts_with("v_mad_i32_")
            || name.starts_with("v_cvt_f32_")
            || name.starts_with("v_cvt_u32_")
            || name.starts_with("v_cvt_i32_")
            || name.starts_with("v_pack_")
            || name.starts_with("v_class_")
            || name.starts_with("v_sad_")
            || name.starts_with("v_dot")
            || name.starts_with("v_interp_p1"))
}

/// Finds every coherent (`glc` or `dlc`) load inside a loop whose loaded value
/// can reach an exit of that loop — through registers (including partial writes
/// that keep old lanes or bits), or through memory the loop writes.
///
/// Memory is not followed. A coherent load is included if its value reaches a
/// store, an atomic or an LDS write in the loop, as an operand or through
/// `exec`; or if it decides any branch of a loop that writes memory. Image
/// loads found this way and coherent loads into LDS inside any loop are refused
/// with [`ShaderError::Unsupported`] (`"coherent load in a wait loop"`).
pub(crate) fn coherent_wait_loads(program: &Program) -> Result<HashSet<(usize, usize)>, ShaderError> {
    let blocks = &program.blocks;
    if !blocks.iter().flat_map(|b| &b.insts).any(is_coherent_load) {
        return Ok(HashSet::new());
    }
    let modifies_exec = program_modifies_exec(program);
    let all_active = if modifies_exec {
        all_active_exec(program)
    } else {
        HashSet::new()
    };
    let order = reverse_postorder(blocks);
    let mut index = vec![usize::MAX; blocks.len()];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let idom = idoms(blocks, &order, &index);
    let dominates = |a: usize, mut b: usize| loop {
        if a == b {
            return true;
        }
        if idom[b] == usize::MAX || idom[b] == b {
            return false;
        }
        b = idom[b];
    };
    let mut found = HashSet::new();
    for &header in &order {
        // The natural loop of this header: what reaches a back edge to it.
        let mut stack: Vec<usize> = blocks[header]
            .preds
            .iter()
            .copied()
            .filter(|&p| index[p] != usize::MAX && dominates(header, p))
            .collect();
        if stack.is_empty() {
            continue;
        }
        let mut body = HashSet::from([header]);
        while let Some(b) = stack.pop() {
            if body.insert(b) {
                stack.extend(&blocks[b].preds);
            }
        }
        // What each value defined in the loop depends on, and what the loop
        // puts in memory.
        let mut defs: HashMap<Value, (Vec<Value>, Option<(usize, usize)>)> = HashMap::new();
        let mut pending: Vec<Value> = Vec::new();
        let mut stores = false;
        for &b in &body {
            for phi in &blocks[b].phis {
                defs.insert(phi.value, (phi.args.clone(), None));
            }
            for (ii, inst) in blocks[b].insts.iter().enumerate() {
                let load = is_coherent_load(inst).then_some((b, ii));
                if load.is_some() && loads_into_lds(inst) {
                    return Err(refusal(inst.machine.offset));
                }
                let reads = operand_values(program, inst);
                if writes_memory(inst) {
                    stores = true;
                    pending.extend(&reads);
                }
                for &(reg, value) in &inst.writes {
                    let mut val_reads = reads.clone();
                    if let Reg::V(v) = reg
                        && keeps_old_vgpr(program, inst, v, modifies_exec, &all_active)
                        && let Some(old) = inst.read(reg)
                        && !val_reads.contains(&old)
                    {
                        val_reads.push(old);
                    }
                    defs.insert(value, (val_reads, load));
                }
            }
        }
        // The conditions of the loop's exits, and of every branch in it if it
        // writes memory: one of those can decide what is stored.
        pending.extend(
            body.iter()
                .filter(|&&b| match blocks[b].exit {
                    Exit::Branch { taken, not_taken } => {
                        stores || !body.contains(&taken) || !body.contains(&not_taken)
                    }
                    _ => false,
                })
                .filter_map(|&b| blocks[b].insts.last())
                .flat_map(|branch| branch.reads.iter().map(|&(_, value)| value)),
        );
        let mut seen = HashSet::new();
        while let Some(value) = pending.pop() {
            if let Some((reads, load)) = defs.get(&value)
                && seen.insert(value)
            {
                if let &Some((b, ii)) = load {
                    let inst = &blocks[b].insts[ii];
                    if is_image_load(inst) {
                        return Err(refusal(inst.machine.offset));
                    }
                    found.insert((b, ii));
                }
                pending.extend(reads);
            }
        }
    }
    Ok(found)
}

/// Refuses `program` if it contains a coherent wait-loop load that cannot be
/// translated (image loads and loads into LDS).
pub(super) fn refuse_coherent_wait(program: &Program) -> Result<(), ShaderError> {
    coherent_wait_loads(program).map(|_| ())
}
