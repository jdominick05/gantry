//! `glc` and `dlc` loads in a loop that may wait on what they read.
//!
//! Loads are translated as plain loads, so a driver may reuse the first value
//! and such a loop never ends. The program is refused instead.

use std::collections::{HashMap, HashSet};

use crate::ShaderError;
use crate::gfx10::Fields;

use super::cfg::{idoms, reverse_postorder};
use super::effects::operand_reads;
use super::types::{Exit, Inst, Program, Value};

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
        && !name.contains("atomic")
        && (name.contains("_load")
            || name.starts_with("image_sample")
            || name.starts_with("image_gather"))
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

/// Refuses `program` if what a coherent load read inside a loop can reach an
/// exit of that loop: through registers, or through memory the loop writes.
///
/// Memory is not followed. A loop with such a load is refused if the loaded
/// value reaches a store, an atomic or an LDS write in the loop, as an operand
/// or through `exec`; if it decides any branch of a loop that writes memory;
/// and if the load writes to LDS.
pub(super) fn refuse_coherent_wait(program: &Program) -> Result<(), ShaderError> {
    let blocks = &program.blocks;
    if !blocks.iter().flat_map(|b| &b.insts).any(is_coherent_load) {
        return Ok(());
    }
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
        let mut defs: HashMap<Value, (Vec<Value>, Option<usize>)> = HashMap::new();
        let mut pending: Vec<Value> = Vec::new();
        let mut stores = false;
        for &b in &body {
            for phi in &blocks[b].phis {
                defs.insert(phi.value, (phi.args.clone(), None));
            }
            for inst in &blocks[b].insts {
                let load = is_coherent_load(inst).then_some(inst.machine.offset);
                if let Some(offset) = load
                    && loads_into_lds(inst)
                {
                    return Err(refusal(offset));
                }
                let reads = operand_values(program, inst);
                if writes_memory(inst) {
                    stores = true;
                    pending.extend(&reads);
                }
                for &(_, value) in &inst.writes {
                    defs.insert(value, (reads.clone(), load));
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
                if let &Some(offset) = load {
                    return Err(refusal(offset));
                }
                pending.extend(reads);
            }
        }
    }
    Ok(())
}
