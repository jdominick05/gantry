//! `glc` and `dlc` loads in a loop that waits on what they read.
//!
//! Loads are translated as plain loads, so a driver may reuse the first value
//! and such a loop never ends. The program is refused instead.

use std::collections::{HashMap, HashSet};

use crate::ShaderError;
use crate::gfx10::Fields;

use super::cfg::{idoms, reverse_postorder};
use super::effects::operand_reads;
use super::types::{Exit, Inst, Program, Value};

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

/// Refuses `program` if a conditional exit of a loop depends on a coherent load
/// inside that loop.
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
        // What each value defined in the loop depends on.
        let mut defs: HashMap<Value, (Vec<Value>, Option<usize>)> = HashMap::new();
        for &b in &body {
            for phi in &blocks[b].phis {
                defs.insert(phi.value, (phi.args.clone(), None));
            }
            for inst in &blocks[b].insts {
                let reads: Vec<Value> = operand_reads(program, inst)
                    .into_iter()
                    .filter_map(|reg| inst.read(reg))
                    .collect();
                let load = is_coherent_load(inst).then_some(inst.machine.offset);
                for &(_, value) in &inst.writes {
                    defs.insert(value, (reads.clone(), load));
                }
            }
        }
        let mut pending: Vec<Value> = body
            .iter()
            .filter(|&&b| match blocks[b].exit {
                Exit::Branch { taken, not_taken } => {
                    !body.contains(&taken) || !body.contains(&not_taken)
                }
                _ => false,
            })
            .filter_map(|&b| blocks[b].insts.last())
            .flat_map(|branch| branch.reads.iter().map(|&(_, value)| value))
            .collect();
        let mut seen = HashSet::new();
        while let Some(value) = pending.pop() {
            if let Some((reads, load)) = defs.get(&value)
                && seen.insert(value)
            {
                if let &Some(offset) = load {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "coherent load in a wait loop",
                    });
                }
                pending.extend(reads);
            }
        }
    }
    Ok(())
}
