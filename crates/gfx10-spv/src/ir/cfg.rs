use crate::ShaderError;

use super::types::{Block, Exit, Inst, Phi, Program, Reg, Value};

/// Rename register reads and writes after changing edges in a reducible graph.
pub(super) fn rename(
    mut blocks: Vec<Block>,
    wave64: bool,
    vgprs: u16,
    code: Vec<u8>,
    code_intervals: Vec<(usize, usize)>,
) -> Program {
    let order = reverse_postorder(&blocks);
    let (live_in, live_out) = liveness(&blocks, &order);
    let mut values = 0u32;
    let mut new_value = || {
        values += 1;
        Value(values - 1)
    };
    let mut inputs = Vec::new();
    let mut outs: Vec<Vec<(Reg, Value)>> = vec![Vec::new(); blocks.len()];
    let mut current = [NONE; REGS];
    for &b in &order {
        current.fill(NONE);
        let block = &mut blocks[b];
        for reg in members(&live_in[b]) {
            current[index(reg)] = match block.preds[..] {
                [] => {
                    let v = new_value();
                    inputs.push((reg, v));
                    v
                }
                // A single predecessor comes earlier in reverse postorder.
                [p] => lookup(&outs[p], reg),
                _ => {
                    let value = new_value();
                    block.phis.push(Phi {
                        reg,
                        value,
                        args: Vec::new(),
                    });
                    value
                }
            };
        }
        for inst in &mut block.insts {
            for (reg, v) in &mut inst.reads {
                *v = current[index(*reg)];
                debug_assert_ne!(*v, NONE, "{reg:?} read at {:#x}", inst.machine.offset);
            }
            for (reg, v) in &mut inst.writes {
                *v = new_value();
                current[index(*reg)] = *v;
            }
        }
        outs[b] = members(&live_out[b])
            .map(|reg| (reg, current[index(reg)]))
            .collect();
    }
    for block in &mut blocks {
        for phi in &mut block.phis {
            phi.args = block
                .preds
                .iter()
                .map(|&p| lookup(&outs[p], phi.reg))
                .collect();
            debug_assert!(!phi.args.contains(&NONE), "{phi:?}");
        }
    }
    remove_trivial_phis(&mut blocks, values);
    Program {
        wave64,
        vgprs,
        code,
        code_intervals,
        blocks,
        inputs,
    }
}

/// Duplicate a join for each proven (predecessor, join, destination) edge.
/// The instructions still execute on that path and define fresh SSA values.
pub(crate) fn thread_edges(
    p: &Program,
    edges: &[(usize, usize, usize)],
) -> Result<Program, ShaderError> {
    let mut blocks = p.blocks.clone();
    for block in &mut blocks {
        block.phis.clear();
    }
    for &(pred, join, dest) in edges {
        let mut copy = blocks[join].clone();
        copy.exit = Exit::Jump(dest);
        let target = blocks.len();
        match &mut blocks[pred].exit {
            Exit::Jump(t) => *t = target,
            Exit::Branch { taken, not_taken } => {
                if *taken == join {
                    *taken = target;
                }
                if *not_taken == join {
                    *not_taken = target;
                }
            }
            _ => unreachable!("threading an incoming edge"),
        }
        blocks.push(copy);
    }
    link(&mut blocks);
    split_irreducible(&mut blocks)?;
    Ok(rename(
        blocks,
        p.wave64,
        p.vgprs,
        p.code.clone(),
        p.code_intervals.clone(),
    ))
}

/// The program without its early-outs: an `s_cbranch_execz` to a block that
/// only ends the program (`if (!inBounds) return;`, the outermost branch of
/// most compute programs) is left out, so the lanes that would have left
/// walk the body with EXEC clear. Vector instructions and every effect are
/// masked by EXEC already, as on the console, where the branch is taken
/// only when no lane of the wave is left; scalar code has no effects. The
/// body is then code every lane runs, which a console wave run as two host
/// waves needs for the barriers of its exchanges and LDS accesses.
/// A program too long for the branch to reach its end has the other form of the same
/// early-out: `s_cbranch_execnz` over a far jump to that end, which is left out as well.
/// `None` if the program has no such branch.
pub(crate) fn without_early_outs(p: &Program) -> Option<Program> {
    let mut blocks = p.blocks.clone();
    let mut any = false;
    for (b, block) in blocks.iter_mut().enumerate() {
        if let Some(next) = early_out_continuation(p, b) {
            block.insts.pop();
            block.exit = Exit::Jump(next);
            any = true;
        }
    }
    if !any {
        return None;
    }
    for block in &mut blocks {
        block.phis.clear();
    }
    link(&mut blocks);
    split_irreducible(&mut blocks).ok()?;
    Some(rename(
        blocks,
        p.wave64,
        p.vgprs,
        p.code.clone(),
        p.code_intervals.clone(),
    ))
}

/// Whether block `b` only ends the program.
fn ends_program(p: &Program, b: usize) -> bool {
    p.blocks[b].exit == Exit::End
        && p.blocks[b].insts.iter().all(|i| matches!(i.fields, crate::gfx10::Fields::Sopp { .. }))
}

/// Whether block `b` is the far jump of a console branch whose target is too far for the
/// branch's 16-bit offset (`s_getpc_b64`, an address added to it, `s_setpc_b64`) to a block
/// that only ends the program. Code that does any work on the way stays what it is.
fn far_jump_to_end(p: &Program, b: usize) -> bool {
    let block = &p.blocks[b];
    matches!(block.exit, Exit::Jump(target) if ends_program(p, target))
        && block
            .insts
            .iter()
            .all(|i| matches!(i.name(), "s_getpc_b64" | "s_add_u32" | "s_addc_u32" | "s_sub_u32" | "s_subb_u32" | "s_setpc_b64"))
}

/// Where the lanes that stay go when block `b` ends in an early-out: `s_cbranch_execz` to a
/// block that only ends the program, or `s_cbranch_execnz` whose other way is a far jump to
/// such a block (a program too long for the branch to reach its end). The branch is then
/// left out and the code goes on there.
fn early_out_continuation(p: &Program, b: usize) -> Option<usize> {
    let Exit::Branch { taken, not_taken } = p.blocks[b].exit else {
        return None;
    };
    match p.blocks[b].insts.last()?.name() {
        "s_cbranch_execz" if ends_program(p, taken) => Some(not_taken),
        "s_cbranch_execnz" if far_jump_to_end(p, not_taken) => Some(taken),
        _ => None,
    }
}

/// As [`without_early_outs`], and also without the branches that only skip a
/// region when no lane is left for it: an `s_cbranch_execz` whose target is
/// where the skipped code ends up anyway (`if (c) { ... }` with nothing
/// else leaving the region). Every lane then walks the region with EXEC
/// clear for those that would have skipped it, and LDS accesses and
/// exchanges inside it are in code every lane runs.
/// The console takes such a branch only when no lane of the wave is left,
/// and then its scalar code does not run: a branch is kept if the code
/// after it could see that (a scalar register or SCC that the region
/// changes and the join merges with the value from before; EXEC aside,
/// which is empty either way). `None` if nothing changes.
///
/// `deep` looks closer at what the code after the branch can see. A scalar the region moves
/// away and back (the compiler parks scalars in VGPR lanes around a branch and takes them
/// back before the join, `unspill`) is the value it copies, and so is a scalar phi whose
/// arguments all come to one value (a join of branches that left it alone); a join nothing
/// reads shows no one the difference (a restore of EXEC that the next one overwrites reads
/// nothing); and the join may have other ways in (an inner branch that ends together with an
/// outer one).
/// That leaves out most of the skips of the title's large lighting programs, whose bodies
/// are then code every lane runs.
pub(crate) fn without_skips(p: &Program, deep: bool) -> Option<Program> {
    let n = p.blocks.len();
    // Scalars moved from register to register (a scalar the compiler parked in a VGPR lane
    // comes back by such a move, `unspill`) are the value they copy.
    let mut copy: std::collections::HashMap<Value, Value> = Default::default();
    // Values something reads, directly or through joins. A scalar operation none of whose
    // results is read reads nothing either (the compiler restores EXEC from a saved mask
    // and overwrites it at once where two branches end together).
    let mut live: std::collections::HashSet<Value> = Default::default();
    let idle = |inst: &Inst, live: &std::collections::HashSet<Value>| {
        let name = inst.name();
        matches!(inst.fields, crate::gfx10::Fields::Sop { .. })
            && !(name.starts_with("s_setpc")
                || name.starts_with("s_swappc")
                || name.starts_with("s_call")
                || name.starts_with("s_rfe")
                || name.starts_with("s_movrel")
                || name.starts_with("s_subvector"))
            && inst.writes.iter().all(|w| !live.contains(&w.1))
    };
    for block in &p.blocks {
        for inst in &block.insts {
            if matches!(inst.name(), "s_mov_b32" | "s_mov_b64")
                && inst.reads.len() == inst.writes.len()
                && inst.reads.iter().chain(&inst.writes).all(|r| matches!(r.0, Reg::S(_)))
            {
                copy.extend(inst.writes.iter().zip(&inst.reads).map(|(w, r)| (w.1, r.1)));
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for block in &p.blocks {
            for inst in &block.insts {
                if !idle(inst, &live) {
                    for r in &inst.reads {
                        changed |= live.insert(r.1);
                    }
                }
            }
            for phi in &block.phis {
                if live.contains(&phi.value) {
                    for &a in &phi.args {
                        changed |= live.insert(a);
                    }
                }
            }
        }
    }
    if deep {
        copy_through_phis(p, &mut copy);
    }
    let root = |v: Value| if deep { follow(&copy, v) } else { v };
    // The region a skip of `b` to `target` leaves out, if it is a pure skip.
    let skipped = |b: usize, target: usize, first: usize| -> Option<Vec<bool>> {
        let mut inside = vec![false; n];
        let mut stack = vec![first];
        while let Some(x) = stack.pop() {
            if x == target || inside[x] {
                continue;
            }
            if x == b {
                return None; // a loop back to the branch
            }
            inside[x] = true;
            match p.blocks[x].exit {
                Exit::End | Exit::Indirect => return None,
                exit => stack.extend(exit.successors()),
            }
        }
        // entered only through the branch
        for x in (0..n).filter(|&x| inside[x]) {
            if p.blocks[x].preds.iter().any(|&q| q != b && !inside[q]) {
                return None;
            }
        }
        // the join sees no scalar the region changed
        let join = &p.blocks[target];
        for phi in &join.phis {
            let scalar = match phi.reg {
                Reg::S(c) => c != 126 && c != 127,
                Reg::Scc => true,
                Reg::V(_) => false,
            };
            // (a join nothing reads shows no one the difference)
            if !scalar || deep && !live.contains(&phi.value) {
                continue;
            }
            let before: Vec<Value> =
                join.preds.iter().zip(&phi.args).filter(|(q, _)| **q == b).map(|(_, a)| root(*a)).collect();
            let within = join.preds.iter().zip(&phi.args).filter(|(q, _)| inside[**q]).map(|(_, a)| root(*a));
            if within.into_iter().any(|a| !before.contains(&a)) {
                return None;
            }
        }
        // Other ways into the join than the branch and the region (an inner branch that ends
        // together with an outer one) change nothing in that: the lanes that would have
        // skipped arrive from the region instead, with the same scalars.
        if !deep && join.preds.iter().any(|&q| q != b && !inside[q]) {
            return None;
        }
        Some(inside)
    };
    let mut blocks = p.blocks.clone();
    let mut any = false;
    for b in 0..n {
        let Exit::Branch { taken, not_taken } = p.blocks[b].exit else {
            continue;
        };
        let next = early_out_continuation(p, b).or_else(|| {
            let skip = p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz");
            (skip && skipped(b, taken, not_taken).is_some()).then_some(not_taken)
        });
        if let Some(next) = next {
            blocks[b].insts.pop();
            blocks[b].exit = Exit::Jump(next);
            any = true;
        }
    }
    if !any {
        return None;
    }
    for block in &mut blocks {
        block.phis.clear();
    }
    link(&mut blocks);
    split_irreducible(&mut blocks).ok()?;
    Some(rename(
        blocks,
        p.wave64,
        p.vgprs,
        p.code.clone(),
        p.code_intervals.clone(),
    ))
}

/// The value `v` is a copy of, followed to the end of `copy`'s chains.
fn follow(copy: &std::collections::HashMap<Value, Value>, mut v: Value) -> Value {
    while let Some(&c) = copy.get(&v) {
        v = c;
    }
    v
}

/// The one value every argument of the scalar `phi` comes to (the phi's own value left
/// aside, as a loop's back edge brings it), if there is one.
fn single_source(copy: &std::collections::HashMap<Value, Value>, phi: &Phi) -> Option<Value> {
    let mut one = None;
    for x in phi.args.iter().map(|&a| follow(copy, a)).filter(|&x| x != phi.value) {
        if *one.get_or_insert(x) != x {
            return None;
        }
    }
    one
}

/// Adds to `copy` the scalar phis that pass one value through (a join of branches none of
/// which changed it, one after the other, as the console's compiler leaves them): such a phi
/// is a copy of that value. A phi that merges a real change is not. Repeats until no phi is
/// added, for a phi may pass through the ones before it.
fn copy_through_phis(p: &Program, copy: &mut std::collections::HashMap<Value, Value>) {
    let mut added = true;
    while added {
        added = false;
        for phi in p.blocks.iter().flat_map(|b| &b.phis) {
            if copy.contains_key(&phi.value) || !matches!(phi.reg, Reg::S(_) | Reg::Scc) {
                continue;
            }
            if let Some(one) = single_source(copy, phi) {
                copy.insert(phi.value, one);
                added = true;
            }
        }
    }
}

/// Placeholder before renaming.
pub(super) const NONE: Value = Value(u32::MAX);
/// Scalar codes 0-255 (from [`PARKED`] up: parked scalars), SCC, VGPRs 0-255.
const REGS: usize = 256 + 1 + 256;
pub(super) type RegSet = [u64; REGS.div_ceil(64)];

fn index(reg: Reg) -> usize {
    match reg {
        Reg::S(c) => usize::from(c),
        Reg::Scc => 256,
        Reg::V(r) => 257 + usize::from(r),
    }
}

fn reg_at(i: usize) -> Reg {
    match i {
        0..256 => Reg::S(i as u8),
        256 => Reg::Scc,
        _ => Reg::V((i - 257) as u8),
    }
}

fn insert(set: &mut RegSet, reg: Reg) {
    let i = index(reg);
    set[i / 64] |= 1 << (i % 64);
}

pub(super) fn contains(set: &RegSet, reg: Reg) -> bool {
    let i = index(reg);
    set[i / 64] >> (i % 64) & 1 != 0
}

/// In [`Reg`] order, which is also index order.
fn members(set: &RegSet) -> impl Iterator<Item = Reg> + '_ {
    let (mut word, mut bits) = (0, set[0]);
    std::iter::from_fn(move || loop {
        if bits != 0 {
            let b = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            return Some(reg_at(word * 64 + b));
        }
        word += 1;
        if word >= set.len() {
            return None;
        }
        bits = set[word];
    })
}

/// `outs` is sorted by register, and holds every register live out.
fn lookup(outs: &[(Reg, Value)], reg: Reg) -> Value {
    outs.binary_search_by_key(&reg, |&(r, _)| r)
        .map_or(NONE, |i| outs[i].1)
}

pub(crate) fn reverse_postorder(blocks: &[Block]) -> Vec<usize> {
    let mut seen = vec![false; blocks.len()];
    let mut post = Vec::with_capacity(blocks.len());
    let mut stack = vec![(0, 0)];
    seen[0] = true;
    while let Some(top) = stack.last_mut() {
        let (b, i) = *top;
        top.1 += 1;
        match blocks[b].exit.successors().get(i) {
            Some(&s) if !seen[s] => {
                seen[s] = true;
                stack.push((s, 0));
            }
            Some(_) => {}
            None => {
                post.push(b);
                stack.pop();
            }
        }
    }
    post.reverse();
    post
}

/// Recomputes every block's predecessors from the exits.
pub(super) fn link(blocks: &mut [Block]) {
    for block in blocks.iter_mut() {
        block.preds.clear();
    }
    for b in 0..blocks.len() {
        for s in blocks[b].exit.successors() {
            blocks[s].preds.push(b);
        }
    }
}

/// An edge to an earlier block in reverse postorder whose target does not
/// dominate its source, if any: there the control flow is irreducible.
/// `index` is each block's position in `order`.
pub(crate) fn irreducible_edge(
    blocks: &[Block],
    order: &[usize],
    index: &[usize],
) -> Option<(usize, usize)> {
    let &entry = order.first()?;
    let idom = idoms(blocks, order, index);
    for &b in order {
        for s in blocks[b].exit.successors() {
            if index[s] > index[b] {
                continue;
            }
            let mut d = b;
            while d != s && d != entry {
                d = idom[d];
            }
            if d != s {
                return Some((b, s));
            }
        }
    }
    None
}

/// Each block's immediate dominator (the entry's is itself, unreachable
/// blocks' `usize::MAX`); `order` is reverse postorder, `index` each
/// block's position in it.
pub(crate) fn idoms(blocks: &[Block], order: &[usize], index: &[usize]) -> Vec<usize> {
    let mut idom = vec![usize::MAX; blocks.len()];
    let Some(&entry) = order.first() else {
        return idom;
    };
    idom[entry] = entry;
    let intersect = |idom: &[usize], mut a: usize, mut b: usize| {
        while a != b {
            while index[a] > index[b] {
                a = idom[a];
            }
            while index[b] > index[a] {
                b = idom[b];
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &order[1..] {
            let mut new = usize::MAX;
            for &q in blocks[b].preds.iter().filter(|&&q| idom[q] != usize::MAX) {
                new = if new == usize::MAX {
                    q
                } else {
                    intersect(&idom, q, new)
                };
            }
            if idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
    }
    idom
}

/// Split multi-entry loops before SSA. Keep reverse postorder as the
/// default, but prefer a cheaper copy for two-entry loops. Only external
/// edges to the duplicated entry move. Copies rejoin at the header.
pub(super) fn split_irreducible(blocks: &mut Vec<Block>) -> Result<(), ShaderError> {
    let limit = 4 * blocks.len() + 64;
    loop {
        let order = reverse_postorder(blocks);
        let mut index = vec![usize::MAX; blocks.len()];
        for (i, &b) in order.iter().enumerate() {
            index[b] = i;
        }
        let Some((from, _)) = irreducible_edge(blocks, &order, &index) else {
            return Ok(());
        };
        let found = multi_entry_loop(blocks, &vec![true; blocks.len()]);
        let Some((region, mut entries)) = found.filter(|_| blocks.len() < limit) else {
            return Err(ShaderError::Unsupported {
                offset: blocks[from].offset,
                what: "irreducible control flow",
            });
        };
        entries.sort_by_key(|&e| index[e]);
        let plan = |header: usize, entry: usize| {
            let mut copy = vec![usize::MAX; blocks.len()];
            let mut copied = Vec::new();
            let mut stack = vec![entry];
            let mut insts = 0usize;
            while let Some(b) = stack.pop() {
                if copy[b] != usize::MAX {
                    continue;
                }
                copy[b] = blocks.len() + copied.len();
                copied.push(b);
                insts += blocks[b].insts.len();
                for s in blocks[b].exit.successors() {
                    if region[s] && s != header {
                        stack.push(s);
                    }
                }
            }
            (entry, copy, copied, insts)
        };
        let creates_shared_header_loop = |header: usize, copy: &[usize], copied: &[usize]| {
            let base = blocks.len();
            if !blocks[header].preds.iter().any(|&p| !region[p]) {
                return false;
            }
            let exits_region = copied
                .iter()
                .any(|&b| blocks[b].exit.successors().into_iter().any(|s| !region[s]));
            let enters_header = copied
                .iter()
                .any(|&b| blocks[b].exit.successors().into_iter().any(|s| s == header));
            if !exits_region || !enters_header {
                return false;
            }
            // Iterative 3-color DFS over the induced subgraph on `copied`.
            let mut state = vec![0u8; copied.len()];
            let mut stack: Vec<(usize, usize)> = Vec::new();
            for start in 0..copied.len() {
                if state[start] != 0 {
                    continue;
                }
                state[start] = 1;
                stack.push((start, 0));
                while let Some((ci, next)) = stack.last_mut() {
                    let succs = blocks[copied[*ci]].exit.successors();
                    if let Some(&s) = succs.get(*next) {
                        *next += 1;
                        if copy[s] == usize::MAX {
                            continue;
                        }
                        let si = copy[s] - base;
                        if state[si] == 1 {
                            return true;
                        }
                        if state[si] == 0 {
                            state[si] = 1;
                            stack.push((si, 0));
                        }
                    } else {
                        state[*ci] = 2;
                        stack.pop();
                    }
                }
            }
            false
        };
        let (mut entry, mut copy, mut copied, insts) = plan(entries[0], entries[1]);
        if entries.len() == 2 && entries[0] != 0 && index[entries[1]] != usize::MAX {
            let (other_entry, other_copy, other_blocks, other_insts) = plan(entries[1], entries[0]);
            let risk = creates_shared_header_loop(entries[0], &copy, &copied);
            let other_risk = creates_shared_header_loop(entries[1], &other_copy, &other_blocks);
            // Avoid cloning a cyclic exit-bearing latch that re-enters the
            // other entry (creating a shared-header multi-exit dispatch loop).
            // Otherwise preserve the original choice on ties or conflicting costs.
            if (!other_risk && risk)
                || (other_risk == risk
                    && other_blocks.len() <= copied.len()
                    && other_insts <= insts
                    && (other_blocks.len() < copied.len() || other_insts < insts))
            {
                (entry, copy, copied) = (other_entry, other_copy, other_blocks);
            }
        }
        let retarget = |exit: &mut Exit, to: &dyn Fn(usize) -> usize| match exit {
            Exit::Jump(s) => *s = to(*s),
            Exit::Branch { taken, not_taken } => {
                *taken = to(*taken);
                *not_taken = to(*not_taken);
            }
            Exit::End | Exit::Indirect => {}
        };
        for &b in &copied {
            let mut block = blocks[b].clone();
            retarget(&mut block.exit, &|s| {
                if copy[s] == usize::MAX { s } else { copy[s] }
            });
            blocks.push(block);
        }
        let outside: Vec<usize> = blocks[entry]
            .preds
            .iter()
            .copied()
            .filter(|&p| !region[p])
            .collect();
        for p in outside {
            retarget(&mut blocks[p].exit, &|s| {
                if s == entry { copy[entry] } else { s }
            });
        }
        link(blocks);
    }
}

/// Maximum number of blocks in a single cloned shared-exit tail region.
const MAX_SHARED_EXIT_CLONE_BLOCKS: usize = 16;

/// Post-dominators of `blocks`, with virtual exit at `blocks.len()`.
/// Returns `None` if any block never reaches an `End`/`Indirect` exit.
fn post_dominators(blocks: &[Block]) -> Option<Vec<usize>> {
    let n = blocks.len();
    let exit = n;
    let mut reverse_successors: Vec<Vec<usize>> =
        blocks.iter().map(|block| block.preds.clone()).collect();
    reverse_successors.push(
        blocks
            .iter()
            .enumerate()
            .filter(|(_, block)| matches!(block.exit, Exit::End | Exit::Indirect))
            .map(|(b, _)| b)
            .collect(),
    );

    let mut seen = vec![false; n + 1];
    let mut post = Vec::with_capacity(n + 1);
    seen[exit] = true;
    let mut stack = vec![(exit, 0usize)];
    while let Some(top) = stack.last_mut() {
        let (block, next) = *top;
        if let Some(&successor) = reverse_successors[block].get(next) {
            top.1 = next + 1;
            if !seen[successor] {
                seen[successor] = true;
                stack.push((successor, 0));
            }
        } else {
            post.push(block);
            stack.pop();
        }
    }
    if post.len() != n + 1 {
        return None;
    }
    post.reverse();
    let mut index = vec![usize::MAX; n + 1];
    for (i, &block) in post.iter().enumerate() {
        index[block] = i;
    }

    let mut reverse_predecessors: Vec<Vec<usize>> = blocks
        .iter()
        .map(|block| {
            let mut successors = block.exit.successors();
            if matches!(block.exit, Exit::End | Exit::Indirect) {
                successors.push(exit);
            }
            successors
        })
        .collect();
    reverse_predecessors.push(Vec::new());

    let mut pdom = vec![usize::MAX; n + 1];
    pdom[exit] = exit;
    let intersect = |pdom: &[usize], mut a: usize, mut b: usize| {
        while a != b {
            while index[a] > index[b] {
                a = pdom[a];
            }
            while index[b] > index[a] {
                b = pdom[b];
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &block in &post[1..] {
            let mut candidate = usize::MAX;
            for &pred in &reverse_predecessors[block] {
                if pdom[pred] == usize::MAX {
                    continue;
                }
                candidate = if candidate == usize::MAX {
                    pred
                } else {
                    intersect(&pdom, pred, candidate)
                };
            }
            if candidate != usize::MAX && pdom[block] != candidate {
                pdom[block] = candidate;
                changed = true;
            }
        }
    }
    Some(pdom)
}

/// Depth in the post-dominator tree (virtual exit `n` has depth 0).
fn pdom_depths(pdom: &[usize], n: usize) -> Vec<usize> {
    let mut depth = vec![usize::MAX; n + 1];
    depth[n] = 0;
    let mut path = Vec::new();
    for start in 0..=n {
        if depth[start] != usize::MAX {
            continue;
        }
        let mut block = start;
        path.clear();
        while depth[block] == usize::MAX {
            path.push(block);
            block = pdom[block];
        }
        let mut d = depth[block];
        for &p in path.iter().rev() {
            d += 1;
            depth[p] = d;
        }
    }
    depth
}

/// Collect the bounded acyclic tail region rooted at `succ` whose exits all
/// target `join`, with no loop headers, no back-edges, no overlap with
/// `lp_body`, and no `Indirect` exit. `End` exits are allowed only for
/// [`split_ending_loop_exits`].
fn collect_shared_exit_tail(
    blocks: &[Block],
    succ: usize,
    join: Option<usize>,
    ending: bool,
    lp_body: &[bool],
    is_header: &[bool],
    index: &[usize],
) -> Option<Vec<usize>> {
    let mut region = Vec::new();
    let mut in_region = vec![false; blocks.len()];
    let mut stack = vec![succ];
    let mut ends = false;
    while let Some(b) = stack.pop() {
        if Some(b) == join || in_region[b] {
            continue;
        }
        if b == 0 || lp_body[b] || is_header[b] {
            return None;
        }
        if region.len() >= MAX_SHARED_EXIT_CLONE_BLOCKS {
            return None;
        }
        match blocks[b].exit {
            Exit::Indirect => return None,
            Exit::End if !ending => return None,
            Exit::End => ends = true,
            Exit::Branch { taken, not_taken } if taken == not_taken => return None,
            _ => {}
        }
        in_region[b] = true;
        region.push(b);
        for s in blocks[b].exit.successors() {
            if Some(s) != join {
                if index[s] <= index[b] {
                    return None;
                }
                stack.push(s);
            }
        }
    }
    let barrier = |&b: &usize| blocks[b].insts.iter().any(|i| i.name() == "s_barrier");
    if region.is_empty() || (ends && region.iter().any(barrier)) {
        return None;
    }
    Some(region)
}

/// Split shared non-join exit successors of natural multi-exit loops before SSA.
///
/// When a natural multi-exit loop `L` has an attributed exit successor `S` that
/// is not the successors' common join `J` and also has an outside-loop
/// predecessor not dominated by `S`, `cfg::plan` cannot own `S` as a dispatch
/// arm (`loop exit successor is shared`). When `S` roots a bounded acyclic tail
/// region whose exits all reach `J` (no back-edge, no loop header, no
/// `End`/`Indirect`), clone that tail region, retarget only `L`'s attributed
/// exit edges to the clone, keep outside-loop edges on original `S`, and
/// re-`link` so `rename` mints distinct SSA definitions and join phis at `J`.
/// Unclonable shapes are left untouched so `cfg::plan` keeps its named refusals.
pub(crate) fn split_shared_loop_exits(blocks: &mut Vec<Block>) {
    split_loop_exit_tails(blocks, false);
}

/// [`split_shared_loop_exits`] for tails that may also end the program: each
/// path of `S` reaches the join or an `End`, and the successors of a loop
/// outside every other loop need no common join at all. A tail with a path to
/// `End` that holds an `s_barrier` is left alone, because a workgroup barrier
/// is met at one instruction and cannot be two.
///
/// Some shapes `cfg::plan` accepts already have such a tail, so the caller
/// uses the result only where the graph is refused without it.
pub(crate) fn split_ending_loop_exits(blocks: &mut Vec<Block>) {
    split_loop_exit_tails(blocks, true);
}

fn split_loop_exit_tails(blocks: &mut Vec<Block>, ending: bool) {
    if blocks.is_empty() {
        return;
    }
    let limit = 2 * blocks.len() + 64;
    loop {
        let n = blocks.len();
        let order = reverse_postorder(blocks);
        if order.len() != n {
            return;
        }
        let mut index = vec![usize::MAX; n];
        for (i, &b) in order.iter().enumerate() {
            index[b] = i;
        }
        let idom = idoms(blocks, &order, &index);
        let dominates = |a: usize, mut b: usize| -> bool {
            loop {
                if a == b {
                    return true;
                }
                let parent = idom[b];
                if parent == b || parent == usize::MAX {
                    return false;
                }
                b = parent;
            }
        };

        let mut latches = vec![Vec::new(); n];
        let mut is_header = vec![false; n];
        let mut any_loop = false;
        for from in 0..n {
            for to in blocks[from].exit.successors() {
                if dominates(to, from) {
                    if !latches[to].contains(&from) {
                        latches[to].push(from);
                    }
                    is_header[to] = true;
                    any_loop = true;
                } else if index[to] <= index[from] {
                    return;
                }
            }
        }
        if !any_loop {
            return;
        }

        struct NatLoop {
            header: usize,
            body: Vec<bool>,
            attributed: Vec<usize>,
        }
        let mut loops: Vec<NatLoop> = Vec::new();
        for header in 0..n {
            if latches[header].is_empty() {
                continue;
            }
            let mut body = vec![false; n];
            body[header] = true;
            let mut stack = latches[header].clone();
            while let Some(block) = stack.pop() {
                if body[block] {
                    continue;
                }
                body[block] = true;
                for &pred in &blocks[block].preds {
                    if pred != header && dominates(header, pred) {
                        stack.push(pred);
                    }
                }
            }
            loops.push(NatLoop {
                header,
                body,
                attributed: Vec::new(),
            });
        }

        let mut enclosing = vec![Vec::new(); n];
        for (l, lp) in loops.iter().enumerate() {
            for block in 0..n {
                if lp.body[block] {
                    enclosing[block].push(l);
                }
            }
        }
        for list in &mut enclosing {
            list.sort_by_key(|&l| index[loops[l].header]);
        }

        let mut any_multi_exit = false;
        for which in 0..loops.len() {
            let mut attributed = Vec::new();
            for from in (0..n).filter(|&b| loops[which].body[b]) {
                for to in blocks[from].exit.successors() {
                    let leaving = enclosing[from].iter().rev().find(|&&l| !loops[l].body[to]);
                    if leaving == Some(&which) && !attributed.contains(&to) {
                        attributed.push(to);
                    }
                }
            }
            if attributed.len() > 1 {
                any_multi_exit = true;
            }
            loops[which].attributed = attributed;
        }
        if !any_multi_exit {
            return;
        }

        let Some(pdom) = post_dominators(blocks) else {
            return;
        };
        let depth = pdom_depths(&pdom, n);
        let lca = |mut a: usize, mut b: usize| {
            while a != b {
                if depth[a] >= depth[b] {
                    a = pdom[a];
                } else {
                    b = pdom[b];
                }
            }
            a
        };

        let mut split_done = false;
        'search: for which in 0..loops.len() {
            let lp = &loops[which];
            if lp.attributed.len() <= 1 {
                continue;
            }
            let multi_exit_block = (0..n).filter(|&b| lp.body[b]).any(|from| {
                let mut first: Option<usize> = None;
                for to in blocks[from].exit.successors() {
                    let leaving = enclosing[from].iter().rev().find(|&&l| !loops[l].body[to]);
                    if leaving == Some(&which) {
                        if let Some(prev) = first {
                            if prev != to {
                                return true;
                            }
                        } else {
                            first = Some(to);
                        }
                    }
                }
                false
            });
            if multi_exit_block {
                continue;
            }

            let mut join: Option<usize> = None;
            for &succ in &lp.attributed {
                join = Some(match join {
                    None => succ,
                    Some(j) => lca(j, succ),
                });
            }
            if join == Some(n) {
                join = None;
                for &succ in &lp.attributed {
                    if blocks[succ].exit == Exit::End {
                        continue;
                    }
                    join = Some(match join {
                        None => succ,
                        Some(j) => lca(j, succ),
                    });
                }
            }
            let join = join.filter(|&j| j < n);
            let outer_loop = enclosing[lp.header]
                .iter()
                .rev()
                .find(|&&l| l != which)
                .copied();
            let in_loop_all_exit = outer_loop.is_some_and(|outer_idx| {
                let outer = &loops[outer_idx];
                lp.attributed.iter().all(|&succ| outer.body[succ])
                    && join.is_none_or(|j| j == outer.header || !outer.body[j])
            });
            if in_loop_all_exit || (join.is_none() && (!ending || outer_loop.is_some())) {
                continue;
            }

            for &succ in &lp.attributed {
                if Some(succ) == join || succ == 0 {
                    continue;
                }
                let is_shared = blocks[succ]
                    .preds
                    .iter()
                    .any(|&pred| !lp.body[pred] && !dominates(succ, pred));
                if !is_shared {
                    continue;
                }
                let has_inner_loop_exit = blocks[succ].preds.iter().any(|&pred| {
                    lp.body[pred]
                        && enclosing[pred].iter().rev().find(|&&l| !loops[l].body[succ])
                            != Some(&which)
                });
                if has_inner_loop_exit {
                    continue;
                }

                let Some(region) = collect_shared_exit_tail(
                    blocks, succ, join, ending, &lp.body, &is_header, &index,
                ) else {
                    continue;
                };
                if blocks.len() + region.len() > limit {
                    continue;
                }

                let mut copy = vec![usize::MAX; n];
                for (i, &b) in region.iter().enumerate() {
                    copy[b] = n + i;
                }
                let retarget = |exit: &mut Exit, map: &dyn Fn(usize) -> usize| match exit {
                    Exit::Jump(s) => *s = map(*s),
                    Exit::Branch { taken, not_taken } => {
                        *taken = map(*taken);
                        *not_taken = map(*not_taken);
                    }
                    Exit::End | Exit::Indirect => {}
                };
                for &b in &region {
                    let mut cloned = blocks[b].clone();
                    cloned.preds.clear();
                    cloned.phis.clear();
                    retarget(&mut cloned.exit, &|s| {
                        if copy[s] != usize::MAX { copy[s] } else { s }
                    });
                    blocks.push(cloned);
                }
                let clone_root = copy[succ];
                for from in (0..n).filter(|&b| lp.body[b]) {
                    let leaving = enclosing[from].iter().rev().find(|&&l| !loops[l].body[succ]);
                    if leaving == Some(&which) {
                        retarget(&mut blocks[from].exit, &|s| {
                            if s == succ { clone_root } else { s }
                        });
                    }
                }
                link(blocks);
                split_done = true;
                break 'search;
            }
        }
        if !split_done {
            return;
        }
    }
}

/// Maximum number of exclusive jump-only continuation blocks cloned per shared
/// selection guard.
const MAX_SHARED_GUARD_CONT_BLOCKS: usize = 16;

/// Maximum total number of blocks added across all shared selection guard
/// splits.
const MAX_SHARED_GUARD_ADDED_BLOCKS: usize = 64;

/// Whether `block` is a bare terminal `Exit::End` block (no non-`s_endpgm*`
/// instructions), matching `cfg::ladder`'s Tier 1 `LadderStep::Return` test.
fn is_bare_end(block: &Block) -> bool {
    block.exit == Exit::End
        && block.phis.is_empty()
        && block
            .insts
            .iter()
            .all(|inst| inst.name().starts_with("s_endpgm"))
}

/// Duplicate bounded acyclic shared early-exit selection guards before SSA.
///
/// When an acyclic branch block `G` (a shared guard) has at least two
/// predecessors with no single predecessor dominating `G`, and its two
/// successors go to (a) a shared early-exit block `E` (not dominated by `G`)
/// and (b) an exclusive jump-only continuation chain `C*` leading to a shared
/// continuation `M` (not dominated by `G`), `cfg::plan` refuses `G` with
/// `selection merge is shared`.
///
/// Cloning `G` plus its exclusive jump-only continuation chain once per
/// incoming predecessor — and cloning `E` per guard copy when `E` carries
/// instructions and has predecessors outside the cloned set, while leaving
/// bare `Exit::End` blocks shared for Tier 1 ladder privatization — privatizes
/// each arm pre-SSA so `rename` produces fresh SSA values and phis. Cyclic
/// shapes and graphs exceeding the hard clone cap are left untouched so
/// `cfg::plan` keeps its exact refusal.
pub(crate) fn split_shared_selection_guards(blocks: &mut Vec<Block>) {
    if blocks.is_empty() {
        return;
    }
    let max_blocks = blocks.len().saturating_add(MAX_SHARED_GUARD_ADDED_BLOCKS);
    loop {
        let n = blocks.len();
        let order = reverse_postorder(blocks);
        if order.len() != n {
            return;
        }
        let mut index = vec![usize::MAX; n];
        for (i, &b) in order.iter().enumerate() {
            index[b] = i;
        }
        let idom = idoms(blocks, &order, &index);
        let dominates = |a: usize, mut b: usize| -> bool {
            loop {
                if a == b {
                    return true;
                }
                let parent = idom[b];
                if parent == b || parent == usize::MAX {
                    return false;
                }
                b = parent;
            }
        };

        // Mark blocks belonging to any natural loop; bail on irreducibility.
        let mut latches = vec![Vec::new(); n];
        for from in 0..n {
            for to in blocks[from].exit.successors() {
                if dominates(to, from) {
                    if !latches[to].contains(&from) {
                        latches[to].push(from);
                    }
                } else if index[to] <= index[from] {
                    return;
                }
            }
        }
        let mut in_loop = vec![false; n];
        for header in 0..n {
            if latches[header].is_empty() {
                continue;
            }
            let mut body = vec![false; n];
            body[header] = true;
            let mut stack = latches[header].clone();
            while let Some(block) = stack.pop() {
                if body[block] {
                    continue;
                }
                body[block] = true;
                for &pred in &blocks[block].preds {
                    if pred != header && dominates(header, pred) {
                        stack.push(pred);
                    }
                }
            }
            for (b, &member) in body.iter().enumerate() {
                if member {
                    in_loop[b] = true;
                }
            }
        }

        let mut pdom_cache: Option<Option<Vec<usize>>> = None;
        let mut split_done = false;

        'search: for g in 1..n {
            if in_loop[g] {
                continue;
            }
            let Exit::Branch { taken, not_taken } = blocks[g].exit else {
                continue;
            };
            if taken == not_taken {
                continue;
            }

            let mut preds: Vec<usize> = Vec::new();
            for &p in &blocks[g].preds {
                if !preds.contains(&p) {
                    preds.push(p);
                }
            }
            if preds.len() < 2 {
                continue;
            }
            if preds
                .iter()
                .any(|&p| in_loop[p] || index[p] >= index[g] || dominates(p, g))
            {
                continue;
            }

            let mut matched = None;
            for (early_exit, cont_succ, early_is_taken) in
                [(taken, not_taken, true), (not_taken, taken, false)]
            {
                if early_exit == 0
                    || early_exit == g
                    || in_loop[early_exit]
                    || index[early_exit] <= index[g]
                    || dominates(g, early_exit)
                {
                    continue;
                }
                if !blocks[early_exit].preds.iter().any(|&p| p != g) {
                    continue;
                }
                let is_direct_end = blocks[early_exit].exit == Exit::End;
                let is_jump_to_bare_end = matches!(
                    blocks[early_exit].exit,
                    Exit::Jump(end) if end != early_exit && end != g && is_bare_end(&blocks[end])
                );
                if !is_direct_end && !is_jump_to_bare_end {
                    continue;
                }
                if !is_direct_end {
                    let pdom_opt = pdom_cache.get_or_insert_with(|| post_dominators(blocks));
                    let Some(pdom) = pdom_opt.as_ref() else {
                        continue;
                    };
                    let mut x = cont_succ;
                    let mut post_doms = false;
                    while x < n {
                        if x == early_exit {
                            post_doms = true;
                            break;
                        }
                        let parent = pdom[x];
                        if parent == x || parent == usize::MAX {
                            break;
                        }
                        x = parent;
                    }
                    if post_doms {
                        continue;
                    }
                }

                let mut cont_chain = Vec::new();
                let mut cur = cont_succ;
                let mut prev = g;
                let mut shared_cont = None;
                loop {
                    if cur == 0 || cur == g || cur == early_exit || index[cur] <= index[prev] {
                        break;
                    }
                    if blocks[cur]
                        .preds
                        .iter()
                        .any(|&p| p != prev && !dominates(cur, p))
                    {
                        let cur_is_terminal = matches!(
                            blocks[cur].exit,
                            Exit::End | Exit::Indirect
                        ) || matches!(
                            blocks[cur].exit,
                            Exit::Jump(end) if end != cur && is_bare_end(&blocks[end])
                        );
                        if !cur_is_terminal && !dominates(g, cur) {
                            shared_cont = Some(cur);
                        }
                        break;
                    }
                    if blocks[cur].preds.len() != 1
                        || in_loop[cur]
                        || cont_chain.len() >= MAX_SHARED_GUARD_CONT_BLOCKS
                    {
                        break;
                    }
                    let Exit::Jump(next) = blocks[cur].exit else {
                        break;
                    };
                    cont_chain.push(cur);
                    prev = cur;
                    cur = next;
                }

                if let Some(target_cont) = shared_cont {
                    matched = Some((early_exit, early_is_taken, cont_chain, target_cont));
                    break;
                }
            }

            let Some((early_exit, early_is_taken, cont_chain, shared_cont)) = matched else {
                continue;
            };

            let has_external_exit_pred = blocks[early_exit]
                .preds
                .iter()
                .any(|&p| p != g && !cont_chain.contains(&p));
            let clone_early_exit = !is_bare_end(&blocks[early_exit]) && has_external_exit_pred;

            let k = preds.len();
            let added = (k - 1)
                .saturating_mul(1 + cont_chain.len())
                .saturating_add(if clone_early_exit { k } else { 0 });
            if blocks.len().saturating_add(added) > max_blocks {
                continue;
            }

            let guard_template = blocks[g].clone();
            let early_template = clone_early_exit.then(|| blocks[early_exit].clone());

            if let Some(ref ee_tmpl) = early_template {
                let ee_0 = blocks.len();
                let mut ee = ee_tmpl.clone();
                ee.preds.clear();
                ee.phis.clear();
                blocks.push(ee);
                if let Exit::Branch { taken, not_taken } = &mut blocks[g].exit {
                    if early_is_taken {
                        *taken = ee_0;
                    } else {
                        *not_taken = ee_0;
                    }
                }
            }

            for &pred in &preds[1..] {
                let g_copy_idx = blocks.len();
                let mut g_copy = guard_template.clone();
                g_copy.preds.clear();
                g_copy.phis.clear();
                blocks.push(g_copy);

                let ee_i = if let Some(ref ee_tmpl) = early_template {
                    let idx = blocks.len();
                    let mut ee = ee_tmpl.clone();
                    ee.preds.clear();
                    ee.phis.clear();
                    blocks.push(ee);
                    idx
                } else {
                    early_exit
                };

                let first_cont_i = if cont_chain.is_empty() {
                    shared_cont
                } else {
                    let first = blocks.len();
                    for (j, &cb) in cont_chain.iter().enumerate() {
                        let mut c_copy = blocks[cb].clone();
                        c_copy.preds.clear();
                        c_copy.phis.clear();
                        let next_target = if j + 1 < cont_chain.len() {
                            blocks.len() + 1
                        } else {
                            shared_cont
                        };
                        c_copy.exit = Exit::Jump(next_target);
                        blocks.push(c_copy);
                    }
                    first
                };

                blocks[g_copy_idx].exit = if early_is_taken {
                    Exit::Branch {
                        taken: ee_i,
                        not_taken: first_cont_i,
                    }
                } else {
                    Exit::Branch {
                        taken: first_cont_i,
                        not_taken: ee_i,
                    }
                };

                match &mut blocks[pred].exit {
                    Exit::Jump(s) => {
                        if *s == g {
                            *s = g_copy_idx;
                        }
                    }
                    Exit::Branch { taken, not_taken } => {
                        if *taken == g {
                            *taken = g_copy_idx;
                        }
                        if *not_taken == g {
                            *not_taken = g_copy_idx;
                        }
                    }
                    Exit::End | Exit::Indirect => {}
                }
            }

            link(blocks);
            split_done = true;
            break 'search;
        }

        if !split_done {
            return;
        }
    }
}

#[test]
fn split_copies_shorter_path_and_preserves_loop_edges() {
    let branch = |taken, not_taken| Exit::Branch { taken, not_taken };
    let mut blocks: Vec<Block> = [
        branch(1, 2),
        Exit::Jump(2),
        Exit::Jump(3),
        branch(1, 4),
        Exit::End,
    ]
    .into_iter()
    .enumerate()
    .map(|(offset, exit)| Block {
        offset,
        preds: Vec::new(),
        phis: Vec::new(),
        insts: Vec::new(),
        exit,
    })
    .collect();
    link(&mut blocks);
    split_irreducible(&mut blocks).unwrap();
    assert_eq!(blocks.len(), 6);
    assert_eq!(blocks[0].exit, branch(5, 2));
    assert_eq!(blocks[5].offset, 1);
    assert_eq!(blocks[5].exit, Exit::Jump(2));
    assert_eq!(blocks[3].exit, branch(1, 4));
    assert_eq!(blocks[1].preds, vec![3]);
    assert_eq!(blocks[2].preds, vec![0, 1, 5]);
}

/// A loop among the `inside` blocks entered at more than one block, with
/// its entries. Loops nested in a single-entry loop are searched with its
/// header removed, so one is found whenever the control flow is irreducible.
fn multi_entry_loop(blocks: &[Block], inside: &[bool]) -> Option<(Vec<bool>, Vec<usize>)> {
    let reach = |from: usize, forward: bool| {
        let mut seen = vec![false; blocks.len()];
        let mut stack = vec![from];
        while let Some(b) = stack.pop() {
            let next = if forward {
                blocks[b].exit.successors()
            } else {
                blocks[b].preds.clone()
            };
            for n in next {
                if inside[n] && !seen[n] {
                    seen[n] = true;
                    stack.push(n);
                }
            }
        }
        seen
    };
    let mut done = vec![false; blocks.len()];
    for v in (0..blocks.len()).filter(|&v| inside[v]) {
        if done[v] {
            continue;
        }
        // Blocks on a cycle through `v`; `v` itself only if there is one.
        let (ahead, behind) = (reach(v, true), reach(v, false));
        let region: Vec<bool> = ahead.iter().zip(&behind).map(|(a, b)| a & b).collect();
        if !region[v] {
            continue;
        }
        let members = (0..blocks.len()).filter(|&b| region[b]);
        for b in members.clone() {
            done[b] = true;
        }
        let entries: Vec<usize> = members
            .filter(|&b| blocks[b].preds.iter().any(|&p| !region[p]))
            .collect();
        match entries[..] {
            [] => {}
            [header] => {
                let mut nested = region;
                nested[header] = false;
                if let Some(found) = multi_entry_loop(blocks, &nested) {
                    return Some(found);
                }
            }
            _ => return Some((region, entries)),
        }
    }
    None
}

/// Registers live into and out of each block.
pub(super) fn liveness(blocks: &[Block], order: &[usize]) -> (Vec<RegSet>, Vec<RegSet>) {
    let empty = [0; REGS.div_ceil(64)];
    let mut uses = vec![empty; blocks.len()];
    let mut defs = vec![empty; blocks.len()];
    for (b, block) in blocks.iter().enumerate() {
        for inst in &block.insts {
            for &(reg, _) in &inst.reads {
                if !contains(&defs[b], reg) {
                    insert(&mut uses[b], reg);
                }
            }
            for &(reg, _) in &inst.writes {
                insert(&mut defs[b], reg);
            }
        }
    }
    let mut live_in = vec![empty; blocks.len()];
    let mut live_out = vec![empty; blocks.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().rev() {
            let mut out = empty;
            for s in blocks[b].exit.successors() {
                for (o, i) in out.iter_mut().zip(&live_in[s]) {
                    *o |= i;
                }
            }
            let mut inn = empty;
            for w in 0..inn.len() {
                inn[w] = uses[b][w] | out[w] & !defs[b][w];
            }
            if inn != live_in[b] || out != live_out[b] {
                (live_in[b], live_out[b]) = (inn, out);
                changed = true;
            }
        }
    }
    (live_in, live_out)
}

/// Phis are placed for every live register at every join; those whose
/// arguments are all one value (or the phi itself) are replaced by it.
fn remove_trivial_phis(blocks: &mut [Block], values: u32) {
    remove_trivial_phis_steps(blocks, values);
}

pub(super) fn remove_trivial_phis_steps(blocks: &mut [Block], values: u32) -> usize {
    fn find(replaced: &mut [Value], v: Value, steps: &mut usize) -> Value {
        let mut root = v;
        while replaced[root.0 as usize] != root {
            *steps += 1;
            root = replaced[root.0 as usize];
        }
        let mut cur = v;
        while replaced[cur.0 as usize] != root {
            *steps += 1;
            let next = replaced[cur.0 as usize];
            replaced[cur.0 as usize] = root;
            cur = next;
        }
        root
    }

    let mut replaced: Vec<Value> = (0..values).map(Value).collect();
    let mut steps = 0usize;
    let mut changed = true;
    while changed {
        changed = false;
        for block in blocks.iter_mut() {
            block.phis.retain(|phi| {
                let mut only = None;
                for &a in &phi.args {
                    let a = find(&mut replaced, a, &mut steps);
                    if a == phi.value || Some(a) == only {
                        continue;
                    }
                    if only.is_some() {
                        return true;
                    }
                    only = Some(a);
                }
                let Some(v) = only else { return true };
                replaced[phi.value.0 as usize] = v;
                changed = true;
                false
            });
        }
    }
    for block in blocks {
        for phi in &mut block.phis {
            for a in &mut phi.args {
                *a = find(&mut replaced, *a, &mut steps);
            }
        }
        for inst in &mut block.insts {
            for (_, v) in &mut inst.reads {
                *v = find(&mut replaced, *v, &mut steps);
            }
        }
    }
    steps
}
