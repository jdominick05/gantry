//! Early exits to a shared join, structured as a switch with one case.
//!
//! The console compiler turns an unrolled loop with `break` into a chain of
//! branches to one join `M`: each block of the chain leaves for `M` or goes
//! on. Only the chain's first block `H` can name `M` as its selection merge,
//! so the ladder pass would flatten the whole chain into a state machine,
//! with a state test, a state phi and a phi per live value at every block.
//! SPIR-V lets any block of a switch construct branch to the switch's merge,
//! so `H` becomes an `OpSwitch` with a default case only and each early exit
//! stays a bare conditional branch. A chain inside a chain nests the same
//! way, each exit leaving the innermost switch.
//!
//! A branch inside the construct with no join of its own, both arms going on
//! (an `if`/`else` where each side may `break`), declares a merge that is
//! only `OpUnreachable`, which is allowed when nothing it dominates leaves
//! for anywhere but the switch's merge.
//!
//! What this cannot express, such as an exit that leaves two switches at
//! once, is left to the ladder pass as before.

use super::*;

/// The fewest early exits that make a program worth restructuring. A short
/// chain costs the ladder pass little, and leaving those programs alone keeps
/// their modules word for word.
///
/// Kept on purpose, not for want of a lower one: restructuring every chain
/// saved about 1.4% more words over a large shader set, at the price of new
/// control flow, which no driver has run, in more than half of its modules.
pub(crate) const MIN_EXITS: usize = 64;

/// Rounds of dropping constructs that turn out not to be closed. Dropping one
/// can open the one around it; a program that needs more rounds than this is
/// left to the ladders.
const MAX_ROUNDS: usize = 16;

/// The switch constructs of a program: which blocks head one, and which
/// branches are early exits from one.
struct Constructs {
    /// The merge of the construct each block heads.
    merge_of: Vec<Option<usize>>,
    /// The header of the innermost construct each block lies in. A header
    /// lies in the construct around its own.
    inside: Vec<Option<usize>>,
    /// Branches without a merge of their own, one arm leaving for the merge.
    exits: Vec<bool>,
    /// Branches that declare an unreachable merge.
    dead_ends: Vec<bool>,
}

impl Constructs {
    /// The construct whose rules `block` follows: its own if it heads one.
    fn of(&self, block: usize) -> Option<usize> {
        if self.merge_of[block].is_some() {
            Some(block)
        } else {
            self.inside[block]
        }
    }
}

fn arms(block: &Block) -> Option<[usize; 2]> {
    match block.exit {
        Exit::Branch { taken, not_taken } if taken != not_taken => Some([taken, not_taken]),
        _ => None,
    }
}

/// Branches that the plain selection pass left without a merge and that no
/// loop structures: the ones a ladder would be built for.
fn unstructured(plan: &Plan, blocks: &[Block], block: usize) -> bool {
    let Some(targets) = arms(&blocks[block]) else {
        return false;
    };
    if plan.selection[block].is_some() || plan.loops.iter().any(|l| l.header == block) {
        return false;
    }
    let exits = plan.exits_of(block);
    targets
        .iter()
        .all(|&s| plan.target(block, s) == Target::Block(s) && !exits.contains(&s))
}

/// The headers to try: those whose join an unstructured branch leaves for.
fn candidates(plan: &Plan, blocks: &[Block], idom: &[usize]) -> Vec<Option<usize>> {
    let mut merge_of = vec![None; blocks.len()];
    for block in 0..blocks.len() {
        if !unstructured(plan, blocks, block) {
            continue;
        }
        for join in arms(&blocks[block]).into_iter().flatten() {
            let header = idom[join];
            if header == join
                || header == usize::MAX
                || plan.selection[header] != Some(join)
                || plan.header_body[header].is_some()
                || plan.loops.iter().any(|l| l.header == header)
                || plan.enclosing[header] != plan.enclosing[join]
                || arms(&blocks[header]).is_none()
            {
                continue;
            }
            merge_of[header] = Some(join);
        }
    }
    merge_of
}

/// The innermost construct around each block, from the dominator tree:
/// `order` lists a block after its immediate dominator.
fn nesting(merge_of: &[Option<usize>], order: &[usize], idom: &[usize]) -> Vec<Option<usize>> {
    let mut inside = vec![None; merge_of.len()];
    for &block in order {
        let parent = idom[block];
        if parent == block || parent == usize::MAX {
            continue;
        }
        inside[block] = match merge_of[parent] {
            Some(merge) if merge != block => Some(parent),
            _ => inside[parent],
        };
    }
    inside
}

/// The blocks whose dominator subtree is left only for a switch merge: the
/// ones that may declare an unreachable merge. An edge `u -> v` leaves the
/// subtree of every block below `idom[v]` on the way up from `u`.
fn closed(blocks: &[Block], constructs: &Constructs, order: &[usize], idom: &[usize]) -> Vec<bool> {
    let n = blocks.len();
    let mut depth = vec![0usize; n];
    for &block in order.iter().skip(1) {
        depth[block] = depth[idom[block]] + 1;
    }
    // The depth of the highest block that an edge from the subtree needs.
    let mut reach = vec![usize::MAX; n];
    let mut closed = vec![false; n];
    for &block in order.iter().rev() {
        let merge = constructs
            .of(block)
            .and_then(|header| constructs.merge_of[header]);
        for target in blocks[block].exit.successors() {
            if Some(target) != merge && idom[target] < n {
                reach[block] = reach[block].min(depth[idom[target]]);
            }
        }
        closed[block] = reach[block] >= depth[block];
        let parent = idom[block];
        if parent < n && parent != block {
            reach[parent] = reach[parent].min(reach[block]);
        }
    }
    closed
}

/// How a block stands in a construct.
#[derive(Clone, Copy, PartialEq)]
enum Role {
    Plain,
    Exit,
    DeadEnd,
}

/// Whether `block` may stand where it does in the construct headed by
/// `header`, and as what.
fn check(
    plan: &Plan,
    blocks: &[Block],
    constructs: &Constructs,
    closed: &[bool],
    header: usize,
    block: usize,
) -> Option<Role> {
    let merge = constructs.merge_of[header]?;
    if plan.enclosing[block] != plan.enclosing[header]
        || plan.loops.iter().any(|l| l.header == block)
        || blocks[block].exit == Exit::Indirect
    {
        return None;
    }
    let stays = |s: usize| s == merge || constructs.inside[s] == Some(header);
    let successors = blocks[block].exit.successors();
    if !successors
        .iter()
        .all(|&s| plan.target(block, s) == Target::Block(s) && stays(s))
    {
        return None;
    }
    let Some(targets) = arms(&blocks[block]) else {
        return Some(Role::Plain);
    };
    let direct = targets.contains(&merge);
    if block == header {
        // The switch's merge is outside the branch it wraps, so this one
        // needs nothing but a merge of its own.
        return Some(if direct { Role::Plain } else { Role::DeadEnd });
    }
    match plan.selection[block] {
        Some(own) => {
            (own != merge && constructs.inside[own] == Some(header)).then_some(Role::Plain)
        }
        None if direct => Some(Role::Exit),
        None => closed[block].then_some(Role::DeadEnd),
    }
}

/// Drop constructs until every one that is left is closed and has an early
/// exit.
fn close(
    plan: &Plan,
    blocks: &[Block],
    order: &[usize],
    idom: &[usize],
    mut merge_of: Vec<Option<usize>>,
) -> Option<Constructs> {
    let n = blocks.len();
    for _ in 0..MAX_ROUNDS {
        if merge_of.iter().all(Option::is_none) {
            return None;
        }
        let mut constructs = Constructs {
            inside: nesting(&merge_of, order, idom),
            merge_of,
            exits: vec![false; n],
            dead_ends: vec![false; n],
        };
        let closed = closed(blocks, &constructs, order, idom);
        let mut open = vec![false; n];
        let mut used = vec![false; n];
        for block in 0..n {
            let Some(header) = constructs.of(block) else {
                continue;
            };
            match check(plan, blocks, &constructs, &closed, header, block) {
                Some(Role::Exit) => {
                    constructs.exits[block] = true;
                    used[header] = true;
                }
                Some(Role::DeadEnd) => constructs.dead_ends[block] = true,
                Some(Role::Plain) => {}
                None => open[header] = true,
            }
        }
        let mut changed = false;
        for header in 0..n {
            if constructs.merge_of[header].is_some() && (open[header] || !used[header]) {
                constructs.merge_of[header] = None;
                changed = true;
            }
        }
        if !changed {
            return Some(constructs);
        }
        merge_of = constructs.merge_of;
    }
    None
}

/// Give each header a second label for its own instructions and branch, and
/// mark the branches that need no selection merge of the plan's.
fn apply(plan: &mut Plan, constructs: &Constructs) {
    for block in 0..constructs.merge_of.len() {
        if let Some(merge) = constructs.merge_of[block] {
            plan.switch_merge[block] = Some(merge);
            plan.header_body[block] = Some(plan.label_count());
        }
        plan.switch_exit[block] = constructs.exits[block] || constructs.dead_ends[block];
        plan.dead_end[block] = constructs.dead_ends[block];
    }
}

/// Constructs that the ladder pass reached into.
fn clashes(plan: &Plan, blocks: &[Block], constructs: &Constructs) -> Vec<usize> {
    let mut merged = vec![false; blocks.len()];
    for merge in &plan.merges {
        if merge.selection_header.is_some() {
            for &block in &merge.selection_region {
                merged[block] = true;
            }
        }
    }
    let mut found = Vec::new();
    for block in 0..blocks.len() {
        let Some(header) = constructs.of(block) else {
            continue;
        };
        if plan.in_ladder[block].is_some()
            || plan.ladder_at[block].is_some()
            || merged[block]
            || blocks[block]
                .exit
                .successors()
                .iter()
                .any(|&s| plan.target(block, s) != Target::Block(s))
        {
            found.push(header);
        }
    }
    found.sort_unstable();
    found.dedup();
    found
}

/// Plan switch constructs for the early exits, then ladders for what is left.
/// Without a construct, or when the two cannot live together, the ladder pass
/// runs on the plan as it was.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_exits_and_ladders(
    plan: &mut Plan,
    blocks: &[Block],
    order: &[usize],
    idom: &[usize],
    pdom: &[usize],
    dominates: &dyn Fn(usize, usize) -> bool,
    deferred_headers: &[bool],
) -> Result<(), ShaderError> {
    let ladders = |plan: &mut Plan| {
        ladder::plan_ladders_and_selections(plan, blocks, idom, pdom, dominates, deferred_headers)
    };
    let mut merge_of = candidates(plan, blocks, idom);
    let before = (
        plan.selection.clone(),
        plan.merges.clone(),
        plan.retarget.clone(),
        plan.exit_parent.clone(),
        plan.header_body.clone(),
    );
    let restore = |plan: &mut Plan| {
        plan.selection.clone_from(&before.0);
        plan.merges.clone_from(&before.1);
        plan.retarget.clone_from(&before.2);
        plan.exit_parent.clone_from(&before.3);
        plan.header_body.clone_from(&before.4);
        plan.ladders.clear();
        plan.ladder_at.fill(None);
        plan.in_ladder.fill(None);
        plan.switch_merge.fill(None);
        plan.switch_exit.fill(false);
        plan.dead_end.fill(false);
    };
    for _ in 0..MAX_ROUNDS {
        let Some(constructs) = close(plan, blocks, order, idom, merge_of) else {
            break;
        };
        if constructs.exits.iter().filter(|&&exit| exit).count() < MIN_EXITS {
            break;
        }
        apply(plan, &constructs);
        if ladders(plan).is_err() {
            restore(plan);
            break;
        }
        let clashing = clashes(plan, blocks, &constructs);
        if clashing.is_empty() {
            return Ok(());
        }
        restore(plan);
        merge_of = constructs.merge_of;
        for header in clashing {
            merge_of[header] = None;
        }
    }
    ladders(plan)
}
