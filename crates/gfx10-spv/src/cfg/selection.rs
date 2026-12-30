use super::*;

/// Whether the selection at `header`, with arms `arms` and merge `merge`, is
/// a construct that nests inside the innermost loop `lp` that contains it:
/// every block reachable from an arm without passing `merge` stays in the loop
/// body and never reaches the loop's header (the back edge) or a loop exit,
/// and is entered only from `header` or from inside the construct. The common
/// post-dominator alone does not say so: it is global, so with an
/// unconditional latch it can be an arm that is reached again only by going
/// round the back edge, and an arm can be entered from the merge itself
/// (`merge -> arm`), which SPIR-V forbids (a construct is entered only at its
/// header).
fn selection_is_contained(
    blocks: &[Block],
    lp: &Loop,
    header: usize,
    merge: usize,
    arms: [usize; 2],
) -> bool {
    let mut inside = vec![false; blocks.len()];
    let mut stack: Vec<usize> = arms.into_iter().filter(|&arm| arm != merge).collect();
    while let Some(block) = stack.pop() {
        if std::mem::replace(&mut inside[block], true) {
            continue;
        }
        for successor in blocks[block].exit.successors() {
            if successor == merge {
                continue;
            }
            if successor == lp.header || !lp.body[successor] {
                return false;
            }
            stack.push(successor);
        }
    }
    (0..blocks.len()).all(|block| {
        !inside[block]
            || blocks[block]
                .preds
                .iter()
                .all(|&pred| pred == header || inside[pred])
    })
}

pub(super) fn plan_plain_selections(
    plan: &mut Plan,
    blocks: &[Block],
    dominates: &dyn Fn(usize, usize) -> bool,
    lca: &dyn Fn(usize, usize) -> usize,
) -> Result<Vec<bool>, ShaderError> {
    let n = blocks.len();
    let mut deferred_headers = vec![false; n];
    for block in 0..n {
        let Exit::Branch { taken, not_taken } = blocks[block].exit else {
            continue;
        };
        let first = plan.target(block, taken);
        let second = plan.target(block, not_taken);
        let header = plan.loops.iter().find(|l| l.header == block);
        if let Some(lp) = header {
            // The header's conditional follows `OpLoopMerge`, so one way may
            // be the loop's merge or continue target and nothing more is
            // needed.
            let ends = [lp.merge, lp.continue_node];
            if ends.contains(&first.node(n)) || ends.contains(&second.node(n)) {
                continue;
            }
        } else if first.node(n) == second.node(n) {
            continue;
        }
        let exits = plan.exits_of(block);
        if header.is_none() && (exits.contains(&first.node(n)) || exits.contains(&second.node(n))) {
            // A loop exit or continue: no selection, the loop structures it.
            continue;
        }
        // A header that chooses between two blocks of its body is a
        // selection that needs a header block of its own. An arm that leaves
        // for an enclosing loop's merge or continue target is not.
        if header.is_some() && (exits.contains(&first.node(n)) || exits.contains(&second.node(n))) {
            return Err(unsupported(
                blocks[block].offset,
                "selection in a loop header",
            ));
        }
        // The common post-dominator is the join. Only when the arms never
        // reconverge may a direct `End` successor be the terminal arm and the
        // other successor the merge (the form glslang emits for
        // `if (c) return;`).
        let (Target::Block(first), Target::Block(second)) = (first, second) else {
            unreachable!("loop exits were handled above")
        };
        let common = lca(first, second);
        let merge = if common != n {
            if common == block || !dominates(block, common) || exits.contains(&common) {
                None
            } else {
                Some(common)
            }
        } else {
            // A terminal arm belongs to this selection's construct, so only
            // the branch may enter it. One that another block also reaches (a
            // shared early-return block, or the other arm rejoining it) would
            // be entered from outside the construct.
            let terminal =
                |arm: usize| blocks[arm].exit == Exit::End && blocks[arm].preds == [block];
            match (terminal(first), terminal(second)) {
                (true, _) => Some(second),
                (false, true) => Some(first),
                (false, false) => None,
            }
            .filter(|&m| m != block && dominates(block, m) && m < n && !exits.contains(&m))
        };
        // A selection inside a loop must nest in it: its merge lies in the
        // body and its arms reach the merge without closing the loop or
        // leaving it, and without being entered from outside (the merge
        // included). The post-dominator is global, so it can be a block the
        // arms reach only by going round the back edge, or one that branches
        // back into an arm. A header has no other lowering and is refused;
        // any other branch is left without a merge for the ladder pass.
        let innermost = plan.enclosing[block].last().map(|&l| &plan.loops[l]);
        let merge = match innermost {
            Some(lp) => merge.filter(|&m| {
                lp.body[m] && selection_is_contained(blocks, lp, block, m, [first, second])
            }),
            None => merge,
        };
        if header.is_some() {
            if merge.is_none() {
                deferred_headers[block] = true;
            } else {
                plan.header_body[block] = Some(plan.label_count());
            }
        }
        plan.selection[block] = merge;
    }
    Ok(deferred_headers)
}

/// Branch blocks in `scope_loop` (`None` for the top level) that the plain
/// selection pass left without a merge and that are not loop exits: the
/// blocks the ladder pass must structure, and (#355) the blocks a
/// synthetic selection merge may be allocated for when no ladder does.
/// This is `find_ladders_in_scope`'s failing set, kept in one place so
/// the retry there sees exactly the blocks that pass refused.
pub(super) fn failing_selections(
    plan: &Plan,
    blocks: &[Block],
    scope_loop: Option<usize>,
    deferred_headers: &[bool],
) -> Vec<usize> {
    let enclosing_header = scope_loop.map(|l| plan.loops[l].header);
    let mut failing = Vec::new();
    for block in 0..blocks.len() {
        if plan.enclosing[block].last().copied() != scope_loop
            || (Some(block) == enclosing_header && !deferred_headers[block])
        {
            continue;
        }
        if plan.switch_exit[block] {
            continue;
        }
        let Exit::Branch { taken, not_taken } = blocks[block].exit else {
            continue;
        };
        let first = plan.target(block, taken);
        let second = plan.target(block, not_taken);
        if first.node(blocks.len()) == second.node(blocks.len()) {
            continue;
        }
        let exits = plan.exits_of(block);
        if exits.contains(&first.node(blocks.len())) || exits.contains(&second.node(blocks.len())) {
            continue;
        }
        if plan.selection[block].is_none() {
            failing.push(block);
        }
    }
    failing
}

/// The deepest failing selection sharing `fallback`'s merge in
/// `scope_loop` (#375 round 1): among the scope's failing branch
/// headers whose common post-dominator is the same merge as
/// `fallback`'s (the header the ladder pass refused), the one lying
/// in the most other such headers' arm regions (reachable from an
/// arm without passing that header's post-dominator), ties broken by
/// block order, or `fallback` itself when no region computation
/// applies. Restricting to one merge group keeps every other shape's
/// allocation order -- and refusal -- exactly as before (a nested
/// selection with its own intermediate merge, as in a ladder arm, is
/// not allocated early). Allocating innermost-first within the group
/// means a nested chain is built inside-out: every later claim on an
/// edge is an ancestor insertion after a descendant's chain, never a
/// middle insertion between an inner chain and an outer merge, which
/// the composable retargeting in `allocate_selection_merge` does not
/// do (it refuses that as `selection merge is shared`). Cross-scope
/// nesting (an inner selection in a loop scope allocated after its
/// outer selection in the enclosing scope) still arrives descendant
/// claiming an ancestor's merge and is chained in front, as before.
pub(super) fn deepest_failing_selection(
    plan: &Plan,
    blocks: &[Block],
    pdom: &[usize],
    scope_loop: Option<usize>,
    fallback: usize,
    candidates: Option<&[usize]>,
    deferred_headers: &[bool],
) -> usize {
    let n = blocks.len();
    let scope_lp = scope_loop.map(|l| &plan.loops[l]);
    let region_of = |header: usize| -> Vec<bool> {
        let mut region = vec![false; n];
        let Exit::Branch { taken, not_taken } = blocks[header].exit else {
            return region;
        };
        let (Target::Block(first), Target::Block(second)) =
            (plan.target(header, taken), plan.target(header, not_taken))
        else {
            return region;
        };
        if first == second {
            return region;
        }
        let merge = common_postdominator(pdom, first, second);
        let mut stack = vec![first, second];
        while let Some(block) = stack.pop() {
            if block == merge || block == header || region[block] {
                continue;
            }
            if scope_lp.is_some_and(|lp| block == lp.header || !lp.body[block]) {
                continue;
            }
            region[block] = true;
            for successor in blocks[block].exit.successors() {
                if successor != merge
                    && successor != header
                    && !scope_lp.is_some_and(|lp| successor == lp.header || !lp.body[successor])
                {
                    stack.push(successor);
                }
            }
        }
        region
    };
    let merge_of = |header: usize| -> Option<usize> {
        let Exit::Branch { taken, not_taken } = blocks[header].exit else {
            return None;
        };
        let (Target::Block(first), Target::Block(second)) =
            (plan.target(header, taken), plan.target(header, not_taken))
        else {
            return None;
        };
        if first == second {
            return None;
        }
        Some(common_postdominator(pdom, first, second))
    };
    let Some(fallback_merge) = merge_of(fallback) else {
        return fallback;
    };
    let source = match candidates {
        Some(list) => list.to_vec(),
        None => failing_selections(plan, blocks, scope_loop, deferred_headers),
    };
    let regions: Vec<(usize, Vec<bool>)> = source
        .into_iter()
        .filter(|&header| merge_of(header) == Some(fallback_merge))
        .map(|header| (header, region_of(header)))
        .collect();
    let depth = |header: usize| {
        regions
            .iter()
            .filter(|&(other, region)| *other != header && region[header])
            .count()
    };
    let mut best = fallback;
    let mut best_depth = depth(fallback);
    for &(header, _) in &regions {
        let d = depth(header);
        if d > best_depth {
            best = header;
            best_depth = d;
        }
    }
    best
}

/// Allocate a synthetic selection merge (#355) in front of `header`'s
/// post-dominator `M` for the branch at `header`, which the ladder pass
/// refused: `plan.selection[header]` becomes the new merge's node id and
/// every arm edge to `M` is retargeted to it, so `M`'s phis name the
/// synthetic merge for those edges and the other predecessors directly.
/// The synthetic merge is dominated by `header` (its only predecessors
/// are `header` and blocks of its arms), branches on to `M`, and is
/// neither another construct's merge nor (checked after the ladders
/// are built) a ladder step; a shape where that does not hold is
/// refused by name rather than emitted unstructured. When the
/// post-dominator is the virtual exit (`merge == blocks.len()`, #369)
/// the merge is a `to_return` merge instead: the region end blocks
/// that may branch to it as a structured exit do so instead of
/// returning and it returns with no phis, so only a final return
/// moves; end blocks inside an inner selection, a loop body or a
/// dispatch arm keep theirs. A header inside a loop is refused
/// there; a loop wholly inside the region (its header and every
/// successor in the region) may stand in an arm, synthetic or not,
/// because its own merge and exits nest inside the region either way.
pub(super) fn allocate_selection_merge(
    plan: &mut Plan,
    blocks: &[Block],
    pdom: &[usize],
    dominates: &dyn Fn(usize, usize) -> bool,
    header: usize,
) -> Result<(), ShaderError> {
    let offset = blocks[header].offset;
    let nest = "selection merge does not nest";
    let Exit::Branch { taken, not_taken } = blocks[header].exit else {
        return Err(unsupported(offset, nest));
    };
    // A loop header was already refused in the plain pass when its arms
    // do not reconverge inside the loop; one block cannot be both.
    if plan.loops.iter().any(|lp| lp.header == header) {
        return Err(unsupported(offset, "selection in a loop header"));
    }
    let target_first = plan.target(header, taken);
    let target_second = plan.target(header, not_taken);
    let (first, second) = match (target_first, target_second) {
        (Target::Block(first), Target::Block(second)) => (first, second),
        (Target::Continue(lp), Target::Block(other))
        | (Target::Block(other), Target::Continue(lp))
            if plan.enclosing[header].last() == Some(&lp)
                && common_postdominator(pdom, plan.loops[lp].header, other)
                    == plan.loops[lp].header =>
        {
            let h = plan.loops[lp].header;
            if matches!(target_first, Target::Continue(_)) {
                (h, other)
            } else {
                (other, h)
            }
        }
        _ => return Err(unsupported(offset, nest)),
    };
    if first == second {
        return Err(unsupported(offset, nest));
    }
    let n = blocks.len();
    let merge = common_postdominator(pdom, first, second);
    // In-loop all-exit selection (#81): when `header` sits inside an
    // enclosing loop `outer` and its global post-dominator lies outside
    // `outer.body` (or at the virtual exit `n`), every arm path leaves
    // `outer` via `Continue(outer)`, `Merge(outer)`, or `Exit::End`. Give
    // it an unreachable synthetic selection merge with zero predecessors
    // that emits `OpUnreachable`. When `merge == outer.header`, every arm
    // path returns to `outer.header` via backedges instead, so route it
    // through the synthetic selection merge path below with
    // `next = Target::Continue(outer_idx)` (#202).
    let outer_idx = plan.enclosing[header].last().copied();
    if let Some(outer_idx) = outer_idx {
        let outer = &plan.loops[outer_idx];
        if merge != outer.header
            && (merge == n
                || !outer.body[merge]
                || !selection_is_contained(blocks, outer, header, merge, [first, second]))
        {
            let mut region = vec![false; n];
            let mut stack = vec![first, second];
            while let Some(block) = stack.pop() {
                if block == outer.header || !outer.body[block] {
                    continue;
                }
                if block == header {
                    return Err(unsupported(offset, nest));
                }
                if region[block] {
                    continue;
                }
                region[block] = true;
                for successor in blocks[block].exit.successors() {
                    if successor == outer.header || !outer.body[successor] {
                        continue;
                    }
                    if successor == header {
                        return Err(unsupported(offset, nest));
                    }
                    stack.push(successor);
                }
            }
            if !region[first] || !region[second] {
                return Err(unsupported(offset, nest));
            }
            for u in 0..n {
                if !region[u] {
                    continue;
                }
                for v in blocks[u].exit.successors() {
                    if region[v] {
                        continue;
                    }
                    if v == outer.header {
                        continue;
                    }
                    if !outer.body[v] {
                        let target = plan.target(u, v);
                        if target.node(n) == outer.merge {
                            continue;
                        }
                        if let Target::Merge(m) = target {
                            let mb = plan.merge_block(m);
                            let escaping_inner = !mb.selection_x
                                && !mb.dispatch_x
                                && !mb.to_return
                                && mb.which < plan.loops.len()
                                && plan.immediate_outer_loop(mb.which) == Some(outer_idx)
                                && (!outer.synthetic || outer.successors.len() == 1)
                                && v == outer.after
                                && if mb.successors.is_empty() {
                                    !mb.to_unreachable
                                        && mb.after == outer.after
                                        && mb.next.node(n) == outer.merge
                                } else {
                                    mb.successors.contains(&outer.after)
                                };
                            if escaping_inner {
                                continue;
                            }
                        }
                    }
                    return Err(unsupported(offset, nest));
                }
            }
            for block in 0..n {
                if region[block]
                    && blocks[block]
                        .preds
                        .iter()
                        .any(|&pred| pred != header && !region[pred])
                {
                    return Err(unsupported(offset, "selection merge is shared"));
                }
            }
            for (inner_idx, inner) in plan.loops.iter().enumerate() {
                if inner.body[header] {
                    continue;
                }
                let intersects = (0..n).any(|block| region[block] && inner.body[block]);
                if !intersects {
                    continue;
                }
                let is_direct_outer_exit = |succ: usize| {
                    inner.synthetic
                        && plan.immediate_outer_loop(inner_idx) == Some(outer_idx)
                        && (!outer.synthetic || outer.successors.len() == 1)
                        && succ == outer.after
                        && !outer.body[succ]
                        && (inner.successors.len() > 1
                            || plan.merge_block(inner.merge).next.node(n) == outer.merge)
                };
                if !region[inner.header]
                    || !inner
                        .body
                        .iter()
                        .zip(&region)
                        .all(|(&in_body, &in_region)| !in_body || in_region)
                    || !inner
                        .successors
                        .iter()
                        .all(|&succ| region[succ] || is_direct_outer_exit(succ))
                {
                    return Err(unsupported(offset, nest));
                }
                if inner.successors.len() > 1 {
                    let join = plan
                        .merges
                        .iter()
                        .find(|m| m.node == inner.merge)
                        .and_then(|m| m.join);
                    if join.is_some_and(|j| j >= n || !region[j]) {
                        return Err(unsupported(offset, nest));
                    }
                }
            }
            let region_blocks: Vec<usize> = (0..n).filter(|&b| region[b]).collect();
            let node = plan.label_count();
            plan.merges.push(MergeBlock {
                which: usize::MAX,
                node,
                after: n,
                next: Target::Block(0),
                from_blocks: Vec::new(),
                from_merges: Vec::new(),
                successors: Vec::new(),
                edges: Vec::new(),
                join: None,
                dispatch_targets: Vec::new(),
                dispatch_merge: None,
                dispatch_x: false,
                to_return: false,
                to_unreachable: true,
                from_dispatch: false,
                carried: Vec::new(),
                selection_x: true,
                selection_header: Some(header),
                selection_region: region_blocks,
            });
            plan.selection[header] = Some(node);
            return Ok(());
        }
    }
    // The virtual exit (#369): the arms never reconverge at a real
    // block, so there is no merge block to stand in front of. The
    // synthetic merge returns instead (the `to_return` form), and a
    // header inside a loop stays refused: its end blocks are loop
    // exits or the loop's own merge now.
    let to_return = merge == n;
    if to_return {
        if !plan.enclosing[header].is_empty() {
            return Err(unsupported(offset, nest));
        }
    } else if merge == header || dominates(header, merge) {
        return Err(unsupported(offset, nest));
    }
    // Classify a loop-header merge (#202):
    // - Case A (`header` outside `target_loop`): arm edges enter the loop
    //   header (`Target::Block(merge)`), so the synthetic merge branches
    //   unconditionally to `Target::Block(merge)`.
    // - Case B (`header` directly inside `target_loop`): arm edges are
    //   backedges (`Target::Continue(tl)`), so the synthetic merge branches
    //   to `Target::Continue(tl)` (matching #164 in `loops.rs`) so backedges
    //   never bypass the loop's continue block.
    // A selection nested inside a deeper inner loop whose merge is an outer
    // loop's header stays refused here (handled by #81 when applicable).
    let target_loop = if to_return {
        None
    } else {
        plan.loops.iter().position(|lp| lp.header == merge)
    };
    let target_loop_continue = match target_loop {
        Some(tl) if plan.loops[tl].body[header] => {
            if plan.enclosing[header].last() != Some(&tl) {
                return Err(unsupported(offset, nest));
            }
            Some(tl)
        }
        _ => None,
    };
    let target_next = match target_loop_continue {
        Some(tl) => Target::Continue(tl),
        None => Target::Block(merge),
    };
    if !to_return && target_loop_continue.is_none() && plan.exits_of(header).contains(&merge) {
        return Err(unsupported(offset, "selection merge is a loop exit"));
    }
    if !to_return && plan.loops.iter().any(|lp| lp.merge == merge) {
        return Err(unsupported(offset, "selection merge is a loop merge"));
    }
    // The arms: blocks reachable from a successor without passing the
    // merge. A block outside the arms may not enter them, and the merge
    // may not branch back into them (the latch-arm shape
    // `selection_is_contained` names for loops).
    let mut region = vec![false; n];
    let mut stack = vec![first, second];
    while let Some(block) = stack.pop() {
        if block == merge {
            continue;
        }
        if block == header {
            return Err(unsupported(offset, nest));
        }
        if region[block] {
            continue;
        }
        region[block] = true;
        for successor in blocks[block].exit.successors() {
            if successor == merge {
                continue;
            }
            if successor == header {
                return Err(unsupported(offset, nest));
            }
            stack.push(successor);
        }
    }
    for block in 0..n {
        if region[block]
            && blocks[block]
                .preds
                .iter()
                .any(|&pred| pred != header && !region[pred])
        {
            return Err(unsupported(offset, "selection merge is shared"));
        }
    }
    // Inside a loop the selection must nest in it, as a plain selection
    // does: the merge is in the body and the arms reach it without
    // reaching the header or leaving the body.
    if let Some(which) = plan.enclosing[header].last().copied() {
        let lp = &plan.loops[which];
        if !lp.body[merge] || !selection_is_contained(blocks, lp, header, merge, [first, second]) {
            return Err(unsupported(offset, nest));
        }
    }
    // A loop the arms enter is entered at its header and left inside
    // the arms (its merge is an arm block), so an ordinary loop may be
    // crossed that way. A synthetic loop wholly inside an arm may
    // also be crossed when it does not stand between an arm exit and
    // the merge (#368 B2): its header, body and every successor (and,
    // for a multi-exit loop, its join) are in the region and no
    // successor is the merge, so the loop's own synthetic merge
    // already branches on inside the arm and the after/join block
    // takes the arm edge to the merge directly. When a one-successor
    // synthetic loop's successor is the merge itself (#368 B1), the
    // loop merge is chained into the new selection merge instead
    // (below). A multi-successor loop whose dispatch would have to
    // reach the merge is refused by the dispatch name. Every other
    // entered loop is crossed: the merge itself may not sit inside a
    // loop the header is outside, because the synthetic merge would
    // branch into the loop past its header.
    let mut b1_loops: Vec<usize> = Vec::new();
    let mut b1_dispatch_loops: Vec<usize> = Vec::new();
    let mut b1_dispatch_via_outer: Vec<(usize, usize)> = Vec::new();
    for (which, lp) in plan.loops.iter().enumerate() {
        if to_return {
            // In front of the virtual exit a loop wholly inside the
            // region nests either way: its header is entered from the
            // selection header or the region (the shared check above),
            // its own merge - real, synthetic or dispatch - branches
            // only to its successors, which are region blocks ending
            // at the region's end blocks. A loop entered anywhere but
            // its header, or leaving the region, does not.
            let entered = (0..n).any(|block| region[block] && lp.body[block]);
            if entered && (!region[lp.header] || !lp.successors.iter().all(|&succ| region[succ])) {
                return Err(unsupported(offset, nest));
            }
            continue;
        }
        if lp.body[merge] && lp.header != merge && !lp.body[header] {
            return Err(unsupported(offset, nest));
        }
        let entered = (0..n).any(|block| region[block] && lp.body[block]);
        if !entered || lp.body[header] {
            continue;
        }
        let header_in = region[lp.header];
        let body_in = lp
            .body
            .iter()
            .zip(&region)
            .all(|(&in_body, &in_region)| !in_body || in_region);
        if !lp.synthetic {
            if header_in && lp.merge < n && region[lp.merge] {
                continue;
            }
            return Err(unsupported(offset, nest));
        }
        if lp.successors.len() == 1 && lp.after == merge {
            if header_in && body_in {
                b1_loops.push(which);
                continue;
            }
            return Err(unsupported(offset, nest));
        }
        if lp.successors.len() > 1 {
            let lp_merge = plan.merge_block(lp.merge);
            let join = lp_merge.join;
            if header_in
                && body_in
                && lp.successors.iter().all(|&s| s == merge || region[s])
                && join == Some(merge)
            {
                b1_dispatch_loops.push(which);
                continue;
            }
            if header_in
                && body_in
                && join.is_none()
                && lp_merge.to_unreachable
                && !lp_merge.to_return
                && let Some(outer_idx) = plan.immediate_outer_loop(which)
                && {
                    let outer = &plan.loops[outer_idx];
                    (!outer.synthetic || outer.successors.len() == 1)
                        && !outer.body[outer.after]
                        && outer.after == merge
                        && region[outer.header]
                        && outer
                            .body
                            .iter()
                            .zip(&region)
                            .all(|(&in_body, &in_region)| !in_body || in_region)
                        && lp.successors.iter().all(|&s| {
                            s == merge || region[s] || s == outer.header || s == outer.after
                        })
                }
            {
                b1_dispatch_via_outer.push((which, outer_idx));
                continue;
            }
            if lp.successors.contains(&merge) || join == Some(merge) {
                return Err(unsupported(offset, "loop exit dispatch does not nest"));
            }
            if header_in
                && body_in
                && lp.successors.iter().all(|&succ| region[succ])
                && join.is_some_and(|join| join < n && region[join])
            {
                continue;
            }
            if header_in
                && body_in
                && lp.successors.iter().all(|&succ| region[succ])
                && join.is_none()
                && lp_merge.to_unreachable
                && !lp_merge.to_return
                && plan.enclosing[lp.header]
                    .iter()
                    .rev()
                    .find(|&&l| l != which)
                    .copied()
                    .is_some_and(|outer| !plan.loops[outer].body[header])
            {
                continue;
            }
            return Err(unsupported(offset, nest));
        }
        if header_in && body_in && lp.successors.iter().all(|&succ| region[succ]) {
            continue;
        }
        return Err(unsupported(offset, nest));
    }
    // The outermost merge of each B1 loop's chain: follow its synthetic
    // merge's `next` through other B1 loops to the one that branches
    // straight to the merge; that merge is chained into the selection
    // merge, and the inner ones already branch to it.
    let mut b1_outermost: Vec<(usize, usize)> = Vec::new();
    for &which in &b1_loops {
        let mut node = plan.loops[which].merge;
        let mut outermost = None;
        for _ in 0..=plan.loops.len() {
            let Some(next) = plan
                .merges
                .iter()
                .find(|merge| merge.node == node)
                .map(|merge| merge.next)
            else {
                return Err(unsupported(offset, nest));
            };
            match next {
                target if target == target_next => {
                    outermost = Some(node);
                    break;
                }
                Target::Merge(next_node) => {
                    if let Some(next_which) = plan.loops.iter().position(|lp| lp.merge == next_node)
                    {
                        if !b1_loops.contains(&next_which) {
                            return Err(unsupported(offset, nest));
                        }
                        node = next_node;
                    } else if plan
                        .merges
                        .iter()
                        .find(|existing| existing.node == next_node)
                        .is_some_and(|existing| existing.selection_x && existing.after == merge)
                    {
                        // A selection merge already chained after this
                        // loop merge (#375 nested selections): the loop
                        // merge is still the outermost B1 merge, and
                        // the edge scan below chains through it.
                        outermost = Some(node);
                        break;
                    } else {
                        return Err(unsupported(offset, nest));
                    }
                }
                _ => return Err(unsupported(offset, nest)),
            }
        }
        let Some(outermost) = outermost else {
            return Err(unsupported(offset, nest));
        };
        b1_outermost.push((which, outermost));
    }
    for &which in &b1_dispatch_loops {
        let node = plan.loops[which].merge;
        let Some(next) = plan
            .merges
            .iter()
            .find(|merge| merge.node == node)
            .map(|merge| merge.next)
        else {
            return Err(unsupported(offset, nest));
        };
        if let Target::Merge(next_node) = next
            && !plan
                .merges
                .iter()
                .find(|existing| existing.node == next_node)
                .is_some_and(|existing| existing.selection_x && existing.after == merge)
        {
            return Err(unsupported(offset, nest));
        }
        b1_outermost.push((which, node));
    }
    for &(which, outer_idx) in &b1_dispatch_via_outer {
        let Some(&(_, outermost)) = b1_outermost.iter().find(|&&(w, _)| w == outer_idx) else {
            return Err(unsupported(offset, "loop exit dispatch does not nest"));
        };
        b1_outermost.push((which, outermost));
    }
    // The arm edges to the merge (the header's own direct edge
    // included): each must branch straight to the merge block today,
    // except a B1 loop exit, which branches to its loop merge and is
    // chained from there. An edge a synthetic selection merge for a
    // nested selection already takes is chained instead (#375): when
    // this header lies in that merge's region its new merge goes in
    // front of it (the edge moves to the new merge, which branches
    // to the existing one, and the existing merge gains the new one
    // in `from_merges`), and when that merge's header lies in this
    // region the new merge goes after its chain (its last merge
    // branches to the new one, which gains that merge in
    // `from_merges`, and the edge's phi parent becomes the new one).
    // plan()'s retry allocates the deepest failing selection first
    // (innermost-first), so claims within one scope arrive as an
    // ancestor going after its descendants' chain; a descendant
    // claim (new merge in front) still arises across scopes (an
    // inner selection in a loop scope allocated after its outer
    // selection in the top scope), and the retargeting composes
    // for both. An edge taken by any other synthetic merge is shared.
    // In front of the virtual exit (#369) there are no edges to the
    // merge (that path is scanned separately below): the
    // region's end blocks are the predecessors, and they branch to
    // the synthetic merge instead of returning. Their instructions
    // (stores, exports, discards) stay in those blocks.
    let chain_last = |imm: usize| -> Option<usize> {
        let mut node = imm;
        for _ in 0..=plan.merges.len() {
            let existing = plan.merges.iter().find(|existing| existing.node == node)?;
            if !existing.selection_x || existing.after != merge {
                return None;
            }
            match existing.next {
                target if target == target_next => return Some(node),
                Target::Merge(next_node) => node = next_node,
                _ => return None,
            }
        }
        None
    };
    // Whether the whole chain from `imm` descends from this header:
    // every merge in it has its header in this region and this header
    // outside its region. Appending the new merge after such a chain
    // keeps emission order innermost-first; if the chain contains an
    // ancestor merge of this header (a mixed allocation order, e.g.
    // outer allocated before an inner scope's middle selection), the
    // new merge would have to go before that ancestor instead, and
    // appending after it would let this selection's other arm reach
    // the new merge without passing its header. Refuse that by name
    // below rather than emit an invalid chain.
    let chain_descends_from = |imm: usize| -> bool {
        let mut node = imm;
        for _ in 0..=plan.merges.len() {
            let Some(existing) = plan.merges.iter().find(|existing| existing.node == node) else {
                return false;
            };
            if !existing.selection_x || existing.after != merge {
                return false;
            }
            let Some(eh) = existing.selection_header else {
                return false;
            };
            if !region[eh] || existing.selection_region.contains(&header) {
                return false;
            }
            match existing.next {
                target if target == target_next => return true,
                Target::Merge(next_node) => node = next_node,
                _ => return false,
            }
        }
        false
    };
    // `Some(true)` when `imm`'s selection region contains this header
    // (the new merge goes in front of it), `Some(false)` when its
    // header is in this region (the new merge goes after its chain).
    let chaining = |imm: usize| -> Option<bool> {
        let existing = plan.merges.iter().find(|existing| existing.node == imm)?;
        if !existing.selection_x || existing.after != merge {
            return None;
        }
        let before = existing.selection_region.contains(&header);
        let after = existing.selection_header.is_some_and(|eh| region[eh]);
        match (before, after) {
            (true, false) => Some(true),
            (false, true) => Some(false),
            _ => None,
        }
    };
    let mut from_blocks: Vec<usize> = Vec::new();
    let mut from_merges: Vec<usize> = Vec::new();
    let mut fresh_edges: Vec<usize> = Vec::new();
    let mut b1_fresh_edges: Vec<usize> = Vec::new();
    let mut b1_fresh_merges: Vec<usize> = Vec::new();
    let mut descendant_edges: Vec<usize> = Vec::new();
    let mut descendant_b1_merges: Vec<usize> = Vec::new();
    let mut ancestor_edges: Vec<usize> = Vec::new();
    let mut chain_before: Option<usize> = None;
    let mut chain_after: Vec<usize> = Vec::new();
    if to_return {
        for from in 0..n {
            if !region[from] || blocks[from].exit != Exit::End {
                continue;
            }
            // An end block may branch to the synthetic merge only
            // where that is a structured exit: not from inside an
            // inner selection's arm (its merge is not this merge, and
            // an outer selection's merge is no structured exit from
            // it - spirv-val rejects that branch), not from inside a
            // loop body, and not from a multi-exit loop's dispatch
            // arm (its merge is the dispatch merge). Such an end
            // block keeps its own return, a terminating exit from
            // every construct it sits in. An end block that is an
            // inner construct's merge, or after it, is outside it.
            let mut inner = plan.loops.iter().any(|lp| lp.body[from]);
            if !inner {
                for (h2, sel) in plan.selection.iter().enumerate() {
                    let Some(m2) = sel else { continue };
                    if h2 == header {
                        continue;
                    }
                    let inside = if *m2 < n {
                        dominates(h2, from) && !dominates(*m2, from)
                    } else {
                        plan.merges
                            .iter()
                            .find(|merge| merge.node == *m2)
                            .is_some_and(|merge| merge.selection_region.contains(&from))
                    };
                    if inside {
                        inner = true;
                        break;
                    }
                }
            }
            if !inner {
                // Multi-exit dispatch arms: a successor of a
                // multi-exit loop, and every block it dominates short
                // of the dispatch join, sits inside the dispatch
                // selection in that loop's synthetic merge - whose
                // merge is the join (or its dispatch merge), not this
                // one - so branching it here would exit that selection
                // unstructured. The test below
                // (`a_virtual_exit_merge_never_retargets_a_dispatch_arm`)
                // pins this: such an end block is never in
                // `from_blocks` (it keeps its own return) even in a
                // plan that otherwise allocates this merge.
                for (which, lp) in plan.loops.iter().enumerate() {
                    if lp.successors.len() <= 1 {
                        continue;
                    }
                    let join = plan
                        .merges
                        .iter()
                        .find(|merge| merge.which == which)
                        .and_then(|merge| merge.join);
                    let outer_continue_header = plan
                        .immediate_outer_loop(which)
                        .map(|outer_idx| plan.loops[outer_idx].header);
                    let outer_exit_after = plan
                        .immediate_outer_loop(which)
                        .filter(|&outer_idx| {
                            let outer = &plan.loops[outer_idx];
                            (!outer.synthetic || outer.successors.len() == 1)
                                && !outer.body[outer.after]
                        })
                        .map(|outer_idx| plan.loops[outer_idx].after);
                    if lp.successors.iter().any(|&succ| {
                        Some(succ) != outer_continue_header
                            && Some(succ) != outer_exit_after
                            && dominates(succ, from)
                            && !join.is_some_and(|j| dominates(j, from))
                    }) {
                        inner = true;
                        break;
                    }
                }
            }
            if !inner {
                from_blocks.push(from);
            }
        }
    } else {
        for from in std::iter::once(header).chain((0..n).filter(|&b| region[b])) {
            if !blocks[from].exit.successors().contains(&merge) {
                continue;
            }
            match plan.target(from, merge) {
                target if target == target_next => {
                    match (
                        plan.retarget.get(&(from, merge)),
                        plan.exit_parent.get(&(from, merge)),
                    ) {
                        (None, None) => {
                            fresh_edges.push(from);
                            if !from_blocks.contains(&from) {
                                from_blocks.push(from);
                            }
                        }
                        (Some(&imm), Some(&last)) => {
                            let Some(before) = chaining(imm) else {
                                return Err(unsupported(offset, "selection merge is shared"));
                            };
                            if chain_last(imm) != Some(last) {
                                return Err(unsupported(offset, "selection merge is shared"));
                            }
                            if before {
                                if !chain_after.is_empty()
                                    || !plan.merge_block(imm).from_blocks.contains(&from)
                                    || chain_before.is_some_and(|existing| existing != imm)
                                {
                                    return Err(unsupported(offset, "selection merge is shared"));
                                }
                                chain_before = Some(imm);
                                descendant_edges.push(from);
                                if !from_blocks.contains(&from) {
                                    from_blocks.push(from);
                                }
                            } else {
                                if chain_before.is_some() || !chain_descends_from(imm) {
                                    return Err(unsupported(offset, "selection merge is shared"));
                                }
                                ancestor_edges.push(from);
                                if !chain_after.contains(&last) {
                                    chain_after.push(last);
                                }
                            }
                        }
                        _ => return Err(unsupported(offset, "selection merge is shared")),
                    }
                }
                Target::Merge(node) => {
                    let Some(which) = plan.loops.iter().position(|lp| lp.merge == node) else {
                        return Err(unsupported(offset, nest));
                    };
                    let Some(&(_, outermost)) = b1_outermost.iter().find(|&&(w, _)| w == which)
                    else {
                        if plan.loops[which].successors.len() > 1 {
                            return Err(unsupported(offset, "loop exit dispatch does not nest"));
                        }
                        return Err(unsupported(offset, nest));
                    };
                    if plan.retarget.contains_key(&(from, merge)) {
                        return Err(unsupported(offset, "selection merge is shared"));
                    }
                    let via_outer = b1_dispatch_via_outer.iter().any(|&(w, _)| w == which);
                    if via_outer {
                        let expected_node = plan.loops[which].merge;
                        if plan.exit_parent.get(&(from, merge)) != Some(&expected_node) {
                            return Err(unsupported(offset, "selection merge is shared"));
                        }
                        match plan.merge_block(outermost).next {
                            target if target == target_next => {
                                b1_fresh_edges.push(from);
                                if !b1_fresh_merges.contains(&outermost) {
                                    b1_fresh_merges.push(outermost);
                                }
                                if !from_merges.contains(&outermost) {
                                    from_merges.push(outermost);
                                }
                            }
                            Target::Merge(imm) => {
                                let Some(before) = chaining(imm) else {
                                    return Err(unsupported(offset, "selection merge is shared"));
                                };
                                let Some(last) = chain_last(imm) else {
                                    return Err(unsupported(offset, "selection merge is shared"));
                                };
                                if before {
                                    if !chain_after.is_empty()
                                        || chain_before.is_some_and(|existing| existing != imm)
                                    {
                                        return Err(unsupported(
                                            offset,
                                            "selection merge is shared",
                                        ));
                                    }
                                    chain_before = Some(imm);
                                    if !descendant_b1_merges.contains(&outermost) {
                                        descendant_b1_merges.push(outermost);
                                    }
                                    if !from_merges.contains(&outermost) {
                                        from_merges.push(outermost);
                                    }
                                } else {
                                    if chain_before.is_some() || !chain_descends_from(imm) {
                                        return Err(unsupported(
                                            offset,
                                            "selection merge is shared",
                                        ));
                                    }
                                    ancestor_edges.push(from);
                                    if !chain_after.contains(&last) {
                                        chain_after.push(last);
                                    }
                                }
                            }
                            _ => return Err(unsupported(offset, "selection merge is shared")),
                        }
                        continue;
                    }
                    match plan.exit_parent.get(&(from, merge)) {
                        Some(&last) if last == outermost => {
                            b1_fresh_edges.push(from);
                            if !b1_fresh_merges.contains(&outermost) {
                                b1_fresh_merges.push(outermost);
                            }
                            if !from_merges.contains(&outermost) {
                                from_merges.push(outermost);
                            }
                        }
                        Some(&last) => {
                            let imm = match plan.merge_block(outermost).next {
                                Target::Merge(next_node) => next_node,
                                _ => return Err(unsupported(offset, "selection merge is shared")),
                            };
                            let Some(before) = chaining(imm) else {
                                return Err(unsupported(offset, "selection merge is shared"));
                            };
                            if chain_last(imm) != Some(last) {
                                return Err(unsupported(offset, "selection merge is shared"));
                            }
                            if before {
                                if !chain_after.is_empty()
                                    || chain_before.is_some_and(|existing| existing != imm)
                                {
                                    return Err(unsupported(offset, "selection merge is shared"));
                                }
                                chain_before = Some(imm);
                                if !descendant_b1_merges.contains(&outermost) {
                                    descendant_b1_merges.push(outermost);
                                }
                                if !from_merges.contains(&outermost) {
                                    from_merges.push(outermost);
                                }
                            } else {
                                if chain_before.is_some() || !chain_descends_from(imm) {
                                    return Err(unsupported(offset, "selection merge is shared"));
                                }
                                ancestor_edges.push(from);
                                if !chain_after.contains(&last) {
                                    chain_after.push(last);
                                }
                            }
                        }
                        None => return Err(unsupported(offset, "selection merge is shared")),
                    }
                }
                _ => return Err(unsupported(offset, nest)),
            }
        }
    }
    if from_blocks.is_empty() && from_merges.is_empty() && chain_after.is_empty() {
        return Err(unsupported(offset, nest));
    }
    for &last in &chain_after {
        if !from_merges.contains(&last) {
            from_merges.push(last);
        }
    }
    from_merges.sort_unstable();
    from_merges.dedup();
    for existing in &plan.merges {
        if !existing.selection_x || existing.after != merge {
            continue;
        }
        if Some(existing.node) == chain_before {
            let shared_block = existing
                .from_blocks
                .iter()
                .any(|from| from_blocks.contains(from) && !descendant_edges.contains(from));
            let shared_inner = existing
                .from_merges
                .iter()
                .any(|inner| from_merges.contains(inner) && !descendant_b1_merges.contains(inner));
            if shared_block || shared_inner {
                return Err(unsupported(offset, "selection merge is shared"));
            }
            continue;
        }
        if chain_after.contains(&existing.node) {
            if existing
                .from_blocks
                .iter()
                .any(|from| from_blocks.contains(from))
                || existing
                    .from_merges
                    .iter()
                    .any(|inner| from_merges.contains(inner))
            {
                return Err(unsupported(offset, "selection merge is shared"));
            }
            continue;
        }
        if existing
            .from_blocks
            .iter()
            .any(|from| from_blocks.contains(from))
            || existing
                .from_merges
                .iter()
                .any(|inner| from_merges.contains(inner))
        {
            return Err(unsupported(offset, "selection merge is shared"));
        }
    }
    let region_blocks: Vec<usize> = (0..n).filter(|&b| region[b]).collect();
    let node = plan.label_count();
    plan.merges.push(MergeBlock {
        // No loop owns this merge; `selection_header` names its header.
        which: usize::MAX,
        node,
        after: merge,
        // Unused when `to_return` (the merge returns): there is no
        // block after the virtual exit to branch on to.
        next: if to_return {
            Target::Block(0)
        } else {
            match chain_before {
                Some(imm) => Target::Merge(imm),
                None => target_next,
            }
        },
        from_blocks: from_blocks.clone(),
        from_merges: from_merges.clone(),
        successors: Vec::new(),
        edges: Vec::new(),
        join: if to_return { None } else { Some(merge) },
        dispatch_targets: Vec::new(),
        dispatch_merge: None,
        dispatch_x: false,
        to_return,
        to_unreachable: false,
        from_dispatch: false,
        carried: Vec::new(),
        selection_x: true,
        selection_header: Some(header),
        selection_region: region_blocks,
    });
    plan.selection[header] = Some(node);
    // In front of the virtual exit there is no real edge to retarget:
    // the end blocks have no successor to name, and `return_merge`
    // finds this merge from `from_blocks` instead. No phi names it.
    if !to_return {
        for from in fresh_edges {
            plan.retarget.insert((from, merge), node);
            plan.exit_parent.insert((from, merge), node);
        }
    }
    // #375 descendant chaining: the edges this merge takes over now
    // branch to it, and it branches on to the existing merge, which
    // gains it in `from_merges` and loses those edges (its phis
    // carry them through the new merge's phi). The merge's own phis
    // still name the chain's last merge, unchanged.
    for &from in &descendant_edges {
        plan.retarget.insert((from, merge), node);
    }
    if let Some(imm) = chain_before
        && let Some(existing) = plan.merges.iter_mut().find(|existing| existing.node == imm)
    {
        existing
            .from_blocks
            .retain(|from| !descendant_edges.contains(from));
        existing
            .from_merges
            .retain(|inner| !descendant_b1_merges.contains(inner));
        if !existing.from_merges.contains(&node) {
            existing.from_merges.push(node);
        }
        existing.from_merges.sort_unstable();
        existing.from_merges.dedup();
    }
    // #375 ancestor chaining: this merge goes after the existing
    // chain, so phis in the merge name it for the chained edges.
    for from in ancestor_edges {
        plan.exit_parent.insert((from, merge), node);
    }
    for &last in &chain_after {
        if let Some(existing) = plan
            .merges
            .iter_mut()
            .find(|existing| existing.node == last)
        {
            existing.next = Target::Merge(node);
        }
    }
    // B1 (#368): the outermost loop merge of each freshly chained
    // exit now branches to the selection merge instead of straight
    // to the merge, so phis in the merge name the selection merge
    // for those edges too. The loop exits themselves still branch
    // to their loop merge (the `exit` retargeting is unchanged). A
    // B1 loop merge taken over from an ancestor selection merge
    // (#375) instead branches to the new merge, which branches on
    // to that ancestor merge; its edges keep naming the chain's
    // last merge.
    for from in b1_fresh_edges {
        plan.exit_parent.insert((from, merge), node);
    }
    for &inner in b1_fresh_merges.iter().chain(&descendant_b1_merges) {
        if let Some(merge_block) = plan.merges.iter_mut().find(|merge| merge.node == inner) {
            merge_block.next = Target::Merge(node);
        }
    }
    Ok(())
}

/// Verify that every synthetic `selection_x` merge is disjoint from
/// non-exempt selection-DAG ladders. A ladder wholly contained inside
/// `merge.selection_region` (#434) — directly, inside an ordinary or
/// synthetic loop in the region, 0-exit, or exiting to `merge.node`
/// (when `!merge.to_return && !merge.to_unreachable`) — is exempt; for
/// a `to_unreachable` merge (#81), exits to its enclosing loop's continue
/// or merge target are also allowed.
pub(super) fn check_selection_merges(plan: &Plan, blocks: &[Block]) -> Result<(), ShaderError> {
    let n = blocks.len();
    for merge in &plan.merges {
        let Some(header) = merge.selection_header else {
            continue;
        };
        let offset = blocks[header].offset;
        let no_after = merge.to_return || merge.to_unreachable;
        let outer_loop = merge
            .to_unreachable
            .then(|| plan.enclosing[header].last().map(|&l| &plan.loops[l]))
            .flatten();
        let in_step =
            |block: usize| plan.in_ladder[block].is_some() || plan.ladder_at[block].is_some();
        let mut in_region = vec![false; n];
        for &b in &merge.selection_region {
            in_region[b] = true;
        }
        fn loop_in_region_rec(
            plan: &Plan,
            n: usize,
            header: usize,
            after: usize,
            no_after: bool,
            in_region: &[bool],
            which: usize,
        ) -> bool {
            let lp = &plan.loops[which];
            in_region[lp.header]
                && lp
                    .body
                    .iter()
                    .enumerate()
                    .all(|(b, &in_body)| !in_body || in_region[b])
                && if !lp.synthetic {
                    lp.merge < n && in_region[lp.merge]
                } else if lp.successors.len() == 1 {
                    in_region[lp.after] || (!no_after && lp.after == after)
                } else {
                    let lp_merge = plan.merge_block(lp.merge);
                    lp.successors
                        .iter()
                        .all(|&s| in_region[s] || (!no_after && s == after))
                        && match lp_merge.join {
                            None => {
                                no_after
                                    || (lp_merge.to_unreachable
                                        && !lp_merge.to_return
                                        && plan.enclosing[lp.header]
                                            .iter()
                                            .rev()
                                            .find(|&&l| l != which)
                                            .copied()
                                            .is_some_and(|outer| {
                                                !plan.loops[outer].body[header]
                                                    && loop_in_region_rec(
                                                        plan, n, header, after, no_after,
                                                        in_region, outer,
                                                    )
                                            }))
                            }
                            Some(j) => (j < n && in_region[j]) || (!no_after && j == after),
                        }
                }
        }
        let loop_in_region = |which: usize| -> bool {
            loop_in_region_rec(plan, n, header, merge.after, no_after, &in_region, which)
        };
        let sel_x_in_region = |node: usize| -> bool {
            (!no_after && node == merge.node) || {
                let mb = plan.merge_block(node);
                mb.selection_x
                    && !mb.to_return
                    && !mb.to_unreachable
                    && mb.selection_header.is_some_and(|h| in_region[h])
                    && mb.selection_region.iter().all(|&b| in_region[b])
            }
        };
        let exempt: Vec<bool> = plan
            .ladders
            .iter()
            .map(|ladder| {
                in_region[ladder.entry]
                    && ladder
                        .blocks
                        .iter()
                        .enumerate()
                        .all(|(b, &in_ladder)| !in_ladder || in_region[b])
                    && ladder.steps.iter().all(|step| match *step {
                        LadderStep::Block(b) => in_region[b],
                        LadderStep::Loop(c) => {
                            let lp = &plan.loops[c];
                            loop_in_region(c)
                                && (!lp.synthetic
                                    || (lp.successors.len() == 1 && in_region[lp.after])
                                    // A multi-exit loop whose successors and
                                    // their join all lie in the region keeps
                                    // its dispatch inside the selection.
                                    || (plan.loop_dispatch_in_selection
                                        && lp.successors.len() > 1
                                        && lp.successors.iter().all(|&s| in_region[s])
                                        && plan
                                            .merge_block(lp.merge)
                                            .join
                                            .is_some_and(|j| j < n && in_region[j]))
                                    || (lp.synthetic
                                        && lp.successors.len() > 1
                                        && {
                                            let mb = plan.merge_block(lp.merge);
                                            mb.join.is_none()
                                                && mb.to_unreachable
                                                && !mb.to_return
                                        }
                                        && plan.enclosing[lp.header]
                                            .iter()
                                            .rev()
                                            .find(|&&l| l != c)
                                            .copied()
                                            .is_some_and(|outer| {
                                                !plan.loops[outer].body[header]
                                                    && loop_in_region(outer)
                                            })))
                        }
                        LadderStep::Return(_) => true,
                    })
                    && ladder.exits.iter().all(|exit| match *exit {
                        Target::Block(b) => {
                            (b < n && in_region[b])
                                || (merge.to_unreachable
                                    && outer_loop.is_some_and(|ol| !ol.synthetic && ol.merge == b))
                        }
                        Target::Continue(c) => {
                            loop_in_region(c)
                                || (merge.to_unreachable
                                    && plan.enclosing[header].last() == Some(&c))
                        }
                        Target::Merge(node) => {
                            plan.loops.iter().enumerate().any(|(w, lp)| {
                                lp.synthetic && lp.merge == node && loop_in_region(w)
                            }) || (merge.to_unreachable
                                && outer_loop.is_some_and(|ol| ol.synthetic && ol.merge == node))
                                || sel_x_in_region(node)
                        }
                    })
            })
            .collect();
        let in_loop_step = plan.ladders.iter().zip(&exempt).any(|(ladder, &exempt)| {
            !exempt
                && ladder.steps.iter().any(|step| match step {
                    LadderStep::Loop(c) => {
                        let lp = &plan.loops[*c];
                        let inside = lp.body[header]
                            && ((merge.to_unreachable
                                && merge.selection_region.iter().all(|&b| lp.body[b]))
                                || (!no_after
                                    && merge.after < n
                                    && lp.body[merge.after]
                                    && merge.selection_region.iter().all(|&b| lp.body[b])));
                        (!no_after && lp.merge == merge.after)
                            || (lp.body[header] && !inside)
                            || (!lp.body[header]
                                && merge.selection_region.iter().any(|&b| lp.body[b]))
                    }
                    LadderStep::Block(_) | LadderStep::Return(_) => false,
                })
        });
        if plan.selection[header].is_none()
            || in_step(header)
            // In front of the virtual exit `after` is not a block, so
            // it cannot be a ladder step. A merge that is a ladder
            // entry (`ladder_at[after]`, not `in_ladder[after]`) is
            // emitted at its normal label after the synthetic merge.
            || (merge.after < n && plan.in_ladder[merge.after].is_some())
            || merge.selection_region.iter().any(|&b| {
                in_step(b)
                    && !plan
                        .ladders
                        .iter()
                        .zip(&exempt)
                        .any(|(ladder, &exempt)| exempt && ladder.blocks[b])
            })
            || merge.from_blocks.iter().any(|&b| {
                in_step(b)
                    && (no_after
                        || !plan.ladders.iter().zip(&exempt).any(|(l, &ex)| {
                            ex && l.blocks[b]
                                && l.exits.as_slice() == [Target::Merge(merge.node)]
                        }))
            })
            || in_loop_step
        {
            return Err(unsupported(offset, "selection merge is a ladder step"));
        }
    }
    Ok(())
}
