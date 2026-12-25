use std::collections::VecDeque;

use super::*;

#[derive(Clone, Copy)]
struct LadderCaps {
    extended_exits: bool,
    synthetic_single_exit_loops: bool,
    synthetic_multi_exit_loops: bool,
}

pub(super) fn is_allowed_synthetic_loop(plan: &Plan, which: usize) -> bool {
    let lp = &plan.loops[which];
    lp.synthetic
        && lp.successors.len() == 1
        && lp.merge >= plan.enclosing.len()
        && !plan
            .immediate_outer_loop(which)
            .is_some_and(|outer_idx| !plan.loops[outer_idx].body[lp.after])
        && plan
            .merges
            .iter()
            .any(|m| m.node == lp.merge && m.next == Target::Block(lp.after))
}

pub(super) fn is_allowed_multi_exit_ladder_loop(
    plan: &Plan,
    blocks: &[Block],
    which: usize,
    scope_loop: Option<usize>,
) -> bool {
    let n = blocks.len();
    let lp = &plan.loops[which];
    if !lp.synthetic || lp.successors.len() <= 1 || lp.merge < n {
        return false;
    }
    if plan.immediate_outer_loop(which).is_some_and(|outer_idx| {
        let outer = &plan.loops[outer_idx];
        lp.successors.contains(&outer.header) || lp.successors.iter().any(|&s| !outer.body[s])
    }) {
        return false;
    }
    let mb = plan.merge_block(lp.merge);
    let in_scope_unreachable = mb.join.is_none()
        && mb.to_unreachable
        && !mb.to_return
        && scope_loop.is_some()
        && plan.enclosing[lp.header]
            .iter()
            .rev()
            .find(|&&l| l != which)
            .copied()
            == scope_loop;
    if !(mb.join.is_some_and(|j| j < n)
        || (mb.join.is_none() && scope_loop.is_none())
        || in_scope_unreachable)
    {
        return false;
    }
    for &succ in &lp.successors {
        if Some(succ) == mb.join {
            continue;
        }
        if blocks[succ]
            .preds
            .iter()
            .any(|&pred| !lp.body[pred] && !plan.block_dominates(succ, pred))
        {
            return false;
        }
    }
    if plan
        .merges
        .iter()
        .any(|m| m.selection_x && m.from_merges.contains(&lp.merge))
    {
        return false;
    }
    let scope_depth = scope_loop.map_or(0, |l| plan.enclosing[plan.loops[l].header].len());
    for &succ in &lp.successors {
        if Some(succ) == mb.join {
            continue;
        }
        let enc = &plan.enclosing[succ];
        let in_scope = enc.last().copied() == scope_loop;
        let is_child_header = plan.loops.iter().any(|other| {
            other.header == succ
                && match scope_loop {
                    None => enc.len() == 1,
                    Some(l) => enc.len() == scope_depth + 1 && enc[scope_depth - 1] == l,
                }
        });
        if !in_scope && !is_child_header {
            return false;
        }
    }
    let arms = plan.loop_dispatch_arms(which);
    for (b, &in_arm) in arms.iter().enumerate() {
        if !in_arm {
            continue;
        }
        if let Some(l_idx) = plan.in_ladder[b]
            && !arms[plan.ladders[l_idx].entry]
        {
            return false;
        }
        if let Some(j) = mb.join
            && let Some(&m) = plan.retarget.get(&(b, j))
        {
            let sel = plan.merge_block(m);
            if sel.selection_x && sel.selection_header.is_some_and(|h| !arms[h]) {
                return false;
            }
        }
    }
    true
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScopeTarget {
    Unit(LadderStep),
    Exit(Target),
}

// Build structured acyclic selection-DAG ladders in each scope (top-level
// and each loop body) for any branch that could not take a plain
// `OpSelectionMerge`.
pub(super) fn plan_ladders_and_selections(
    plan: &mut Plan,
    blocks: &[Block],
    idom: &[usize],
    pdom: &[usize],
    dominates: &dyn Fn(usize, usize) -> bool,
    deferred_headers: &[bool],
) -> Result<(), ShaderError> {
    let n = blocks.len();
    let scope_count = 1 + plan.loops.len();
    let tiers = [
        LadderCaps {
            extended_exits: false,
            synthetic_single_exit_loops: false,
            synthetic_multi_exit_loops: false,
        },
        LadderCaps {
            extended_exits: true,
            synthetic_single_exit_loops: false,
            synthetic_multi_exit_loops: false,
        },
        LadderCaps {
            extended_exits: true,
            synthetic_single_exit_loops: true,
            synthetic_multi_exit_loops: false,
        },
        LadderCaps {
            extended_exits: true,
            synthetic_single_exit_loops: true,
            synthetic_multi_exit_loops: true,
        },
    ];
    for scope_idx in 0..scope_count {
        let scope_loop = (scope_idx > 0).then(|| scope_idx - 1);
        // #355: when the ladder pass refuses one branch because every
        // ladder entry would have to step through a synthetic loop,
        // give exactly that branch a synthetic merge in front of its
        // shared post-dominator and try the ladders again; a branch
        // the synthetic merge cannot stand for is refused by its
        // precise name there. Trying ladders first (Tier 0), and
        // enabling extended exits / single-exit synthetic loop steps
        // only when Tier 0 hits "selection merge is shared" (#435),
        // keeps every previously accepted module word for word.
        let snap = (
            plan.selection.clone(),
            plan.merges.clone(),
            plan.retarget.clone(),
            plan.exit_parent.clone(),
            plan.ladders.len(),
            plan.ladder_at.clone(),
            plan.in_ladder.clone(),
            plan.header_body.clone(),
        );
        let mut tier_ok = false;
        for (tier_idx, &caps) in tiers.iter().enumerate() {
            if tier_idx > 0 {
                plan.selection = snap.0.clone();
                plan.merges = snap.1.clone();
                plan.retarget = snap.2.clone();
                plan.exit_parent = snap.3.clone();
                plan.ladders.truncate(snap.4);
                plan.ladder_at = snap.5.clone();
                plan.in_ladder = snap.6.clone();
                plan.header_body = snap.7.clone();
            }
            if let Some(l) = scope_loop {
                let h = plan.loops[l].header;
                if deferred_headers[h] {
                    plan.header_body[h] = Some(plan.label_count());
                }
            }
            let res: Result<Vec<Ladder>, ShaderError> = loop {
                match find_ladders_in_scope(
                    plan,
                    blocks,
                    &idom,
                    &pdom,
                    &dominates,
                    scope_loop,
                    caps,
                    deferred_headers,
                ) {
                    Ok(ladders) => break Ok(ladders),
                    Err((
                        error @ ShaderError::Unsupported {
                            what: "unstructured acyclic selection",
                            ..
                        },
                        unladderable,
                    )) if !unladderable.is_empty() => {
                        let enclosing_header = scope_loop.map(|l| plan.loops[l].header);
                        let fallback = unladderable[0];
                        if plan.selection[fallback].is_some() {
                            break Err(error);
                        }
                        if enclosing_header.is_some_and(|h| {
                            deferred_headers[h]
                                && (fallback == h
                                    || (tier_idx + 1 < tiers.len() && unladderable.contains(&h)))
                        }) {
                            let h = enclosing_header.expect("deferred enclosing header");
                            break Err(unsupported(blocks[h].offset, "selection in a loop header"));
                        }
                        let non_header: Vec<usize> = unladderable
                            .iter()
                            .copied()
                            .filter(|&u| Some(u) != enclosing_header)
                            .collect();
                        let Some(&non_header_fallback) = non_header.first() else {
                            let h = enclosing_header.expect("header in unladderable");
                            break Err(unsupported(blocks[h].offset, "selection in a loop header"));
                        };
                        // Innermost-first (#375 round 1): allocate the
                        // deepest failing header in this scope, not
                        // necessarily the refused one.
                        let candidates = caps.extended_exits.then_some(non_header.as_slice());
                        let header = deepest_failing_selection(
                            plan,
                            blocks,
                            &pdom,
                            scope_loop,
                            non_header_fallback,
                            candidates,
                            deferred_headers,
                        );
                        if Some(header) == enclosing_header {
                            break Err(unsupported(
                                blocks[header].offset,
                                "selection in a loop header",
                            ));
                        }
                        if plan.selection[header].is_some() {
                            break Err(error);
                        }
                        if let Err(err) =
                            allocate_selection_merge(plan, blocks, &pdom, &dominates, header)
                        {
                            if enclosing_header
                                .is_some_and(|h| deferred_headers[h] && unladderable.contains(&h))
                            {
                                let h = enclosing_header.expect("deferred enclosing header");
                                break Err(unsupported(
                                    blocks[h].offset,
                                    "selection in a loop header",
                                ));
                            }
                            break Err(err);
                        }
                    }
                    Err((error, _)) => break Err(error),
                }
            };
            let scope_ladders = match res {
                Ok(ladders) => ladders,
                Err(ShaderError::Unsupported {
                    what: "selection merge is shared" | "selection in a loop header",
                    ..
                }) if tier_idx + 1 < tiers.len() => continue,
                Err(error) => return Err(error),
            };
            for ladder in scope_ladders {
                let l_idx = plan.ladders.len();
                plan.ladder_at[ladder.entry] = Some(l_idx);
                plan.selection[ladder.entry] = None;
                for &step in &ladder.steps {
                    match step {
                        LadderStep::Block(b) => {
                            plan.in_ladder[b] = Some(l_idx);
                            plan.selection[b] = None;
                        }
                        LadderStep::Loop(c) => {
                            let merge = plan.loops[c].merge;
                            if merge < n {
                                plan.in_ladder[merge] = Some(l_idx);
                                plan.selection[merge] = None;
                            }
                        }
                        LadderStep::Return(_) => {}
                    }
                }
                plan.ladders.push(ladder);
            }
            if let Some(l) = scope_loop {
                let h = plan.loops[l].header;
                if deferred_headers[h] && plan.ladder_at[h].is_none() {
                    return Err(unsupported(blocks[h].offset, "selection in a loop header"));
                }
            }
            if tier_idx > 0
                && tier_idx + 1 < tiers.len()
                && let Err(ShaderError::Unsupported {
                    what: "selection merge is a ladder step",
                    ..
                }) = check_selection_merges(plan, blocks)
            {
                continue;
            }
            tier_ok = true;
            break;
        }
        assert!(tier_ok, "tier loop either succeeds or returns");
    }

    // Scope cross-latch continues outside ladders (#164): keep the fail-closed
    // refusal whenever a cross latch sits inside a ladder or inside a
    // `LadderStep::Loop`.
    for (&(latch, outer_header), _) in &plan.cross_back {
        let in_any_ladder = plan.in_ladder[latch].is_some()
            || plan.ladder_at[latch].is_some()
            || plan.ladders.iter().any(|ladder| {
                ladder.steps.iter().any(|step| {
                    matches!(*step, LadderStep::Loop(c) if plan.loop_step_owns_block(c, latch))
                })
            });
        if in_any_ladder {
            return Err(unsupported(
                blocks[outer_header].offset,
                "loop continue from nested loop",
            ));
        }
    }

    // Scope escaping inner-loop exits outside ladders (#188, mirroring #164):
    // refuse fail-closed when an inner loop with a successor outside its
    // immediate outer loop sits inside a ladder or inside a `LadderStep::Loop`.
    for (inner_idx, inner_lp) in plan.loops.iter().enumerate() {
        let Some(outer_idx) = plan.immediate_outer_loop(inner_idx) else {
            continue;
        };
        let outer_lp = &plan.loops[outer_idx];
        if !inner_lp.successors.iter().any(|&s| !outer_lp.body[s]) {
            continue;
        }
        let in_any_ladder = (0..n).any(|b| {
            inner_lp.body[b]
                && (plan.in_ladder[b].is_some()
                    || plan.ladder_at[b].is_some()
                    || plan.ladders.iter().any(|ladder| {
                        ladder.steps.iter().any(|step| {
                            matches!(*step, LadderStep::Loop(c) if plan.loop_step_owns_block(c, b))
                        })
                    }))
        });
        if in_any_ladder {
            return Err(unsupported(
                blocks[outer_lp.header].offset,
                "loop exit owned by a nested loop",
            ));
        }
    }

    for ladder in &plan.ladders {
        for &exit in &ladder.exits {
            if let Target::Block(ex) = exit
                && let Some(outer_idx) = plan.in_ladder[ex]
                && !plan.enclosing[ladder.entry]
                    .iter()
                    .any(|&c| !plan.loops[c].synthetic && plan.loops[c].merge == ex)
            {
                let arm_exit_to_outer_join =
                    plan.ladders[outer_idx]
                        .steps
                        .iter()
                        .any(|step| match *step {
                            LadderStep::Loop(c) => {
                                let lpc = &plan.loops[c];
                                lpc.synthetic
                                    && lpc.successors.len() > 1
                                    && plan.merge_block(lpc.merge).join == Some(ex)
                                    && plan.block_in_loop_dispatch_arms(c, ladder.entry)
                            }
                            LadderStep::Block(_) | LadderStep::Return(_) => false,
                        });
                return Err(unsupported(
                    blocks[ladder.entry].offset,
                    if arm_exit_to_outer_join {
                        "loop exit dispatch does not nest"
                    } else {
                        "unstructured acyclic selection"
                    },
                ));
            }
        }
    }

    for ladder in &plan.ladders {
        for &exit in &ladder.exits {
            if let Target::Merge(mid) = exit
                && plan
                    .merges
                    .iter()
                    .any(|merge| merge.node == mid && merge.successors.len() > 1)
                && (ladder.exits.len() > 2
                    || ladder.steps.iter().any(|step| match *step {
                        LadderStep::Loop(c) => {
                            let lpc = &plan.loops[c];
                            (0..n).any(|b| {
                                lpc.body[b]
                                    && b != lpc.merge
                                    && blocks[b]
                                        .exit
                                        .successors()
                                        .into_iter()
                                        .any(|s| plan.target(b, s) == Target::Merge(mid))
                            })
                        }
                        LadderStep::Block(_) | LadderStep::Return(_) => false,
                    }))
            {
                return Err(unsupported(
                    blocks[ladder.entry].offset,
                    "loop exit dispatch does not nest",
                ));
            }
        }
        check_ladder_loop_steps(plan, blocks, ladder)?;
    }

    check_selection_merges(plan, blocks)?;
    Ok(())
}

fn find_ladders_in_scope(
    plan: &Plan,
    blocks: &[Block],
    idom: &[usize],
    pdom: &[usize],
    dominates: &dyn Fn(usize, usize) -> bool,
    scope_loop: Option<usize>,
    caps: LadderCaps,
    deferred_headers: &[bool],
) -> Result<Vec<Ladder>, (ShaderError, Vec<usize>)> {
    let n = blocks.len();
    let enclosing_header = scope_loop.map(|l| plan.loops[l].header);
    let enclosing_merge = scope_loop.map(|l| plan.loops[l].merge);

    // Immediate child loops of `scope_loop`, indexed by header block.
    let scope_depth = scope_loop.map_or(0, |l| plan.enclosing[plan.loops[l].header].len());
    let mut child_loop_by_header = vec![None; n];
    for (c, lp) in plan.loops.iter().enumerate() {
        let enc = &plan.enclosing[lp.header];
        let is_child = match scope_loop {
            None => enc.len() == 1,
            Some(l) => enc.len() == scope_depth + 1 && enc[scope_depth - 1] == l,
        };
        if is_child {
            child_loop_by_header[lp.header] = Some(c);
        }
    }

    let in_scope_block = |b: usize| -> bool {
        plan.enclosing[b].last().copied() == scope_loop && Some(b) != enclosing_header
    };

    let classify = |from: usize, to: usize| -> Option<ScopeTarget> {
        match plan.target(from, to) {
            Target::Continue(l) => {
                if Some(l) == scope_loop {
                    Some(ScopeTarget::Exit(Target::Continue(l)))
                } else {
                    None
                }
            }
            Target::Merge(m) => {
                // An edge that leaves a synthetic scope loop branches to
                // its synthetic merge, which stands in for the loop's
                // merge as a ladder exit (as an ordinary loop's merge block
                // does). A merge of any other loop is the exit of a step
                // loop, never of this scope.
                if Some(m) == enclosing_merge {
                    Some(ScopeTarget::Exit(Target::Merge(m)))
                } else {
                    None
                }
            }
            Target::Block(s) => {
                if Some(s) == enclosing_merge {
                    Some(ScopeTarget::Exit(Target::Block(s)))
                } else if let Some(c) = child_loop_by_header[s] {
                    Some(ScopeTarget::Unit(LadderStep::Loop(c)))
                } else if in_scope_block(s) {
                    Some(ScopeTarget::Unit(LadderStep::Block(s)))
                } else {
                    None
                }
            }
        }
    };

    let unit_entry = |u: LadderStep| match u {
        LadderStep::Block(b) | LadderStep::Return(b) => b,
        LadderStep::Loop(c) => plan.loops[c].header,
    };
    let unit_exit_block = |u: LadderStep| match u {
        LadderStep::Block(b) | LadderStep::Return(b) => b,
        // A synthetic merge is not a block; its real successor stands in,
        // and a ladder that would step to such a loop is abandoned below.
        LadderStep::Loop(c) if plan.loops[c].synthetic => plan.loops[c].after,
        LadderStep::Loop(c) => plan.loops[c].merge,
    };
    let is_bare_end = |b: usize| {
        blocks[b].exit == Exit::End
            && blocks[b].phis.is_empty()
            && blocks[b]
                .insts
                .iter()
                .all(|inst| inst.name().starts_with("s_endpgm"))
    };

    // Find all branch blocks in this scope that failed standard selection planning.
    let failing = failing_selections(plan, blocks, scope_loop, deferred_headers);
    if failing.is_empty() {
        return Ok(Vec::new());
    }
    // A synthetic scope loop is allowed: its steps stay in the body and an
    // exit that leaves it names the synthetic merge (see `classify`), as an
    // ordinary loop's ladder names its merge or continue block. The checks
    // after this call refuse a ladder that steps through a synthetic loop
    // or exits to a multi-exit loop's dispatch merge.

    let allow_synthetic_loop = |c: usize| {
        let lp = &plan.loops[c];
        if lp.successors.len() <= 1 {
            caps.synthetic_single_exit_loops && is_allowed_synthetic_loop(plan, c)
        } else {
            caps.synthetic_multi_exit_loops
                && is_allowed_multi_exit_ladder_loop(plan, blocks, c, scope_loop)
        }
    };

    let is_valid_scope_merge = |m: usize| -> bool {
        m < n
            && Some(m) != enclosing_merge
            && (in_scope_block(m) || child_loop_by_header[m].is_some())
    };

    let build_region = |entry: usize,
                        merge: Option<usize>,
                        target_b: usize,
                        allow_bare_returns: bool|
     -> Option<Ladder> {
        let mut units = Vec::new();
        let mut seen_block = vec![false; n];
        let mut seen_return = vec![false; n];
        let mut seen_loop = vec![false; plan.loops.len()];
        let mut exits = Vec::new();
        let mut queue = VecDeque::new();
        seen_block[entry] = true;
        queue.push_back(LadderStep::Block(entry));

        let push_target = |target: ScopeTarget,
                           seen_block: &mut [bool],
                           seen_return: &mut [bool],
                           seen_loop: &mut [bool],
                           exits: &mut Vec<Target>,
                           units: &mut Vec<LadderStep>,
                           queue: &mut VecDeque<LadderStep>|
         -> Option<()> {
            match target {
                ScopeTarget::Exit(t) => {
                    if merge.is_some() {
                        return None;
                    }
                    if !exits.contains(&t) {
                        exits.push(t);
                    }
                }
                ScopeTarget::Unit(next_u) => {
                    let next_entry = unit_entry(next_u);
                    if !dominates(entry, next_entry) {
                        if allow_bare_returns
                            && let LadderStep::Block(nb) = next_u
                            && is_bare_end(nb)
                        {
                            if !seen_return[nb] {
                                seen_return[nb] = true;
                                units.push(LadderStep::Return(nb));
                            }
                            return Some(());
                        }
                        return None;
                    }
                    match next_u {
                        LadderStep::Block(nb) => {
                            if !seen_block[nb] {
                                seen_block[nb] = true;
                                queue.push_back(next_u);
                            }
                        }
                        LadderStep::Loop(c) => {
                            if plan.loops[c].synthetic && !allow_synthetic_loop(c) {
                                return None;
                            }
                            if !seen_loop[c] {
                                seen_loop[c] = true;
                                if !plan.loops[c].synthetic {
                                    let lm = plan.loops[c].merge;
                                    if merge == Some(lm) {
                                        return None;
                                    }
                                    seen_block[lm] = true;
                                }
                                queue.push_back(next_u);
                            }
                        }
                        LadderStep::Return(_) => {}
                    }
                }
            }
            Some(())
        };

        while let Some(u) = queue.pop_front() {
            if u != LadderStep::Block(entry) {
                units.push(u);
            }
            if let LadderStep::Loop(c) = u
                && plan.loops[c].synthetic
            {
                let lp = &plan.loops[c];
                let after_opt = if lp.successors.len() > 1 {
                    plan.merge_block(lp.merge).join
                } else {
                    Some(lp.after)
                };
                let Some(after) = after_opt else {
                    continue;
                };
                if merge == Some(after) {
                    let exit_target = Target::Block(after);
                    if !exits.contains(&exit_target) {
                        if !exits.is_empty() {
                            return None;
                        }
                        exits.push(exit_target);
                    }
                    continue;
                }
                let target = if Some(after) == enclosing_merge {
                    ScopeTarget::Exit(Target::Block(after))
                } else if let Some(c2) = child_loop_by_header[after] {
                    ScopeTarget::Unit(LadderStep::Loop(c2))
                } else if in_scope_block(after) {
                    ScopeTarget::Unit(LadderStep::Block(after))
                } else {
                    return None;
                };
                push_target(
                    target,
                    &mut seen_block,
                    &mut seen_return,
                    &mut seen_loop,
                    &mut exits,
                    &mut units,
                    &mut queue,
                )?;
                continue;
            }
            let out_block = unit_exit_block(u);
            for succ in blocks[out_block].exit.successors() {
                if let Some(m) = merge
                    && plan.target(out_block, succ) == Target::Block(m)
                {
                    let exit_target = match plan.retarget.get(&(out_block, m)) {
                        Some(&x) => Target::Merge(x),
                        None => Target::Block(m),
                    };
                    if !exits.contains(&exit_target) {
                        if !exits.is_empty() {
                            return None;
                        }
                        exits.push(exit_target);
                    }
                    continue;
                }
                let target = classify(out_block, succ)?;
                push_target(
                    target,
                    &mut seen_block,
                    &mut seen_return,
                    &mut seen_loop,
                    &mut exits,
                    &mut units,
                    &mut queue,
                )?;
            }
        }
        if !seen_block[target_b] {
            return None;
        }
        if units.is_empty() {
            return None;
        }

        // Topologically sort `units`, placing `Exit::End` units last when
        // `exits` is empty (so non-End steps precede all End steps).
        let is_end_unit = |u: LadderStep| match u {
            LadderStep::Block(b) => blocks[b].exit == Exit::End,
            LadderStep::Loop(c) if plan.loops[c].synthetic => {
                plan.loops[c].successors.len() > 1
                    && plan.merge_block(plan.loops[c].merge).join.is_none()
            }
            LadderStep::Loop(c) => blocks[plan.loops[c].merge].exit == Exit::End,
            LadderStep::Return(_) => true,
        };
        let k = units.len();
        let mut unit_idx_by_block = HashMap::new();
        for (i, &u) in units.iter().enumerate() {
            unit_idx_by_block.insert(unit_entry(u), i);
        }
        let mut adj = vec![Vec::new(); k];
        let mut indeg = vec![0usize; k];
        for (i, &u) in units.iter().enumerate() {
            if matches!(u, LadderStep::Return(_)) {
                continue;
            }
            if let LadderStep::Loop(c) = u
                && plan.loops[c].synthetic
            {
                let lp = &plan.loops[c];
                let after_opt = if lp.successors.len() > 1 {
                    plan.merge_block(lp.merge).join
                } else {
                    Some(lp.after)
                };
                if let Some(after) = after_opt
                    && merge != Some(after)
                    && let Some(&j) = unit_idx_by_block.get(&after)
                    && !adj[i].contains(&j)
                {
                    adj[i].push(j);
                    indeg[j] += 1;
                }
                continue;
            }
            let out_block = unit_exit_block(u);
            for succ in blocks[out_block].exit.successors() {
                if let Some(m) = merge
                    && plan.target(out_block, succ) == Target::Block(m)
                {
                    continue;
                }
                if let Some(ScopeTarget::Unit(next_u)) = classify(out_block, succ)
                    && let Some(&j) = unit_idx_by_block.get(&unit_entry(next_u))
                    && !adj[i].contains(&j)
                {
                    adj[i].push(j);
                    indeg[j] += 1;
                }
            }
        }
        let mut ready: Vec<usize> = (0..k).filter(|&i| indeg[i] == 0).collect();
        let mut steps = Vec::with_capacity(k);
        while !ready.is_empty() {
            // Prefer non-End units first, then preserve `units` (BFS) order.
            let pos = ready
                .iter()
                .position(|&i| !is_end_unit(units[i]))
                .unwrap_or(0);
            let i = ready.remove(pos);
            steps.push(units[i]);
            for &j in &adj[i] {
                indeg[j] -= 1;
                if indeg[j] == 0 {
                    ready.push(j);
                }
            }
        }
        if steps.len() != k {
            return None;
        }

        let mut region_blocks = vec![false; n];
        region_blocks[entry] = true;
        for &u in &steps {
            match u {
                LadderStep::Block(b) => region_blocks[b] = true,
                LadderStep::Loop(c) => {
                    region_blocks[plan.loops[c].header] = true;
                    if plan.loops[c].merge < n {
                        region_blocks[plan.loops[c].merge] = true;
                    }
                }
                LadderStep::Return(_) => {}
            }
        }

        // Enforce single-entry predecessor closure: every internal step must
        // receive all outside-of-loop predecessors from inside the region.
        // Shared bare empty `Exit::End` blocks become private `LadderStep::Return`
        // steps under `extended_exits` rather than being claimed in `in_ladder`.
        loop {
            let mut replace_idx = None;
            for (idx, &step) in steps.iter().enumerate() {
                let owned_in_region = |p: usize| {
                    region_blocks[p]
                        || steps.iter().any(
                            |&u| matches!(u, LadderStep::Loop(c) if plan.loop_step_owns_block(c, p)),
                        )
                };
                match step {
                    LadderStep::Block(b) => {
                        if blocks[b].preds.iter().any(|&pred| !owned_in_region(pred)) {
                            if allow_bare_returns && is_bare_end(b) {
                                replace_idx = Some((idx, b));
                                break;
                            } else {
                                return None;
                            }
                        }
                    }
                    LadderStep::Loop(c) => {
                        let hdr = plan.loops[c].header;
                        if blocks[hdr].preds.iter().any(|&pred| !owned_in_region(pred)) {
                            return None;
                        }
                    }
                    LadderStep::Return(_) => {}
                }
            }
            if let Some((idx, b)) = replace_idx {
                steps[idx] = LadderStep::Return(b);
                region_blocks[b] = false;
            } else {
                break;
            }
        }

        Some(Ladder {
            entry,
            steps,
            exits,
            blocks: region_blocks,
        })
    };

    let mut ladders: Vec<Ladder> = Vec::new();
    let mut unladderable: Vec<usize> = Vec::new();
    for b in failing {
        if ladders.iter().any(|l| l.blocks[b]) {
            continue;
        }
        let mut cand = b;
        let mut chosen: Option<Ladder> = None;
        loop {
            let tier0_eligible = in_scope_block(cand)
                || (Some(cand) == enclosing_header
                    && deferred_headers[cand]
                    && plan.header_body[cand].is_some());
            if tier0_eligible {
                let m = pdom[cand];
                if m != cand
                    && is_valid_scope_merge(m)
                    && dominates(cand, m)
                    && !plan.exits_of(cand).contains(&m)
                    && let Some(ladder) = build_region(cand, Some(m), b, false)
                {
                    chosen = Some(ladder);
                    break;
                }
                if let Some(ladder) = build_region(cand, None, b, false) {
                    chosen = Some(ladder);
                    break;
                }
            }
            if Some(cand) == enclosing_header {
                break;
            }
            let parent = idom[cand];
            if parent == cand || parent == usize::MAX {
                break;
            }
            if Some(parent) == enclosing_header {
                if deferred_headers[parent] && plan.header_body[parent].is_some() {
                    cand = parent;
                } else {
                    break;
                }
            } else {
                cand = parent;
            }
        }
        if chosen.is_none() && caps.extended_exits {
            let mut cand = b;
            loop {
                let eligible = in_scope_block(cand)
                    || (Some(cand) == enclosing_header && plan.header_body[cand].is_some());
                if eligible {
                    // S1: 1-exit ladder without requiring `dominates(cand, m)`.
                    let mut m = pdom[cand];
                    while m < n {
                        if m != cand
                            && is_valid_scope_merge(m)
                            && !plan.exits_of(cand).contains(&m)
                            && let Some(ladder) =
                                build_region(cand, Some(m), b, caps.extended_exits)
                        {
                            chosen = Some(ladder);
                            break;
                        }
                        m = pdom[m];
                    }
                    if chosen.is_some() {
                        break;
                    }
                    // S4: continuing-join frontier when early returns poison `pdom[cand] == n`.
                    if pdom[cand] == n {
                        let mut visited = vec![false; n];
                        let mut bfs = VecDeque::new();
                        let mut non_dom_merges: Vec<usize> = Vec::new();
                        let mut frontier: Vec<usize> = Vec::new();
                        visited[cand] = true;
                        bfs.push_back(cand);
                        while let Some(u) = bfs.pop_front() {
                            if u != cand && blocks[u].exit == Exit::End {
                                continue;
                            }
                            if u != cand && pdom[u] < n {
                                frontier.push(u);
                                continue;
                            }
                            for succ in blocks[u].exit.successors() {
                                let Target::Block(s) = plan.target(u, succ) else {
                                    continue;
                                };
                                if Some(s) == enclosing_merge {
                                    continue;
                                }
                                if !dominates(cand, s) {
                                    if !is_bare_end(s)
                                        && is_valid_scope_merge(s)
                                        && !non_dom_merges.contains(&s)
                                    {
                                        non_dom_merges.push(s);
                                    }
                                    continue;
                                }
                                if let Some(c) = child_loop_by_header[s] {
                                    let lp = &plan.loops[c];
                                    if !lp.synthetic {
                                        let lm = lp.merge;
                                        if lm < n
                                            && !visited[lm]
                                            && dominates(cand, lm)
                                            && is_valid_scope_merge(lm)
                                        {
                                            visited[lm] = true;
                                            bfs.push_back(lm);
                                        }
                                    } else if allow_synthetic_loop(c) {
                                        let after_opt = if lp.successors.len() > 1 {
                                            plan.merge_block(lp.merge).join
                                        } else {
                                            Some(lp.after)
                                        };
                                        if let Some(after) = after_opt
                                            && after < n
                                            && !visited[after]
                                        {
                                            if dominates(cand, after) {
                                                if in_scope_block(after)
                                                    || child_loop_by_header[after].is_some()
                                                {
                                                    visited[after] = true;
                                                    bfs.push_back(after);
                                                }
                                            } else if is_valid_scope_merge(after)
                                                && !non_dom_merges.contains(&after)
                                            {
                                                non_dom_merges.push(after);
                                            }
                                        }
                                    }
                                    continue;
                                }
                                if in_scope_block(s) && !visited[s] {
                                    visited[s] = true;
                                    bfs.push_back(s);
                                }
                            }
                        }
                        if non_dom_merges.len() == 1 {
                            let m = non_dom_merges[0];
                            if m != cand
                                && !plan.exits_of(cand).contains(&m)
                                && let Some(ladder) =
                                    build_region(cand, Some(m), b, caps.extended_exits)
                            {
                                chosen = Some(ladder);
                                break;
                            }
                        }
                        if !frontier.is_empty() {
                            let mut m = frontier[0];
                            for &f in &frontier[1..] {
                                m = common_postdominator(pdom, m, f);
                            }
                            while m < n {
                                if m != cand
                                    && is_valid_scope_merge(m)
                                    && !plan.exits_of(cand).contains(&m)
                                    && let Some(ladder) =
                                        build_region(cand, Some(m), b, caps.extended_exits)
                                {
                                    chosen = Some(ladder);
                                    break;
                                }
                                m = pdom[m];
                            }
                            if chosen.is_some() {
                                break;
                            }
                        }
                    }
                    if let Some(ladder) = build_region(cand, None, b, caps.extended_exits) {
                        chosen = Some(ladder);
                        break;
                    }
                }
                if Some(cand) == enclosing_header {
                    break;
                }
                let parent = idom[cand];
                if parent == cand || parent == usize::MAX {
                    break;
                }
                if Some(parent) == enclosing_header {
                    if plan.header_body[parent].is_some() {
                        cand = parent;
                    } else {
                        break;
                    }
                } else {
                    cand = parent;
                }
            }
        }
        let Some(new_ladder) = chosen else {
            if !caps.extended_exits {
                return Err((
                    unsupported(blocks[b].offset, "unstructured acyclic selection"),
                    vec![b],
                ));
            }
            unladderable.push(b);
            continue;
        };
        if ladders
            .iter()
            .any(|old| old.entry != new_ladder.entry && old.blocks[new_ladder.entry])
        {
            continue;
        }
        ladders.retain(|old| !new_ladder.blocks[old.entry]);
        ladders.push(new_ladder);
    }
    unladderable.retain(|&u| !ladders.iter().any(|l| l.blocks[u]));
    if let Some(&first) = unladderable.first() {
        return Err((
            unsupported(blocks[first].offset, "unstructured acyclic selection"),
            unladderable,
        ));
    }

    Ok(ladders)
}

pub(crate) fn check_ladder_loop_steps(
    plan: &Plan,
    blocks: &[Block],
    ladder: &Ladder,
) -> Result<(), ShaderError> {
    let scope_loop = plan.enclosing[ladder.entry].last().copied();
    for &step in &ladder.steps {
        if let LadderStep::Loop(c) = step {
            let lpc = &plan.loops[c];
            if lpc.synthetic {
                let allowed = if lpc.successors.len() <= 1 {
                    is_allowed_synthetic_loop(plan, c)
                } else {
                    is_allowed_multi_exit_ladder_loop(plan, blocks, c, scope_loop)
                };
                if !allowed {
                    return Err(unsupported(
                        blocks[lpc.header].offset,
                        "loop exit not dominated by its header",
                    ));
                }
            }
            let c_join = (lpc.synthetic && lpc.successors.len() > 1)
                .then(|| plan.merge_block(lpc.merge).join)
                .flatten();
            let exit_ok = |target: usize| {
                plan.loop_step_owns_block(c, target)
                    || if !lpc.synthetic {
                        target == lpc.merge
                    } else if lpc.successors.len() == 1 {
                        target == lpc.after
                    } else {
                        c_join == Some(target)
                    }
            };
            for (d, other) in plan.loops.iter().enumerate() {
                if d != c && other.synthetic && plan.loop_step_owns_block(c, other.header) {
                    let om = plan.merge_block(other.merge);
                    let contained = other
                        .body
                        .iter()
                        .enumerate()
                        .all(|(b, &in_b)| !in_b || plan.loop_step_owns_block(c, b))
                        && other.successors.iter().all(|&succ| exit_ok(succ))
                        && (other.successors.len() <= 1 || om.join.is_none_or(exit_ok));
                    if !contained {
                        return Err(unsupported(
                            blocks[lpc.header].offset,
                            "loop exit not dominated by its header",
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

// Post-dispatch Part 1 containment check for nested synthetic loops inside
// `LadderStep::Loop(c)`.
pub(super) fn check_ladder_loops_post_dispatch(
    plan: &Plan,
    blocks: &[Block],
) -> Result<(), ShaderError> {
    let n = blocks.len();
    for ladder in &plan.ladders {
        for &step in &ladder.steps {
            let LadderStep::Loop(c) = step else {
                continue;
            };
            let lpc = &plan.loops[c];
            let multi_exit = lpc.synthetic && lpc.successors.len() > 1;
            let c_join = multi_exit
                .then(|| plan.merge_block(lpc.merge).join)
                .flatten();
            let c_x = if multi_exit {
                let lpm = plan.merge_block(lpc.merge);
                let Some(Target::Merge(x)) = lpm.dispatch_merge else {
                    return Err(unsupported(
                        blocks[lpc.header].offset,
                        "loop exit not dominated by its header",
                    ));
                };
                Some(x)
            } else {
                None
            };
            let qualifying_in_c = |m: usize| -> bool {
                let mm = plan.merge_block(m);
                (!mm.selection_x
                    && !mm.to_return
                    && mm.which != c
                    && plan.loop_step_owns_block(c, plan.loops[mm.which].header))
                    || (mm.selection_x
                        && mm
                            .selection_header
                            .is_some_and(|h| plan.loop_step_owns_block(c, h))
                        && ((mm.to_return && multi_exit && c_join.is_none())
                            || mm.to_unreachable
                            || (!mm.to_return
                                && !mm.to_unreachable
                                && mm.after < n
                                && (plan.loop_step_owns_block(c, mm.after)
                                    || c_join == Some(mm.after)))))
            };
            if let Some(x_c) = c_x {
                let lpm = plan.merge_block(lpc.merge);
                let xm = plan.merge_block(x_c);
                let x_ok = xm.dispatch_x
                    && match lpm.join {
                        Some(j) => !xm.to_return && !xm.to_unreachable && xm.next == Target::Block(j),
                        None if lpm.to_unreachable && !lpm.to_return => {
                            xm.to_unreachable && !xm.to_return
                        }
                        None => xm.to_return && !xm.to_unreachable,
                    }
                    && xm.from_merges.iter().all(|&m| qualifying_in_c(m));
                if !x_ok {
                    return Err(unsupported(
                        blocks[lpc.header].offset,
                        "loop exit not dominated by its header",
                    ));
                }
            }
            let in_c_or_exit = |b: usize| -> bool {
                plan.loop_step_owns_block(c, b)
                    || if !lpc.synthetic {
                        b == lpc.merge
                    } else if lpc.successors.len() == 1 {
                        b == lpc.after
                    } else {
                        c_join == Some(b)
                    }
            };
            for (d, other) in plan.loops.iter().enumerate() {
                if d == c || !other.synthetic || !plan.loop_step_owns_block(c, other.header) {
                    continue;
                }
                let om = plan.merge_block(other.merge);
                let mut ok = om.from_merges.iter().all(|&m| qualifying_in_c(m));
                if ok {
                    ok = if other.successors.len() <= 1 {
                        match om.next {
                            Target::Block(b) => in_c_or_exit(b),
                            Target::Merge(m) => {
                                qualifying_in_c(m)
                                    || (lpc.synthetic && m == lpc.merge)
                                    || c_x == Some(m)
                            }
                            _ => false,
                        }
                    } else {
                        match (om.join, om.dispatch_merge) {
                            (None, Some(Target::Merge(x))) => {
                                let xm = plan.merge_block(x);
                                let to_return_ok = xm.to_return && multi_exit && c_join.is_none();
                                let to_unreach_ok = om.to_unreachable
                                    && !om.to_return
                                    && xm.to_unreachable
                                    && !xm.to_return;
                                xm.dispatch_x
                                    && (to_return_ok || to_unreach_ok)
                                    && xm.from_merges.iter().all(|&m| qualifying_in_c(m))
                            }
                            (Some(j), Some(Target::Block(b))) => b == j && in_c_or_exit(j),
                            (Some(j), Some(Target::Merge(x))) => {
                                let xm = plan.merge_block(x);
                                in_c_or_exit(j)
                                    && xm.dispatch_x
                                    && !xm.to_return
                                    && xm.from_merges.iter().all(|&m| qualifying_in_c(m))
                                    && match xm.next {
                                        Target::Block(b) => in_c_or_exit(b),
                                        Target::Merge(m) => qualifying_in_c(m) || c_x == Some(m),
                                        _ => false,
                                    }
                            }
                            _ => false,
                        }
                    };
                }
                if !ok {
                    return Err(unsupported(
                        blocks[lpc.header].offset,
                        "loop exit not dominated by its header",
                    ));
                }
            }
        }
    }
    Ok(())
}
