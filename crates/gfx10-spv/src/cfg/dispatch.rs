use super::*;

// Multi-exit loops (#349): the common join of the successors that
// continue, whether each successor can be an arm of the dispatch in
// the synthetic merge, and which loop-defined values the arms use.
// An arm is the part of a successor's region that no other path
// enters: the blocks it dominates, short of the join. An edge out of
// an arm must go to the join (the dispatch selection's merge, or the
// block the dispatch merge stands in front of); anything else leaves
// the dispatch construct without a structured exit.
pub(super) fn analyze_multi_exit_loops(
    blocks: &[Block],
    loops: &[Loop],
    enclosing: &[Vec<usize>],
    merges: &mut [MergeBlock],
    dominates: &dyn Fn(usize, usize) -> bool,
    lca: &dyn Fn(usize, usize) -> usize,
) -> Result<(), ShaderError> {
    let n = blocks.len();
    let mut def_block: HashMap<Value, usize> = HashMap::new();
    for (b, block) in blocks.iter().enumerate() {
        for phi in &block.phis {
            def_block.insert(phi.value, b);
        }
        for inst in &block.insts {
            for &(_, value) in &inst.writes {
                def_block.insert(value, b);
            }
        }
    }
    for merge in merges.iter_mut() {
        if merge.successors.len() <= 1 {
            continue;
        }
        let lp = &loops[merge.which];
        let header_offset = blocks[lp.header].offset;
        // One block branching to two successors of the same loop leaves
        // the merge block with no single selector operand for that edge.
        for pair in merge.edges.windows(2) {
            if pair[0].0 == pair[1].0 && pair[0].1 != pair[1].1 {
                return Err(unsupported(
                    header_offset,
                    "loop exit from one block to several successors",
                ));
            }
        }
        let outer_loop = enclosing[lp.header]
            .iter()
            .rev()
            .find(|&&l| l != merge.which)
            .copied();
        let outer_continue_header = outer_loop
            .map(|outer_idx| loops[outer_idx].header)
            .filter(|&hdr| merge.successors.contains(&hdr));
        let is_continue_succ = |succ: usize| outer_continue_header == Some(succ);
        let outer_exit_succ = outer_loop
            .filter(|&outer_idx| {
                let outer = &loops[outer_idx];
                (!outer.synthetic || outer.successors.len() == 1) && !outer.body[outer.after]
            })
            .map(|outer_idx| loops[outer_idx].after)
            .filter(|&after| merge.successors.contains(&after));
        let is_direct_outer_exit_succ = |succ: usize| outer_exit_succ == Some(succ);
        let mut join: Option<usize> = None;
        for &succ in &merge.successors {
            if is_continue_succ(succ) || is_direct_outer_exit_succ(succ) {
                continue;
            }
            join = Some(match join {
                None => succ,
                Some(j) => lca(j, succ),
            });
        }
        if join == Some(n) {
            // No block every continuing successor reaches (some arm ends the
            // program on its own): the join of the successors that continue, if
            // they have one, is still the dispatch's meeting point.
            join = None;
            for &succ in &merge.successors {
                if is_continue_succ(succ)
                    || is_direct_outer_exit_succ(succ)
                    || blocks[succ].exit == Exit::End
                {
                    continue;
                }
                join = Some(match join {
                    None => succ,
                    Some(j) => lca(j, succ),
                });
            }
        }
        let join = join.filter(|&j| j < n);
        // In-loop all-exit multi-exit dispatch (#82, #188): when `lp` sits
        // inside an enclosing loop `outer_idx`, every attributed successor
        // lies in `outer.body` or is a direct outer-merge exit (`outer.after`
        // for an ordinary or single-exit synthetic `outer`), and the remaining
        // join is not strictly inside `outer.body` (`None`, `outer.header`, or
        // outside `outer.body`), the dispatch arms exit `outer` directly and
        // the dispatch selection merges at an unreachable `dispatch_x` block.
        let in_loop_all_exit = outer_loop.is_some_and(|outer_idx| {
            let outer = &loops[outer_idx];
            merge
                .successors
                .iter()
                .all(|&succ| outer.body[succ] || is_direct_outer_exit_succ(succ))
                && join.is_none_or(|j| j == outer.header || !outer.body[j])
        });
        let join = if in_loop_all_exit {
            merge.join = None;
            merge.to_unreachable = true;
            None
        } else {
            merge.join = join;
            join
        };
        // A dispatch merge never feeds another merge: an inner merge
        // branching to this one would have to be named in this merge's
        // selector phi from a block that is not its predecessor, and this
        // merge branching on to an enclosing merge would leave the
        // enclosing construct from inside the dispatch selection.
        if !merge.from_merges.is_empty() {
            return Err(unsupported(
                header_offset,
                "loop exit dispatch does not nest",
            ));
        }
        // The shared-successor check itself is deferred to the dispatch
        // decision below, after the dominance and tails checks that
        // name these shapes `loop exit dispatch does not nest`.
        let region_of = |succ: usize| -> Vec<bool> {
            let mut region = vec![false; n];
            if Some(succ) == join || is_continue_succ(succ) || is_direct_outer_exit_succ(succ) {
                return region;
            }
            for block in 0..n {
                if !dominates(succ, block) {
                    continue;
                }
                if in_loop_all_exit
                    && let Some(outer_idx) = outer_loop
                    && !loops[outer_idx].body[block]
                {
                    continue;
                }
                if let Some(j) = join
                    && (block == j || dominates(j, block))
                {
                    continue;
                }
                region[block] = true;
            }
            region
        };
        let is_outer_exit = |block: usize, s2: usize| -> bool {
            if !in_loop_all_exit {
                return false;
            }
            let Some(outer_idx) = outer_loop else {
                return false;
            };
            let outer = &loops[outer_idx];
            if s2 == outer.header {
                return true;
            }
            !outer.body[s2]
                && enclosing[block]
                    .iter()
                    .rev()
                    .find(|&&l| !loops[l].body[s2])
                    == Some(&outer_idx)
        };
        let mut carried: Vec<Value> = Vec::new();
        let mut region_any = vec![false; n];
        for &succ in &merge.successors {
            let region = region_of(succ);
            for (block, &in_region) in region.iter().enumerate() {
                if in_region {
                    region_any[block] = true;
                }
            }
            for (block, &in_region) in region.iter().enumerate() {
                if in_region {
                    for s2 in blocks[block].exit.successors() {
                        if !region[s2] && Some(s2) != join && !is_outer_exit(block, s2) {
                            return Err(unsupported(
                                header_offset,
                                "loop exit dispatch does not nest",
                            ));
                        }
                    }
                }
            }
            // A successor or arm exit outside an enclosing loop leaves
            // that loop's construct from inside this dispatch: only an
            // ordinary (non-synthetic, one-successor) enclosing loop can
            // be left, and only to its merge block when that is this
            // loop's join, or not at all (an arm that ends the program
            // inside its region never branches out).
            for &outer in &enclosing[lp.header] {
                if outer == merge.which || loops[outer].body[succ] {
                    continue;
                }
                if is_direct_outer_exit_succ(succ) {
                    if Some(outer) == outer_loop {
                        continue;
                    }
                    return Err(unsupported(
                        header_offset,
                        "loop exit dispatch does not nest",
                    ));
                }
                let enclosing_loop = &loops[outer];
                if enclosing_loop.successors.len() > 1 || enclosing_loop.synthetic {
                    return Err(unsupported(
                        header_offset,
                        "loop exit dispatch does not nest",
                    ));
                }
                if Some(succ) == join && succ != enclosing_loop.after {
                    return Err(unsupported(
                        header_offset,
                        "loop exit dispatch does not nest",
                    ));
                }
                for (block, &in_region) in region.iter().enumerate() {
                    if !in_region {
                        continue;
                    }
                    for s2 in blocks[block].exit.successors() {
                        if !enclosing_loop.body[s2]
                            && !(join == Some(s2) && s2 == enclosing_loop.after)
                        {
                            return Err(unsupported(
                                header_offset,
                                "loop exit dispatch does not nest",
                            ));
                        }
                    }
                }
            }
            let scan = |value: Value, carried: &mut Vec<Value>| {
                if let Some(&def) = def_block.get(&value)
                    && lp.body[def]
                    && !carried.contains(&value)
                {
                    carried.push(value);
                }
            };
            for (block, &in_region) in region.iter().enumerate() {
                if !in_region {
                    continue;
                }
                for phi in &blocks[block].phis {
                    for &arg in &phi.args {
                        scan(arg, &mut carried);
                    }
                }
                for inst in &blocks[block].insts {
                    for &(_, value) in &inst.reads {
                        scan(value, &mut carried);
                    }
                }
            }
            if Some(succ) == join {
                for inst in &blocks[succ].insts {
                    for &(_, value) in &inst.reads {
                        scan(value, &mut carried);
                    }
                }
            }
        }
        if let Some(j) = join {
            for phi in &blocks[j].phis {
                for &arg in &phi.args {
                    if let Some(&def) = def_block.get(&arg)
                        && lp.body[def]
                        && !carried.contains(&arg)
                    {
                        carried.push(arg);
                    }
                }
            }
        }
        for block in 0..n {
            if lp.body[block] || region_any[block] {
                continue;
            }
            for inst in &blocks[block].insts {
                for &(_, value) in &inst.reads {
                    if let Some(&def) = def_block.get(&value)
                        && lp.body[def]
                        && def != lp.header
                        && dominates(lp.header, block)
                        && !carried.contains(&value)
                    {
                        carried.push(value);
                    }
                }
            }
            for phi in &blocks[block].phis {
                for (&pred, &arg) in blocks[block].preds.iter().zip(&phi.args) {
                    if let Some(&def) = def_block.get(&arg)
                        && lp.body[def]
                        && def != lp.header
                        && !lp.body[pred]
                        && dominates(lp.header, pred)
                        && !carried.contains(&arg)
                    {
                        carried.push(arg);
                    }
                }
            }
        }
        carried.sort_unstable_by_key(|value| value.0);
        carried.dedup();
        // General liveness refusal (round-3 Codex finding, replacing the
        // downstream-use scan): a value defined in the loop body or in
        // an arm region that is live at any block outside the body and
        // the arm regions - a direct use there, or an operand of a phi
        // there (including through further phis, whose own values are
        // then defined outside and may be used freely) - and that the
        // dispatch merge does not carry (neither a carried phi of its
        // own nor an argument of the join's phis) would be referenced
        // across the synthetic dispatch from a definition the new
        // edges no longer dominate. The check is use-based, so the
        // dispatch's added paths cannot invalidate it. A value defined
        // in the header block itself is exempt: the header dominates
        // the synthetic merge on every path.
        {
            let mut exempt: std::collections::HashSet<Value> = carried.iter().copied().collect();
            if let Some(j) = join {
                for phi in &blocks[j].phis {
                    exempt.extend(phi.args.iter().copied());
                }
            }
            let outer_for_unreach = outer_loop
                .filter(|_| in_loop_all_exit)
                .map(|outer_idx| &loops[outer_idx]);
            for block in 0..n {
                if lp.body[block] || region_any[block] {
                    continue;
                }
                let refuse = |value: Value,
                              exempt: &std::collections::HashSet<Value>,
                              phi_pred: Option<usize>| {
                    def_block.get(&value).is_some_and(|&def| {
                        if !(lp.body[def] || region_any[def])
                            || def == lp.header
                            || exempt.contains(&value)
                        {
                            return false;
                        }
                        if Some(block) == outer_continue_header
                            && phi_pred.is_some_and(|pred| lp.body[pred])
                        {
                            return false;
                        }
                        if Some(block) == outer_exit_succ
                            && phi_pred.is_some_and(|pred| lp.body[pred])
                        {
                            return false;
                        }
                        if region_any[def]
                            && let Some(outer) = outer_for_unreach
                        {
                            if !outer.body[block] {
                                return false;
                            }
                            if block == outer.header
                                && let Some(pred) = phi_pred
                                && region_any[pred]
                                && dominates(def, pred)
                            {
                                return false;
                            }
                        }
                        true
                    })
                };
                for inst in &blocks[block].insts {
                    for &(_, value) in &inst.reads {
                        if refuse(value, &exempt, None) {
                            return Err(unsupported(
                                header_offset,
                                "loop exit dispatch does not nest",
                            ));
                        }
                    }
                }
                for phi in &blocks[block].phis {
                    for (i, &arg) in phi.args.iter().enumerate() {
                        let pred = blocks[block].preds.get(i).copied();
                        if refuse(arg, &exempt, pred) {
                            return Err(unsupported(
                                header_offset,
                                "loop exit dispatch does not nest",
                            ));
                        }
                    }
                }
            }
        }
        merge.carried = carried;
    }
    Ok(())
}

// Multi-exit dispatch (#349): the selection in the synthetic merge
// names the successors' join when no other construct already declares
// it as a merge. Otherwise a synthetic dispatch merge stands in front
// of the join (or ends the program when there is no join), arm exits
// to the join branch there instead, and the dispatch reaches a
// successor that is the join through it.
pub(super) fn plan_multi_exit_dispatches(
    plan: &mut Plan,
    blocks: &[Block],
    idom: &[usize],
    dominates: &dyn Fn(usize, usize) -> bool,
) -> Result<(), ShaderError> {
    let n = blocks.len();
    let mut declared: std::collections::HashSet<usize> = std::collections::HashSet::new();
    for lp in &plan.loops {
        if lp.merge < n {
            declared.insert(lp.merge);
        }
    }
    for merge in plan.selection.iter().flatten() {
        declared.insert(*merge);
    }
    for ladder in &plan.ladders {
        if let [Target::Block(m)] = ladder.exits.as_slice() {
            declared.insert(*m);
        }
    }
    let mut multi: Vec<usize> = plan
        .merges
        .iter()
        .enumerate()
        .filter(|(_, merge)| merge.successors.len() > 1)
        .map(|(index, _)| index)
        .collect();
    let dom_depth = |mut b: usize| -> usize {
        let mut d = 0;
        while idom[b] != b && idom[b] != usize::MAX {
            b = idom[b];
            d += 1;
        }
        d
    };
    let mut by_join: HashMap<usize, Vec<usize>> = HashMap::new();
    for (pos, &m_idx) in multi.iter().enumerate() {
        if let Some(j) = plan.merges[m_idx].join {
            by_join.entry(j).or_default().push(pos);
        }
    }
    for positions in by_join.values() {
        if positions.len() < 2 {
            continue;
        }
        let has_nested = positions.iter().enumerate().any(|(i, &pi)| {
            let hi = plan.loops[plan.merges[multi[pi]].which].header;
            positions.iter().enumerate().any(|(k, &pk)| {
                if i == k {
                    return false;
                }
                let hk = plan.loops[plan.merges[multi[pk]].which].header;
                dominates(hi, hk)
            })
        });
        if has_nested {
            let mut entries: Vec<(usize, usize)> =
                positions.iter().map(|&pos| (multi[pos], pos)).collect();
            entries.sort_by_key(|&(m_idx, orig_pos)| {
                let h = plan.loops[plan.merges[m_idx].which].header;
                (std::cmp::Reverse(dom_depth(h)), orig_pos)
            });
            for (&pos, &(m_idx, _)) in positions.iter().zip(&entries) {
                multi[pos] = m_idx;
            }
        }
    }
    for index in multi {
        let (join, which, successors, edges, to_unreachable) = {
            let merge = &plan.merges[index];
            (
                merge.join,
                merge.which,
                merge.successors.clone(),
                merge.edges.clone(),
                merge.to_unreachable,
            )
        };
        let header_offset = blocks[plan.loops[which].header].offset;
        let lp_header = plan.loops[which].header;
        let outer_loop = plan.immediate_outer_loop(which);
        let outer_continue =
            outer_loop.filter(|&outer_idx| successors.contains(&plan.loops[outer_idx].header));
        let is_continue_succ = |succ: usize| {
            outer_continue.is_some_and(|outer_idx| succ == plan.loops[outer_idx].header)
        };
        let outer_exit = outer_loop.filter(|&outer_idx| {
            let outer = &plan.loops[outer_idx];
            (!outer.synthetic || outer.successors.len() == 1)
                && !outer.body[outer.after]
                && successors.contains(&outer.after)
        });
        let is_direct_outer_exit_succ =
            |succ: usize| outer_exit.is_some_and(|outer_idx| succ == plan.loops[outer_idx].after);
        let is_ladder_step = plan
            .ladders
            .iter()
            .any(|l| l.steps.contains(&LadderStep::Loop(which)));
        let direct = !is_ladder_step
            && join.is_some_and(|j| {
                !declared.contains(&j) && blocks[j].preds.iter().all(|&p| dominates(lp_header, p))
            });
        if direct {
            let j = join.expect("a direct join");
            let lp = &plan.loops[which];
            for &succ in &successors {
                if Some(succ) == join || is_continue_succ(succ) || is_direct_outer_exit_succ(succ) {
                    continue;
                }
                if blocks[succ]
                    .preds
                    .iter()
                    .any(|&pred| !lp.body[pred] && !dominates(succ, pred))
                {
                    return Err(unsupported(header_offset, "loop exit successor is shared"));
                }
            }
            plan.merges[index].dispatch_targets = successors
                .iter()
                .map(|&succ| {
                    if let Some(outer_idx) = outer_continue
                        && succ == plan.loops[outer_idx].header
                    {
                        Target::Continue(outer_idx)
                    } else if let Some(outer_idx) = outer_exit
                        && succ == plan.loops[outer_idx].after
                    {
                        let outer = &plan.loops[outer_idx];
                        if outer.synthetic {
                            Target::Merge(outer.merge)
                        } else {
                            Target::Block(outer.after)
                        }
                    } else {
                        Target::Block(succ)
                    }
                })
                .collect();
            plan.merges[index].dispatch_merge = Some(Target::Block(j));
            declared.insert(j);
            if let Some(outer_idx) = outer_exit
                && plan.loops[outer_idx].synthetic
            {
                let outer_merge = plan.loops[outer_idx].merge;
                let outer_after = plan.loops[outer_idx].after;
                let lp_merge_node = plan.loops[which].merge;
                if let Some(s_outer) = plan.merges.iter_mut().find(|m| m.node == outer_merge)
                    && !s_outer.from_merges.contains(&lp_merge_node)
                {
                    s_outer.from_merges.push(lp_merge_node);
                    s_outer.from_merges.sort_unstable();
                }
                for &(from, to) in &edges {
                    if to == outer_after {
                        let mut last = outer_merge;
                        while let Target::Merge(next) = plan.merge_block(last).next {
                            let next_mb = plan.merge_block(next);
                            if next_mb.to_return || next_mb.to_unreachable {
                                break;
                            }
                            last = next;
                        }
                        plan.exit_parent.insert((from, to), last);
                    }
                }
            }
            continue;
        }
        let is_owned_in_arm = |mb: &MergeBlock, succ: usize| -> bool {
            if mb.successors.len() > 1 || mb.to_return || mb.to_unreachable {
                return false;
            }
            let owner_header = if mb.selection_x {
                mb.selection_header
            } else if mb.which < plan.loops.len() {
                Some(plan.loops[mb.which].header)
            } else {
                None
            };
            owner_header.is_some_and(|h| dominates(succ, h))
        };
        let follow_single_next_inside_arm =
            |start_m: usize,
             succ: usize,
             j: usize|
             -> Result<(usize, Option<usize>), ShaderError> {
                let mut curr = start_m;
                if !is_owned_in_arm(plan.merge_block(curr), succ) {
                    return Err(unsupported(
                        header_offset,
                        "loop exit dispatch does not nest",
                    ));
                }
                for _ in 0..=plan.merges.len() {
                    let mb = plan.merge_block(curr);
                    match mb.next {
                        Target::Block(b) if b == j => return Ok((curr, None)),
                        Target::Merge(next_m) => {
                            let next_mb = plan.merge_block(next_m);
                            if is_owned_in_arm(next_mb, succ) {
                                curr = next_m;
                            } else if next_mb.selection_x
                                && !next_mb.to_return
                                && !next_mb.to_unreachable
                                && next_mb.after == j
                                && next_mb.selection_region.contains(&lp_header)
                            {
                                return Ok((curr, Some(next_m)));
                            } else {
                                return Err(unsupported(
                                    header_offset,
                                    "loop exit dispatch does not nest",
                                ));
                            }
                        }
                        _ => {
                            return Err(unsupported(
                                header_offset,
                                "loop exit dispatch does not nest",
                            ));
                        }
                    }
                }
                Err(unsupported(
                    header_offset,
                    "loop exit dispatch does not nest",
                ))
            };
        let mut expected_outer_sel: Option<Option<usize>> = None;
        let record_outer_sel = |expected: &mut Option<Option<usize>>, cand: Option<usize>| {
            if let Some(prev) = *expected
                && prev != cand
            {
                return Err(unsupported(
                    header_offset,
                    "loop exit dispatch does not nest",
                ));
            }
            *expected = Some(cand);
            Ok(())
        };
        let mut tails: Vec<usize> = Vec::new();
        let mut arm_from_merges: Vec<usize> = Vec::new();
        if let Some(j) = join {
            for &succ in &successors {
                if Some(succ) == join || is_continue_succ(succ) || is_direct_outer_exit_succ(succ) {
                    continue;
                }
                for block in 0..n {
                    if !dominates(succ, block)
                        || (block == j || dominates(j, block))
                        || !blocks[block].exit.successors().contains(&j)
                    {
                        continue;
                    }
                    if plan.in_ladder[block].is_some()
                        || plan.ladders.iter().any(|ladder| {
                            ladder.exits.contains(&Target::Block(j))
                                && (ladder.blocks[block] || dominates(succ, ladder.entry))
                        })
                    {
                        return Err(unsupported(
                            header_offset,
                            "loop exit dispatch does not nest",
                        ));
                    }
                    match plan.target(block, j) {
                        Target::Block(tb) if tb == j => {
                            if let Some(&m) = plan.retarget.get(&(block, j)) {
                                let mb = plan.merge_block(m);
                                if (mb.dispatch_x
                                    && !mb.to_return
                                    && !mb.to_unreachable
                                    && dominates(succ, plan.loops[mb.which].header))
                                    || (mb.selection_x
                                        && !mb.to_return
                                        && !mb.to_unreachable
                                        && mb.selection_header.is_some_and(|h| dominates(succ, h)))
                                {
                                    let (inner_out, osel) =
                                        follow_single_next_inside_arm(m, succ, j)?;
                                    record_outer_sel(&mut expected_outer_sel, osel)?;
                                    if !arm_from_merges.contains(&inner_out) {
                                        arm_from_merges.push(inner_out);
                                    }
                                } else if mb.selection_x
                                    && !mb.to_return
                                    && !mb.to_unreachable
                                    && mb.after == j
                                    && mb.selection_region.contains(&lp_header)
                                {
                                    record_outer_sel(&mut expected_outer_sel, Some(m))?;
                                    tails.push(block);
                                } else {
                                    return Err(unsupported(
                                        header_offset,
                                        "loop exit dispatch does not nest",
                                    ));
                                }
                            } else {
                                record_outer_sel(&mut expected_outer_sel, None)?;
                                tails.push(block);
                            }
                        }
                        Target::Merge(m) => {
                            if plan.retarget.contains_key(&(block, j)) {
                                return Err(unsupported(
                                    header_offset,
                                    "loop exit dispatch does not nest",
                                ));
                            }
                            let mb = plan.merge_block(m);
                            if mb.successors.len() <= 1
                                && !mb.dispatch_x
                                && !mb.selection_x
                                && dominates(succ, plan.loops[mb.which].header)
                            {
                                let (inner_out, osel) = follow_single_next_inside_arm(m, succ, j)?;
                                record_outer_sel(&mut expected_outer_sel, osel)?;
                                if !arm_from_merges.contains(&inner_out) {
                                    arm_from_merges.push(inner_out);
                                }
                            } else if mb.successors.len() > 1
                                && dominates(succ, plan.loops[mb.which].header)
                            {
                                continue;
                            } else {
                                return Err(unsupported(
                                    header_offset,
                                    "loop exit dispatch does not nest",
                                ));
                            }
                        }
                        _ => {
                            return Err(unsupported(
                                header_offset,
                                "loop exit dispatch does not nest",
                            ));
                        }
                    }
                }
            }
            let existing_x2: Vec<(usize, usize)> = plan
                .merges
                .iter()
                .filter(|m| m.dispatch_x && !m.to_return && m.join == Some(j) && m.which != which)
                .map(|m| (m.node, plan.loops[m.which].header))
                .collect();
            for &succ in &successors {
                if Some(succ) == join || is_continue_succ(succ) || is_direct_outer_exit_succ(succ) {
                    continue;
                }
                for &(x2_node, x2_header) in &existing_x2 {
                    if dominates(succ, x2_header) {
                        let (inner_out, osel) = follow_single_next_inside_arm(x2_node, succ, j)?;
                        record_outer_sel(&mut expected_outer_sel, osel)?;
                        if !arm_from_merges.contains(&inner_out) {
                            arm_from_merges.push(inner_out);
                        }
                    }
                }
            }
        }
        tails.sort_unstable();
        tails.dedup();
        arm_from_merges.sort_unstable();
        arm_from_merges.dedup();
        for &succ in &successors {
            if Some(succ) == join || is_continue_succ(succ) || is_direct_outer_exit_succ(succ) {
                continue;
            }
            if blocks[succ]
                .preds
                .iter()
                .any(|&pred| !plan.loops[which].body[pred] && !dominates(succ, pred))
            {
                return Err(unsupported(header_offset, "loop exit successor is shared"));
            }
        }
        let from_dispatch = join.is_some_and(|j| successors.contains(&j));
        let lp_merge_node = plan.loops[which].merge;
        let dispatch_sel = plan
            .merges
            .iter()
            .find(|m| m.selection_x && m.from_merges.contains(&lp_merge_node))
            .map(|m| m.node);
        if from_dispatch {
            record_outer_sel(&mut expected_outer_sel, dispatch_sel)?;
        } else if dispatch_sel.is_some() {
            return Err(unsupported(
                header_offset,
                "loop exit dispatch does not nest",
            ));
        }
        let outer_sel = expected_outer_sel.flatten();
        if is_ladder_step && outer_sel.is_some() {
            return Err(unsupported(
                header_offset,
                "loop exit dispatch does not nest",
            ));
        }
        let x_node = plan.label_count();
        let next = match outer_sel {
            Some(s_outer) => Target::Merge(s_outer),
            None => match join {
                Some(j) => Target::Block(j),
                None => Target::Block(0),
            },
        };
        plan.merges.push(MergeBlock {
            which,
            node: x_node,
            after: if to_unreachable { n } else { join.unwrap_or(0) },
            next,
            from_blocks: tails.clone(),
            from_merges: arm_from_merges.clone(),
            successors: Vec::new(),
            edges: Vec::new(),
            join,
            dispatch_targets: Vec::new(),
            dispatch_merge: Some(Target::Merge(x_node)),
            dispatch_x: true,
            to_return: !to_unreachable && join.is_none(),
            to_unreachable,
            from_dispatch,
            carried: Vec::new(),
            selection_x: false,
            selection_header: None,
            selection_region: Vec::new(),
        });
        plan.merges[index].dispatch_targets = successors
            .iter()
            .map(|&succ| {
                if let Some(outer_idx) = outer_continue
                    && succ == plan.loops[outer_idx].header
                {
                    Target::Continue(outer_idx)
                } else if let Some(outer_idx) = outer_exit
                    && succ == plan.loops[outer_idx].after
                {
                    let outer = &plan.loops[outer_idx];
                    if outer.synthetic {
                        Target::Merge(outer.merge)
                    } else {
                        Target::Block(outer.after)
                    }
                } else if Some(succ) == join {
                    Target::Merge(x_node)
                } else {
                    Target::Block(succ)
                }
            })
            .collect();
        plan.merges[index].dispatch_merge = Some(Target::Merge(x_node));
        if let Some(outer_idx) = outer_exit
            && plan.loops[outer_idx].synthetic
        {
            let outer_merge = plan.loops[outer_idx].merge;
            let outer_after = plan.loops[outer_idx].after;
            if let Some(s_outer) = plan.merges.iter_mut().find(|m| m.node == outer_merge)
                && !s_outer.from_merges.contains(&lp_merge_node)
            {
                s_outer.from_merges.push(lp_merge_node);
                s_outer.from_merges.sort_unstable();
            }
            for &(from, to) in &edges {
                if to == outer_after {
                    let mut last = outer_merge;
                    while let Target::Merge(next) = plan.merge_block(last).next {
                        let next_mb = plan.merge_block(next);
                        if next_mb.to_return || next_mb.to_unreachable {
                            break;
                        }
                        last = next;
                    }
                    plan.exit_parent.insert((from, to), last);
                }
            }
        }
        if let Some(j) = join {
            match outer_sel {
                None => {
                    for &tail in &tails {
                        plan.retarget.insert((tail, j), x_node);
                        plan.exit_parent.insert((tail, j), x_node);
                    }
                    for &inner in &arm_from_merges {
                        if let Some(m) = plan.merges.iter_mut().find(|m| m.node == inner) {
                            m.next = Target::Merge(x_node);
                        }
                        for ((_, to), parent) in &mut plan.exit_parent {
                            if *to == j && *parent == inner {
                                *parent = x_node;
                            }
                        }
                    }
                    if from_dispatch {
                        for &(from, to) in &edges {
                            if to == j {
                                plan.exit_parent.insert((from, to), x_node);
                            }
                        }
                    }
                }
                Some(s_outer) => {
                    for &tail in &tails {
                        plan.retarget.insert((tail, j), x_node);
                    }
                    for &inner in &arm_from_merges {
                        if let Some(m) = plan.merges.iter_mut().find(|m| m.node == inner) {
                            m.next = Target::Merge(x_node);
                        }
                    }
                    if let Some(s) = plan.merges.iter_mut().find(|m| m.node == s_outer) {
                        s.from_blocks.retain(|b| !tails.contains(b));
                        s.from_merges
                            .retain(|m| !arm_from_merges.contains(m) && *m != lp_merge_node);
                        if !s.from_merges.contains(&x_node) {
                            s.from_merges.push(x_node);
                            s.from_merges.sort_unstable();
                        }
                        if s.from_blocks.is_empty() && s.from_merges.is_empty() {
                            return Err(unsupported(
                                header_offset,
                                "loop exit dispatch does not nest",
                            ));
                        }
                    }
                }
            }
        }
    }
    // Post-check invariant: no `selection_x`'s `from_merges` may still
    // hold a multi-exit `lp.merge` placeholder.
    for merge in &plan.merges {
        if merge.selection_x
            && merge.from_merges.iter().any(|&inner| {
                plan.merges
                    .iter()
                    .any(|m| m.node == inner && m.successors.len() > 1)
            })
        {
            let offset = merge
                .selection_header
                .map_or(blocks[0].offset, |h| blocks[h].offset);
            return Err(unsupported(offset, "loop exit dispatch does not nest"));
        }
    }
    Ok(())
}

impl Plan {
    /// Whether `block` is in a private dispatch arm of a multi-exit synthetic
    /// loop `which`: dominated by a non-join successor of `which`, and not
    /// equal to or dominated by its `join` block (if any).
    pub(crate) fn block_in_loop_dispatch_arms(&self, which: usize, block: usize) -> bool {
        let lp = &self.loops[which];
        if !lp.synthetic || lp.successors.len() <= 1 {
            return false;
        }
        let merge = self.merge_block(lp.merge);
        let join = merge.join;
        if join.is_some_and(|j| block == j || self.block_dominates(j, block)) {
            return false;
        }
        if merge.to_unreachable
            && let Some(&outer_idx) = self.enclosing[lp.header]
                .iter()
                .rev()
                .find(|&&l| l != which)
            && !self.loops[outer_idx].body[block]
        {
            return false;
        }
        let outer_continue_header = self
            .immediate_outer_loop(which)
            .map(|outer_idx| self.loops[outer_idx].header);
        let outer_exit_after = self
            .immediate_outer_loop(which)
            .filter(|&outer_idx| {
                let outer = &self.loops[outer_idx];
                (!outer.synthetic || outer.successors.len() == 1) && !outer.body[outer.after]
            })
            .map(|outer_idx| self.loops[outer_idx].after);
        lp.successors.iter().any(|&succ| {
            Some(succ) != join
                && Some(succ) != outer_continue_header
                && Some(succ) != outer_exit_after
                && self.block_dominates(succ, block)
        })
    }

    /// Blocks in private dispatch arms of a multi-exit synthetic loop `which`:
    /// dominated by a non-join successor of `which`, and not equal to or
    /// dominated by its `join` block (if any). Empty for ordinary, unstructured,
    /// or single-exit loops.
    pub(crate) fn loop_dispatch_arms(&self, which: usize) -> Vec<bool> {
        let n = self.enclosing.len();
        let lp = &self.loops[which];
        if !lp.synthetic || lp.successors.len() <= 1 {
            return vec![false; n];
        }
        let merge = self.merge_block(lp.merge);
        let join = merge.join;
        let outer_body = if merge.to_unreachable {
            self.enclosing[lp.header]
                .iter()
                .rev()
                .find(|&&l| l != which)
                .map(|&outer_idx| &self.loops[outer_idx].body)
        } else {
            None
        };
        // state: 0 = unvisited, 1 = not in arm, 2 = in private dispatch arm.
        let mut state = vec![0u8; n];
        if let Some(j) = join {
            state[j] = 1;
        }
        let outer_continue_header = self
            .immediate_outer_loop(which)
            .map(|outer_idx| self.loops[outer_idx].header);
        let outer_exit_after = self
            .immediate_outer_loop(which)
            .filter(|&outer_idx| {
                let outer = &self.loops[outer_idx];
                (!outer.synthetic || outer.successors.len() == 1) && !outer.body[outer.after]
            })
            .map(|outer_idx| self.loops[outer_idx].after);
        for &succ in &lp.successors {
            if Some(succ) != join
                && Some(succ) != outer_continue_header
                && Some(succ) != outer_exit_after
                && !join.is_some_and(|j| self.block_dominates(j, succ))
            {
                state[succ] = 2;
            }
        }
        let mut path = Vec::new();
        for b in 0..n {
            if state[b] != 0 {
                continue;
            }
            path.clear();
            let mut cur = b;
            let result = loop {
                if state[cur] != 0 {
                    break state[cur];
                }
                path.push(cur);
                let parent = self.idom[cur];
                if parent == cur || parent == usize::MAX {
                    break 1;
                }
                cur = parent;
            };
            for &node in &path {
                state[node] = result;
            }
        }
        state
            .into_iter()
            .enumerate()
            .map(|(b, s)| s == 2 && outer_body.is_none_or(|body| body[b]))
            .collect()
    }

    /// Whether `LadderStep::Loop(which)` owns `block` (its loop body, or a
    /// private dispatch arm of a multi-exit synthetic loop).
    pub(crate) fn loop_step_owns_block(&self, which: usize, block: usize) -> bool {
        self.loops[which].body[block] || self.block_in_loop_dispatch_arms(which, block)
    }
}
