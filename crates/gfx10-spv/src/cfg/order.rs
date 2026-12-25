use super::*;

fn unreachable_merge_outer(plan: &Plan, merge: &MergeBlock) -> Option<usize> {
    if merge.selection_x {
        merge
            .selection_header
            .and_then(|h| plan.enclosing[h].last().copied())
    } else if merge.dispatch_x && merge.which < plan.loops.len() {
        plan.enclosing[plan.loops[merge.which].header]
            .iter()
            .rev()
            .find(|&&l| l != merge.which)
            .copied()
    } else {
        None
    }
}

/// Verify the explicit `header .. continue .. merge` positional invariant for
/// every in-scope loop after reverse-postorder layout, failing closed if any
/// shape cannot be safely ordered.
fn verify_loop_order(
    plan: &Plan,
    blocks: &[Block],
    nodes: &[Node],
    in_scope: impl Fn(usize) -> bool,
) -> Result<(), ShaderError> {
    let n = blocks.len();
    let loops = plan.loops.len();
    let mut pos = vec![usize::MAX; plan.node_count()];
    for (i, &node) in nodes.iter().enumerate() {
        pos[node.id(n, loops)] = i;
    }
    for (c, lp) in plan.loops.iter().enumerate() {
        if !in_scope(c) {
            continue;
        }
        let h = pos[lp.header];
        let cont = pos[lp.continue_node];
        let m = pos[lp.merge];
        if h == usize::MAX || cont == usize::MAX || m == usize::MAX || !(h < cont && cont < m) {
            return Err(unsupported(
                blocks[lp.header].offset,
                "unstructured control flow",
            ));
        }
    }
    Ok(())
}

pub(super) fn build_loop_nodes(plan: &mut Plan, blocks: &[Block]) -> Result<(), ShaderError> {
    let mut need_loop_nodes = vec![false; plan.loops.len()];
    for ladder in &plan.ladders {
        for &step in &ladder.steps {
            if let LadderStep::Loop(c) = step {
                need_loop_nodes[c] = true;
            }
        }
    }
    // Any nested ordinary loop inside a `LadderStep::Loop` also uses `loop_nodes`.
    let mut changed = true;
    while changed {
        changed = false;
        for (c, _lp) in plan.loops.iter().enumerate() {
            if need_loop_nodes[c] {
                for (other, other_lp) in plan.loops.iter().enumerate() {
                    if other != c
                        && (!other_lp.synthetic
                            || plan
                                .ladders
                                .iter()
                                .any(|l| l.steps.contains(&LadderStep::Loop(other))))
                        && plan.loop_step_owns_block(c, other_lp.header)
                        && !need_loop_nodes[other]
                    {
                        need_loop_nodes[other] = true;
                        changed = true;
                    }
                }
            }
        }
    }
    plan.loop_nodes = (0..plan.loops.len())
        .map(|l| {
            if need_loop_nodes[l] {
                order_loop_nodes(plan, blocks, l)
            } else {
                Ok(Vec::new())
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(())
}

/// Reverse postorder with each construct's merge visited after its arms.
pub(super) fn order_nodes(plan: &Plan, blocks: &[Block]) -> Result<Vec<Node>, ShaderError> {
    let n = blocks.len();
    let loops = plan.loops.len();
    let entry_node = n + loops;
    let count = plan.node_count();
    let mut is_merge = vec![false; count];
    for merge in plan.selection.iter().flatten() {
        is_merge[*merge] = true;
    }
    for lp in &plan.loops {
        is_merge[lp.merge] = true;
    }
    for ladder in &plan.ladders {
        if let [Target::Block(m)] = ladder.exits.as_slice() {
            is_merge[*m] = true;
        }
    }
    for merge in &plan.merges {
        if merge.dispatch_x || merge.selection_x || !merge.dispatch_targets.is_empty() {
            is_merge[merge.node] = true;
            for target in &merge.dispatch_targets {
                if let Target::Block(b) = target {
                    is_merge[*b] = true;
                }
            }
            if let Some(Target::Block(b)) = merge.dispatch_merge {
                is_merge[b] = true;
            }
        }
    }

    let mut skipped = vec![false; count];
    for b in 0..n {
        if plan.in_ladder[b].is_some() {
            skipped[b] = true;
        }
    }
    for ladder in &plan.ladders {
        for &step in &ladder.steps {
            if let LadderStep::Loop(c) = step {
                let arms = plan.loop_dispatch_arms(c);
                for b in 0..n {
                    if plan.loops[c].body[b] || arms[b] {
                        skipped[b] = true;
                    }
                }
            }
        }
    }
    for (c, lp) in plan.loops.iter().enumerate() {
        if skipped[lp.header] {
            skipped[n + c] = true;
        }
    }
    for merge in &plan.merges {
        if (merge.selection_x && merge.selection_header.is_some_and(|h| skipped[h]))
            || (!merge.selection_x && skipped[plan.loops[merge.which].header])
        {
            skipped[merge.node] = true;
        }
    }

    let mut successors: Vec<Vec<usize>> = vec![Vec::new(); count];
    let node_for = |from: usize, to: usize| -> usize {
        plan.retarget
            .get(&(from, to))
            .copied()
            .unwrap_or_else(|| plan.target(from, to).node(n))
    };
    for block in 0..n {
        let mut list = if let Some(l_idx) = plan.ladder_at[block] {
            let mut list: Vec<usize> = plan.ladders[l_idx]
                .exits
                .iter()
                .map(|t| t.node(n))
                .collect();
            for &step in &plan.ladders[l_idx].steps {
                if let LadderStep::Loop(c) = step {
                    let lp = &plan.loops[c];
                    if lp.synthetic && lp.successors.len() > 1 {
                        let mb = plan.merge_block(lp.merge);
                        if mb.to_unreachable
                            && !mb.to_return
                            && let Some(Target::Merge(x_c)) = mb.dispatch_merge
                            && let Some(outer_idx) =
                                unreachable_merge_outer(plan, plan.merge_block(x_c))
                        {
                            let outer = &plan.loops[outer_idx];
                            list.push(outer.merge);
                            list.push(outer.continue_node);
                        }
                    }
                }
            }
            list
        } else {
            match blocks[block].exit {
                // An end block in front of the virtual exit (#369)
                // branches to the synthetic merge that returns.
                Exit::End => plan.return_merge(block).into_iter().collect(),
                Exit::Indirect => Vec::new(),
                Exit::Jump(to) => vec![node_for(block, to)],
                Exit::Branch { taken, not_taken } => {
                    vec![node_for(block, taken), node_for(block, not_taken)]
                }
            }
        };
        if let Some(m) = plan.selection[block]
            && m >= n + loops
            && plan.merge_block(m).to_unreachable
        {
            list.push(m);
        }
        list.sort_by_key(|&node| !is_merge[node]);
        list.dedup();
        successors[block] = list;
    }
    for (c, lp) in plan.loops.iter().enumerate() {
        // Ordering-only edge `Continue(c) -> lp.merge` ensures DFS visits the
        // loop's merge before finishing its continue block, so reverse
        // postorder preserves `header .. continue .. merge` even when a direct
        // latch precedes an inner loop or non-direct dispatch.
        let mut list = Vec::new();
        if !skipped[n + c] && !skipped[lp.merge] {
            list.push(lp.merge);
        }
        list.push(lp.header);
        successors[n + c] = list;
    }
    if plan.entry_preheader {
        successors[entry_node] = vec![0];
    }
    for merge in &plan.merges {
        successors[merge.node] = if !merge.dispatch_targets.is_empty() {
            // Visit `Target::Continue(_)` and direct outer-merge exit targets
            // before forward arms so RPO places the enclosing loop's continue
            // and merge blocks after the dispatch arms.
            let outer_merge_node = plan
                .immediate_outer_loop(merge.which)
                .map(|outer_idx| plan.loops[outer_idx].merge);
            let is_outer_exit = |t: &Target| {
                matches!(t, Target::Continue(_)) || outer_merge_node.is_some_and(|m| t.node(n) == m)
            };
            let mut list: Vec<usize> = merge
                .dispatch_targets
                .iter()
                .filter(|t| is_outer_exit(t))
                .chain(merge.dispatch_targets.iter().filter(|t| !is_outer_exit(t)))
                .map(|t| t.node(n))
                .collect();
            if let Some(dm) = merge.dispatch_merge {
                let node = dm.node(n);
                let front = matches!(dm, Target::Merge(_)) && plan.merge_block(node).to_unreachable;
                if front {
                    list.retain(|&s| s != node);
                    list.insert(0, node);
                } else if !list.contains(&node) {
                    list.push(node);
                }
            }
            list
        } else if merge.to_return {
            Vec::new()
        } else if merge.to_unreachable {
            // Ordering-only edges so RPO places this unreachable merge
            // after its arms and before the enclosing loop's continue/merge.
            if let Some(outer_idx) = unreachable_merge_outer(plan, merge) {
                let outer = &plan.loops[outer_idx];
                let mut list = vec![outer.merge, outer.continue_node];
                list.dedup();
                list
            } else {
                Vec::new()
            }
        } else {
            vec![merge.next.node(n)]
        };
    }
    for ladder in &plan.ladders {
        for &step in &ladder.steps {
            if let LadderStep::Return(end_block) = step
                && !skipped[end_block]
                && !(0..count).any(|node| !skipped[node] && successors[node].contains(&end_block))
            {
                skipped[end_block] = true;
            }
        }
    }
    let mut is_node = vec![false; count];
    for block in 0..n {
        is_node[block] = true;
    }
    for c in 0..plan.loops.len() {
        is_node[n + c] = true;
    }
    if plan.entry_preheader {
        is_node[entry_node] = true;
    }
    for merge in &plan.merges {
        is_node[merge.node] = true;
    }

    let root = if plan.entry_preheader { entry_node } else { 0 };
    let mut seen = vec![false; count];
    let mut post = Vec::with_capacity(count);
    seen[root] = true;
    let mut stack = vec![(root, 0usize)];
    while let Some(top) = stack.last_mut() {
        let (node, next) = *top;
        if let Some(&successor) = successors[node].get(next) {
            top.1 = next + 1;
            if !seen[successor] {
                seen[successor] = true;
                stack.push((successor, 0));
            }
        } else {
            post.push(node);
            stack.pop();
        }
    }
    let expected = (0..count).filter(|&id| is_node[id] && !skipped[id]).count();
    if post.len() != expected {
        return Err(unsupported(blocks[0].offset, "unstructured control flow"));
    }
    post.reverse();
    let nodes: Vec<Node> = post
        .into_iter()
        .map(|node| {
            if plan.entry_preheader && node == entry_node {
                Node::Entry
            } else if node < n {
                Node::Block(node)
            } else if node < entry_node {
                Node::Continue(node - n)
            } else {
                Node::Merge(node)
            }
        })
        .collect();
    verify_loop_order(plan, blocks, &nodes, |c| !skipped[plan.loops[c].header])?;
    Ok(nodes)
}

/// Ordered emission nodes for loop `which` (`header .. continue .. merge`),
/// used when `which` is emitted as a `LadderStep::Loop`.
pub(crate) fn order_loop_nodes(
    plan: &Plan,
    blocks: &[Block],
    which: usize,
) -> Result<Vec<Node>, ShaderError> {
    let n = blocks.len();
    let lp = &plan.loops[which];
    let multi_exit = lp.synthetic && lp.successors.len() > 1;
    let (join, stop_node) = if multi_exit {
        let lpm = plan.merge_block(lp.merge);
        let Some(Target::Merge(x_c)) = lpm.dispatch_merge else {
            return Err(unsupported(
                blocks[lp.header].offset,
                "loop exit not dominated by its header",
            ));
        };
        if !plan.merge_block(x_c).dispatch_x {
            return Err(unsupported(
                blocks[lp.header].offset,
                "loop exit not dominated by its header",
            ));
        }
        (lpm.join, x_c)
    } else {
        if lp.synthetic && !is_allowed_synthetic_loop(plan, which) {
            return Err(unsupported(
                blocks[lp.header].offset,
                "loop exit not dominated by its header",
            ));
        }
        (None, lp.merge)
    };
    let mut owned = plan.loop_dispatch_arms(which);
    for (flag, &in_body) in owned.iter_mut().zip(&lp.body) {
        *flag |= in_body;
    }
    let count = plan.node_count();
    let mut qualifying = vec![false; count];
    for merge in &plan.merges {
        if (multi_exit && merge.node == lp.merge)
            || (merge.selection_x
                && merge.selection_header.is_some_and(|h| owned[h])
                && ((merge.to_return && multi_exit && join.is_none())
                    || merge.to_unreachable
                    || (!merge.to_return
                        && !merge.to_unreachable
                        && merge.after < n
                        && (owned[merge.after] || (multi_exit && join == Some(merge.after))))))
            || (!merge.selection_x
                && merge.node != stop_node
                && merge.which != which
                && owned[plan.loops[merge.which].header])
        {
            qualifying[merge.node] = true;
        }
    }
    let mut is_merge = vec![false; count];
    for merge in plan.selection.iter().flatten() {
        is_merge[*merge] = true;
    }
    for l in &plan.loops {
        if l.merge < count {
            is_merge[l.merge] = true;
        }
    }
    for ladder in &plan.ladders {
        if let [Target::Block(m)] = ladder.exits.as_slice() {
            is_merge[*m] = true;
        }
    }
    for merge in &plan.merges {
        if qualifying[merge.node] {
            is_merge[merge.node] = true;
            if merge.selection_x && merge.after < n && merge.after != stop_node {
                is_merge[merge.after] = true;
            }
            for target in &merge.dispatch_targets {
                if let Target::Block(b) = *target
                    && b != stop_node
                {
                    is_merge[b] = true;
                }
            }
            if let Some(Target::Block(b)) = merge.dispatch_merge
                && b != stop_node
            {
                is_merge[b] = true;
            }
        }
    }

    let mut skipped = vec![false; count];
    for b in 0..n {
        if owned[b] && plan.in_ladder[b].is_some() {
            skipped[b] = true;
        }
    }
    for ladder in &plan.ladders {
        if !owned[ladder.entry] {
            continue;
        }
        for &step in &ladder.steps {
            if let LadderStep::Loop(d) = step {
                let d_arms = plan.loop_dispatch_arms(d);
                for b in 0..n {
                    if owned[b] && (plan.loops[d].body[b] || d_arms[b]) {
                        skipped[b] = true;
                    }
                }
            }
        }
    }
    for (d, other_lp) in plan.loops.iter().enumerate() {
        if d != which && owned[other_lp.header] && skipped[other_lp.header] {
            skipped[n + d] = true;
        }
    }
    for merge in &plan.merges {
        if qualifying[merge.node]
            && ((merge.selection_x && merge.selection_header.is_some_and(|h| skipped[h]))
                || (!merge.selection_x && skipped[plan.loops[merge.which].header]))
        {
            skipped[merge.node] = true;
        }
    }

    let mut seen = vec![false; count];
    let mut post = Vec::new();
    seen[lp.header] = true;
    let mut stack = vec![(lp.header, 0usize)];
    let in_loop_order = |s: usize| -> bool {
        if s == stop_node {
            return false;
        }
        if s < n {
            owned[s]
        } else if s < n + plan.loops.len() {
            let d = s - n;
            d == which || owned[plan.loops[d].header]
        } else {
            qualifying[s]
        }
    };
    let succs_of = |node: usize| -> Vec<usize> {
        if node >= n + plan.loops.len() {
            if qualifying[node] {
                let merge = plan.merge_block(node);
                if !merge.dispatch_targets.is_empty() {
                    let outer_merge_node = plan
                        .immediate_outer_loop(merge.which)
                        .map(|outer_idx| plan.loops[outer_idx].merge);
                    let is_outer_exit = |t: &Target| {
                        matches!(t, Target::Continue(_))
                            || outer_merge_node.is_some_and(|m| t.node(n) == m)
                    };
                    let mut list: Vec<usize> = merge
                        .dispatch_targets
                        .iter()
                        .filter(|t| is_outer_exit(t))
                        .chain(merge.dispatch_targets.iter().filter(|t| !is_outer_exit(t)))
                        .map(|t| t.node(n))
                        .collect();
                    if let Some(dm) = merge.dispatch_merge {
                        let dm_node = dm.node(n);
                        let front = matches!(dm, Target::Merge(_))
                            && plan.merge_block(dm_node).to_unreachable;
                        if front {
                            list.retain(|&s| s != dm_node);
                            list.insert(0, dm_node);
                        } else if !list.contains(&dm_node) {
                            list.push(dm_node);
                        }
                    }
                    list.retain(|&s| in_loop_order(s));
                    return list;
                } else if merge.to_return {
                    return Vec::new();
                } else if merge.to_unreachable {
                    let Some(outer_idx) = unreachable_merge_outer(plan, merge) else {
                        return Vec::new();
                    };
                    let outer = &plan.loops[outer_idx];
                    let mut list = Vec::new();
                    for s in [outer.merge, outer.continue_node] {
                        if !list.contains(&s) && in_loop_order(s) {
                            list.push(s);
                        }
                    }
                    return list;
                } else {
                    let next = merge.next.node(n);
                    return if !in_loop_order(next) {
                        Vec::new()
                    } else {
                        vec![next]
                    };
                }
            }
            // A non-qualifying synthetic merge (or the entry slot): no
            // successors inside this loop's own ordering.
            return Vec::new();
        }
        if node >= n {
            let l_idx = node - n;
            let mut list = Vec::new();
            let merge_node = plan.loops[l_idx].merge;
            if in_loop_order(merge_node) && !skipped[merge_node] {
                list.push(merge_node);
            }
            if l_idx != which {
                list.push(plan.loops[l_idx].header);
            }
            return list;
        }
        let mut list: Vec<usize> = if let Some(l_idx) = plan.ladder_at[node] {
            let mut list: Vec<usize> = plan.ladders[l_idx]
                .exits
                .iter()
                .map(|t| t.node(n))
                .collect();
            for &step in &plan.ladders[l_idx].steps {
                if let LadderStep::Loop(c) = step {
                    let lp = &plan.loops[c];
                    if lp.synthetic && lp.successors.len() > 1 {
                        let mb = plan.merge_block(lp.merge);
                        if mb.to_unreachable
                            && !mb.to_return
                            && let Some(Target::Merge(x_c)) = mb.dispatch_merge
                            && let Some(outer_idx) =
                                unreachable_merge_outer(plan, plan.merge_block(x_c))
                        {
                            let outer = &plan.loops[outer_idx];
                            list.push(outer.merge);
                            list.push(outer.continue_node);
                        }
                    }
                }
            }
            list.retain(|&s| in_loop_order(s));
            list
        } else {
            let push_succ = |list: &mut Vec<usize>, to: usize| {
                if let Some(&ret) = plan.retarget.get(&(node, to)) {
                    if in_loop_order(ret) {
                        list.push(ret);
                    }
                } else {
                    let orig = plan.target(node, to).node(n);
                    if in_loop_order(orig) {
                        list.push(orig);
                    }
                }
            };
            let mut list = Vec::new();
            match blocks[node].exit {
                Exit::End => {
                    if let Some(rm) = plan.return_merge(node)
                        && qualifying[rm]
                    {
                        list.push(rm);
                    }
                }
                Exit::Indirect => {}
                Exit::Jump(to) => push_succ(&mut list, to),
                Exit::Branch { taken, not_taken } => {
                    push_succ(&mut list, taken);
                    push_succ(&mut list, not_taken);
                }
            }
            list
        };
        if let Some(m) = plan.selection[node]
            && m >= n + plan.loops.len()
            && qualifying[m]
            && plan.merge_block(m).to_unreachable
        {
            list.push(m);
        }
        list.sort_by_key(|&s| !is_merge[s]);
        list.dedup();
        list
    };
    let mut cached_succs: HashMap<usize, Vec<usize>> = HashMap::new();
    while let Some(top) = stack.last_mut() {
        let (node, next) = *top;
        let list = cached_succs.entry(node).or_insert_with(|| succs_of(node));
        if let Some(&successor) = list.get(next) {
            top.1 = next + 1;
            if !seen[successor] {
                seen[successor] = true;
                stack.push((successor, 0));
            }
        } else {
            post.push(node);
            stack.pop();
        }
    }
    for ladder in &plan.ladders {
        if !owned[ladder.entry] {
            continue;
        }
        for &step in &ladder.steps {
            if let LadderStep::Return(end_block) = step
                && owned[end_block]
                && !skipped[end_block]
                && !seen[end_block]
            {
                skipped[end_block] = true;
            }
        }
    }
    let expected_blocks = (0..n).filter(|&b| owned[b] && !skipped[b]).count();
    let expected_continues = (0..plan.loops.len())
        .filter(|&d| (d == which || owned[plan.loops[d].header]) && !skipped[n + d])
        .count();
    let expected_merges = (0..count)
        .filter(|&id| qualifying[id] && !skipped[id])
        .count();
    let expected_without_merge = expected_blocks + expected_continues + expected_merges;
    if post.len() != expected_without_merge
        || (0..count).any(|id| qualifying[id] && !skipped[id] && !seen[id])
    {
        return Err(unsupported(
            blocks[lp.header].offset,
            "unstructured control flow",
        ));
    }
    post.reverse();
    let mut nodes: Vec<Node> = post
        .into_iter()
        .map(|node| {
            if node < n {
                Node::Block(node)
            } else if node < n + plan.loops.len() {
                Node::Continue(node - n)
            } else {
                Node::Merge(node)
            }
        })
        .collect();
    nodes.push(if lp.synthetic {
        Node::Merge(stop_node)
    } else {
        Node::Block(stop_node)
    });
    verify_loop_order(plan, blocks, &nodes, |d| {
        (d == which || owned[plan.loops[d].header]) && !skipped[n + d]
    })?;
    Ok(nodes)
}
