use super::*;

pub(super) struct DiscoveredLoops {
    pub(super) loops: Vec<Loop>,
    pub(super) enclosing: Vec<Vec<usize>>,
    pub(super) back: HashMap<(usize, usize), usize>,
    pub(super) cross_back: HashMap<(usize, usize), usize>,
    pub(super) exit: HashMap<(usize, usize), usize>,
    pub(super) exit_parent: HashMap<(usize, usize), usize>,
    pub(super) merges: Vec<MergeBlock>,
}

pub(super) fn discover_loops(
    blocks: &[Block],
    entry_preheader: bool,
    index: &[usize],
    dominates: &dyn Fn(usize, usize) -> bool,
) -> Result<DiscoveredLoops, ShaderError> {
    let n = blocks.len();
    // Back edges, and the natural loop of each header.
    let mut latches = vec![Vec::new(); n];
    for from in 0..n {
        for &to in &blocks[from].exit.successors() {
            if dominates(to, from) && !latches[to].contains(&from) {
                latches[to].push(from);
            }
        }
    }
    let mut loops = Vec::new();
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
        let mut outside = Vec::new();
        for block in (0..n).filter(|&b| body[b]) {
            for successor in blocks[block].exit.successors() {
                if !body[successor] && !outside.contains(&successor) {
                    outside.push(successor);
                }
            }
        }
        if outside.is_empty() {
            return Err(unsupported(blocks[header].offset, "loop without one exit"));
        }
        let merge = outside[0];
        loops.push(Loop {
            header,
            latches: std::mem::take(&mut latches[header]),
            merge,
            after: merge,
            successors: outside,
            // Decided after attribution below: an exit target belongs to
            // the innermost loop the edge leaves, not to every loop it
            // leaves, and only those targets are this loop's successors.
            synthetic: false,
            continue_node: n + loops.len(),
            body,
        });
    }

    // The innermost loop containing each block, for loop-exit recognition.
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
    // Classify back edges: a direct latch sits immediately in `which`, while a
    // 2-level cross latch sits in an immediate child loop of `which` and routes
    // through that inner loop's synthetic merge to `Target::Continue(which)`.
    // Deeper (>2-level) cross chains remain refused fail-closed.
    let mut back = HashMap::new();
    let mut cross_back = HashMap::new();
    for (which, lp) in loops.iter().enumerate() {
        for &latch in &lp.latches {
            if enclosing[latch].last() == Some(&which) {
                back.insert((latch, lp.header), which);
            } else {
                let pos = enclosing[latch]
                    .iter()
                    .position(|&l| l == which)
                    .expect("latch is in loop body");
                if pos + 2 != enclosing[latch].len() {
                    return Err(unsupported(
                        blocks[lp.header].offset,
                        "loop continue from nested loop",
                    ));
                }
                cross_back.insert((latch, lp.header), which);
            }
        }
    }
    // Attribute each exit target to the innermost loop its edge leaves:
    // an edge from an inner loop body to a block outside an outer loop
    // is the inner loop's successor, not the outer's (#349 round 2: a
    // multi-exit loop nested in another loop otherwise claims the inner
    // loop's successors too, and its dispatch would branch to blocks it
    // does not dominate). An exit that the header does not dominate
    // cannot be the loop's merge block either: another path reaches it,
    // so it is the merge of whatever selection that path leaves, and
    // every exit goes to a merge block of the loop's own instead.
    // Several attributed successors always need the synthetic merge:
    // `OpLoopMerge` names one merge block, and the exits first meet in it.
    for which in 0..loops.len() {
        let mut attributed: Vec<usize> = Vec::new();
        for from in (0..n).filter(|&b| loops[which].body[b]) {
            for to in blocks[from].exit.successors() {
                let leaving = enclosing[from].iter().rev().find(|&&l| !loops[l].body[to]);
                if leaving == Some(&which) && !attributed.contains(&to) {
                    attributed.push(to);
                }
            }
        }
        if attributed.is_empty() {
            // Every raw exit edge leaves an inner loop first, so this
            // loop has no exit of its own (distinct from having no exit
            // at all, refused above). Accept 2-level nesting only when
            // every raw exiting edge originates in an immediate child
            // loop (`pos + 2 == enclosing[from].len()`) and targets one
            // unique outside block `after`; keep deeper (>2-level)
            // escapes and multi-target inherited exits fail-closed.
            let mut inherited: Vec<usize> = Vec::new();
            let mut all_immediate_child = true;
            for from in (0..n).filter(|&b| loops[which].body[b]) {
                for to in blocks[from].exit.successors() {
                    if !loops[which].body[to] {
                        let pos = enclosing[from]
                            .iter()
                            .position(|&l| l == which)
                            .expect("from is in loop body");
                        if pos + 2 != enclosing[from].len() {
                            all_immediate_child = false;
                            break;
                        }
                        if !inherited.contains(&to) {
                            inherited.push(to);
                        }
                    }
                }
                if !all_immediate_child {
                    break;
                }
            }
            if !all_immediate_child || inherited.len() != 1 {
                return Err(unsupported(
                    blocks[loops[which].header].offset,
                    "loop exit owned by a nested loop",
                ));
            }
            attributed = inherited;
        }
        let lp = &mut loops[which];
        lp.after = attributed[0];
        lp.merge = lp.after;
        lp.synthetic = attributed.len() > 1 || !dominates(lp.header, lp.after);
        lp.successors = attributed;
    }
    // A single-successor inner loop whose sole exit lies outside its immediate
    // enclosing loop cannot share that enclosing loop's `OpLoopMerge` block
    // (SPIR-V §2.11.1, VUID-StandaloneSpirv-OpLoopMerge-04651). Force a fresh
    // synthetic merge inside the outer loop; multi-successor inner loops are
    // already synthetic above.
    for which in 0..loops.len() {
        if loops[which].successors.len() == 1 && !loops[which].synthetic {
            let immediate_outer = enclosing[loops[which].header]
                .iter()
                .rev()
                .find(|&&l| l != which)
                .copied();
            if let Some(outer_idx) = immediate_outer
                && !loops[outer_idx].body[loops[which].after]
            {
                loops[which].synthetic = true;
            }
        }
    }
    // The synthetic merges take node ids after the entry's (when there is one).
    let first_merge = n + loops.len() + usize::from(entry_preheader);
    let mut merge_loops = Vec::new();
    for (which, lp) in loops.iter_mut().enumerate() {
        if lp.synthetic {
            lp.merge = first_merge + merge_loops.len();
            merge_loops.push(which);
        }
    }
    // An edge that leaves a loop with a synthetic merge goes to that merge.
    // The edge leaves the innermost loop that contains its source and not
    // its target. Each merge branches on to the next enclosing loop's merge
    // when that loop is synthetic too and does not contain the target.
    let mut exit = HashMap::new();
    for from in 0..n {
        for to in blocks[from].exit.successors() {
            if back.contains_key(&(from, to)) {
                continue;
            }
            let leaving = enclosing[from].iter().rev().find(|&&l| !loops[l].body[to]);
            if let Some(&l) = leaving
                && loops[l].synthetic
            {
                exit.insert((from, to), loops[l].merge);
            }
        }
    }
    let mut merges: Vec<MergeBlock> = merge_loops
        .iter()
        .map(|&which| {
            let lp = &loops[which];
            let immediate_outer = enclosing[lp.header]
                .iter()
                .rev()
                .find(|&&l| l != which)
                .copied();
            let outer = enclosing[lp.header]
                .iter()
                .rev()
                .find(|&&l| l != which && loops[l].body[lp.header] && !loops[l].body[lp.after]);
            // A multi-exit merge dispatches to its successors itself; it
            // never branches on to an enclosing merge, so it is never
            // another merge's inner predecessor (#349 round 2). A single-exit
            // merge whose sole successor is the immediate enclosing loop's
            // header routes directly to that loop's continue target (#164).
            let next = if lp.successors.len() > 1 {
                Target::Block(lp.after)
            } else if let Some(outer_idx) = immediate_outer
                && lp.after == loops[outer_idx].header
            {
                Target::Continue(outer_idx)
            } else {
                match outer {
                    Some(&l) if loops[l].synthetic => Target::Merge(loops[l].merge),
                    _ => Target::Block(lp.after),
                }
            };
            MergeBlock {
                which,
                node: lp.merge,
                after: lp.after,
                next,
                from_blocks: Vec::new(),
                from_merges: Vec::new(),
                successors: if lp.successors.len() > 1 {
                    lp.successors.clone()
                } else {
                    Vec::new()
                },
                edges: Vec::new(),
                join: None,
                dispatch_targets: Vec::new(),
                dispatch_merge: None,
                dispatch_x: false,
                to_return: false,
                to_unreachable: false,
                from_dispatch: false,
                carried: Vec::new(),
                selection_x: false,
                selection_header: None,
                selection_region: Vec::new(),
            }
        })
        .collect();
    for (&(from, to), &node) in &exit {
        merges[node - first_merge].from_blocks.push(from);
        merges[node - first_merge].edges.push((from, to));
    }
    for merge in &mut merges {
        merge.edges.sort_unstable();
        merge.edges.dedup();
    }
    for k in 0..merges.len() {
        if let Target::Merge(next) = merges[k].next {
            let node = merges[k].node;
            merges[next - first_merge].from_merges.push(node);
        }
    }
    for merge in &mut merges {
        merge.from_blocks.sort_unstable();
        merge.from_merges.sort_unstable();
    }
    let mut exit_parent = HashMap::new();
    for (&edge, &first) in &exit {
        let mut last = first;
        while let Target::Merge(next) = merges[last - first_merge].next {
            last = next;
        }
        exit_parent.insert(edge, last);
    }
    // Every edge back to an earlier reverse-postorder block must be a loop
    // back edge. An irreducible cycle (a cycle with two entries) has one that
    // is not; without this check `order_nodes` would emit it as a branch to an
    // earlier block with no `OpLoopMerge`, which spirv-val rejects. The IR is
    // reducible by construction (`ir::split_irreducible`), but `emit_compute`
    // is public and `Program` can be built by hand.
    for from in 0..n {
        for to in blocks[from].exit.successors() {
            if index[to] <= index[from]
                && !back.contains_key(&(from, to))
                && !cross_back.contains_key(&(from, to))
            {
                return Err(unsupported(blocks[from].offset, "irreducible control flow"));
            }
        }
    }
    Ok(DiscoveredLoops {
        loops,
        enclosing,
        back,
        cross_back,
        exit,
        exit_parent,
        merges,
    })
}
