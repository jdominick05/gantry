use super::*;

/// The nearest common post-dominator of `a` and `b` (the virtual exit
/// `pdom.len() - 1` when their paths never meet in a block).
pub(super) fn common_postdominator(pdom: &[usize], a: usize, b: usize) -> usize {
    let mut ancestors = vec![false; pdom.len()];
    let mut block = a;
    loop {
        ancestors[block] = true;
        if pdom[block] == block {
            break;
        }
        block = pdom[block];
    }
    let mut block = b;
    while !ancestors[block] {
        block = pdom[block];
    }
    block
}

/// Post-dominators of the whole program. The returned vector has one entry
/// per block plus the virtual exit at index `blocks.len()`, which is its own
/// parent. Every block must reach an exit.
pub(super) fn post_dominators(blocks: &[Block]) -> Result<Vec<usize>, ShaderError> {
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

    // Reverse postorder of the reversed graph, rooted at the virtual exit.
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
        return Err(unsupported(
            blocks[0].offset,
            "block that never reaches an end",
        ));
    }
    post.reverse();
    let mut index = vec![usize::MAX; n + 1];
    for (i, &block) in post.iter().enumerate() {
        index[block] = i;
    }

    // Predecessors in the reversed graph: the original successors.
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

    let mut idom = vec![usize::MAX; n + 1];
    idom[exit] = exit;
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
        for &block in &post[1..] {
            let mut candidate = usize::MAX;
            for &pred in &reverse_predecessors[block] {
                if idom[pred] == usize::MAX {
                    continue;
                }
                candidate = if candidate == usize::MAX {
                    pred
                } else {
                    intersect(&idom, pred, candidate)
                };
            }
            if candidate != usize::MAX && idom[block] != candidate {
                idom[block] = candidate;
                changed = true;
            }
        }
    }
    Ok(idom)
}

/// Depth in the post-dominator tree (root = 0).
pub(super) fn depths(pdom: &[usize], n: usize) -> Vec<usize> {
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
