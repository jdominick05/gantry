//! Block dominance from the entry block, as a dominator tree.
//!
//! A set of dominators per block takes memory and time in the square of the block count,
//! which is seconds for a program of some thousand blocks. The tree takes linear memory
//! and answers a query from two numbers per block.

use crate::ir::Program;
use crate::spirv::work_count::{self, Work};

/// Which blocks dominate which, for the blocks that block 0 reaches. A block that it does
/// not reach is dominated by itself only, and dominates itself only.
pub(super) struct Dominators {
    /// Depth-first entry and exit numbers in the dominator tree; `None` when unreachable.
    spans: Vec<Option<(u32, u32)>>,
    /// The blocks that each block immediately dominates.
    children: Vec<Vec<usize>>,
}

impl Dominators {
    pub(super) fn of(program: &Program) -> Self {
        let n = program.blocks.len();
        let successors: Vec<Vec<usize>> = program
            .blocks
            .iter()
            .map(|block| {
                let mut targets = block.exit.successors();
                targets.retain(|&t| t < n);
                targets
            })
            .collect();
        Self::build(&successors, true)
    }

    pub(super) fn of_uncounted(program: &Program) -> Self {
        let n = program.blocks.len();
        let successors: Vec<Vec<usize>> = program
            .blocks
            .iter()
            .map(|block| {
                let mut targets = block.exit.successors();
                targets.retain(|&t| t < n);
                targets
            })
            .collect();
        Self::new_uncounted(&successors)
    }

    pub(super) fn new_uncounted(successors: &[Vec<usize>]) -> Self {
        Self::build(successors, false)
    }

    /// The tree of a graph given as the successors of each block, with block 0 the entry.
    #[cfg(test)]
    pub(super) fn new(successors: &[Vec<usize>]) -> Self {
        Self::build(successors, true)
    }

    fn build(successors: &[Vec<usize>], count_work: bool) -> Self {
        let n = successors.len();
        let mut spans = vec![None; n];
        if n == 0 {
            return Self {
                spans,
                children: Vec::new(),
            };
        }
        // Blocks in postorder of a depth-first walk from the entry.
        let mut order = Vec::with_capacity(n);
        let mut seen = vec![false; n];
        seen[0] = true;
        let mut walk = vec![(0usize, 0usize)];
        while let Some(top) = walk.last_mut() {
            let (block, next) = *top;
            if let Some(&to) = successors[block].get(next) {
                top.1 += 1;
                if !seen[to] {
                    seen[to] = true;
                    walk.push((to, 0));
                }
            } else {
                order.push(block);
                walk.pop();
            }
        }
        let mut number = vec![usize::MAX; n];
        for (at, &block) in order.iter().enumerate() {
            number[block] = at;
        }
        let mut predecessors = vec![Vec::new(); n];
        for &block in &order {
            for &to in &successors[block] {
                predecessors[to].push(block);
            }
        }

        // Immediate dominators by the iteration of Cooper, Harvey and Kennedy.
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let meet = |idom: &[usize], mut a: usize, mut b: usize| {
            while a != b {
                while number[a] < number[b] {
                    if count_work {
                        work_count::count(Work::DominatorSteps);
                    }
                    a = idom[a];
                }
                while number[b] < number[a] {
                    if count_work {
                        work_count::count(Work::DominatorSteps);
                    }
                    b = idom[b];
                }
            }
            a
        };
        let mut changed = true;
        while changed {
            changed = false;
            // Reverse postorder; the entry is last in postorder.
            for &block in order.iter().rev().skip(1) {
                let mut found = usize::MAX;
                for &from in &predecessors[block] {
                    if count_work {
                        work_count::count(Work::DominatorSteps);
                    }
                    if idom[from] == usize::MAX {
                        continue;
                    }
                    found = if found == usize::MAX {
                        from
                    } else {
                        meet(&idom, from, found)
                    };
                }
                if found != usize::MAX && idom[block] != found {
                    idom[block] = found;
                    changed = true;
                }
            }
        }

        // Number the tree, so that dominance is containment of spans.
        let mut children = vec![Vec::new(); n];
        for &block in order.iter().rev().skip(1) {
            children[idom[block]].push(block);
        }
        let mut clock = 0u32;
        let mut walk = vec![(0usize, 0usize)];
        let mut entered = vec![0u32; n];
        while let Some(top) = walk.last_mut() {
            let (block, next) = *top;
            if next == 0 {
                entered[block] = clock;
                clock += 1;
            }
            if let Some(&child) = children[block].get(next) {
                top.1 += 1;
                walk.push((child, 0));
            } else {
                spans[block] = Some((entered[block], clock));
                clock += 1;
                walk.pop();
            }
        }
        Self { spans, children }
    }

    /// The blocks that `block` immediately dominates, in reverse postorder.
    pub(super) fn children(&self, block: usize) -> &[usize] {
        self.children.get(block).map_or(&[], Vec::as_slice)
    }

    /// Whether every path from the entry to `block` passes `dominator`. False for an index
    /// that is no block.
    pub(super) fn dominates(&self, dominator: usize, block: usize) -> bool {
        if block >= self.spans.len() {
            return false;
        }
        if dominator == block {
            return true;
        }
        match (self.spans.get(dominator), self.spans[block]) {
            (Some(&Some((from, to))), Some((start, end))) => from < start && end < to,
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Dominators;
    use crate::spirv::work_count::{self, Work};

    /// The definition, by removing a block and asking what stays reachable.
    fn dominates(successors: &[Vec<usize>], a: usize, b: usize) -> bool {
        let reached = |without: Option<usize>| {
            let mut seen = vec![false; successors.len()];
            let mut work = Vec::new();
            if without != Some(0) {
                seen[0] = true;
                work.push(0);
            }
            while let Some(block) = work.pop() {
                for &to in &successors[block] {
                    if Some(to) != without && !seen[to] {
                        seen[to] = true;
                        work.push(to);
                    }
                }
            }
            seen
        };
        a == b || reached(None)[b] && reached(None)[a] && !reached(Some(a))[b]
    }

    #[test]
    fn the_tree_answers_as_the_definition_does_on_random_graphs() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut random = |below: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % below as u64) as usize
        };
        for _ in 0..3000 {
            let n = 1 + random(12);
            let successors: Vec<Vec<usize>> = (0..n)
                .map(|block| match random(4) {
                    0 => Vec::new(),
                    1 => vec![(block + 1) % n],
                    2 => vec![random(n)],
                    _ => vec![random(n), random(n)],
                })
                .collect();
            let tree = Dominators::new(&successors);
            for a in 0..n {
                for b in 0..n {
                    assert_eq!(
                        tree.dominates(a, b),
                        dominates(&successors, a, b),
                        "{a} over {b} in {successors:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_work_grows_with_the_edges_not_with_the_square_of_the_blocks() {
        // A long chain in which every block may also leave for the last one, and the
        // block before last jumps back to the second.
        let n = 20_000;
        let successors: Vec<Vec<usize>> = (0..n)
            .map(|block| match block {
                b if b + 2 < n => vec![b + 1, n - 1],
                b if b + 2 == n => vec![1, n - 1],
                _ => Vec::new(),
            })
            .collect();
        work_count::take(Work::DominatorSteps);
        let tree = Dominators::new(&successors);
        let steps = work_count::take(Work::DominatorSteps);
        assert!(tree.dominates(n / 2, n - 2) && !tree.dominates(n / 2, n - 1));
        assert!(
            steps > 0 && steps <= 16 * n as u64,
            "{steps} steps for {n} blocks"
        );
    }
}
