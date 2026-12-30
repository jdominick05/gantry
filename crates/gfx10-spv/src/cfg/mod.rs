//! S4: structured-control-flow planning for the SPIR-V emitter.
//!
//! [`crate::ir`] keeps the console's control-flow graph, which is reducible
//! (`ir::split_irreducible`), pre-SSA tail-splits shared non-join exit
//! successors of natural multi-exit loops when bounded and acyclic
//! (`ir::split_shared_loop_exits`), and pre-SSA duplicates bounded acyclic
//! shared early-exit selection guards (`ir::split_shared_selection_guards`). SPIR-V for Vulkan is stricter: every conditional
//! branch must be part of a selection (`OpSelectionMerge`) or a loop
//! (`OpLoopMerge`), and every loop and selection has one merge block. This
//! module computes that structure and the order in which blocks are emitted.
//! It emits nothing.
//!
//! The shapes accepted here are the ones the console compiler produces and
//! this slice can prove:
//!
//! - a sequence of blocks;
//! - a selection whose arms reconverge at their post-dominator (a diamond or
//!   an `if` without an `else`), or whose one arm ends the program;
//! - an acyclic selection DAG whose branch post-dominator is not strictly
//!   dominated by the branch header (short-circuit `&&`/`||`, shared tails,
//!   shared terminal arms), lowered into a linear-size topological-order
//!   `OpSelectionMerge` ladder (`Ladder`);
//! - a chain of early exits to one join that only the chain's first block
//!   dominates (an unrolled loop with `break`): that block becomes an
//!   `OpSwitch` with a default case only, whose merge the exits may branch
//!   to from any depth, instead of a ladder over the chain (`breaks`);
//! - a natural loop with one back edge and one outside successor, whose
//!   header, if it branches, branches to the loop's merge or continue target,
//!   or else to two blocks of the body that reconverge at a selection merge
//!   inside the loop (the header is then split, see below);
//! - a natural loop with several outside successors (#349): every exit
//!   branches to one synthetic merge `S` carrying a selector phi (one
//!   constant per exiting edge, naming its successor) and a phi per value
//!   defined in the loop and live into a successor, and `S` dispatches on
//!   the selector to the successors. The dispatch is a selection whose
//!   merge is the successors' common join (or a synthetic block in front
//!   of it when that join is already another construct's merge, or the
//!   program end when no join exists); a shared non-join successor whose
//!   bounded acyclic tail exits solely to that join is tail-split pre-SSA
//!   (`ir::split_shared_loop_exits`), while any remaining shared successor
//!   (unclonable shapes or hand-built `Program`s) or arm exit that cannot
//!   nest that way is refused by name;
//! - a selection whose post-dominator `M` is also reached from outside
//!   it, so the header does not dominate `M`, and no ladder structures
//!   it because every ladder would have to cross a synthetic multi-exit
//!   loop as a step (#355): a synthetic selection merge in front of `M`
//!   instead, which the header's arm edges to `M` branch to and which
//!   branches on to `M`; `M`'s phis name it for those edges. The
//!   synthetic merge is tried only after the ladder pass refuses, so a
//!   shape a ladder already structures keeps its words; since #368 an
//!   arm may contain a synthetic loop exiting to the merge (chained
//!   into the selection merge) or wholly inside the arm (its own merge
//!   kept, the after/join block taking the arm edge), nested
//!   selections sharing the merge chain their synthetic merges in
//!   either allocation order (#375), and a synthetic
//!   merge that cannot nest (its header does not dominate it, an arm
//!   edge is shared, it would be a ladder step, or it would cross any
//!   other synthetic loop) is refused by name.
//! - a selection whose arms never reconverge at a real block, so their
//!   common post-dominator is the virtual exit (#369): a synthetic
//!   selection merge in front of the virtual exit instead (the
//!   `to_return` form of #349's dispatch merge). The region end
//!   blocks that may branch to it as a structured exit keep their
//!   instructions and branch to it instead of returning; it returns,
//!   with no phis. An end block inside an inner selection's arm, a
//!   loop body or a multi-exit dispatch arm keeps its own return
//!   instead: an outer selection's merge is no structured exit from
//!   those constructs. The unchanged region-entry check (a region
//!   block is entered only from the header or the region) is what
//!   dominates it by the header; a region that reaches the header,
//!   an end block entered from outside the region, a loop header,
//!   and a header inside a loop stay refused by name. Only a final
//!   `OpReturn` moves: stores, exports and discards before it stay
//!   on their paths, in their blocks.
//!
//! A conditional whose successor is the merge or continue target of an
//! enclosing loop needs no merge instruction: the validator accepts that form
//! and glslang emits it for `while`, `break` and `continue`. A branch whose
//! one arm is an `End` block reached only from that branch uses the other
//! successor as the selection merge, also as glslang does. Anything else is
//! refused with [`ShaderError::Unsupported`] rather than guessed at.
//!
//! Every loop gets a synthetic continue block. All back edges are retargeted
//! to it, so the loop has one effective continue block and the header's phi
//! arguments name a real predecessor. The loop's merge is its single outside successor,
//! but `OpLoopMerge` needs that successor dominated by the header. When it is
//! also reached from outside the loop (#342), the merge is a synthetic block
//! in front of it instead ([`MergeBlock`]): every exit branches there, its
//! phis carry the values live into the successor per exiting edge, and it
//! branches on (to an enclosing loop's synthetic merge when the exit leaves
//! that loop too), so a phi in the successor names it for the loop's edges.
//! A loop with several outside successors (#349) uses the same synthetic
//! merge for all of them and dispatches from it (see above). A ladder
//! inside such a loop (#354) keeps its steps in the body and its exits at
//! blocks of the body, at the loop's continue target, or at that synthetic
//! merge; only the multi-exit dispatch merge refuses a ladder exit, under
//! `loop exit dispatch does not nest`.
//! A selection that no ladder structures gets the analogous synthetic merge in front
//! of its post-dominator (#355, see above).
//! When block 0 is a loop header (a hand-built program can start with its
//! loop), one synthetic entry block branches to it: SPIR-V requires the
//! function's first block not to be a branch target.
//!
//! A block cannot be both a loop header and a selection header, so a loop
//! header that chooses between two body blocks is split when it is emitted:
//! the header keeps its label, its phis, `OpLoopMerge` and an unconditional
//! branch, and a second label ([`Plan::header_body`]) carries its
//! instructions, the `OpSelectionMerge` and the conditional. Edges out of the
//! header leave from the second label, which is what [`Plan::phi_parent`]
//! names.
//!
//! Core planner types, [`Plan`], [`value_at_end`], and the thin [`plan`] phase
//! orchestrator live here; topic passes live in [`dom`], [`loops`],
//! [`dispatch`], [`selection`], [`ladder`], and [`order`], with unit tests
//! under `tests/`.
mod breaks;
#[cfg(test)]
pub(crate) use breaks::MIN_EXITS;
mod dispatch;
mod dom;
mod ladder;
mod loops;
mod order;
mod selection;

use std::collections::HashMap;

use crate::ShaderError;
use crate::ir::{self, Block, Exit, Program, Reg, Value};
use dom::{common_postdominator, depths, post_dominators};
use ladder::is_allowed_synthetic_loop;
use selection::{
    allocate_selection_merge, check_selection_merges, deepest_failing_selection, failing_selections,
};

#[cfg(test)]
pub(crate) use ladder::check_ladder_loop_steps;
#[cfg(test)]
pub(crate) use order::order_loop_nodes;

/// A node in the structured program: the synthetic entry block, an IR block,
/// a synthetic continue block or a synthetic loop merge. Node ids are `block`
/// for [`Node::Block`], `blocks + loop` for [`Node::Continue`], `blocks +
/// loops` for [`Node::Entry`] and, for a loop merge, its own id (`blocks +
/// loops + entry_preheader + k` for the `k`th, reusing the entry slot when
/// there is no preheader), so a plan can index labels by node id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Node {
    Entry,
    Block(usize),
    Continue(usize),
    Merge(usize),
}

impl Node {
    pub(crate) fn id(self, blocks: usize, loops: usize) -> usize {
        match self {
            Node::Entry => blocks + loops,
            Node::Block(b) => b,
            Node::Continue(l) => blocks + l,
            Node::Merge(id) => id,
        }
    }
}

/// A target of one block edge, after back edges and loop exits are
/// retargeted. `Merge` holds the node id of a synthetic loop merge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Target {
    Block(usize),
    Continue(usize),
    Merge(usize),
}

impl Target {
    pub(crate) fn node(self, blocks: usize) -> usize {
        match self {
            Target::Block(b) => b,
            Target::Continue(l) => blocks + l,
            Target::Merge(id) => id,
        }
    }
}

#[derive(Debug)]
pub(crate) struct Loop {
    pub header: usize,
    /// Back-edge source blocks targeting `header`, deduplicated and sorted ascending.
    pub latches: Vec<usize>,
    /// The node the loop's `OpLoopMerge` names: the block after the loop, or
    /// (when `synthetic`) the id of the synthetic merge block in front of it.
    pub merge: usize,
    /// The block after the loop (its one outside successor). For a loop
    /// with several outside successors (#349) this is the first of them
    /// and carries no meaning on its own; use `successors`.
    pub after: usize,
    /// Every distinct outside successor, in first-appearance order. A
    /// one-exit loop has exactly one entry.
    pub successors: Vec<usize>,
    /// The outside successor is also reachable from outside the loop, so
    /// every exit branches to a synthetic merge block that branches on to it.
    /// A loop with several outside successors is always synthetic.
    pub synthetic: bool,
    /// Node id of the synthetic continue block.
    pub continue_node: usize,
    pub body: Vec<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LadderStep {
    Block(usize),
    Loop(usize),
    /// A private `OpReturn` replacing a shared bare empty `Exit::End` block
    /// (storing the original block index) so the ladder keeps single-entry
    /// closure without claiming the shared block in `in_ladder`.
    Return(usize),
}

#[derive(Debug)]
pub(crate) struct Ladder {
    /// Entry block of the region (single entry, dominates all internal nodes).
    pub entry: usize,
    /// Ordered steps after `entry` (topological order of internal nodes in `R \ {entry}`).
    pub steps: Vec<LadderStep>,
    /// Distinct external targets that edges leaving `R` can reach.
    /// Empty when every path in `R` ends at an internal `Exit::End` block.
    pub exits: Vec<Target>,
    /// Internal blocks belonging directly to this ladder (including `entry`,
    /// `LadderStep::Block(b)` and `loops[c].merge` for `LadderStep::Loop(c)`).
    pub blocks: Vec<bool>,
}

#[derive(Debug)]
pub(crate) struct Plan {
    /// Nodes in emission order (reverse postorder, merges last).
    pub nodes: Vec<Node>,
    pub loops: Vec<Loop>,
    /// See [`plan_with`].
    loop_dispatch_in_selection: bool,
    /// Whether a synthetic entry block branches to the original header,
    /// because block 0 is a loop header (or is otherwise a back-edge target).
    pub entry_preheader: bool,
    /// Node id of the merge for each block that needs `OpSelectionMerge`.
    pub selection: Vec<Option<usize>>,
    /// For a loop header that is also a selection (its conditional chooses
    /// between two body blocks), the label index of the block that holds the
    /// header's instructions and conditional branch. Label indices past the
    /// node ids (`blocks + loops + entry preheader`) are allocated one per
    /// split header, so a program without one has exactly one label per node.
    pub header_body: Vec<Option<usize>>,
    /// The merge of each block that heads a switch construct (`breaks`). Its
    /// `header_body` label holds its instructions and branch.
    pub switch_merge: Vec<Option<usize>>,
    /// Branches that a switch construct structures: no selection merge of the
    /// plan's and no ladder.
    pub switch_exit: Vec<bool>,
    /// The ones among them that declare a merge of their own, an
    /// `OpUnreachable` block.
    pub dead_end: Vec<bool>,
    /// Acyclic selection-DAG ladders for non-dominated merges and shared exits.
    pub ladders: Vec<Ladder>,
    /// Ladder index for each block that is a `Ladder::entry`.
    pub ladder_at: Vec<Option<usize>>,
    /// Ladder index for each block emitted as an internal step of a ladder
    /// (`LadderStep::Block(b)` or `loops[c].merge` of `LadderStep::Loop(c)`).
    pub in_ladder: Vec<Option<usize>>,
    /// Ordered nodes for each loop (`header .. continue .. merge`), used when
    /// a loop is emitted as a `LadderStep::Loop`.
    pub loop_nodes: Vec<Vec<Node>>,
    /// The loop a direct back edge (source, target) belongs to.
    back: HashMap<(usize, usize), usize>,
    /// The enclosing loop a 2-level cross-latch back edge (source, target)
    /// belongs to, routed through the inner loop's synthetic merge (#164).
    cross_back: HashMap<(usize, usize), usize>,
    /// The loops containing each block, innermost last.
    enclosing: Vec<Vec<usize>>,
    /// The synthetic merge an edge that leaves a loop is retargeted to.
    exit: HashMap<(usize, usize), usize>,
    /// The last synthetic merge before the real target of such an edge: the
    /// block a phi in the target names.
    exit_parent: HashMap<(usize, usize), usize>,
    /// For each synthetic merge, in node order: its loop, where it branches
    /// on, the exiting edges' source blocks and the inner merges it receives.
    pub merges: Vec<MergeBlock>,
    /// Edges whose emitted branch is retargeted to a synthetic dispatch
    /// merge in front of their real target (#349): `(from, to) -> node` of
    /// the synthetic merge. Only arm-exit edges to a loop's common join go
    /// through a dispatch merge that is not the join itself.
    pub retarget: HashMap<(usize, usize), usize>,
    /// Immediate dominator of each IR block (for dominance checks in the emitter).
    idom: Vec<usize>,
}

/// One synthetic loop merge (see [`Loop::synthetic`]).
#[derive(Clone, Debug)]
pub(crate) struct MergeBlock {
    pub which: usize,
    /// The node id of this merge.
    pub node: usize,
    /// The block after the loop; phis in it are the merge's phis. For a
    /// multi-exit loop's merge this is its first successor and is unused;
    /// for a dispatch merge in front of a join it is the join. For a
    /// selection merge in front of the virtual exit (#369, `to_return`)
    /// it is the virtual exit's index (`blocks.len()`), which is not a
    /// block.
    pub after: usize,
    /// Where the merge branches on: the next enclosing loop's merge when that
    /// one is synthetic too, else `after`. Unused for a multi-exit merge
    /// (its successors are `dispatch_targets`) and for a dispatch merge
    /// that ends the program (`to_return`).
    pub next: Target,
    /// Source blocks of the edges `source -> after` that this merge takes.
    /// For a multi-exit merge, every exiting edge's source; for a dispatch
    /// merge, the arm-exit blocks that branch to it instead of `after`.
    pub from_blocks: Vec<usize>,
    /// Node ids of the inner merges that branch to this one.
    pub from_merges: Vec<usize>,
    /// The loop's outside successors when it has several (#349); empty for
    /// a one-exit merge and for a dispatch merge in front of a join.
    pub successors: Vec<usize>,
    /// Every exiting edge `(source, successor)` of a multi-exit loop.
    pub edges: Vec<(usize, usize)>,
    /// The common join of a multi-exit loop's successors: the immediate
    /// post-dominator shared by the successors that continue, or `None`
    /// when every path ends without one (the dispatch merge then ends
    /// the program). Also set on the dispatch merge in front of the join.
    pub join: Option<usize>,
    /// Where the dispatch in a multi-exit merge branches for each
    /// successor, in `successors` order: the successor itself, or the
    /// dispatch merge when the successor is the join and the dispatch
    /// merge is in front of it.
    pub dispatch_targets: Vec<Target>,
    /// The dispatch selection's merge: the join itself when it is free,
    /// else the synthetic dispatch merge in front of it.
    pub dispatch_merge: Option<Target>,
    /// This entry is the synthetic dispatch merge in front of `join`
    /// (or the program end when `to_return`): its phis carry the join's
    /// phis over the arm-exit edges, and it branches on to the join.
    pub dispatch_x: bool,
    /// This merge ends the program: a dispatch merge with no join
    /// (#349), or a selection merge in front of the virtual exit
    /// (#369), whose region end blocks branch here instead of
    /// returning and which returns with no phis.
    pub to_return: bool,
    /// This merge is an unreachable synthetic merge inside an enclosing loop:
    /// either a selection merge (#81) or a multi-exit dispatch merge (#82)
    /// whose arm paths all exit the enclosing loop via its continue target,
    /// its merge, or `Exit::End`. It has zero predecessors, no phis,
    /// `after = blocks.len()`, `join = None`, and emits `OpUnreachable`.
    pub to_unreachable: bool,
    /// Whether an arm-exit edge that would go to the join can instead go
    /// to this dispatch merge: set when a successor is the join itself, so
    /// the dispatch reaches the join through the merge.
    pub from_dispatch: bool,
    /// Values defined in the loop and used in a successor's arm (or as a
    /// join phi argument from an arm): each gets a phi in the multi-exit
    /// merge over the exiting edges, and uses after the merge name it.
    pub carried: Vec<Value>,
    /// This entry is a synthetic selection merge in front of `after`
    /// (#355): its phis carry `after`'s phis over the arm-exit edges in
    /// `from_blocks`, and it branches on to `after`, which may already
    /// be another construct's merge. In front of the virtual exit
    /// (#369, `to_return`) it has no phis and returns; `from_blocks`
    /// are then the region end blocks that may branch to it as a
    /// structured exit (the rest keep their own return).
    pub selection_x: bool,
    /// The selection header this synthetic merge stands for (#355), or
    /// `None` for a loop merge or a dispatch merge.
    pub selection_header: Option<usize>,
    /// Blocks of the selection's arms (without the header or `after`)
    /// that this synthetic merge stands in front of (#355), for the
    /// ladder-step check; empty for a loop or dispatch merge.
    pub selection_region: Vec<usize>,
}

impl Plan {
    /// Where an edge from block `from` to block `to` goes after retargeting.
    pub(crate) fn target(&self, from: usize, to: usize) -> Target {
        match self.back.get(&(from, to)) {
            Some(&which) => Target::Continue(which),
            None => match self.exit.get(&(from, to)) {
                Some(&merge) => Target::Merge(merge),
                None => Target::Block(to),
            },
        }
    }

    /// The loop whose direct back edge `(from, to)` targets `to`, if any.
    pub(crate) fn back_loop(&self, from: usize, to: usize) -> Option<usize> {
        self.back.get(&(from, to)).copied()
    }

    /// The enclosing loop whose cross-latch back edge `(from, to)` exits a
    /// nested loop to continue `to`, if any.
    pub(crate) fn cross_back_loop(&self, from: usize, to: usize) -> Option<usize> {
        self.cross_back.get(&(from, to)).copied()
    }

    /// Whether loop `which` has any latch nested inside an immediate child loop.
    pub(crate) fn has_cross_latches(&self, which: usize) -> bool {
        self.cross_back.values().any(|&l| l == which)
    }

    /// Whether loop `which`'s synthetic continue block needs `OpPhi`s (either
    /// multiple latches or any cross latch routed through an inner loop merge).
    pub(crate) fn needs_continue_phis(&self, which: usize) -> bool {
        self.loops[which].latches.len() > 1 || self.has_cross_latches(which)
    }

    /// The immediate enclosing loop of `which`, if any.
    pub(crate) fn immediate_outer_loop(&self, which: usize) -> Option<usize> {
        self.enclosing[self.loops[which].header]
            .iter()
            .rev()
            .find(|&&l| l != which)
            .copied()
    }

    /// The label a phi in `to` names for the value coming from `from`.
    pub(crate) fn phi_parent(&self, from: usize, to: usize) -> usize {
        match self.back.get(&(from, to)) {
            Some(&which) => self.enclosing.len() + which,
            None => match self.exit_parent.get(&(from, to)) {
                Some(&merge) => merge,
                None => self.header_body[from].unwrap_or(from),
            },
        }
    }

    /// The last synthetic merge on the way out of the loops that the edge
    /// `from -> to` leaves: the label a phi in `to` names for it.
    pub(crate) fn exit_merge(&self, from: usize, to: usize) -> Option<usize> {
        self.exit_parent.get(&(from, to)).copied()
    }

    /// The node id of the synthetic selection merge in front of the
    /// virtual exit (#369) that end block `block` branches to instead
    /// of returning, if it is one of that merge's region end blocks.
    pub(crate) fn return_merge(&self, block: usize) -> Option<usize> {
        self.merges
            .iter()
            .find(|merge| {
                merge.selection_x && merge.to_return && merge.from_blocks.contains(&block)
            })
            .map(|merge| merge.node)
    }

    /// The synthetic merge block with node id `node`.
    pub(crate) fn merge_block(&self, node: usize) -> &MergeBlock {
        self.merges
            .iter()
            .find(|merge| merge.node == node)
            .expect("a merge node id")
    }

    /// Whether block `a` dominates block `b` in the original CFG.
    pub(crate) fn block_dominates(&self, a: usize, mut b: usize) -> bool {
        loop {
            if a == b {
                return true;
            }
            let parent = self.idom[b];
            if parent == b || parent == usize::MAX {
                return false;
            }
            b = parent;
        }
    }

    /// How many node ids a plan labels: the blocks, the continue blocks, the
    /// entry preheader when there is one, one per synthetic loop merge
    /// (including a dispatch merge in front of a join, #349, and a
    /// synthetic selection merge in front of a shared merge, #355) and
    /// one per split loop header (`header_body`). Node ids are allocated
    /// in that order, so every id is below this count.
    pub(crate) fn node_count(&self) -> usize {
        self.enclosing.len()
            + self.loops.len()
            + usize::from(self.entry_preheader)
            + self.merges.len()
            + self.header_body.iter().flatten().count()
    }

    /// How many labels the emitter allocates: one per node id.
    pub(crate) fn label_count(&self) -> usize {
        self.node_count()
    }

    /// Node ids of every merge and continue target of the loops enclosing
    /// `block`. A branch to one of them is a loop exit or continue and needs
    /// no selection merge.
    fn exits_of(&self, block: usize) -> Vec<usize> {
        let mut exits = Vec::new();
        for &which in &self.enclosing[block] {
            exits.push(self.loops[which].merge);
            exits.push(self.loops[which].continue_node);
            if self.loops[which].synthetic {
                // Not a branch target (the exits go to the synthetic merge),
                // but a selection inside the loop must not merge there.
                exits.extend(self.loops[which].successors.iter().copied());
            }
        }
        exits
    }
}

fn unsupported(offset: usize, what: &'static str) -> ShaderError {
    ShaderError::Unsupported { offset, what }
}

/// The value `reg` holds at the end of `block`: its phi or last write in
/// the block, else the value its single predecessor (or every predecessor,
/// when they agree) holds. `None` when the paths disagree without a phi
/// (a malformed hand-built program) or the register is an undefined input.
pub(crate) fn value_at_end(program: &Program, block: usize, reg: Reg) -> Option<Value> {
    fn go(
        blocks: &[Block],
        inputs: &[(Reg, Value)],
        block: usize,
        reg: Reg,
        memo: &mut HashMap<(usize, Reg), Option<Value>>,
        visiting: &mut std::collections::HashSet<(usize, Reg)>,
    ) -> Option<Value> {
        if let Some(&value) = memo.get(&(block, reg)) {
            return value;
        }
        if !visiting.insert((block, reg)) {
            return None;
        }
        let block_ref = &blocks[block];
        let mut value = block_ref
            .insts
            .iter()
            .rev()
            .find_map(|inst| inst.write(reg));
        if value.is_none() {
            value = block_ref
                .phis
                .iter()
                .find(|phi| phi.reg == reg)
                .map(|phi| phi.value);
        }
        if value.is_none() {
            let mut preds = block_ref.preds.iter();
            match preds.next() {
                None => {
                    value = inputs
                        .iter()
                        .find(|(input, _)| *input == reg)
                        .map(|&(_, input)| input);
                }
                Some(&pred) => {
                    let first = go(blocks, inputs, pred, reg, memo, visiting);
                    if preds.all(|&other| {
                        other == pred || go(blocks, inputs, other, reg, memo, visiting) == first
                    }) {
                        value = first;
                    }
                }
            }
        }
        visiting.remove(&(block, reg));
        memo.insert((block, reg), value);
        value
    }
    go(
        &program.blocks,
        &program.inputs,
        block,
        reg,
        &mut HashMap::new(),
        &mut std::collections::HashSet::new(),
    )
}

/// Build the structured plan for `program`, or refuse the control flow.
pub(crate) fn plan(program: &Program) -> Result<Plan, ShaderError> {
    // The wider rule is tried only for a refused graph, so it changes no
    // module that the strict rule already builds.
    plan_with(program, false).or_else(|refusal| plan_with(program, true).map_err(|_| refusal))
}

/// [`plan`], where `loop_dispatch_in_selection` lets a ladder that steps
/// through a multi-exit loop sit inside a synthetic selection merge.
fn plan_with(program: &Program, loop_dispatch_in_selection: bool) -> Result<Plan, ShaderError> {
    let blocks = &program.blocks;
    let n = blocks.len();
    if n == 0 {
        return Err(ShaderError::Malformed("program has no blocks"));
    }
    for block in blocks {
        if block.exit == Exit::Indirect {
            return Err(unsupported(block.offset, "indirect branch"));
        }
        let mut preds = block.preds.clone();
        preds.sort_unstable();
        if preds.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(unsupported(block.offset, "two edges from one block"));
        }
    }
    // The entry block is the function's first block; spirv-val rejects any
    // branch to it ("First block ... is targeted by block ..."). A program
    // can start with its loop header (a hand-built `Program`; `ir::build`
    // refuses a machine branch to offset 0), so emit one synthetic entry
    // block that falls through to the original header. A phi in that header
    // gets one more operand from the synthetic entry: the register's value
    // before the loop (its program input, or OpUndef when there is none).
    let entry_preheader = blocks
        .iter()
        .any(|block| block.exit.successors().contains(&0));

    let order = ir::reverse_postorder(blocks);
    if order.len() != n {
        return Err(unsupported(blocks[0].offset, "unreachable block"));
    }
    let mut index = vec![usize::MAX; n];
    for (i, &block) in order.iter().enumerate() {
        index[block] = i;
    }
    let idom = ir::idoms(blocks, &order, &index);
    let dominates = |a: usize, mut b: usize| {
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

    let loops::DiscoveredLoops {
        loops,
        enclosing,
        back,
        cross_back,
        exit,
        exit_parent,
        mut merges,
    } = loops::discover_loops(blocks, entry_preheader, &index, &dominates)?;

    let pdom = post_dominators(blocks)?;
    let depth = depths(&pdom, n);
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

    dispatch::analyze_multi_exit_loops(blocks, &loops, &enclosing, &mut merges, &dominates, &lca)?;

    let mut plan = Plan {
        nodes: Vec::new(),
        loops,
        entry_preheader,
        selection: vec![None; n],
        header_body: vec![None; n],
        switch_merge: vec![None; n],
        switch_exit: vec![false; n],
        dead_end: vec![false; n],
        ladders: Vec::new(),
        ladder_at: vec![None; n],
        in_ladder: vec![None; n],
        loop_nodes: Vec::new(),
        back,
        cross_back,
        enclosing,
        exit,
        exit_parent,
        merges,
        retarget: HashMap::new(),
        idom: idom.clone(),
        loop_dispatch_in_selection,
    };

    let deferred_headers = selection::plan_plain_selections(&mut plan, blocks, &dominates, &lca)?;

    breaks::plan_exits_and_ladders(
        &mut plan,
        blocks,
        &order,
        &idom,
        &pdom,
        &dominates,
        &deferred_headers,
    )?;

    dispatch::plan_multi_exit_dispatches(&mut plan, blocks, &idom, &dominates)?;

    ladder::check_ladder_loops_post_dispatch(&plan, blocks)?;

    order::build_loop_nodes(&mut plan, blocks)?;

    plan.nodes = order::order_nodes(&plan, blocks)?;
    Ok(plan)
}

#[cfg(test)]
mod tests;
