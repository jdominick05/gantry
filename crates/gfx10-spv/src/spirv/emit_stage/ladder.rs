use super::*;
use crate::spirv::work_count::{self, Work};

/// Minimum number of steps before a ladder switches from linear `if (state == i)`
/// headers to chunked `OpLoop` + `OpSwitch` dispatch.
pub(super) const COMPACT_LADDER_MIN_STEPS: usize = 32;

/// Number of active steps per `OpLoop` + `OpSwitch` chunk. Chunking keeps
/// cross-chunk values in SSA via a single `OpLoad` at each chunk's exit rather
/// than reloading at every later step or paying `O(N)` arms per loop-header phi.
pub(super) const COMPACT_LADDER_CHUNK_SIZE: usize = 128;

fn ladder_effective_target(plan: &crate::cfg::Plan, from: usize, to: usize) -> crate::cfg::Target {
    if let Some(&node) = plan.retarget.get(&(from, to)) {
        crate::cfg::Target::Merge(node)
    } else {
        plan.target(from, to)
    }
}

fn ladder_phi_target_in(plan: &crate::cfg::Plan, from: usize, to: usize) -> Option<usize> {
    match ladder_effective_target(plan, from, to) {
        crate::cfg::Target::Block(tb) => Some(tb),
        crate::cfg::Target::Merge(_) => Some(to),
        crate::cfg::Target::Continue(w) if plan.needs_continue_phis(w) => {
            Some(plan.loops[w].header)
        }
        crate::cfg::Target::Continue(_) => None,
    }
}

fn ladder_multi_exit_mid(plan: &crate::cfg::Plan, ladder: &crate::cfg::Ladder) -> Option<usize> {
    ladder.exits.iter().find_map(|exit| match *exit {
        crate::cfg::Target::Merge(mid) if plan.merge_block(mid).successors.len() > 1 => Some(mid),
        _ => None,
    })
}

fn ladder_target_sel_of(
    program: &Program,
    plan: &crate::cfg::Plan,
    multi_exit_mid: Option<usize>,
    out_b: usize,
) -> Option<u32> {
    let mid = multi_exit_mid?;
    let merge = plan.merge_block(mid);
    program.blocks[out_b]
        .exit
        .successors()
        .into_iter()
        .find(|&succ| plan.target(out_b, succ) == crate::cfg::Target::Merge(mid))
        .map(|succ| {
            merge
                .successors
                .iter()
                .position(|&s| s == succ)
                .expect("a loop successor") as u32
        })
}

#[allow(clippy::too_many_arguments)]
fn compute_empty_step_folds(
    program: &Program,
    plan: &crate::cfg::Plan,
    live: &std::collections::HashSet<Value>,
    root_ptrs: &HashMap<Value, PtrClass>,
    casts: &HashMap<(usize, usize, Value), u32>,
    mesh_join: Option<usize>,
    ladder: &crate::cfg::Ladder,
    multi_exit_mid: Option<usize>,
) -> (
    Vec<bool>,
    Vec<usize>,
    HashMap<crate::cfg::Target, crate::cfg::Target>,
) {
    let m = ladder.steps.len();
    let mut has_edge_cast = std::collections::HashSet::new();
    for &(from, _, _) in casts.keys() {
        has_edge_cast.insert(from);
    }
    let mut folded = vec![false; m];
    let mut raw_fold: HashMap<crate::cfg::Target, crate::cfg::Target> = HashMap::new();
    for (i, &step) in ladder.steps.iter().enumerate() {
        let crate::cfg::LadderStep::Block(b) = step else {
            continue;
        };
        let block = &program.blocks[b];
        let Exit::Jump(succ) = block.exit else {
            continue;
        };
        // `ir::build` retains the terminator `s_branch` inside `block.insts`,
        // which emits no SPIR-V instruction in `StageEmit::body`.
        let is_empty_jump = block
            .insts
            .iter()
            .all(|inst| inst.writes.is_empty() && inst.name() == "s_branch");
        if !is_empty_jump || mesh_join == Some(b) || has_edge_cast.contains(&b) {
            continue;
        }
        if multi_exit_mid.is_some()
            && ladder_target_sel_of(program, plan, multi_exit_mid, b).is_some()
        {
            continue;
        }
        if block
            .phis
            .iter()
            .any(|p| live.contains(&p.value) && !root_ptrs.contains_key(&p.value))
        {
            continue;
        }
        // Do not fold a block whose outgoing edge feeds a live non-root phi
        // in its target block (the target's phi lists `b` as a predecessor).
        let feeds_live_phi = ladder_phi_target_in(plan, b, succ).is_some_and(|tb| {
            let target_block = &program.blocks[tb];
            target_block.preds.contains(&b)
                && target_block
                    .phis
                    .iter()
                    .any(|p| live.contains(&p.value) && !root_ptrs.contains_key(&p.value))
        });
        if feeds_live_phi {
            continue;
        }
        let target = ladder_effective_target(plan, b, succ);
        if target == crate::cfg::Target::Block(b) {
            continue;
        }
        folded[i] = true;
        raw_fold.insert(crate::cfg::Target::Block(b), target);
    }
    let mut fold_map: HashMap<crate::cfg::Target, crate::cfg::Target> = HashMap::new();
    for &src in raw_fold.keys() {
        let dst = StageEmit::resolve_folded_target(src, &raw_fold);
        fold_map.insert(src, dst);
    }
    let active: Vec<usize> = (0..m).filter(|&i| !folded[i]).collect();
    (folded, active, fold_map)
}

/// Returns `true` when `ladder` will actually take the compacted chunked
/// `OpLoop` + `OpSwitch` emission path (measured on post-fold active steps).
pub(super) fn will_compact_ladder(
    program: &Program,
    plan: &crate::cfg::Plan,
    live: &std::collections::HashSet<Value>,
    root_ptrs: &HashMap<Value, PtrClass>,
    casts: &HashMap<(usize, usize, Value), u32>,
    mesh_join: Option<usize>,
    ladder: &crate::cfg::Ladder,
) -> bool {
    if ladder.steps.len() < COMPACT_LADDER_MIN_STEPS {
        return false;
    }
    let multi_exit_mid = ladder_multi_exit_mid(plan, ladder);
    let (_, active, _) = compute_empty_step_folds(
        program,
        plan,
        live,
        root_ptrs,
        casts,
        mesh_join,
        ladder,
        multi_exit_mid,
    );
    active.len() >= COMPACT_LADDER_MIN_STEPS
}

struct LadderCtx<'a> {
    l_idx: usize,
    b0: usize,
    n: usize,
    m: usize,
    multi_exit_mid: Option<usize>,
    multi_sel: bool,
    single_sel_id: Option<u32>,
    block_stage: Vec<Option<usize>>,
    active: Vec<usize>,
    folded: Vec<bool>,
    state_of: HashMap<crate::cfg::Target, u32>,
    fold_map: HashMap<crate::cfg::Target, crate::cfg::Target>,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl StageEmit<'_> {
    fn ladder_undef(&self, ty: Ty) -> u32 {
        let (u32_undef, f32_undef, bool_undef) =
            self.ladder_undefs.expect("ladder undefs allocated");
        match ty {
            Ty::U32 => u32_undef,
            Ty::F32 => f32_undef,
            Ty::Bool => bool_undef,
        }
    }

    fn ladder_fn_ptr(&self, ty: Ty) -> u32 {
        let (u32_ptr, f32_ptr, bool_ptr) = self
            .ladder_fn_ptrs
            .expect("ladder function pointer types allocated");
        match ty {
            Ty::U32 => u32_ptr,
            Ty::F32 => f32_ptr,
            Ty::Bool => bool_ptr,
        }
    }

    fn alloc_ladder_fn_var(&self, writer: &mut Writer, ty: Ty) -> u32 {
        let var_id = writer.id();
        let ptr_ty = self.ladder_fn_ptr(ty);
        self.ladder_fn_vars.borrow_mut().push((ptr_ty, var_id));
        var_id
    }

    fn validate_ladder_phi(
        &self,
        defined: &mut std::collections::HashSet<Value>,
        index: usize,
        phi: &crate::ir::Phi,
    ) -> Result<bool, ShaderError> {
        if !self.live.contains(&phi.value) {
            return Ok(false);
        }
        if self.root_ptrs.contains_key(&phi.value) {
            defined.insert(phi.value);
            return Ok(false);
        }
        // The checks below read what stays fixed for the module, and that an arm has a
        // slot, which is never taken away: a phi that passed once passes again. Every
        // step of a ladder that leads to a join asks about the join's phis, so checking
        // the arms each time takes the steps times the arms.
        if self.checked_ladder_phis.borrow().contains(&phi.value) {
            defined.insert(phi.value);
            return Ok(true);
        }
        let block = &self.program.blocks[index];
        if let Some(class) = phi.args.iter().find_map(|arg| self.root_ptrs.get(arg))
            && !self.root_ptr_data_phi_allowed(index, phi)
        {
            return Err(ShaderError::Unsupported {
                offset: block.offset,
                what: class.read_as_data(),
            });
        }
        if self.pc_rel.is_mixed_phi(phi.value) && !self.pc_rel.is_disjoint_mixed_phi(phi.value) {
            return Err(ShaderError::Unsupported {
                offset: block.offset,
                what: "pc pointer read as data",
            });
        }
        if block.preds.len() != phi.args.len() || block.preds.is_empty() {
            return Err(ShaderError::Malformed("phi without matching predecessors"));
        }
        for (pos, &arg) in phi.args.iter().enumerate() {
            work_count::count(Work::PhiArmChecks);
            let eff_arg = self.pc_rel.mixed_phi_arg(phi.value, arg);
            if eff_arg != phi.value && !self.phi_mask_arm_allowed(phi, block, pos, eff_arg) {
                return Err(ShaderError::Unsupported {
                    offset: block.offset,
                    what: "phi mask",
                });
            }
            self.phi_arg_id(phi, arg, block.offset)?;
        }
        self.checked_ladder_phis.borrow_mut().insert(phi.value);
        defined.insert(phi.value);
        Ok(true)
    }

    fn effective_target(&self, from: usize, to: usize) -> crate::cfg::Target {
        ladder_effective_target(self.plan, from, to)
    }

    fn resolve_folded_target(
        target: crate::cfg::Target,
        fold_map: &HashMap<crate::cfg::Target, crate::cfg::Target>,
    ) -> crate::cfg::Target {
        let mut cur = target;
        let mut hops = 0usize;
        while let Some(&next) = fold_map.get(&cur) {
            if next == cur || hops > fold_map.len() {
                break;
            }
            cur = next;
            hops += 1;
        }
        cur
    }

    fn ladder_next_state(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        block_index: usize,
        state_of: &HashMap<crate::cfg::Target, u32>,
    ) -> Result<u32, ShaderError> {
        let block = &self.program.blocks[block_index];
        match block.exit {
            Exit::Jump(target) => {
                let target = self.effective_target(block_index, target);
                let state = state_of[&target];
                self.constant(Ty::U32, state, block.offset)
            }
            Exit::Branch { taken, not_taken } => {
                let condition = self.branch_condition(writer, defined, block_index)?;
                let branch = block
                    .insts
                    .iter()
                    .rev()
                    .find(|inst| inst.name().starts_with("s_cbranch_"))
                    .ok_or(ShaderError::Malformed("branch without an instruction"))?;
                let invert = matches!(
                    branch.name(),
                    "s_cbranch_scc0" | "s_cbranch_vccz" | "s_cbranch_execz"
                );
                let (first, second) = if invert {
                    (not_taken, taken)
                } else {
                    (taken, not_taken)
                };
                let t1 = self.effective_target(block_index, first);
                let t2 = self.effective_target(block_index, second);
                let s1 = state_of[&t1];
                let s2 = state_of[&t2];
                let c1 = self.constant(Ty::U32, s1, block.offset)?;
                if s1 == s2 {
                    return Ok(c1);
                }
                let c2 = self.constant(Ty::U32, s2, block.offset)?;
                let id = writer.id();
                writer.op(OP_SELECT, &[self.u32_type, id, condition, c1, c2]);
                Ok(id)
            }
            Exit::End | Exit::Indirect => Err(ShaderError::Unsupported {
                offset: block.offset,
                what: "indirect branch",
            }),
        }
    }

    fn step_defined_live_after(
        &self,
        step: crate::cfg::LadderStep,
        step_stage: usize,
        block_stage: &[Option<usize>],
        multi_exit_mid: Option<usize>,
    ) -> Vec<Value> {
        let n = self.program.blocks.len();
        let mut in_step = vec![false; n];
        let mut defined_in_step = Vec::new();
        let mut seen_in_step = std::collections::HashSet::new();
        let mut push_val = |v: Value| {
            if self.live.contains(&v) && !self.root_ptrs.contains_key(&v) && seen_in_step.insert(v)
            {
                defined_in_step.push(v);
            }
        };
        match step {
            crate::cfg::LadderStep::Block(b) => {
                in_step[b] = true;
                for inst in &self.program.blocks[b].insts {
                    for &(_, v) in &inst.writes {
                        push_val(v);
                    }
                }
            }
            crate::cfg::LadderStep::Loop(c) => {
                let lp = &self.plan.loops[c];
                for (b, &in_body) in lp.body.iter().enumerate() {
                    if in_body {
                        in_step[b] = true;
                    }
                }
                for (b, &in_arm) in self.plan.loop_dispatch_arms(c).iter().enumerate() {
                    if in_arm {
                        in_step[b] = true;
                    }
                }
                if !lp.synthetic {
                    in_step[lp.merge] = true;
                }
                for (b, &flag) in in_step.iter().enumerate() {
                    if !flag {
                        continue;
                    }
                    for phi in &self.program.blocks[b].phis {
                        push_val(phi.value);
                    }
                    for inst in &self.program.blocks[b].insts {
                        for &(_, v) in &inst.writes {
                            push_val(v);
                        }
                    }
                }
            }
            crate::cfg::LadderStep::Return(_) => {}
        }
        if defined_in_step.is_empty() {
            return defined_in_step;
        }
        let carried_needed: Option<std::collections::HashSet<Value>> =
            multi_exit_mid.map(|mid| self.plan.merge_block(mid).carried.iter().copied().collect());
        let is_needed = |v: &Value| -> bool {
            if carried_needed.as_ref().is_some_and(|s| s.contains(v)) {
                return true;
            }
            if self.read_blocks.get(v).is_some_and(|blocks| {
                blocks
                    .iter()
                    .any(|&b| !in_step[b] && block_stage[b].is_none_or(|st| st > step_stage))
            }) {
                return true;
            }
            self.phi_uses.get(v).is_some_and(|uses| {
                uses.iter().any(|&(phi_b, pred)| {
                    !in_step[phi_b]
                        && (!in_step[pred]
                            || self.loops_by_header[phi_b].is_some_and(|c| {
                                !self.plan.needs_continue_phis(c)
                                    && self.plan.loops[c].latches[0] == pred
                            }))
                })
            })
        };
        defined_in_step.retain(is_needed);
        defined_in_step
    }

    fn ladder_step_entry(&self, step: crate::cfg::LadderStep) -> usize {
        match step {
            crate::cfg::LadderStep::Block(b) | crate::cfg::LadderStep::Return(b) => b,
            crate::cfg::LadderStep::Loop(c) => self.plan.loops[c].header,
        }
    }

    fn ladder_step_exit_node(&self, step: crate::cfg::LadderStep, n: usize) -> usize {
        match step {
            crate::cfg::LadderStep::Block(b) | crate::cfg::LadderStep::Return(b) => b,
            crate::cfg::LadderStep::Loop(c) => {
                let lp = &self.plan.loops[c];
                if lp.synthetic && lp.successors.len() > 1 {
                    self.plan
                        .merge_block(lp.merge)
                        .dispatch_merge
                        .expect("multi-exit ladder dispatch_x")
                        .node(n)
                } else {
                    lp.merge
                }
            }
        }
    }

    fn ladder_step_is_synthetic_loop(&self, step: crate::cfg::LadderStep) -> bool {
        matches!(step, crate::cfg::LadderStep::Loop(c) if self.plan.loops[c].synthetic)
    }

    fn ladder_step_is_end(&self, step: crate::cfg::LadderStep) -> bool {
        match step {
            crate::cfg::LadderStep::Block(b) => self.program.blocks[b].exit == Exit::End,
            crate::cfg::LadderStep::Loop(c) => {
                let lp = &self.plan.loops[c];
                if !lp.synthetic {
                    self.program.blocks[lp.merge].exit == Exit::End
                } else if lp.successors.len() > 1 {
                    self.plan.merge_block(lp.merge).join.is_none()
                } else {
                    false
                }
            }
            crate::cfg::LadderStep::Return(_) => true,
        }
    }

    fn ladder_phi_target(&self, from: usize, to: usize) -> Option<usize> {
        ladder_phi_target_in(self.plan, from, to)
    }

    fn ladder_step_offset(&self, step: crate::cfg::LadderStep) -> usize {
        match step {
            crate::cfg::LadderStep::Block(b) | crate::cfg::LadderStep::Return(b) => {
                self.program.blocks[b].offset
            }
            crate::cfg::LadderStep::Loop(c) => {
                self.program.blocks[self.plan.loops[c].header].offset
            }
        }
    }

    pub(super) fn emit_ladder(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        l_idx: usize,
    ) -> Result<(), ShaderError> {
        let ladder = &self.plan.ladders[l_idx];
        let n = self.program.blocks.len();
        let m = ladder.steps.len();

        let from_ladder = |pred: usize| {
            ladder.blocks[pred]
                || ladder.steps.iter().any(|&step| {
                    matches!(
                        step,
                        crate::cfg::LadderStep::Loop(c)
                            if !self.ladder_step_is_end(step)
                                && self.plan.loops[c].synthetic
                                && self.plan.loop_step_owns_block(c, pred)
                    )
                })
        };
        let is_ladder_exit = |from: usize, to: usize, tb: usize| -> bool {
            let target = self.effective_target(from, to);
            ladder.exits.contains(&target) || ladder.exits.contains(&crate::cfg::Target::Block(tb))
        };

        let multi_exit_mid = ladder_multi_exit_mid(self.plan, ladder);
        let target_sel_of = |out_b: usize| -> Option<u32> {
            ladder_target_sel_of(self.program, self.plan, multi_exit_mid, out_b)
        };
        let mut distinct_sel: Vec<u32> = Vec::new();
        if multi_exit_mid.is_some() {
            if let Some(k) = target_sel_of(ladder.entry) {
                distinct_sel.push(k);
            }
            for &step in &ladder.steps {
                if !self.ladder_step_is_end(step)
                    && !self.ladder_step_is_synthetic_loop(step)
                    && let Some(k) = target_sel_of(self.ladder_step_exit_node(step, n))
                    && !distinct_sel.contains(&k)
                {
                    distinct_sel.push(k);
                }
            }
        }
        let multi_sel = distinct_sel.len() > 1;
        let single_sel_id = (distinct_sel.len() == 1)
            .then(|| {
                self.constant(
                    Ty::U32,
                    distinct_sel[0],
                    self.program.blocks[ladder.entry].offset,
                )
            })
            .transpose()?;

        let (folded, active, fold_map) = compute_empty_step_folds(
            self.program,
            self.plan,
            self.live,
            self.root_ptrs,
            self.casts,
            self.mesh.and_then(|mm| mm.plan.join_block()),
            ladder,
            multi_exit_mid,
        );

        let k_len = active.len();
        let mut state_of: HashMap<crate::cfg::Target, u32> = HashMap::new();
        for (pos, &i) in active.iter().enumerate() {
            let step = ladder.steps[i];
            state_of.insert(
                crate::cfg::Target::Block(self.ladder_step_entry(step)),
                pos as u32,
            );
        }
        for (j, &exit) in ladder.exits.iter().enumerate() {
            state_of.insert(exit, (k_len + j) as u32);
        }
        for (&src, &dst) in &fold_map {
            let st = state_of[&dst];
            state_of.insert(src, st);
        }

        let mut block_stage: Vec<Option<usize>> = vec![None; n];
        block_stage[ladder.entry] = Some(0);
        for (i, &step) in ladder.steps.iter().enumerate() {
            let st = i + 1;
            match step {
                crate::cfg::LadderStep::Block(b) | crate::cfg::LadderStep::Return(b) => {
                    block_stage[b] = Some(st);
                }
                crate::cfg::LadderStep::Loop(c) => {
                    let lp = &self.plan.loops[c];
                    for (b, &in_body) in lp.body.iter().enumerate() {
                        if in_body {
                            block_stage[b] = Some(st);
                        }
                    }
                    for (b, &in_arm) in self.plan.loop_dispatch_arms(c).iter().enumerate() {
                        if in_arm {
                            block_stage[b] = Some(st);
                        }
                    }
                    if !lp.synthetic {
                        block_stage[lp.merge] = Some(st);
                    }
                }
            }
        }

        // Emit `ladder.entry` (`b0`).
        let b0 = ladder.entry;
        writer.op(OP_LABEL, &[self.labels[b0]]);
        self.reset_block_caches();
        if b0 == 0 && !self.plan.entry_preheader {
            self.inputs(writer, defined)?;
        }
        if let Some(which) = self.loops_by_header[b0] {
            self.emit_loop_counter_phi(writer, which);
        }
        for phi in &self.program.blocks[b0].phis {
            self.phi(writer, defined, b0, phi)?;
        }
        if let Some(body) = self.plan.header_body[b0] {
            let which = self.loops_by_header[b0];
            self.split_header(writer, which.expect("a split header heads a loop"), body);
        }
        self.mesh_join(writer, b0)?;
        for (inst_index, inst) in self.program.blocks[b0].insts.iter().enumerate() {
            self.body(writer, defined, inst, (b0, inst_index))?;
        }
        self.edge_casts(writer, defined, b0)?;
        let prev_state = self.ladder_next_state(writer, defined, b0, &state_of)?;

        let ctx = LadderCtx {
            l_idx,
            b0,
            n,
            m,
            multi_exit_mid,
            multi_sel,
            single_sel_id,
            block_stage,
            active,
            folded,
            state_of,
            fold_map,
            _marker: std::marker::PhantomData,
        };

        if ctx.active.len() >= COMPACT_LADDER_MIN_STEPS && self.ladder_fn_ptrs.is_some() {
            return self.emit_ladder_compact(
                writer,
                defined,
                ladder,
                &ctx,
                prev_state,
                &from_ladder,
                &is_ladder_exit,
                &target_sel_of,
            );
        }

        self.emit_ladder_linear(
            writer,
            defined,
            ladder,
            &ctx,
            prev_state,
            &from_ladder,
            &is_ladder_exit,
            &target_sel_of,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_ladder_linear(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        ladder: &crate::cfg::Ladder,
        ctx: &LadderCtx<'_>,
        mut prev_state: u32,
        from_ladder: &dyn Fn(usize) -> bool,
        is_ladder_exit: &dyn Fn(usize, usize, usize) -> bool,
        target_sel_of: &dyn Fn(usize) -> Option<u32>,
    ) -> Result<(), ShaderError> {
        let b0 = ctx.b0;
        let n = ctx.n;
        let k_len = ctx.active.len();
        let mut sel_acc = if ctx.multi_sel {
            target_sel_of(b0)
                .map(|k| self.constant(Ty::U32, k, self.program.blocks[b0].offset))
                .transpose()?
        } else {
            None
        };

        let mut acc: HashMap<(usize, Value), u32> = HashMap::new();
        let mut b0_succs = self.program.blocks[b0].exit.successors();
        b0_succs.sort_unstable();
        b0_succs.dedup();
        for succ in b0_succs {
            let Some(tb) = self.ladder_phi_target(b0, succ) else {
                continue;
            };
            if !ladder.blocks[tb] && !is_ladder_exit(b0, succ, tb) {
                continue;
            }
            let target_block = &self.program.blocks[tb];
            for phi in &target_block.phis {
                if !self.validate_ladder_phi(defined, tb, phi)? {
                    continue;
                }
                let pos = target_block
                    .preds
                    .iter()
                    .position(|&p| p == b0)
                    .ok_or(ShaderError::Malformed("phi predecessor"))?;
                let arg = phi.args[pos];
                let arg_id = self.phi_arg_id(phi, arg, target_block.offset)?;
                let val_id = match self.casts.get(&(b0, tb, phi.value)) {
                    Some(&id) => id,
                    None => arg_id,
                };
                acc.insert((tb, phi.value), val_id);
            }
        }

        let mut prev_header_label = self.labels[self.plan.header_body[b0].unwrap_or(b0)];
        if k_len == 0 {
            self.emit_ladder_exits(
                writer,
                ladder,
                ctx,
                prev_state,
                prev_header_label,
                sel_acc,
                &acc,
                from_ladder,
                target_sel_of,
            )?;
            return Ok(());
        }

        let num_headers = if ladder.exits.is_empty() {
            k_len - 1
        } else {
            k_len
        };
        let h_labels: Vec<u32> = (0..num_headers).map(|_| writer.id()).collect();
        let step_labels: Vec<u32> = ctx
            .active
            .iter()
            .map(|&i| match ladder.steps[i] {
                crate::cfg::LadderStep::Return(_) => writer.id(),
                step => self.labels[self.ladder_step_entry(step)],
            })
            .collect();

        let mut last_pred_in_ladder: HashMap<usize, usize> = HashMap::new();
        for (pos, &i) in ctx.active.iter().enumerate() {
            let step = ladder.steps[i];
            if matches!(step, crate::cfg::LadderStep::Return(_)) {
                continue;
            }
            if let crate::cfg::LadderStep::Loop(c) = step
                && self.plan.loops[c].synthetic
            {
                let lp = &self.plan.loops[c];
                if lp.successors.len() > 1 {
                    if let Some(j) = self.plan.merge_block(lp.merge).join {
                        last_pred_in_ladder.insert(j, pos);
                    }
                } else {
                    last_pred_in_ladder.insert(lp.after, pos);
                }
                continue;
            }
            let out_b = self.ladder_step_exit_node(step, n);
            for succ in self.program.blocks[out_b].exit.successors() {
                if let Some(tb) = self.ladder_phi_target(out_b, succ) {
                    last_pred_in_ladder.insert(tb, pos);
                }
            }
        }
        let mut is_step_block = vec![false; n];
        for &i in &ctx.active {
            if let crate::cfg::LadderStep::Block(b) = ladder.steps[i] {
                is_step_block[b] = true;
            }
        }

        if k_len == 1 && ladder.exits.is_empty() {
            writer.op(OP_BRANCH, &[step_labels[0]]);
        } else {
            let zero_c = self.constant(Ty::U32, 0, self.program.blocks[b0].offset)?;
            let cond0 = writer.id();
            writer.op(OP_I_EQUAL, &[self.bool_type, cond0, prev_state, zero_c]);
            writer.op(OP_SELECTION_MERGE, &[h_labels[0], 0]);
            writer.op(OP_BRANCH_CONDITIONAL, &[cond0, step_labels[0], h_labels[0]]);
        }

        for (pos, &i) in ctx.active.iter().enumerate() {
            let step = ladder.steps[i];
            let out_node = self.ladder_step_exit_node(step, n);
            let is_synth = self.ladder_step_is_synthetic_loop(step);
            let is_end = self.ladder_step_is_end(step);
            let step_offset = self.ladder_step_offset(step);

            let mut swapped: Vec<(Value, u32, u32)> = Vec::new();
            if !is_end {
                for v in
                    self.step_defined_live_after(step, i + 1, &ctx.block_stage, ctx.multi_exit_mid)
                {
                    let outer_id = self.slot(v, step_offset)?;
                    let inner_id = writer.id();
                    swapped.push((v, outer_id, inner_id));
                    self.slots.borrow_mut().insert(v, inner_id);
                }
            }

            match step {
                crate::cfg::LadderStep::Block(b) => {
                    writer.op(OP_LABEL, &[self.labels[b]]);
                    self.reset_block_caches();
                    let block = &self.program.blocks[b];
                    for phi in &block.phis {
                        self.validate_ladder_phi(defined, b, phi)?;
                    }
                    self.mesh_join(writer, b)?;
                    for (inst_index, inst) in block.insts.iter().enumerate() {
                        self.body(writer, defined, inst, (b, inst_index))?;
                    }
                    if !is_end {
                        self.edge_casts(writer, defined, b)?;
                    }
                }
                crate::cfg::LadderStep::Loop(c) => {
                    let c_hdr = self.plan.loops[c].header;
                    let hdr_block = &self.program.blocks[c_hdr];
                    for phi in &hdr_block.phis {
                        if !self.live.contains(&phi.value)
                            || self.root_ptrs.contains_key(&phi.value)
                        {
                            continue;
                        }
                        if let Some(&acc_id) = acc.get(&(c_hdr, phi.value)) {
                            let mut preds_map = self.ladder_preds.borrow_mut();
                            for &pred in &hdr_block.preds {
                                if from_ladder(pred) && !self.plan.loops[c].body[pred] {
                                    preds_map.insert(
                                        (c_hdr, pred, phi.value),
                                        (acc_id, prev_header_label),
                                    );
                                }
                            }
                        }
                    }
                    let nodes = &self.plan.loop_nodes[c];
                    for &node in &nodes[..nodes.len() - 1] {
                        self.emit_node(writer, defined, node)?;
                    }
                    if self.plan.loops[c].synthetic {
                        let crate::cfg::Node::Merge(c_merge) = nodes[nodes.len() - 1] else {
                            unreachable!("synthetic loop_nodes ends with merge");
                        };
                        debug_assert_eq!(c_merge, out_node);
                        writer.op(OP_LABEL, &[self.labels[c_merge]]);
                        self.reset_block_caches();
                        if self.plan.loops[c].successors.len() > 1 {
                            self.emit_dispatch_x_phis(writer, c_merge)?;
                        } else {
                            self.emit_single_merge_phis(writer, c_merge)?;
                        }
                    } else {
                        let crate::cfg::Node::Block(c_merge) = nodes[nodes.len() - 1] else {
                            unreachable!("loop_nodes ends with loop merge");
                        };
                        debug_assert_eq!(c_merge, out_node);
                        writer.op(OP_LABEL, &[self.labels[c_merge]]);
                        self.reset_block_caches();
                        let merge_block = &self.program.blocks[c_merge];
                        for phi in &merge_block.phis {
                            self.phi(writer, defined, c_merge, phi)?;
                        }
                        self.mesh_join(writer, c_merge)?;
                        for (inst_index, inst) in merge_block.insts.iter().enumerate() {
                            self.body(writer, defined, inst, (c_merge, inst_index))?;
                        }
                        if !is_end {
                            self.edge_casts(writer, defined, c_merge)?;
                        }
                    }
                }
                crate::cfg::LadderStep::Return(end_block) => {
                    if self.mesh.and_then(|mm| mm.plan.join_block()) == Some(end_block) {
                        return Err(ShaderError::Unsupported {
                            offset: self.program.blocks[end_block].offset,
                            what: "mesh barrier placement",
                        });
                    }
                    writer.op(OP_LABEL, &[step_labels[pos]]);
                    self.reset_block_caches();
                }
            }

            let next_state_step = if is_end {
                let emit_unreachable = matches!(
                    step,
                    crate::cfg::LadderStep::Loop(c)
                        if self.plan.loops[c].synthetic
                            && self.plan.loops[c].successors.len() > 1
                            && !self.plan.merge_block(out_node).to_return
                );
                if emit_unreachable {
                    writer.op(OP_UNREACHABLE, &[]);
                } else {
                    writer.op(OP_RETURN, &[]);
                }
                None
            } else if let crate::cfg::LadderStep::Loop(c) = step
                && self.plan.loops[c].synthetic
            {
                let exit_target = self.plan.merge_block(out_node).next;
                let state = ctx.state_of[&exit_target];
                let ns = self.constant(Ty::U32, state, step_offset)?;
                writer.op(OP_BRANCH, &[h_labels[pos]]);
                Some(ns)
            } else {
                let ns = self.ladder_next_state(writer, defined, out_node, &ctx.state_of)?;
                writer.op(OP_BRANCH, &[h_labels[pos]]);
                Some(ns)
            };

            if pos >= h_labels.len() {
                break;
            }

            writer.op(OP_LABEL, &[h_labels[pos]]);
            self.reset_block_caches();
            if let Some(next_state_step) = next_state_step {
                let step_pred_label = self.labels[out_node];
                if !(pos == k_len - 1 && ladder.exits.len() == 1) {
                    let edges = [
                        (prev_state, prev_header_label),
                        (next_state_step, step_pred_label),
                    ];
                    prev_state = if let Some(canon) = Self::trivial_phi_value(None, &edges)
                        .or_else(|| self.lookup_cached_phi(self.u32_type, &edges))
                    {
                        canon
                    } else {
                        let s = writer.id();
                        writer.op(
                            OP_PHI,
                            &[
                                self.u32_type,
                                s,
                                prev_state,
                                prev_header_label,
                                next_state_step,
                                step_pred_label,
                            ],
                        );
                        self.record_cached_phi(self.u32_type, &edges, s);
                        s
                    };
                }
                if ctx.multi_sel
                    && !is_synth
                    && let Some(k) = target_sel_of(out_node)
                {
                    let prev_sel = sel_acc.unwrap_or_else(|| self.ladder_undef(Ty::U32));
                    let k_id = self.constant(Ty::U32, k, step_offset)?;
                    let edges = [(prev_sel, prev_header_label), (k_id, step_pred_label)];
                    let sel_id = if let Some(canon) = Self::trivial_phi_value(None, &edges)
                        .or_else(|| self.lookup_cached_phi(self.u32_type, &edges))
                    {
                        canon
                    } else {
                        let sel_id = writer.id();
                        writer.op(
                            OP_PHI,
                            &[
                                self.u32_type,
                                sel_id,
                                prev_sel,
                                prev_header_label,
                                k_id,
                                step_pred_label,
                            ],
                        );
                        self.record_cached_phi(self.u32_type, &edges, sel_id);
                        sel_id
                    };
                    sel_acc = Some(sel_id);
                }
                let mut restored_swapped: Vec<(Value, u32)> = Vec::with_capacity(swapped.len());
                for &(v, outer_id, inner_id) in &swapped {
                    let ty = self.ty(v);
                    let ty_id = self.type_id(ty);
                    let undef = self.ladder_undef(ty);
                    let step_val_id = self.slots.borrow().get(&v).copied().unwrap_or(inner_id);
                    let edges = [(step_val_id, step_pred_label), (undef, prev_header_label)];
                    let final_id = if self.can_alias_slot(v, outer_id)
                        && let Some(canon) = Self::trivial_phi_value(Some(outer_id), &edges)
                            .or_else(|| self.lookup_cached_phi(ty_id, &edges))
                    {
                        canon
                    } else {
                        writer.op(
                            OP_PHI,
                            &[
                                ty_id,
                                outer_id,
                                step_val_id,
                                step_pred_label,
                                undef,
                                prev_header_label,
                            ],
                        );
                        self.record_cached_phi(ty_id, &edges, outer_id);
                        outer_id
                    };
                    restored_swapped.push((v, final_id));
                }
                if !swapped.is_empty() {
                    let mut lifted = self.ladder_lifted.borrow_mut();
                    let entry = lifted.entry(ctx.l_idx).or_default();
                    for &(v, _, _) in &swapped {
                        entry.insert(v);
                    }
                }
                if let crate::cfg::LadderStep::Loop(c) = step
                    && self.plan.loops[c].synthetic
                {
                    let lp = &self.plan.loops[c];
                    let tb_opt = if lp.successors.len() > 1 {
                        self.plan.merge_block(lp.merge).join
                    } else {
                        Some(lp.after)
                    };
                    if let Some(tb) = tb_opt
                        && (ladder.blocks[tb]
                            || ladder.exits.contains(&crate::cfg::Target::Block(tb))
                            || ladder.exits.contains(&self.plan.merge_block(out_node).next))
                    {
                        let target_block = &self.program.blocks[tb];
                        let m_node = out_node;
                        for phi in &target_block.phis {
                            if !self.validate_ladder_phi(defined, tb, phi)? {
                                continue;
                            }
                            let step_arg_id = self
                                .merge_phis
                                .borrow()
                                .get(&(m_node, phi.value))
                                .copied()
                                .ok_or(ShaderError::Malformed("loop merge phi"))?;
                            let ty = self.ty(phi.value);
                            let ty_id = self.type_id(ty);
                            let prev_acc_id = acc
                                .get(&(tb, phi.value))
                                .copied()
                                .unwrap_or_else(|| self.ladder_undef(ty));
                            let edges = [
                                (prev_acc_id, prev_header_label),
                                (step_arg_id, step_pred_label),
                            ];
                            let is_final =
                                is_step_block[tb] && last_pred_in_ladder.get(&tb) == Some(&pos);
                            let can_skip = if is_final {
                                let dst_id = self.slot(phi.value, target_block.offset)?;
                                self.can_alias_slot(phi.value, dst_id)
                            } else {
                                true
                            };
                            let res_id = if can_skip
                                && let Some(canon) = Self::trivial_phi_value(None, &edges)
                                    .or_else(|| self.lookup_cached_phi(ty_id, &edges))
                            {
                                if is_final {
                                    self.slots.borrow_mut().insert(phi.value, canon);
                                }
                                canon
                            } else {
                                let res_id = if is_final {
                                    self.slot(phi.value, target_block.offset)?
                                } else {
                                    writer.id()
                                };
                                writer.op(
                                    OP_PHI,
                                    &[
                                        ty_id,
                                        res_id,
                                        prev_acc_id,
                                        prev_header_label,
                                        step_arg_id,
                                        step_pred_label,
                                    ],
                                );
                                self.record_cached_phi(ty_id, &edges, res_id);
                                res_id
                            };
                            acc.insert((tb, phi.value), res_id);
                        }
                    }
                } else {
                    let mut step_succs = self.program.blocks[out_node].exit.successors();
                    step_succs.sort_unstable();
                    step_succs.dedup();
                    for succ in step_succs {
                        let Some(tb) = self.ladder_phi_target(out_node, succ) else {
                            continue;
                        };
                        if !ladder.blocks[tb] && !is_ladder_exit(out_node, succ, tb) {
                            continue;
                        }
                        let target_block = &self.program.blocks[tb];
                        for phi in &target_block.phis {
                            if !self.validate_ladder_phi(defined, tb, phi)? {
                                continue;
                            }
                            let pos_pred = target_block
                                .preds
                                .iter()
                                .position(|&p| p == out_node)
                                .ok_or(ShaderError::Malformed("phi predecessor"))?;
                            let arg = phi.args[pos_pred];
                            let arg_id = self.phi_arg_id(phi, arg, target_block.offset)?;
                            let step_arg_id = match self.casts.get(&(out_node, tb, phi.value)) {
                                Some(&id) => id,
                                None => arg_id,
                            };
                            let ty = self.ty(phi.value);
                            let ty_id = self.type_id(ty);
                            let prev_acc_id = acc
                                .get(&(tb, phi.value))
                                .copied()
                                .unwrap_or_else(|| self.ladder_undef(ty));
                            let edges = [
                                (prev_acc_id, prev_header_label),
                                (step_arg_id, step_pred_label),
                            ];
                            let is_final =
                                is_step_block[tb] && last_pred_in_ladder.get(&tb) == Some(&pos);
                            let can_skip = if is_final {
                                let dst_id = self.slot(phi.value, target_block.offset)?;
                                self.can_alias_slot(phi.value, dst_id)
                            } else {
                                true
                            };
                            let res_id = if can_skip
                                && let Some(canon) = Self::trivial_phi_value(None, &edges)
                                    .or_else(|| self.lookup_cached_phi(ty_id, &edges))
                            {
                                if is_final {
                                    self.slots.borrow_mut().insert(phi.value, canon);
                                }
                                canon
                            } else {
                                let res_id = if is_final {
                                    self.slot(phi.value, target_block.offset)?
                                } else {
                                    writer.id()
                                };
                                writer.op(
                                    OP_PHI,
                                    &[
                                        ty_id,
                                        res_id,
                                        prev_acc_id,
                                        prev_header_label,
                                        step_arg_id,
                                        step_pred_label,
                                    ],
                                );
                                self.record_cached_phi(ty_id, &edges, res_id);
                                res_id
                            };
                            acc.insert((tb, phi.value), res_id);
                        }
                    }
                }
                for (v, final_id) in restored_swapped {
                    self.slots.borrow_mut().insert(v, final_id);
                }
            }

            if pos + 1 < k_len {
                if pos + 1 == k_len - 1 && ladder.exits.is_empty() {
                    writer.op(OP_BRANCH, &[step_labels[pos + 1]]);
                } else {
                    let c = self.constant(
                        Ty::U32,
                        (pos + 1) as u32,
                        self.ladder_step_offset(ladder.steps[ctx.active[pos + 1]]),
                    )?;
                    let cond = writer.id();
                    writer.op(OP_I_EQUAL, &[self.bool_type, cond, prev_state, c]);
                    writer.op(OP_SELECTION_MERGE, &[h_labels[pos + 1], 0]);
                    writer.op(
                        OP_BRANCH_CONDITIONAL,
                        &[cond, step_labels[pos + 1], h_labels[pos + 1]],
                    );
                }
            } else {
                self.emit_ladder_exits(
                    writer,
                    ladder,
                    ctx,
                    prev_state,
                    h_labels[pos],
                    sel_acc,
                    &acc,
                    from_ladder,
                    target_sel_of,
                )?;
            }
            prev_header_label = h_labels[pos];
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_ladder_exits(
        &self,
        writer: &mut Writer,
        ladder: &crate::cfg::Ladder,
        ctx: &LadderCtx<'_>,
        prev_state: u32,
        exit_pred_label: u32,
        sel_acc: Option<u32>,
        acc: &HashMap<(usize, Value), u32>,
        from_ladder: &dyn Fn(usize) -> bool,
        target_sel_of: &dyn Fn(usize) -> Option<u32>,
    ) -> Result<(), ShaderError> {
        let n = ctx.n;
        let b0 = ctx.b0;
        let k_len = ctx.active.len();
        self.register_ladder_exit_preds(
            ladder,
            &ladder.exits,
            ctx,
            exit_pred_label,
            sel_acc,
            acc,
            from_ladder,
            target_sel_of,
        );
        match ladder.exits.as_slice() {
            [only] => {
                writer.op(OP_BRANCH, &[self.labels[only.node(n)]]);
            }
            [first, second] => {
                let c0 = self.constant(Ty::U32, k_len as u32, self.program.blocks[b0].offset)?;
                let cond = writer.id();
                writer.op(OP_I_EQUAL, &[self.bool_type, cond, prev_state, c0]);
                writer.op(
                    OP_BRANCH_CONDITIONAL,
                    &[
                        cond,
                        self.labels[first.node(n)],
                        self.labels[second.node(n)],
                    ],
                );
            }
            _ => {
                return Err(ShaderError::Unsupported {
                    offset: self.program.blocks[b0].offset,
                    what: "ladder with many exits",
                });
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn register_ladder_exit_preds(
        &self,
        ladder: &crate::cfg::Ladder,
        exits: &[crate::cfg::Target],
        ctx: &LadderCtx<'_>,
        exit_pred_label: u32,
        sel_acc: Option<u32>,
        acc: &HashMap<(usize, Value), u32>,
        from_ladder: &dyn Fn(usize) -> bool,
        target_sel_of: &dyn Fn(usize) -> Option<u32>,
    ) {
        let n = ctx.n;
        let b0 = ctx.b0;
        for &exit in exits {
            match exit {
                crate::cfg::Target::Block(ex) => {
                    let ex_block = &self.program.blocks[ex];
                    for phi in &ex_block.phis {
                        if !self.live.contains(&phi.value)
                            || self.root_ptrs.contains_key(&phi.value)
                        {
                            continue;
                        }
                        if let Some(&acc_id) = acc.get(&(ex, phi.value)) {
                            let mut preds_map = self.ladder_preds.borrow_mut();
                            for &pred in &ex_block.preds {
                                if from_ladder(pred) {
                                    preds_map
                                        .insert((ex, pred, phi.value), (acc_id, exit_pred_label));
                                }
                            }
                        }
                    }
                }
                crate::cfg::Target::Merge(mid) => {
                    let mut succs: Vec<usize> = Vec::new();
                    let mut internal: Vec<usize> = Vec::new();
                    internal.push(b0);
                    for &i in &ctx.active {
                        let step = ladder.steps[i];
                        if matches!(step, crate::cfg::LadderStep::Return(_)) {
                            continue;
                        }
                        if self.ladder_step_is_synthetic_loop(step) {
                            let out_m = self.ladder_step_exit_node(step, n);
                            let mb = self.plan.merge_block(out_m);
                            if mb.next == crate::cfg::Target::Merge(mid)
                                && !succs.contains(&mb.after)
                            {
                                succs.push(mb.after);
                            }
                        } else {
                            internal.push(self.ladder_step_exit_node(step, n));
                        }
                    }
                    for &out_b in &internal {
                        for succ in self.program.blocks[out_b].exit.successors() {
                            if self.effective_target(out_b, succ) == crate::cfg::Target::Merge(mid)
                                && !succs.contains(&succ)
                            {
                                succs.push(succ);
                            }
                        }
                    }
                    if let Some(final_sel_id) = if ctx.multi_sel {
                        sel_acc
                    } else {
                        ctx.single_sel_id
                    } {
                        self.merge_ladder_sel
                            .borrow_mut()
                            .insert((mid, exit_pred_label), final_sel_id);
                        let mut info = self.merge_ladder_info.borrow_mut();
                        for &out_b in &internal {
                            if target_sel_of(out_b).is_some() {
                                info.insert((mid, out_b), (exit_pred_label, ctx.l_idx));
                            }
                        }
                    }
                    for &succ in &succs {
                        let succ_block = &self.program.blocks[succ];
                        for phi in &succ_block.phis {
                            if !self.live.contains(&phi.value)
                                || self.root_ptrs.contains_key(&phi.value)
                            {
                                continue;
                            }
                            if let Some(&acc_id) = acc.get(&(succ, phi.value)) {
                                let mut preds_map = self.merge_ladder_preds.borrow_mut();
                                for &pred in &succ_block.preds {
                                    if from_ladder(pred) {
                                        preds_map.insert(
                                            (mid, succ, pred, phi.value),
                                            (acc_id, exit_pred_label),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                crate::cfg::Target::Continue(w) if self.plan.needs_continue_phis(w) => {
                    let c_hdr = self.plan.loops[w].header;
                    let hdr_block = &self.program.blocks[c_hdr];
                    let mut internal: Vec<usize> = Vec::new();
                    internal.push(b0);
                    for &i in &ctx.active {
                        let step = ladder.steps[i];
                        if !self.ladder_step_is_synthetic_loop(step)
                            && !matches!(step, crate::cfg::LadderStep::Return(_))
                        {
                            internal.push(self.ladder_step_exit_node(step, n));
                        }
                    }
                    let mut preds_map = self.continue_ladder_preds.borrow_mut();
                    for &out_b in &internal {
                        if self.plan.back_loop(out_b, c_hdr) != Some(w) {
                            continue;
                        }
                        for phi in &hdr_block.phis {
                            if !self.live.contains(&phi.value)
                                || self.root_ptrs.contains_key(&phi.value)
                            {
                                continue;
                            }
                            if let Some(&acc_id) = acc.get(&(c_hdr, phi.value)) {
                                preds_map.insert((w, out_b, phi.value), (acc_id, exit_pred_label));
                            }
                        }
                    }
                }
                crate::cfg::Target::Continue(_) => {}
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_ladder_compact(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        ladder: &crate::cfg::Ladder,
        ctx: &LadderCtx<'_>,
        entry_state: u32,
        from_ladder: &dyn Fn(usize) -> bool,
        is_ladder_exit: &dyn Fn(usize, usize, usize) -> bool,
        target_sel_of: &dyn Fn(usize) -> Option<u32>,
    ) -> Result<(), ShaderError> {
        let b0 = ctx.b0;
        let n = ctx.n;
        let m = ctx.m;
        let k_len = ctx.active.len();
        let chunk_size = COMPACT_LADDER_CHUNK_SIZE;
        let num_chunks = k_len.div_ceil(chunk_size);

        if ladder.exits.len() > 2 {
            return Err(ShaderError::Unsupported {
                offset: self.program.blocks[b0].offset,
                what: "ladder with many exits",
            });
        }

        // Map original step stage (`i + 1`) to active position (`0..k_len`).
        let mut stage_to_pos: Vec<Option<usize>> = vec![None; m + 1];
        for (pos, &i) in ctx.active.iter().enumerate() {
            stage_to_pos[i + 1] = Some(pos);
        }
        let mut block_to_pos: Vec<Option<usize>> = vec![None; n];
        for b in 0..n {
            if let Some(st) = ctx.block_stage[b] {
                block_to_pos[b] = stage_to_pos[st];
            }
        }
        let mut step_block_pos: Vec<Option<usize>> = vec![None; n];
        for (pos, &i) in ctx.active.iter().enumerate() {
            if let crate::cfg::LadderStep::Block(b) = ladder.steps[i] {
                step_block_pos[b] = Some(pos);
            }
        }

        let carried_needed: Option<std::collections::HashSet<Value>> = ctx
            .multi_exit_mid
            .map(|mid| self.plan.merge_block(mid).carried.iter().copied().collect());

        // Pre-pass: allocate `Function` `OpVariable`s for every `acc[(tb, phi.value)]`
        // fed by `b0` or any active non-end step, and validate every such phi.
        let mut acc_vars: HashMap<(usize, Value), u32> = HashMap::new();
        let mut acc_order: Vec<(usize, Value, u32)> = Vec::new();
        let mut tb_acc_phis: HashMap<usize, Vec<Value>> = HashMap::new();
        let mut record_acc = |tb: usize, phi_val: Value, writer: &mut Writer| -> (u32, bool) {
            if let Some(&var_id) = acc_vars.get(&(tb, phi_val)) {
                return (var_id, false);
            }
            let var_id = self.alloc_ladder_fn_var(writer, self.ty(phi_val));
            acc_vars.insert((tb, phi_val), var_id);
            acc_order.push((tb, phi_val, var_id));
            tb_acc_phis.entry(tb).or_default().push(phi_val);
            (var_id, true)
        };

        let mut b0_succs = self.program.blocks[b0].exit.successors();
        b0_succs.sort_unstable();
        b0_succs.dedup();
        for succ in &b0_succs {
            let Some(tb) = self.ladder_phi_target(b0, *succ) else {
                continue;
            };
            if !ladder.blocks[tb] && !is_ladder_exit(b0, *succ, tb) {
                continue;
            }
            let target_block = &self.program.blocks[tb];
            for phi in &target_block.phis {
                if !self.validate_ladder_phi(defined, tb, phi)? {
                    continue;
                }
                record_acc(tb, phi.value, writer);
            }
        }
        for &i in &ctx.active {
            let step = ladder.steps[i];
            if self.ladder_step_is_end(step) {
                continue;
            }
            let out_node = self.ladder_step_exit_node(step, n);
            if let crate::cfg::LadderStep::Loop(c) = step
                && self.plan.loops[c].synthetic
            {
                let lp = &self.plan.loops[c];
                let tb_opt = if lp.successors.len() > 1 {
                    self.plan.merge_block(lp.merge).join
                } else {
                    Some(lp.after)
                };
                if let Some(tb) = tb_opt
                    && (ladder.blocks[tb]
                        || ladder.exits.contains(&crate::cfg::Target::Block(tb))
                        || ladder.exits.contains(&self.plan.merge_block(out_node).next))
                {
                    for phi in &self.program.blocks[tb].phis {
                        if !self.validate_ladder_phi(defined, tb, phi)? {
                            continue;
                        }
                        record_acc(tb, phi.value, writer);
                    }
                }
            } else {
                let mut step_succs = self.program.blocks[out_node].exit.successors();
                step_succs.sort_unstable();
                step_succs.dedup();
                for succ in step_succs {
                    let Some(tb) = self.ladder_phi_target(out_node, succ) else {
                        continue;
                    };
                    if !ladder.blocks[tb] && !is_ladder_exit(out_node, succ, tb) {
                        continue;
                    }
                    for phi in &self.program.blocks[tb].phis {
                        if !self.validate_ladder_phi(defined, tb, phi)? {
                            continue;
                        }
                        record_acc(tb, phi.value, writer);
                    }
                }
            }
        }

        // Schedule `OpLoad`s for values defined in one step and read in another:
        // - reads in a later step within the same chunk load at the start of that step
        // - reads in a later chunk, outside the ladder, or in `multi_exit_mid.carried`
        //   load ONCE at the defining chunk's exit block so they dominate everything after.
        let mut same_chunk_loads: Vec<Vec<(Value, u32)>> = vec![Vec::new(); k_len];
        let mut chunk_exit_loads: Vec<Vec<(Value, u32)>> = vec![Vec::new(); num_chunks];
        let mut same_chunk_seen: Vec<std::collections::HashSet<Value>> =
            vec![std::collections::HashSet::new(); k_len];
        let mut exit_load_seen: Vec<std::collections::HashSet<Value>> =
            vec![std::collections::HashSet::new(); num_chunks];

        let mut schedule_cross_step_value =
            |val: Value, def_pos: usize, var_id: u32, mark_lifted: bool| {
                let def_chunk = def_pos / chunk_size;
                let mut needs_exit = carried_needed.as_ref().is_some_and(|s| s.contains(&val));
                if let Some(blocks) = self.read_blocks.get(&val) {
                    for &rb in blocks {
                        if rb == b0 {
                            continue;
                        }
                        match block_to_pos[rb] {
                            Some(use_pos) if use_pos == def_pos => {}
                            Some(use_pos) if use_pos > def_pos => {
                                let use_chunk = use_pos / chunk_size;
                                if use_chunk == def_chunk {
                                    if same_chunk_seen[use_pos].insert(val) {
                                        same_chunk_loads[use_pos].push((val, var_id));
                                    }
                                } else {
                                    needs_exit = true;
                                }
                            }
                            None => {
                                needs_exit = true;
                            }
                            _ => {}
                        }
                    }
                }
                if let Some(uses) = self.phi_uses.get(&val) {
                    for &(_, pred) in uses {
                        if pred == b0 {
                            continue;
                        }
                        match block_to_pos[pred] {
                            Some(use_pos) if use_pos == def_pos => {}
                            Some(use_pos) if use_pos > def_pos => {
                                let use_chunk = use_pos / chunk_size;
                                if use_chunk == def_chunk {
                                    if same_chunk_seen[use_pos].insert(val) {
                                        same_chunk_loads[use_pos].push((val, var_id));
                                    }
                                } else {
                                    needs_exit = true;
                                }
                            }
                            None => {
                                needs_exit = true;
                            }
                            _ => {}
                        }
                    }
                }
                if needs_exit && exit_load_seen[def_chunk].insert(val) {
                    chunk_exit_loads[def_chunk].push((val, var_id));
                }
                if mark_lifted && needs_exit {
                    self.ladder_lifted
                        .borrow_mut()
                        .entry(ctx.l_idx)
                        .or_default()
                        .insert(val);
                }
            };

        // Schedule `acc_vars` for `Block(tb)` steps in deterministic insertion order.
        for &(tb, phi_val, var_id) in &acc_order {
            if let Some(tb_pos) = step_block_pos[tb] {
                schedule_cross_step_value(phi_val, tb_pos, var_id, true);
            }
        }

        // Allocate `Function` `OpVariable`s for step-local `swapped` values live after each step.
        let mut swapped_per_pos: Vec<Vec<(Value, u32)>> = vec![Vec::new(); k_len];
        for (pos, &i) in ctx.active.iter().enumerate() {
            let step = ladder.steps[i];
            if self.ladder_step_is_end(step) {
                continue;
            }
            for v in self.step_defined_live_after(step, i + 1, &ctx.block_stage, ctx.multi_exit_mid)
            {
                let var_id = self.alloc_ladder_fn_var(writer, self.ty(v));
                swapped_per_pos[pos].push((v, var_id));
                schedule_cross_step_value(v, pos, var_id, true);
            }
        }

        // Optional multi-exit selector variable.
        let sel_var = ctx
            .multi_sel
            .then(|| self.alloc_ladder_fn_var(writer, Ty::U32));

        // Store `b0`'s outgoing `acc` and `sel` values before entering chunk 0.
        for succ in b0_succs {
            let Some(tb) = self.ladder_phi_target(b0, succ) else {
                continue;
            };
            if !ladder.blocks[tb] && !is_ladder_exit(b0, succ, tb) {
                continue;
            }
            let target_block = &self.program.blocks[tb];
            for phi in &target_block.phis {
                if !self.live.contains(&phi.value) || self.root_ptrs.contains_key(&phi.value) {
                    continue;
                }
                let Some(&var_id) = acc_vars.get(&(tb, phi.value)) else {
                    continue;
                };
                let pos_pred = target_block
                    .preds
                    .iter()
                    .position(|&p| p == b0)
                    .ok_or(ShaderError::Malformed("phi predecessor"))?;
                let arg = phi.args[pos_pred];
                let arg_id = self.phi_arg_id(phi, arg, target_block.offset)?;
                let val_id = match self.casts.get(&(b0, tb, phi.value)) {
                    Some(&id) => id,
                    None => arg_id,
                };
                writer.op(OP_STORE, &[var_id, val_id]);
            }
        }
        if let Some(sv) = sel_var
            && let Some(k) = target_sel_of(b0)
        {
            let k_id = self.constant(Ty::U32, k, self.program.blocks[b0].offset)?;
            writer.op(OP_STORE, &[sv, k_id]);
        }

        let chunk_hdr_labels: Vec<u32> = (0..num_chunks).map(|_| writer.id()).collect();
        let chunk_exit_labels: Vec<u32> = (0..num_chunks).map(|_| writer.id()).collect();
        writer.op(OP_BRANCH, &[chunk_hdr_labels[0]]);

        let mut prev_state = entry_state;
        let mut prev_blk_label = self.labels[self.plan.header_body[b0].unwrap_or(b0)];

        for chunk_idx in 0..num_chunks {
            let start = chunk_idx * chunk_size;
            let end = (start + chunk_size).min(k_len);
            let hdr_lbl = chunk_hdr_labels[chunk_idx];
            let exit_lbl = chunk_exit_labels[chunk_idx];

            let has_continuing =
                (start..end).any(|pos| !self.ladder_step_is_end(ladder.steps[ctx.active[pos]]));

            // Pre-assign switch case target labels for every step in this chunk.
            let mut switch_labels: Vec<u32> = Vec::with_capacity(end - start);
            let mut loop_has_trampoline: Vec<bool> = Vec::with_capacity(end - start);
            for pos in start..end {
                let i = ctx.active[pos];
                let step = ladder.steps[i];
                match step {
                    crate::cfg::LadderStep::Return(_) => {
                        switch_labels.push(writer.id());
                        loop_has_trampoline.push(false);
                    }
                    crate::cfg::LadderStep::Loop(c) => {
                        let c_hdr = self.plan.loops[c].header;
                        let needs_tramp = !same_chunk_loads[pos].is_empty()
                            || tb_acc_phis.get(&c_hdr).is_some_and(|v| !v.is_empty());
                        if needs_tramp {
                            switch_labels.push(writer.id());
                            loop_has_trampoline.push(true);
                        } else {
                            switch_labels.push(self.labels[c_hdr]);
                            loop_has_trampoline.push(false);
                        }
                    }
                    crate::cfg::LadderStep::Block(b) => {
                        switch_labels.push(self.labels[b]);
                        loop_has_trampoline.push(false);
                    }
                }
            }

            let (dispatch_state, sw_merge_lbl, cont_lbl, cont_state, sw_default_lbl) =
                if has_continuing {
                    let dispatch_lbl = writer.id();
                    let sw_merge_lbl = writer.id();
                    let sw_default_lbl = writer.id();
                    let cont_lbl = writer.id();
                    let state_phi = writer.id();
                    let cont_state = writer.id();

                    writer.op(OP_LABEL, &[hdr_lbl]);
                    self.reset_block_caches();
                    writer.op(
                        OP_PHI,
                        &[
                            self.u32_type,
                            state_phi,
                            prev_state,
                            prev_blk_label,
                            cont_state,
                            cont_lbl,
                        ],
                    );
                    writer.op(OP_LOOP_MERGE, &[exit_lbl, cont_lbl, 0]);
                    writer.op(OP_BRANCH, &[dispatch_lbl]);

                    writer.op(OP_LABEL, &[dispatch_lbl]);
                    self.reset_block_caches();
                    writer.op(OP_SELECTION_MERGE, &[sw_merge_lbl, 0]);
                    (
                        state_phi,
                        Some(sw_merge_lbl),
                        Some(cont_lbl),
                        Some(cont_state),
                        Some(sw_default_lbl),
                    )
                } else {
                    writer.op(OP_LABEL, &[hdr_lbl]);
                    self.reset_block_caches();
                    writer.op(OP_SELECTION_MERGE, &[exit_lbl, 0]);
                    (prev_state, None, None, None, None)
                };

            let mut sw_words: Vec<u32> = Vec::with_capacity(2 + (end - start) * 2);
            sw_words.push(dispatch_state);
            sw_words.push(sw_default_lbl.unwrap_or(exit_lbl));
            for (local_idx, pos) in (start..end).enumerate() {
                sw_words.push(pos as u32);
                sw_words.push(switch_labels[local_idx]);
            }
            writer.op(OP_SWITCH, &sw_words);

            if let Some(default_lbl) = sw_default_lbl {
                // SPIR-V requires a switch header to structurally dominate its
                // default target construct; route loop-exit breaks through a
                // trampoline inside the switch selection.
                writer.op(OP_LABEL, &[default_lbl]);
                self.reset_block_caches();
                writer.op(OP_BRANCH, &[exit_lbl]);
            }

            let mut sw_merge_preds: Vec<(u32, u32)> = Vec::new();

            for (local_idx, pos) in (start..end).enumerate() {
                let i = ctx.active[pos];
                let step = ladder.steps[i];
                let out_node = self.ladder_step_exit_node(step, n);
                let is_synth = self.ladder_step_is_synthetic_loop(step);
                let is_end = self.ladder_step_is_end(step);
                let step_offset = self.ladder_step_offset(step);
                let sw_lbl = switch_labels[local_idx];

                let mut saved_slots: Vec<(Value, Option<u32>)> = Vec::new();
                let mut saved_seen: std::collections::HashSet<Value> =
                    std::collections::HashSet::new();
                let mut save_slot = |v: Value, slots: &HashMap<Value, u32>| {
                    if saved_seen.insert(v) {
                        saved_slots.push((v, slots.get(&v).copied()));
                    }
                };

                // Allocate fresh inner ids for `swapped` values defined in this step.
                let mut inner_swapped: Vec<(Value, u32, u32)> =
                    Vec::with_capacity(swapped_per_pos[pos].len());
                if !is_end {
                    for &(v, var_id) in &swapped_per_pos[pos] {
                        let inner_id = writer.id();
                        inner_swapped.push((v, var_id, inner_id));
                    }
                }

                match step {
                    crate::cfg::LadderStep::Block(b) => {
                        writer.op(OP_LABEL, &[self.labels[b]]);
                        self.reset_block_caches();
                        // Load incoming phi values for `b` from `acc_vars`.
                        let mut loaded_here: std::collections::HashSet<Value> =
                            std::collections::HashSet::new();
                        let block = &self.program.blocks[b];
                        for phi in &block.phis {
                            if !self.validate_ladder_phi(defined, b, phi)? {
                                continue;
                            }
                            let loaded_id = if let Some(&var_id) = acc_vars.get(&(b, phi.value)) {
                                let id = writer.id();
                                writer.op(OP_LOAD, &[self.type_id(self.ty(phi.value)), id, var_id]);
                                id
                            } else {
                                self.ladder_undef(self.ty(phi.value))
                            };
                            save_slot(phi.value, &self.slots.borrow());
                            self.slots.borrow_mut().insert(phi.value, loaded_id);
                            loaded_here.insert(phi.value);
                        }
                        // Load same-chunk cross-step values read in `b`.
                        for &(v, var_id) in &same_chunk_loads[pos] {
                            if loaded_here.contains(&v) {
                                continue;
                            }
                            let id = writer.id();
                            writer.op(OP_LOAD, &[self.type_id(self.ty(v)), id, var_id]);
                            save_slot(v, &self.slots.borrow());
                            self.slots.borrow_mut().insert(v, id);
                        }
                        // Rebind `swapped` values to fresh inner ids for this step.
                        for &(v, _, inner_id) in &inner_swapped {
                            save_slot(v, &self.slots.borrow());
                            self.slots.borrow_mut().insert(v, inner_id);
                        }
                        self.mesh_join(writer, b)?;
                        for (inst_index, inst) in block.insts.iter().enumerate() {
                            self.body(writer, defined, inst, (b, inst_index))?;
                        }
                        if !is_end {
                            self.edge_casts(writer, defined, b)?;
                        }
                    }
                    crate::cfg::LadderStep::Loop(c) => {
                        let c_hdr = self.plan.loops[c].header;
                        if loop_has_trampoline[local_idx] {
                            writer.op(OP_LABEL, &[sw_lbl]);
                            self.reset_block_caches();
                            for &(v, var_id) in &same_chunk_loads[pos] {
                                let id = writer.id();
                                writer.op(OP_LOAD, &[self.type_id(self.ty(v)), id, var_id]);
                                save_slot(v, &self.slots.borrow());
                                self.slots.borrow_mut().insert(v, id);
                            }
                            let hdr_block = &self.program.blocks[c_hdr];
                            for phi in &hdr_block.phis {
                                if !self.live.contains(&phi.value)
                                    || self.root_ptrs.contains_key(&phi.value)
                                {
                                    continue;
                                }
                                if let Some(&var_id) = acc_vars.get(&(c_hdr, phi.value)) {
                                    let id = writer.id();
                                    writer.op(
                                        OP_LOAD,
                                        &[self.type_id(self.ty(phi.value)), id, var_id],
                                    );
                                    let mut preds_map = self.ladder_preds.borrow_mut();
                                    for &pred in &hdr_block.preds {
                                        if from_ladder(pred) && !self.plan.loops[c].body[pred] {
                                            preds_map
                                                .insert((c_hdr, pred, phi.value), (id, sw_lbl));
                                        }
                                    }
                                }
                            }
                            writer.op(OP_BRANCH, &[self.labels[c_hdr]]);
                        }
                        for &(v, _, inner_id) in &inner_swapped {
                            save_slot(v, &self.slots.borrow());
                            self.slots.borrow_mut().insert(v, inner_id);
                        }
                        let nodes = &self.plan.loop_nodes[c];
                        for &node in &nodes[..nodes.len() - 1] {
                            self.emit_node(writer, defined, node)?;
                        }
                        if self.plan.loops[c].synthetic {
                            let crate::cfg::Node::Merge(c_merge) = nodes[nodes.len() - 1] else {
                                unreachable!("synthetic loop_nodes ends with merge");
                            };
                            debug_assert_eq!(c_merge, out_node);
                            writer.op(OP_LABEL, &[self.labels[c_merge]]);
                            self.reset_block_caches();
                            if self.plan.loops[c].successors.len() > 1 {
                                self.emit_dispatch_x_phis(writer, c_merge)?;
                            } else {
                                self.emit_single_merge_phis(writer, c_merge)?;
                            }
                        } else {
                            let crate::cfg::Node::Block(c_merge) = nodes[nodes.len() - 1] else {
                                unreachable!("loop_nodes ends with loop merge");
                            };
                            debug_assert_eq!(c_merge, out_node);
                            writer.op(OP_LABEL, &[self.labels[c_merge]]);
                            self.reset_block_caches();
                            let merge_block = &self.program.blocks[c_merge];
                            for phi in &merge_block.phis {
                                self.phi(writer, defined, c_merge, phi)?;
                            }
                            self.mesh_join(writer, c_merge)?;
                            for (inst_index, inst) in merge_block.insts.iter().enumerate() {
                                self.body(writer, defined, inst, (c_merge, inst_index))?;
                            }
                            if !is_end {
                                self.edge_casts(writer, defined, c_merge)?;
                            }
                        }
                    }
                    crate::cfg::LadderStep::Return(end_block) => {
                        if self.mesh.and_then(|mm| mm.plan.join_block()) == Some(end_block) {
                            return Err(ShaderError::Unsupported {
                                offset: self.program.blocks[end_block].offset,
                                what: "mesh barrier placement",
                            });
                        }
                        writer.op(OP_LABEL, &[sw_lbl]);
                        self.reset_block_caches();
                    }
                }

                if is_end {
                    let emit_unreachable = matches!(
                        step,
                        crate::cfg::LadderStep::Loop(c)
                            if self.plan.loops[c].synthetic
                                && self.plan.loops[c].successors.len() > 1
                                && !self.plan.merge_block(out_node).to_return
                    );
                    if emit_unreachable {
                        writer.op(OP_UNREACHABLE, &[]);
                    } else {
                        writer.op(OP_RETURN, &[]);
                    }
                } else {
                    // Store outgoing `acc` values before branching to `sw_merge`.
                    if let crate::cfg::LadderStep::Loop(c) = step
                        && self.plan.loops[c].synthetic
                    {
                        let lp = &self.plan.loops[c];
                        let tb_opt = if lp.successors.len() > 1 {
                            self.plan.merge_block(lp.merge).join
                        } else {
                            Some(lp.after)
                        };
                        if let Some(tb) = tb_opt
                            && (ladder.blocks[tb]
                                || ladder.exits.contains(&crate::cfg::Target::Block(tb))
                                || ladder.exits.contains(&self.plan.merge_block(out_node).next))
                        {
                            for phi in &self.program.blocks[tb].phis {
                                if !self.live.contains(&phi.value)
                                    || self.root_ptrs.contains_key(&phi.value)
                                {
                                    continue;
                                }
                                let Some(&var_id) = acc_vars.get(&(tb, phi.value)) else {
                                    continue;
                                };
                                let step_arg_id = self
                                    .merge_phis
                                    .borrow()
                                    .get(&(out_node, phi.value))
                                    .copied()
                                    .ok_or(ShaderError::Malformed("loop merge phi"))?;
                                writer.op(OP_STORE, &[var_id, step_arg_id]);
                            }
                        }
                    } else {
                        let mut step_succs = self.program.blocks[out_node].exit.successors();
                        step_succs.sort_unstable();
                        step_succs.dedup();
                        for succ in step_succs {
                            let Some(tb) = self.ladder_phi_target(out_node, succ) else {
                                continue;
                            };
                            if !ladder.blocks[tb] && !is_ladder_exit(out_node, succ, tb) {
                                continue;
                            }
                            let target_block = &self.program.blocks[tb];
                            for phi in &target_block.phis {
                                if !self.live.contains(&phi.value)
                                    || self.root_ptrs.contains_key(&phi.value)
                                {
                                    continue;
                                }
                                let Some(&var_id) = acc_vars.get(&(tb, phi.value)) else {
                                    continue;
                                };
                                let pos_pred = target_block
                                    .preds
                                    .iter()
                                    .position(|&p| p == out_node)
                                    .ok_or(ShaderError::Malformed("phi predecessor"))?;
                                let arg = phi.args[pos_pred];
                                let arg_id = self.phi_arg_id(phi, arg, target_block.offset)?;
                                let step_arg_id = match self.casts.get(&(out_node, tb, phi.value)) {
                                    Some(&id) => id,
                                    None => arg_id,
                                };
                                writer.op(OP_STORE, &[var_id, step_arg_id]);
                            }
                        }
                    }

                    if let Some(sv) = sel_var
                        && !is_synth
                        && let Some(k) = target_sel_of(out_node)
                    {
                        let k_id = self.constant(Ty::U32, k, step_offset)?;
                        writer.op(OP_STORE, &[sv, k_id]);
                    }

                    // Store step-defined `swapped` values into their Function variables.
                    for &(v, var_id, inner_id) in &inner_swapped {
                        let step_val_id = self.slots.borrow().get(&v).copied().unwrap_or(inner_id);
                        writer.op(OP_STORE, &[var_id, step_val_id]);
                    }

                    let ns = if let crate::cfg::LadderStep::Loop(c) = step
                        && self.plan.loops[c].synthetic
                    {
                        let exit_target = self.plan.merge_block(out_node).next;
                        let state = ctx.state_of[&exit_target];
                        self.constant(Ty::U32, state, step_offset)?
                    } else {
                        self.ladder_next_state(writer, defined, out_node, &ctx.state_of)?
                    };

                    let merge_lbl = sw_merge_lbl.expect("continuing step requires sw_merge");
                    writer.op(OP_BRANCH, &[merge_lbl]);
                    sw_merge_preds.push((ns, self.labels[out_node]));
                }

                // Restore step-local slot bindings so no switch case sees another case's SSA id.
                let mut slots = self.slots.borrow_mut();
                for (v, old) in saved_slots.into_iter().rev() {
                    match old {
                        Some(id) => {
                            slots.insert(v, id);
                        }
                        None => {
                            slots.remove(&v);
                        }
                    }
                }
            }

            if let (Some(merge_lbl), Some(c_lbl), Some(c_state)) =
                (sw_merge_lbl, cont_lbl, cont_state)
            {
                writer.op(OP_LABEL, &[merge_lbl]);
                self.reset_block_caches();
                let mut phi_words: Vec<u32> = Vec::with_capacity(2 + sw_merge_preds.len() * 2);
                phi_words.push(self.u32_type);
                phi_words.push(c_state);
                for &(val, lbl) in &sw_merge_preds {
                    phi_words.push(val);
                    phi_words.push(lbl);
                }
                writer.op(OP_PHI, &phi_words);
                writer.op(OP_BRANCH, &[c_lbl]);

                writer.op(OP_LABEL, &[c_lbl]);
                self.reset_block_caches();
                writer.op(OP_BRANCH, &[hdr_lbl]);
            }

            writer.op(OP_LABEL, &[exit_lbl]);
            self.reset_block_caches();
            // Load values defined in this chunk that are needed by later chunks or outside.
            for &(v, var_id) in &chunk_exit_loads[chunk_idx] {
                let id = writer.id();
                writer.op(OP_LOAD, &[self.type_id(self.ty(v)), id, var_id]);
                self.slots.borrow_mut().insert(v, id);
            }

            prev_state = dispatch_state;
            prev_blk_label = exit_lbl;
            if chunk_idx + 1 < num_chunks {
                writer.op(OP_BRANCH, &[chunk_hdr_labels[chunk_idx + 1]]);
            }
        }

        // At the final chunk's exit block, load exit-block `acc` values (and `sel`)
        // and branch to the ladder exit(s).
        let final_exit_lbl = chunk_exit_labels[num_chunks - 1];
        match ladder.exits.as_slice() {
            [] => {
                writer.op(OP_UNREACHABLE, &[]);
            }
            [only] => {
                let (acc_loaded, sel_loaded) =
                    self.emit_compact_exit_loads(writer, *only, ctx, &acc_vars, sel_var);
                self.register_ladder_exit_preds(
                    ladder,
                    std::slice::from_ref(only),
                    ctx,
                    final_exit_lbl,
                    sel_loaded,
                    &acc_loaded,
                    from_ladder,
                    target_sel_of,
                );
                writer.op(OP_BRANCH, &[self.labels[only.node(n)]]);
            }
            [first, second] => {
                let tramp0 = writer.id();
                let tramp1 = writer.id();
                let c0 = self.constant(Ty::U32, k_len as u32, self.program.blocks[b0].offset)?;
                let cond = writer.id();
                writer.op(OP_I_EQUAL, &[self.bool_type, cond, prev_state, c0]);
                writer.op(OP_BRANCH_CONDITIONAL, &[cond, tramp0, tramp1]);

                for (tramp_lbl, exit) in [(tramp0, *first), (tramp1, *second)] {
                    writer.op(OP_LABEL, &[tramp_lbl]);
                    self.reset_block_caches();
                    let (acc_loaded, sel_loaded) =
                        self.emit_compact_exit_loads(writer, exit, ctx, &acc_vars, sel_var);
                    self.register_ladder_exit_preds(
                        ladder,
                        std::slice::from_ref(&exit),
                        ctx,
                        tramp_lbl,
                        sel_loaded,
                        &acc_loaded,
                        from_ladder,
                        target_sel_of,
                    );
                    writer.op(OP_BRANCH, &[self.labels[exit.node(n)]]);
                }
            }
            _ => {
                return Err(ShaderError::Unsupported {
                    offset: self.program.blocks[b0].offset,
                    what: "ladder with many exits",
                });
            }
        }

        Ok(())
    }

    fn emit_compact_exit_loads(
        &self,
        writer: &mut Writer,
        exit: crate::cfg::Target,
        ctx: &LadderCtx<'_>,
        acc_vars: &HashMap<(usize, Value), u32>,
        sel_var: Option<u32>,
    ) -> (HashMap<(usize, Value), u32>, Option<u32>) {
        let mut loaded: HashMap<(usize, Value), u32> = HashMap::new();
        let target_blocks: Vec<usize> = match exit {
            crate::cfg::Target::Block(ex) => vec![ex],
            crate::cfg::Target::Merge(mid) => {
                let mb = self.plan.merge_block(mid);
                let mut targets = mb.successors.clone();
                if mb.after < self.program.blocks.len() && !targets.contains(&mb.after) {
                    targets.push(mb.after);
                }
                targets
            }
            crate::cfg::Target::Continue(w) if self.plan.needs_continue_phis(w) => {
                vec![self.plan.loops[w].header]
            }
            crate::cfg::Target::Continue(_) => Vec::new(),
        };
        for tb in target_blocks {
            for phi in &self.program.blocks[tb].phis {
                if !self.live.contains(&phi.value) || self.root_ptrs.contains_key(&phi.value) {
                    continue;
                }
                if let Some(&var_id) = acc_vars.get(&(tb, phi.value)) {
                    let id = writer.id();
                    writer.op(OP_LOAD, &[self.type_id(self.ty(phi.value)), id, var_id]);
                    loaded.insert((tb, phi.value), id);
                }
            }
        }
        let sel_loaded = match exit {
            crate::cfg::Target::Merge(mid) if Some(mid) == ctx.multi_exit_mid => {
                sel_var.map(|sv| {
                    let id = writer.id();
                    writer.op(OP_LOAD, &[self.u32_type, id, sv]);
                    id
                })
            }
            _ => None,
        };
        (loaded, sel_loaded)
    }
}
