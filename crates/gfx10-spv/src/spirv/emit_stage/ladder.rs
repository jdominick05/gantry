use super::*;
use crate::spirv::work_count::{self, Work};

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

    fn validate_ladder_phi(
        &self,
        defined: &mut std::collections::HashSet<Value>,
        block: &crate::ir::Block,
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
        let block_idx = self
            .program
            .blocks
            .iter()
            .position(|b| std::ptr::eq(b, block))
            .unwrap_or(usize::MAX);
        if let Some(class) = phi.args.iter().find_map(|arg| self.root_ptrs.get(arg))
            && !self.root_ptr_data_phi_allowed(block_idx, phi)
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
        if let Some(&node) = self.plan.retarget.get(&(from, to)) {
            crate::cfg::Target::Merge(node)
        } else {
            self.plan.target(from, to)
        }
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

    pub(super) fn emit_ladder(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        l_idx: usize,
    ) -> Result<(), ShaderError> {
        let ladder = &self.plan.ladders[l_idx];
        let n = self.program.blocks.len();
        let m = ladder.steps.len();
        let step_entry = |step: crate::cfg::LadderStep| match step {
            crate::cfg::LadderStep::Block(b) | crate::cfg::LadderStep::Return(b) => b,
            crate::cfg::LadderStep::Loop(c) => self.plan.loops[c].header,
        };
        let step_exit_node = |step: crate::cfg::LadderStep| match step {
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
        };
        let step_is_synthetic_loop = |step: crate::cfg::LadderStep| matches!(step, crate::cfg::LadderStep::Loop(c) if self.plan.loops[c].synthetic);
        let step_is_end = |step: crate::cfg::LadderStep| match step {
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
        };
        let from_ladder = |pred: usize| {
            ladder.blocks[pred]
                || ladder.steps.iter().any(|&step| {
                    matches!(
                        step,
                        crate::cfg::LadderStep::Loop(c)
                            if !step_is_end(step)
                                && self.plan.loops[c].synthetic
                                && self.plan.loop_step_owns_block(c, pred)
                    )
                })
        };
        // The block whose phis an edge feeds: the successor itself for a
        // block edge, and the original successor block for an edge that
        // leaves a synthetic loop (which branches to the synthetic merge
        // instead of that block).
        let phi_target = |from: usize, to: usize| -> Option<usize> {
            match self.effective_target(from, to) {
                crate::cfg::Target::Block(tb) => Some(tb),
                crate::cfg::Target::Merge(_) => Some(to),
                crate::cfg::Target::Continue(w) if self.plan.needs_continue_phis(w) => {
                    Some(self.plan.loops[w].header)
                }
                crate::cfg::Target::Continue(_) => None,
            }
        };
        let is_ladder_exit = |from: usize, to: usize, tb: usize| -> bool {
            let target = self.effective_target(from, to);
            ladder.exits.contains(&target) || ladder.exits.contains(&crate::cfg::Target::Block(tb))
        };

        let mut state_of: HashMap<crate::cfg::Target, u32> = HashMap::new();
        for (i, &step) in ladder.steps.iter().enumerate() {
            state_of.insert(crate::cfg::Target::Block(step_entry(step)), i as u32);
        }
        for (j, &exit) in ladder.exits.iter().enumerate() {
            state_of.insert(exit, (m + j) as u32);
        }

        let num_headers = if ladder.exits.is_empty() { m - 1 } else { m };
        let h_labels: Vec<u32> = (0..num_headers).map(|_| writer.id()).collect();
        let step_labels: Vec<u32> = ladder
            .steps
            .iter()
            .map(|&step| match step {
                crate::cfg::LadderStep::Return(_) => writer.id(),
                _ => self.labels[step_entry(step)],
            })
            .collect();

        let mut last_pred_in_ladder: HashMap<usize, usize> = HashMap::new();
        for (i, &step) in ladder.steps.iter().enumerate() {
            if matches!(step, crate::cfg::LadderStep::Return(_)) {
                continue;
            }
            if let crate::cfg::LadderStep::Loop(c) = step
                && self.plan.loops[c].synthetic
            {
                let lp = &self.plan.loops[c];
                if lp.successors.len() > 1 {
                    if let Some(j) = self.plan.merge_block(lp.merge).join {
                        last_pred_in_ladder.insert(j, i);
                    }
                } else {
                    last_pred_in_ladder.insert(lp.after, i);
                }
                continue;
            }
            let out_b = step_exit_node(step);
            for succ in self.program.blocks[out_b].exit.successors() {
                if let Some(tb) = phi_target(out_b, succ) {
                    last_pred_in_ladder.insert(tb, i);
                }
            }
        }
        let mut is_step_block = vec![false; n];
        for &step in &ladder.steps {
            if let crate::cfg::LadderStep::Block(b) = step {
                is_step_block[b] = true;
            }
        }

        let multi_exit_mid = ladder.exits.iter().find_map(|exit| match *exit {
            crate::cfg::Target::Merge(mid) if self.plan.merge_block(mid).successors.len() > 1 => {
                Some(mid)
            }
            _ => None,
        });
        let target_sel_of = |out_b: usize| -> Option<u32> {
            let mid = multi_exit_mid?;
            let merge = self.plan.merge_block(mid);
            self.program.blocks[out_b]
                .exit
                .successors()
                .into_iter()
                .find(|&succ| self.plan.target(out_b, succ) == crate::cfg::Target::Merge(mid))
                .map(|succ| {
                    merge
                        .successors
                        .iter()
                        .position(|&s| s == succ)
                        .expect("a loop successor") as u32
                })
        };
        let mut distinct_sel: Vec<u32> = Vec::new();
        if multi_exit_mid.is_some() {
            if let Some(k) = target_sel_of(ladder.entry) {
                distinct_sel.push(k);
            }
            for &step in &ladder.steps {
                if !step_is_end(step)
                    && !step_is_synthetic_loop(step)
                    && let Some(k) = target_sel_of(step_exit_node(step))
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
        for phi in &self.program.blocks[b0].phis {
            self.phi(writer, defined, b0, phi)?;
        }
        if let Some(body) = self.plan.header_body[b0] {
            let which = self.loops_by_header[b0];
            self.loop_merge(writer, which.expect("a split header heads a loop"));
            writer.op(OP_BRANCH, &[self.labels[body]]);
            writer.op(OP_LABEL, &[self.labels[body]]);
            self.reset_block_caches();
        }
        self.mesh_join(writer, b0)?;
        for (inst_index, inst) in self.program.blocks[b0].insts.iter().enumerate() {
            self.body(writer, defined, inst, (b0, inst_index))?;
        }
        self.edge_casts(writer, defined, b0)?;
        let mut prev_state = self.ladder_next_state(writer, defined, b0, &state_of)?;
        let mut sel_acc = if multi_sel {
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
            let Some(tb) = phi_target(b0, succ) else {
                continue;
            };
            if !ladder.blocks[tb] && !is_ladder_exit(b0, succ, tb) {
                continue;
            }
            let target_block = &self.program.blocks[tb];
            for phi in &target_block.phis {
                if !self.validate_ladder_phi(defined, target_block, phi)? {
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

        let zero_c = self.constant(Ty::U32, 0, self.program.blocks[b0].offset)?;
        let cond0 = writer.id();
        writer.op(OP_I_EQUAL, &[self.bool_type, cond0, prev_state, zero_c]);
        writer.op(OP_SELECTION_MERGE, &[h_labels[0], 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[cond0, step_labels[0], h_labels[0]]);
        let mut prev_header_label = self.labels[self.plan.header_body[b0].unwrap_or(b0)];

        for (i, &step) in ladder.steps.iter().enumerate() {
            let out_node = step_exit_node(step);
            let is_synth = step_is_synthetic_loop(step);
            let is_end = step_is_end(step);
            let step_offset = match step {
                crate::cfg::LadderStep::Block(b) | crate::cfg::LadderStep::Return(b) => {
                    self.program.blocks[b].offset
                }
                crate::cfg::LadderStep::Loop(c) => {
                    self.program.blocks[self.plan.loops[c].header].offset
                }
            };

            let mut swapped: Vec<(Value, u32, u32)> = Vec::new();
            if !is_end {
                for v in self.step_defined_live_after(step, i + 1, &block_stage, multi_exit_mid) {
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
                        self.validate_ladder_phi(defined, block, phi)?;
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
                    if self.mesh.and_then(|m| m.plan.join_block()) == Some(end_block) {
                        return Err(ShaderError::Unsupported {
                            offset: self.program.blocks[end_block].offset,
                            what: "mesh barrier placement",
                        });
                    }
                    writer.op(OP_LABEL, &[step_labels[i]]);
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
                let state = state_of[&exit_target];
                let ns = self.constant(Ty::U32, state, step_offset)?;
                writer.op(OP_BRANCH, &[h_labels[i]]);
                Some(ns)
            } else {
                let ns = self.ladder_next_state(writer, defined, out_node, &state_of)?;
                writer.op(OP_BRANCH, &[h_labels[i]]);
                Some(ns)
            };

            if i >= h_labels.len() {
                break;
            }

            writer.op(OP_LABEL, &[h_labels[i]]);
            self.reset_block_caches();
            if let Some(next_state_step) = next_state_step {
                let step_pred_label = self.labels[out_node];
                if !(i == m - 1 && ladder.exits.len() == 1) {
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
                if multi_sel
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
                    let entry = lifted.entry(l_idx).or_default();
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
                            if !self.validate_ladder_phi(defined, target_block, phi)? {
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
                                is_step_block[tb] && last_pred_in_ladder.get(&tb) == Some(&i);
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
                        let Some(tb) = phi_target(out_node, succ) else {
                            continue;
                        };
                        if !ladder.blocks[tb] && !is_ladder_exit(out_node, succ, tb) {
                            continue;
                        }
                        let target_block = &self.program.blocks[tb];
                        for phi in &target_block.phis {
                            if !self.validate_ladder_phi(defined, target_block, phi)? {
                                continue;
                            }
                            let pos = target_block
                                .preds
                                .iter()
                                .position(|&p| p == out_node)
                                .ok_or(ShaderError::Malformed("phi predecessor"))?;
                            let arg = phi.args[pos];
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
                                is_step_block[tb] && last_pred_in_ladder.get(&tb) == Some(&i);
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

            if i + 1 < m {
                if i + 1 == m - 1 && ladder.exits.is_empty() {
                    writer.op(OP_BRANCH, &[step_labels[i + 1]]);
                } else {
                    let c = self.constant(
                        Ty::U32,
                        (i + 1) as u32,
                        self.program.blocks[step_entry(ladder.steps[i + 1])].offset,
                    )?;
                    let cond = writer.id();
                    writer.op(OP_I_EQUAL, &[self.bool_type, cond, prev_state, c]);
                    writer.op(OP_SELECTION_MERGE, &[h_labels[i + 1], 0]);
                    writer.op(
                        OP_BRANCH_CONDITIONAL,
                        &[cond, step_labels[i + 1], h_labels[i + 1]],
                    );
                }
            } else {
                for &exit in &ladder.exits {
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
                                            preds_map.insert(
                                                (ex, pred, phi.value),
                                                (acc_id, h_labels[i]),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        crate::cfg::Target::Merge(mid) => {
                            // The ladder's last header branches to the
                            // synthetic merge, so that header is this
                            // merge's predecessor for every edge the ladder
                            // took to its successor, carrying the collapsed
                            // phi value (`merge_block` consumes it).
                            let mut succs: Vec<usize> = Vec::new();
                            let mut internal: Vec<usize> = Vec::new();
                            internal.push(b0);
                            for &step in &ladder.steps {
                                if matches!(step, crate::cfg::LadderStep::Return(_)) {
                                    continue;
                                }
                                if step_is_synthetic_loop(step) {
                                    let out_m = step_exit_node(step);
                                    let mb = self.plan.merge_block(out_m);
                                    if mb.next == crate::cfg::Target::Merge(mid)
                                        && !succs.contains(&mb.after)
                                    {
                                        succs.push(mb.after);
                                    }
                                } else {
                                    internal.push(step_exit_node(step));
                                }
                            }
                            for &out_b in &internal {
                                for succ in self.program.blocks[out_b].exit.successors() {
                                    if self.effective_target(out_b, succ)
                                        == crate::cfg::Target::Merge(mid)
                                        && !succs.contains(&succ)
                                    {
                                        succs.push(succ);
                                    }
                                }
                            }
                            if let Some(final_sel_id) =
                                if multi_sel { sel_acc } else { single_sel_id }
                            {
                                self.merge_ladder_sel
                                    .borrow_mut()
                                    .insert((mid, h_labels[i]), final_sel_id);
                                let mut info = self.merge_ladder_info.borrow_mut();
                                for &out_b in &internal {
                                    if target_sel_of(out_b).is_some() {
                                        info.insert((mid, out_b), (h_labels[i], l_idx));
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
                                                    (acc_id, h_labels[i]),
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
                            for &step in &ladder.steps {
                                if !step_is_synthetic_loop(step)
                                    && !matches!(step, crate::cfg::LadderStep::Return(_))
                                {
                                    internal.push(step_exit_node(step));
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
                                        preds_map
                                            .insert((w, out_b, phi.value), (acc_id, h_labels[i]));
                                    }
                                }
                            }
                        }
                        crate::cfg::Target::Continue(_) => {}
                    }
                }
                match ladder.exits.as_slice() {
                    [only] => {
                        writer.op(OP_BRANCH, &[self.labels[only.node(n)]]);
                    }
                    [first, second] => {
                        let c0 =
                            self.constant(Ty::U32, m as u32, self.program.blocks[b0].offset)?;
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
            }
            prev_header_label = h_labels[i];
        }

        Ok(())
    }
}
