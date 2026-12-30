use super::*;

impl StageEmit<'_> {
    pub(super) fn emit_node(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        node: crate::cfg::Node,
    ) -> Result<(), ShaderError> {
        let n = self.program.blocks.len();
        let loops = self.plan.loops.len();
        match node {
            crate::cfg::Node::Entry => {
                writer.op(OP_LABEL, &[self.labels[node.id(n, loops)]]);
                self.reset_block_caches();
                self.entry(writer, defined)
            }
            crate::cfg::Node::Continue(which) => {
                writer.op(OP_LABEL, &[self.labels[node.id(n, loops)]]);
                self.reset_block_caches();
                self.emit_continue_block(writer, defined, which)
            }
            crate::cfg::Node::Merge(id) => {
                writer.op(OP_LABEL, &[self.labels[id]]);
                self.reset_block_caches();
                self.merge_block(writer, id)
            }
            crate::cfg::Node::Block(block) => {
                if let Some(l_idx) = self.plan.ladder_at[block] {
                    self.emit_ladder(writer, defined, l_idx)
                } else {
                    writer.op(OP_LABEL, &[self.labels[node.id(n, loops)]]);
                    self.reset_block_caches();
                    self.block(writer, defined, block)
                }
            }
        }
    }

    /// Emit the synthetic continue block for loop `which`. Single-latch loops
    /// branch straight to the header (deferring any ladder-step edge cast into
    /// this block); multi-latch loops merge all back-edge phi operands first.
    fn emit_continue_block(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        which: usize,
    ) -> Result<(), ShaderError> {
        let lp = &self.plan.loops[which];
        if !self.plan.needs_continue_phis(which) {
            let latch = lp.latches[0];
            if self.plan.in_ladder[latch].is_some() {
                self.edge_casts_for_target(writer, defined, latch, lp.header)?;
            }
            writer.op(OP_BRANCH, &[self.labels[lp.header]]);
            return Ok(());
        }

        let header = &self.program.blocks[lp.header];
        let cont_phis = self.continue_phis.borrow();
        let cont_ladder_preds = self.continue_ladder_preds.borrow();
        let merge_phis = self.merge_phis.borrow();
        let cont_trampolines = self.continue_trampolines.borrow();
        for phi in &header.phis {
            let Some(&result_id) = cont_phis.get(&(which, phi.value)) else {
                continue;
            };
            if header.preds.len() != phi.args.len() || header.preds.is_empty() {
                return Err(ShaderError::Malformed("phi without matching predecessors"));
            }
            let ty = self.ty(phi.value);
            let mut edges: Vec<(u32, u32)> = Vec::new();
            for &latch in &lp.latches {
                if self.plan.cross_back_loop(latch, lp.header) == Some(which) {
                    let merge_node = self
                        .plan
                        .exit_merge(latch, lp.header)
                        .ok_or(ShaderError::Malformed("loop merge phi"))?;
                    let val_id = merge_phis
                        .get(&(merge_node, phi.value))
                        .copied()
                        .ok_or(ShaderError::Malformed("loop merge phi"))?;
                    let pred_label = cont_trampolines
                        .get(&(merge_node, which))
                        .copied()
                        .unwrap_or(self.labels[merge_node]);
                    edges.push((val_id, pred_label));
                    continue;
                }
                if let Some(merge_node) = self.plan.exit_merge(latch, lp.header) {
                    let val_id = merge_phis
                        .get(&(merge_node, phi.value))
                        .copied()
                        .ok_or(ShaderError::Malformed("loop merge phi"))?;
                    let pred_label = cont_trampolines
                        .get(&(merge_node, which))
                        .copied()
                        .unwrap_or(self.labels[merge_node]);
                    edges.push((val_id, pred_label));
                    continue;
                }
                if let Some(&(acc_id, h_last_label)) =
                    cont_ladder_preds.get(&(which, latch, phi.value))
                {
                    edges.push((acc_id, h_last_label));
                    continue;
                }
                let Some(position) = header.preds.iter().position(|&pred| pred == latch) else {
                    return Err(ShaderError::Malformed("phi predecessor"));
                };
                let arg = phi.args[position];
                let val_id = match self.casts.get(&(latch, lp.header, phi.value)) {
                    Some(&cast) => cast,
                    None => self.phi_arg_id(phi, arg, header.offset)?,
                };
                let pred_label = self.labels[self.plan.header_body[latch].unwrap_or(latch)];
                edges.push((val_id, pred_label));
            }
            let mut seen_labels = std::collections::HashSet::new();
            edges.retain(|&(_, label)| seen_labels.insert(label));
            let mut operands = Vec::with_capacity(2 + edges.len() * 2);
            operands.push(self.type_id(ty));
            operands.push(result_id);
            for (val_id, label) in edges {
                operands.push(val_id);
                operands.push(label);
            }
            writer.op(OP_PHI, &operands);
        }
        writer.op(OP_BRANCH, &[self.labels[lp.header]]);
        Ok(())
    }

    /// A synthetic loop merge: every exit of the loop arrives here and the
    /// block branches on to the loop's outside successor. A phi there takes
    /// one operand from this block, so the merge carries the value each
    /// exiting edge would have given it: the lone edge's value, or an
    /// `OpPhi` over the edges when there are several.
    fn merge_block(&self, writer: &mut Writer, id: usize) -> Result<(), ShaderError> {
        if self.plan.merge_block(id).successors.len() > 1 {
            return self.multi_merge_block(writer, id);
        }
        if self.plan.merge_block(id).dispatch_x {
            return self.dispatch_x_block(writer, id);
        }
        if self.plan.merge_block(id).selection_x {
            return self.selection_x_block(writer, id);
        }
        self.emit_single_merge_phis(writer, id)?;
        let to = self
            .plan
            .merge_block(id)
            .next
            .node(self.program.blocks.len());
        writer.op(OP_BRANCH, &[self.labels[to]]);
        Ok(())
    }

    pub(super) fn emit_single_merge_phis(
        &self,
        writer: &mut Writer,
        id: usize,
    ) -> Result<(), ShaderError> {
        let merge = self.plan.merge_block(id);
        let after = &self.program.blocks[merge.after];
        for phi in &after.phis {
            if !self.live.contains(&phi.value) || self.root_ptrs.contains_key(&phi.value) {
                continue;
            }
            if after.preds.len() != phi.args.len() || after.preds.is_empty() {
                return Err(ShaderError::Malformed("phi without matching predecessors"));
            }
            let mut edges: Vec<(u32, u32)> = Vec::new();
            for &from in &merge.from_blocks {
                let Some(position) = after.preds.iter().position(|&pred| pred == from) else {
                    return Err(ShaderError::Malformed("phi predecessor"));
                };
                // An exit edge inside a ladder reaches this merge from the
                // ladder's last header, carrying the ladder-collapsed
                // value for the successor's phi (see `emit_ladder`).
                if let Some(&(value, label)) =
                    self.merge_ladder_preds
                        .borrow()
                        .get(&(id, merge.after, from, phi.value))
                {
                    edges.push((value, label));
                    continue;
                }
                let arg = phi.args[position];
                let value = match self.casts.get(&(from, merge.after, phi.value)) {
                    Some(&cast) => cast,
                    None => self.phi_arg_id(phi, arg, after.offset)?,
                };
                // A split loop header branches from its body label.
                let from_label = self.plan.header_body[from].unwrap_or(from);
                edges.push((value, self.labels[from_label]));
            }
            for &inner in &merge.from_merges {
                let value = self.merge_phis.borrow().get(&(inner, phi.value)).copied();
                let value = value.ok_or(ShaderError::Malformed("loop merge phi"))?;
                let label = self
                    .exit_trampolines
                    .borrow()
                    .get(&(inner, id))
                    .copied()
                    .unwrap_or(self.labels[inner]);
                edges.push((value, label));
            }
            // Several ladder edges to this merge are one emitted
            // predecessor (the ladder's last header), so they are one phi
            // operand, as in a successor block's own phi.
            let mut seen_labels = std::collections::HashSet::new();
            edges.retain(|&(_, label)| seen_labels.insert(label));
            if edges.is_empty() {
                return Err(ShaderError::Malformed("loop merge phi"));
            }
            let ty_id = self.type_id(self.ty(phi.value));
            let value = if let Some(canon) = Self::trivial_phi_value(None, &edges)
                .or_else(|| self.lookup_cached_phi(ty_id, &edges))
            {
                canon
            } else {
                let result = writer.id();
                let mut operands = vec![ty_id, result];
                for &(value, label) in &edges {
                    operands.push(value);
                    operands.push(label);
                }
                writer.op(OP_PHI, &operands);
                self.record_cached_phi(ty_id, &edges, result);
                result
            };
            self.merge_phis.borrow_mut().insert((id, phi.value), value);
        }
        Ok(())
    }

    /// The synthetic merge of a loop with several outside successors
    /// (#349): a selector phi (one constant per exiting edge, naming its
    /// successor), a phi per successor phi over the exiting edges, and a
    /// phi per loop-defined value an arm uses, then a dispatch selection
    /// on the selector to the successors. The dispatch merge is the
    /// successors' join, or the synthetic dispatch merge in front of it.
    fn multi_merge_block(&self, writer: &mut Writer, id: usize) -> Result<(), ShaderError> {
        let merge = self.plan.merge_block(id);
        let n = self.program.blocks.len();
        let header_offset = self.program.blocks[self.plan.loops[merge.which].header].offset;
        // Values the emitter omits still have reserved slot ids: phis
        // that are not live (or are root pointers), and SCC results of
        // scalar arithmetic whose flag is dead (`alu.rs` emits SCC only
        // when live). Naming one as a phi operand here would reference
        // an undefined id. A reaching value of either kind refuses the
        // dispatch instead (round-4 Codex/Omitted-SCC finding).
        let mut dead_phis: std::collections::HashSet<Value> = self
            .program
            .blocks
            .iter()
            .flat_map(|block| block.phis.iter())
            .filter(|phi| {
                !self.live.contains(&phi.value) || self.root_ptrs.contains_key(&phi.value)
            })
            .map(|phi| phi.value)
            .collect();
        for block in &self.program.blocks {
            for inst in &block.insts {
                for &(reg, value) in &inst.writes {
                    if !self.live.contains(&value)
                        && (reg == Reg::Scc
                            || (!self.uses_exec && inst.name() == "v_interp_p1_f32")
                            || (inst.name() == "v_movreld_b32" && !self.live.contains(&value)))
                    {
                        dead_phis.insert(value);
                    }
                }
            }
        }
        let index_of = |succ: usize| {
            merge
                .successors
                .iter()
                .position(|&s| s == succ)
                .expect("a loop successor")
        };
        // The planner refuses an inner merge feeding this dispatch, so
        // this merge's only predecessors are the exiting edge blocks (or
        // the last header of a ladder exiting to this merge).
        if !merge.from_merges.is_empty() {
            return Err(ShaderError::Unsupported {
                offset: header_offset,
                what: "loop exit dispatch does not nest",
            });
        }
        enum MultiPred {
            Block {
                from: usize,
                label: u32,
                to: usize,
            },
            Ladder {
                label: u32,
                l_idx: usize,
                edges: Vec<(usize, usize)>,
            },
        }
        let mut preds: Vec<MultiPred> = Vec::new();
        let mut ladder_idx_by_label: HashMap<u32, usize> = HashMap::new();
        let ladder_info = self.merge_ladder_info.borrow();
        for &(from, to) in &merge.edges {
            if let Some(&(label, l_idx)) = ladder_info.get(&(id, from)) {
                if let Some(&pos) = ladder_idx_by_label.get(&label) {
                    if let MultiPred::Ladder { edges, .. } = &mut preds[pos] {
                        edges.push((from, to));
                    }
                } else {
                    let pos = preds.len();
                    ladder_idx_by_label.insert(label, pos);
                    preds.push(MultiPred::Ladder {
                        label,
                        l_idx,
                        edges: vec![(from, to)],
                    });
                }
            } else {
                let from_label = self.plan.header_body[from].unwrap_or(from);
                preds.push(MultiPred::Block {
                    from,
                    label: self.labels[from_label],
                    to,
                });
            }
        }
        drop(ladder_info);
        if preds.is_empty() {
            return Err(ShaderError::Unsupported {
                offset: header_offset,
                what: "loop exit dispatch does not nest",
            });
        }
        // The selector phi.
        let selector = {
            let mut operands: Vec<(u32, u32)> = Vec::new();
            let ladder_sel = self.merge_ladder_sel.borrow();
            for pred in &preds {
                match pred {
                    MultiPred::Block { label, to, .. } => {
                        let constant =
                            self.constant(Ty::U32, index_of(*to) as u32, header_offset)?;
                        operands.push((constant, *label));
                    }
                    MultiPred::Ladder { label, .. } => {
                        let sel_id = ladder_sel
                            .get(&(id, *label))
                            .copied()
                            .ok_or(ShaderError::Malformed("loop merge selector"))?;
                        operands.push((sel_id, *label));
                    }
                }
            }
            if let Some(canon) = Self::trivial_phi_value(None, &operands)
                .or_else(|| self.lookup_cached_phi(self.u32_type, &operands))
            {
                canon
            } else {
                let result = writer.id();
                let mut words = vec![self.u32_type, result];
                for &(value, label) in &operands {
                    words.push(value);
                    words.push(label);
                }
                writer.op(OP_PHI, &words);
                self.record_cached_phi(self.u32_type, &operands, result);
                result
            }
        };
        // A phi per successor phi, over every exiting edge. On an edge to
        // another successor the operand is the register's reaching value
        // when its type already matches, else undef: the dispatch never
        // routes that edge to this successor, so the value is unreachable.
        for &succ in &merge.successors {
            let succ_block = &self.program.blocks[succ];
            for phi in &succ_block.phis {
                if !self.live.contains(&phi.value) || self.root_ptrs.contains_key(&phi.value) {
                    continue;
                }
                if succ_block.preds.len() != phi.args.len() || succ_block.preds.is_empty() {
                    return Err(ShaderError::Malformed("phi without matching predecessors"));
                }
                let want = self.ty(phi.value);
                let mut operands: Vec<(u32, u32)> = Vec::new();
                for pred in &preds {
                    match pred {
                        MultiPred::Block { from, label, to } => {
                            let value = if *to == succ {
                                let Some(position) =
                                    succ_block.preds.iter().position(|&p| p == *from)
                                else {
                                    return Err(ShaderError::Malformed("phi predecessor"));
                                };
                                let arg = phi.args[position];
                                match self.casts.get(&(*from, succ, phi.value)) {
                                    Some(&cast) => cast,
                                    None => self.phi_arg_id(phi, arg, succ_block.offset)?,
                                }
                            } else {
                                match crate::cfg::value_at_end(self.program, *from, phi.reg) {
                                    Some(rv)
                                        if !dead_phis.contains(&rv)
                                            && !self.skipped_dead_values.borrow().contains(&rv)
                                            && self.values.contains(&rv)
                                            && !self.root_ptrs.contains_key(&rv)
                                            && self.ty(rv) == want
                                            && self.slot(rv, succ_block.offset).is_ok() =>
                                    {
                                        self.slot(rv, succ_block.offset)?
                                    }
                                    _ => self.merge_undef(want),
                                }
                            };
                            operands.push((value, *label));
                        }
                        MultiPred::Ladder { label, edges, .. } => {
                            let value = if let Some(&(from, _)) =
                                edges.iter().find(|&&(_, to)| to == succ)
                            {
                                self.merge_ladder_preds
                                    .borrow()
                                    .get(&(id, succ, from, phi.value))
                                    .map(|&(v, _)| v)
                                    .ok_or(ShaderError::Malformed("loop merge phi"))?
                            } else {
                                self.merge_undef(want)
                            };
                            operands.push((value, *label));
                        }
                    }
                }
                let ty_id = self.type_id(want);
                let value = if let Some(canon) = Self::trivial_phi_value(None, &operands)
                    .or_else(|| self.lookup_cached_phi(ty_id, &operands))
                {
                    canon
                } else {
                    let result = writer.id();
                    let mut words = vec![ty_id, result];
                    for &(value, label) in &operands {
                        words.push(value);
                        words.push(label);
                    }
                    writer.op(OP_PHI, &words);
                    self.record_cached_phi(ty_id, &operands, result);
                    result
                };
                self.merge_phis.borrow_mut().insert((id, phi.value), value);
            }
        }
        // A phi per loop-defined value an arm uses, remapping its slot so
        // uses after this merge name the phi: emission order is reverse
        // postorder, so every use is in a block emitted from here on. The
        // operands read the slots as they were on entry: remapping one
        // carried value must not rewrite another carried phi's operand.
        let live_carried: std::collections::HashSet<Value> = merge
            .carried
            .iter()
            .copied()
            .filter(|v| self.live.contains(v) && !self.root_ptrs.contains_key(v))
            .collect();
        let mut def_info_map: HashMap<Value, (Reg, usize)> = HashMap::new();
        if !live_carried.is_empty() {
            for (b_idx, block) in self.program.blocks.iter().enumerate() {
                for phi in &block.phis {
                    if live_carried.contains(&phi.value) {
                        def_info_map.entry(phi.value).or_insert((phi.reg, b_idx));
                    }
                }
                for inst in &block.insts {
                    for &(written_reg, written) in &inst.writes {
                        if live_carried.contains(&written) {
                            def_info_map.entry(written).or_insert((written_reg, b_idx));
                        }
                    }
                }
            }
        }
        let mut deferred_slots: Vec<(Value, u32)> = Vec::new();
        for &value in &merge.carried.clone() {
            if !live_carried.contains(&value) {
                continue;
            }
            let Some(&(reg, def)) = def_info_map.get(&value) else {
                continue;
            };
            let want = self.ty(value);
            let mut operands: Vec<(u32, u32)> = Vec::new();
            for pred in &preds {
                match pred {
                    MultiPred::Block { from, label, .. } => {
                        let operand = match crate::cfg::value_at_end(self.program, *from, reg) {
                            Some(rv) if dead_phis.contains(&rv) => {
                                if !self.plan.block_dominates(def, *from) {
                                    self.merge_undef(want)
                                } else {
                                    return Err(ShaderError::Unsupported {
                                        offset: header_offset,
                                        what: "loop exit dispatch does not nest",
                                    });
                                }
                            }
                            Some(rv) if self.skipped_dead_values.borrow().contains(&rv) => {
                                self.merge_undef(want)
                            }
                            Some(rv) if self.ty(rv) == want => {
                                match self.slots.borrow().get(&rv).copied() {
                                    Some(id) => id,
                                    None => self.merge_undef(want),
                                }
                            }
                            _ => self.merge_undef(want),
                        };
                        operands.push((operand, *label));
                    }
                    MultiPred::Ladder { label, l_idx, .. } => {
                        if dead_phis.contains(&value) {
                            return Err(ShaderError::Unsupported {
                                offset: header_offset,
                                what: "loop exit dispatch does not nest",
                            });
                        }
                        let ladder = &self.plan.ladders[*l_idx];
                        let in_joinless_multi_exit_loop = |s: &crate::cfg::LadderStep| {
                            matches!(
                                *s,
                                crate::cfg::LadderStep::Loop(c)
                                    if self.plan.loops[c].body[def]
                                        && self.plan.loops[c].synthetic
                                        && self.plan.loops[c].successors.len() > 1
                                        && self
                                            .plan
                                            .merge_block(self.plan.loops[c].merge)
                                            .join
                                            .is_none()
                            )
                        };
                        let in_ladder_scope = !ladder.steps.iter().any(in_joinless_multi_exit_loop)
                            && (ladder.blocks[def]
                                || ladder.steps.iter().any(|s| {
                                    matches!(
                                        *s,
                                        crate::cfg::LadderStep::Loop(c)
                                            if self.plan.loops[c].body[def]
                                    )
                                }));
                        let operand = if self
                            .ladder_lifted
                            .borrow()
                            .get(l_idx)
                            .is_some_and(|s| s.contains(&value))
                            || (ladder.steps.contains(&crate::cfg::LadderStep::Block(def))
                                && self.program.blocks[def]
                                    .phis
                                    .iter()
                                    .any(|p| p.value == value))
                            || self.plan.block_dominates(def, ladder.entry)
                        {
                            self.slots.borrow().get(&value).copied().ok_or(
                                ShaderError::Unsupported {
                                    offset: header_offset,
                                    what: "loop exit dispatch does not nest",
                                },
                            )?
                        } else if in_ladder_scope {
                            return Err(ShaderError::Unsupported {
                                offset: header_offset,
                                what: "loop exit dispatch does not nest",
                            });
                        } else {
                            self.merge_undef(want)
                        };
                        operands.push((operand, *label));
                    }
                }
            }
            let ty_id = self.type_id(want);
            let result = if let Some(canon) = Self::trivial_phi_value(None, &operands)
                .or_else(|| self.lookup_cached_phi(ty_id, &operands))
            {
                canon
            } else {
                let result = writer.id();
                let mut words = vec![ty_id, result];
                for &(operand, label) in &operands {
                    words.push(operand);
                    words.push(label);
                }
                writer.op(OP_PHI, &words);
                self.record_cached_phi(ty_id, &operands, result);
                result
            };
            self.merge_phis.borrow_mut().insert((id, value), result);
            deferred_slots.push((value, result));
        }
        {
            let mut slots = self.slots.borrow_mut();
            for (value, result) in deferred_slots {
                slots.insert(value, result);
            }
        }
        // The dispatch: one selection in this block on the selector.
        let merge_label = self.labels[merge.dispatch_merge.expect("a dispatch merge").node(n)];
        let mut targets: Vec<u32> = merge
            .dispatch_targets
            .iter()
            .map(|target| self.labels[target.node(n)])
            .collect();
        if targets.len() == 2 {
            let first = self.constant(Ty::U32, 0, header_offset)?;
            let cond = writer.id();
            writer.op(OP_I_EQUAL, &[self.bool_type, cond, selector, first]);
            writer.op(OP_SELECTION_MERGE, &[merge_label, 0]);
            writer.op(OP_BRANCH_CONDITIONAL, &[cond, targets[0], targets[1]]);
        } else {
            // Every non-merge target of `OpSwitch` (literal or default) defines
            // a case construct that cannot be entered from outside the switch
            // (SPIR-V §2.11.1, VUID-StandaloneSpirv-None-04642). Route each
            // distinct `Target::Continue(outer)` and each direct outer-loop
            // merge exit (`Target::Block(outer.after)` or
            // `Target::Merge(outer.merge)`) through a fresh trampoline block
            // inside the switch construct that branches to the enclosing
            // loop's continue or merge target.
            let outer_merge_node = self
                .plan
                .immediate_outer_loop(merge.which)
                .map(|outer_idx| self.plan.loops[outer_idx].merge);
            let mut trampolines: Vec<(u32, u32)> = Vec::new();
            let mut by_outer: HashMap<usize, u32> = HashMap::new();
            let mut by_exit: HashMap<usize, u32> = HashMap::new();
            for (slot, target) in targets.iter_mut().zip(&merge.dispatch_targets) {
                if let crate::cfg::Target::Continue(outer) = *target {
                    let trampoline = *by_outer.entry(outer).or_insert_with(|| {
                        let label = writer.id();
                        trampolines.push((label, *slot));
                        self.continue_trampolines
                            .borrow_mut()
                            .insert((id, outer), label);
                        label
                    });
                    *slot = trampoline;
                } else if let Some(outer_merge) = outer_merge_node
                    && target.node(n) == outer_merge
                {
                    let trampoline = *by_exit.entry(outer_merge).or_insert_with(|| {
                        let label = writer.id();
                        trampolines.push((label, *slot));
                        self.exit_trampolines
                            .borrow_mut()
                            .insert((id, outer_merge), label);
                        label
                    });
                    *slot = trampoline;
                }
            }
            writer.op(OP_SELECTION_MERGE, &[merge_label, 0]);
            let mut words = vec![selector, targets[targets.len() - 1]];
            for (index, &target) in targets.iter().enumerate().take(targets.len() - 1) {
                words.push(index as u32);
                words.push(target);
            }
            writer.op(OP_SWITCH, &words);
            for (trampoline_label, continue_label) in trampolines {
                writer.op(OP_LABEL, &[trampoline_label]);
                self.reset_block_caches();
                writer.op(OP_BRANCH, &[continue_label]);
            }
        }
        Ok(())
    }

    /// The synthetic dispatch merge in front of a multi-exit loop's join
    /// (#349): phis over the arm-exit edges that branch here instead of to
    /// the join, then a branch to the join. With no join it ends the
    /// program and carries no phis.
    fn dispatch_x_block(&self, writer: &mut Writer, id: usize) -> Result<(), ShaderError> {
        self.emit_dispatch_x_phis(writer, id)?;
        let merge = self.plan.merge_block(id);
        if merge.to_return {
            writer.op(OP_RETURN, &[]);
        } else if merge.join.is_none() {
            writer.op(OP_UNREACHABLE, &[]);
        } else {
            writer.op(
                OP_BRANCH,
                &[self.labels[merge.next.node(self.program.blocks.len())]],
            );
        }
        Ok(())
    }

    pub(super) fn emit_dispatch_x_phis(
        &self,
        writer: &mut Writer,
        id: usize,
    ) -> Result<(), ShaderError> {
        let merge = self.plan.merge_block(id);
        if merge.to_return || merge.join.is_none() {
            return Ok(());
        }
        let join = merge.after;
        let join_block = &self.program.blocks[join];
        for phi in &join_block.phis {
            if !self.live.contains(&phi.value) || self.root_ptrs.contains_key(&phi.value) {
                continue;
            }
            if join_block.preds.len() != phi.args.len() || join_block.preds.is_empty() {
                return Err(ShaderError::Malformed("phi without matching predecessors"));
            }
            let mut operands: Vec<(u32, u32)> = Vec::new();
            for &from in &merge.from_blocks {
                let Some(position) = join_block.preds.iter().position(|&pred| pred == from) else {
                    return Err(ShaderError::Malformed("phi predecessor"));
                };
                let arg = phi.args[position];
                let value = match self.casts.get(&(from, join, phi.value)) {
                    Some(&cast) => cast,
                    None => self.phi_arg_id(phi, arg, join_block.offset)?,
                };
                let from_label = self.plan.header_body[from].unwrap_or(from);
                operands.push((value, self.labels[from_label]));
            }
            for &inner in &merge.from_merges {
                let Some(value) = self.merge_phis.borrow().get(&(inner, phi.value)).copied() else {
                    return Err(ShaderError::Unsupported {
                        offset: join_block.offset,
                        what: "loop exit dispatch does not nest",
                    });
                };
                operands.push((value, self.labels[inner]));
            }
            if merge.from_dispatch {
                let node = self.plan.loops[merge.which].merge;
                let Some(value) = self.merge_phis.borrow().get(&(node, phi.value)).copied() else {
                    return Err(ShaderError::Unsupported {
                        offset: join_block.offset,
                        what: "loop exit dispatch does not nest",
                    });
                };
                operands.push((value, self.labels[node]));
            }
            if operands.is_empty() {
                return Err(ShaderError::Unsupported {
                    offset: join_block.offset,
                    what: "loop exit dispatch does not nest",
                });
            }
            let ty_id = self.type_id(self.ty(phi.value));
            let value = if let Some(canon) = Self::trivial_phi_value(None, &operands)
                .or_else(|| self.lookup_cached_phi(ty_id, &operands))
            {
                canon
            } else {
                let result = writer.id();
                let mut words = vec![ty_id, result];
                for &(value, label) in &operands {
                    words.push(value);
                    words.push(label);
                }
                writer.op(OP_PHI, &words);
                self.record_cached_phi(ty_id, &operands, result);
                result
            };
            self.merge_phis.borrow_mut().insert((id, phi.value), value);
        }
        Ok(())
    }

    /// The synthetic selection merge in front of a shared merge (#355):
    /// phis over the selection's arm-exit edges that branch here instead
    /// of to the merge, then a branch to the merge. A phi in the merge
    /// names this block for those edges (the planner's `exit_parent`),
    /// exactly as for a dispatch merge in front of a join. The merge
    /// may already be another construct's merge; this block is the
    /// selection's own, dominated by its header. In front of the
    /// virtual exit (#369) it is the `to_return` form instead: the
    /// region's end blocks branch here with their instructions already
    /// emitted on their own paths, and this block only returns - no
    /// phis, and nothing runs between an end block's last instruction
    /// and the return but the branch and this label, so a discard or
    /// a done export on a path keeps its exact semantics.
    fn selection_x_block(&self, writer: &mut Writer, id: usize) -> Result<(), ShaderError> {
        let merge = self.plan.merge_block(id);
        if merge.to_return {
            writer.op(OP_RETURN, &[]);
            return Ok(());
        }
        if merge.to_unreachable {
            writer.op(OP_UNREACHABLE, &[]);
            return Ok(());
        }
        let after = merge.after;
        let after_block = &self.program.blocks[after];
        for phi in &after_block.phis {
            if !self.live.contains(&phi.value) || self.root_ptrs.contains_key(&phi.value) {
                continue;
            }
            if after_block.preds.len() != phi.args.len() || after_block.preds.is_empty() {
                return Err(ShaderError::Malformed("phi without matching predecessors"));
            }
            let mut operands: Vec<(u32, u32)> = Vec::new();
            for &from in &merge.from_blocks {
                let Some(position) = after_block.preds.iter().position(|&pred| pred == from) else {
                    return Err(ShaderError::Malformed("phi predecessor"));
                };
                // An exit edge inside an arm ladder reaches this merge from
                // the ladder's last header, carrying the ladder-collapsed
                // value for `after`'s phi (see `emit_ladder`).
                if let Some(&(value, label)) = self
                    .merge_ladder_preds
                    .borrow()
                    .get(&(id, after, from, phi.value))
                {
                    operands.push((value, label));
                    continue;
                }
                let arg = phi.args[position];
                let value = match self.casts.get(&(from, after, phi.value)) {
                    Some(&cast) => cast,
                    None => self.phi_arg_id(phi, arg, after_block.offset)?,
                };
                let from_label = self.plan.header_body[from].unwrap_or(from);
                operands.push((value, self.labels[from_label]));
            }
            // A B1 loop merge (#368) branches here instead of to the
            // merge: its phis already carry the merge's phis over the
            // loop's exiting edges, so they are this phi's operands
            // from that predecessor, as in a loop merge's own phis.
            for &inner in &merge.from_merges {
                let Some(value) = self.merge_phis.borrow().get(&(inner, phi.value)).copied() else {
                    return Err(ShaderError::Unsupported {
                        offset: after_block.offset,
                        what: "selection merge does not nest",
                    });
                };
                operands.push((value, self.labels[inner]));
            }
            let mut seen_labels = std::collections::HashSet::new();
            operands.retain(|&(_, label)| seen_labels.insert(label));
            if operands.is_empty() {
                return Err(ShaderError::Unsupported {
                    offset: after_block.offset,
                    what: "selection merge does not nest",
                });
            }
            let ty_id = self.type_id(self.ty(phi.value));
            let value = if let Some(canon) = Self::trivial_phi_value(None, &operands)
                .or_else(|| self.lookup_cached_phi(ty_id, &operands))
            {
                canon
            } else {
                let result = writer.id();
                let mut words = vec![ty_id, result];
                for &(value, label) in &operands {
                    words.push(value);
                    words.push(label);
                }
                writer.op(OP_PHI, &words);
                self.record_cached_phi(ty_id, &operands, result);
                result
            };
            self.merge_phis.borrow_mut().insert((id, phi.value), value);
        }
        // Usually the merge itself; a chained nested selection merge
        // (#375) branches on to the next synthetic merge instead.
        writer.op(
            OP_BRANCH,
            &[self.labels[merge.next.node(self.program.blocks.len())]],
        );
        Ok(())
    }

    fn block(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        index: usize,
    ) -> Result<(), ShaderError> {
        let block = &self.program.blocks[index];
        if index == 0 && !self.plan.entry_preheader {
            self.inputs(writer, defined)?;
        }
        for phi in &block.phis {
            self.phi(writer, defined, index, phi)?;
        }
        if let Some(body) = self.plan.header_body[index]
            && let Some(merge) = self.plan.switch_merge[index]
        {
            // The merge that early exits further down branch to.
            let zero = self.constant(Ty::U32, 0, block.offset)?;
            writer.op(OP_SELECTION_MERGE, &[self.labels[merge], 0]);
            writer.op(OP_SWITCH, &[zero, self.labels[body]]);
            writer.op(OP_LABEL, &[self.labels[body]]);
            self.reset_block_caches();
        } else if let Some(body) = self.plan.header_body[index] {
            // A loop header whose conditional chooses between two body
            // blocks is also a selection header, and one block cannot be
            // both: the header ends here and its body is a block of its own.
            let which = self.loops_by_header[index];
            self.split_header(writer, which.expect("a split header heads a loop"), body);
        }
        self.mesh_join(writer, index)?;
        for (inst_index, inst) in block.insts.iter().enumerate() {
            self.body(writer, defined, inst, (index, inst_index))?;
        }
        self.edge_casts(writer, defined, index)?;
        self.terminator(writer, defined, index)
    }

    /// The synthetic entry block: the program inputs, any conversion for the
    /// phis in block 0, the undefs for phis without an input, then a branch to
    /// the original header. It exists so the function's first block is not a
    /// branch target.
    fn entry(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
    ) -> Result<(), ShaderError> {
        self.inputs(writer, defined)?;
        let block = &self.program.blocks[0];
        let entry = crate::cfg::Node::Entry.id(self.program.blocks.len(), self.plan.loops.len());
        for phi in &block.phis {
            if !self.live.contains(&phi.value) {
                continue;
            }
            let Some(&cast) = self.casts.get(&(entry, 0, phi.value)) else {
                continue;
            };
            let (_, arg) = self
                .program
                .inputs
                .iter()
                .find(|(reg, _)| *reg == phi.reg)
                .expect("an entry phi cast has a program input");
            if !defined.contains(arg) {
                return Err(ShaderError::Unsupported {
                    offset: block.offset,
                    what: "phi argument is not defined",
                });
            }
            if (self.ty(*arg) == Ty::Bool) != (self.ty(phi.value) == Ty::Bool) {
                return Err(ShaderError::Unsupported {
                    offset: block.offset,
                    what: "phi mask",
                });
            }
            let src = self.slot(*arg, block.offset)?;
            self.put(writer, cast, src, self.ty(*arg), self.ty(phi.value));
        }
        for &(id, ty) in self.entry_undefs {
            writer.op(OP_UNDEF, &[self.type_id(ty), id]);
        }
        writer.op(OP_BRANCH, &[self.labels[0]]);
        Ok(())
    }

    pub(super) fn inputs(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
    ) -> Result<(), ShaderError> {
        if let (Some(var), Some(arr_ptr)) = (self.scratch_var, self.scratch_array_ptr) {
            writer.op(OP_VARIABLE, &[arr_ptr, var, STORAGE_FUNCTION]);
        }
        if let (Some(var), Some(arr_ptr)) = (self.movrel_var, self.movrel_array_ptr) {
            writer.op(OP_VARIABLE, &[arr_ptr, var, STORAGE_FUNCTION]);
        }
        let mut loaded_uvec2: HashMap<usize, u32> = HashMap::new();
        let mut loaded_uvec4: HashMap<usize, u32> = HashMap::new();
        let load_composite = |writer: &mut Writer,
                              cache: &mut HashMap<usize, u32>,
                              ptr_type: u32,
                              vec_type: u32,
                              member_index: usize|
         -> u32 {
            if let Some(&id) = cache.get(&member_index) {
                return id;
            }
            let member = writer.id();
            writer.op(
                OP_ACCESS_CHAIN,
                &[
                    ptr_type,
                    member,
                    self.push,
                    self.index_constants[member_index],
                ],
            );
            let loaded = writer.id();
            writer.op(OP_LOAD, &[vec_type, loaded, member]);
            cache.insert(member_index, loaded);
            loaded
        };
        for &(_, value, source) in self.sgprs {
            match source {
                PushSource::Scalar { member_index } => {
                    let member = writer.id();
                    writer.op(
                        OP_ACCESS_CHAIN,
                        &[
                            self.push_member_pointer,
                            member,
                            self.push,
                            self.index_constants[member_index],
                        ],
                    );
                    let slot = self.slot(value, 0)?;
                    writer.op(OP_LOAD, &[self.u32_type, slot, member]);
                }
                PushSource::Extract { member_index, lane } => {
                    let composite = match self.push_members[member_index].1 {
                        RootMember::UVec4 => load_composite(
                            writer,
                            &mut loaded_uvec4,
                            self.push_uvec4_pointer.expect("uvec4 push pointer"),
                            self.uvec4_type.expect("uvec4 type"),
                            member_index,
                        ),
                        RootMember::UVec2 => load_composite(
                            writer,
                            &mut loaded_uvec2,
                            self.push_uvec2_pointer.expect("uvec2 push pointer"),
                            self.uvec2_type.expect("uvec2 type"),
                            member_index,
                        ),
                        RootMember::U32 => unreachable!("extract from u32 member"),
                    };
                    let slot = self.slot(value, 0)?;
                    writer.op(
                        OP_COMPOSITE_EXTRACT,
                        &[self.u32_type, slot, composite, lane],
                    );
                }
                PushSource::TablePtr { member_index } => {
                    load_composite(
                        writer,
                        &mut loaded_uvec2,
                        self.push_uvec2_pointer.expect("uvec2 push pointer"),
                        self.uvec2_type.expect("uvec2 type"),
                        member_index,
                    );
                }
                PushSource::StaticSampler { member_index, .. } => {
                    // #372: no descriptor is materialized in the SGPR. The
                    // value is a defined zero placeholder (its only readers
                    // are refused before emission, and the image instruction
                    // loads the slot from the table); loading the member
                    // here feeds `table_addr_parts` below.
                    load_composite(
                        writer,
                        &mut loaded_uvec2,
                        self.push_uvec2_pointer.expect("uvec2 push pointer"),
                        self.uvec2_type.expect("uvec2 type"),
                        member_index,
                    );
                    let slot = self.slot(value, 0)?;
                    writer.op(OP_COPY_OBJECT, &[self.u32_type, slot, self.zero]);
                }
                PushSource::HeapPtr { member_index } | PushSource::HeapHi { member_index } => {
                    load_composite(
                        writer,
                        &mut loaded_uvec4,
                        self.push_uvec4_pointer.expect("uvec4 push pointer"),
                        self.uvec4_type.expect("uvec4 type"),
                        member_index,
                    );
                }
            }
            defined.insert(value);
        }
        for (&member_index, &(lo_id, hi_id, size_id)) in self.heap_parts {
            let field = loaded_uvec4[&member_index];
            writer.op(OP_COMPOSITE_EXTRACT, &[self.u32_type, lo_id, field, 0]);
            writer.op(OP_COMPOSITE_EXTRACT, &[self.u32_type, hi_id, field, 1]);
            writer.op(OP_COMPOSITE_EXTRACT, &[self.u32_type, size_id, field, 2]);
        }
        // A table member no bound SGPR loaded (a static sampler whose group
        // SGPRs the program writes, #372) is loaded here; members a bound
        // SGPR already loaded are cache hits and emit nothing new.
        let missing: Vec<usize> = self
            .table_addr_parts
            .keys()
            .copied()
            .filter(|member_index| !loaded_uvec2.contains_key(member_index))
            .collect();
        for member_index in missing {
            load_composite(
                writer,
                &mut loaded_uvec2,
                self.push_uvec2_pointer.expect("uvec2 push pointer"),
                self.uvec2_type.expect("uvec2 type"),
                member_index,
            );
        }
        for (&member_index, &(lo_id, hi_id)) in self.table_addr_parts {
            let pair = loaded_uvec2[&member_index];
            writer.op(OP_COMPOSITE_EXTRACT, &[self.u32_type, lo_id, pair, 0]);
            writer.op(OP_COMPOSITE_EXTRACT, &[self.u32_type, hi_id, pair, 1]);
        }
        if let Some(local_inv) = self.local_invocation {
            let invocation = writer.id();
            writer.op(OP_LOAD, &[self.vec3_type, invocation, local_inv]);
            for &(value, component) in self.thread_ids {
                let slot = self.slot(value, 0)?;
                writer.op(
                    OP_COMPOSITE_EXTRACT,
                    &[self.u32_type, slot, invocation, u32::from(component)],
                );
                defined.insert(value);
            }
        }
        if let Some(wg_id) = self.workgroup_id {
            let group = writer.id();
            writer.op(OP_LOAD, &[self.vec3_type, group, wg_id]);
            for &(value, component) in self.group_ids {
                let slot = self.slot(value, 0)?;
                writer.op(
                    OP_COMPOSITE_EXTRACT,
                    &[self.u32_type, slot, group, u32::from(component)],
                );
                defined.insert(value);
            }
        }
        let entry_exec = if self.efem_entry_exec {
            const MEMORY_OPERAND_VOLATILE: u32 = 0x0001;
            let helper_var = self.helper_invocation.expect("efem helper invocation");
            let is_helper = writer.id();
            writer.op(
                OP_LOAD,
                &[
                    self.bool_type,
                    is_helper,
                    helper_var,
                    MEMORY_OPERAND_VOLATILE,
                ],
            );
            let entry_exec = writer.id();
            writer.op(OP_LOGICAL_NOT, &[self.bool_type, entry_exec, is_helper]);
            self.entry_exec_id.set(Some(entry_exec));
            entry_exec
        } else {
            self.true_id
        };
        if self.uses_exec {
            for (reg, value) in &self.program.inputs {
                if is_exec_reg(*reg) {
                    // EXEC is one boolean per invocation: `!HelperInvocation`
                    // under EFEM, otherwise `true` on entry.
                    let slot = self.slot(*value, 0)?;
                    writer.op(OP_COPY_OBJECT, &[self.bool_type, slot, entry_exec]);
                    defined.insert(*value);
                }
            }
        }
        self.emit_graphics_inputs(writer, defined)?;
        self.emit_mesh_inputs(writer, defined)?;
        if self.movrel_var.is_some() {
            for &(reg, value) in &self.program.inputs {
                if let Reg::V(r) = reg
                    && self.movrel_regs[usize::from(r)]
                    && self.values.contains(&value)
                    && defined.contains(&value)
                {
                    let val_id = self.slot(value, 0)?;
                    self.sync_movrel_store(writer, r, val_id, self.ty(value), 0)?;
                }
            }
        }
        if self.keeps_old {
            for (reg, value) in &self.program.inputs {
                if is_vcc_reg(*reg) || matches!(reg, Reg::V(_)) {
                    // Defined by an OpUndef in the constants section (or by
                    // push/group/graphics load if already inserted).
                    defined.insert(*value);
                }
            }
        }
        // Unbound scratch GP SGPRs at/above `Io::initialized_sgprs` are defined
        // by `OpUndef` in the constants section regardless of `keeps_old`.
        defined.extend(self.scratch_undef_sgprs.iter().copied());
        Ok(())
    }

    /// Whether a mixed root-pointer / non-pointer `Ty::U32` phi is safe to
    /// materialize as ordinary `u32` data (the pointer arm uses the root's
    /// push-block address word, and neither the phi nor any transitive
    /// copy/phi derived from it is ever used as an SMEM base or promoted to
    /// `Ty::Bool`).
    pub(super) fn root_ptr_data_phi_allowed(&self, index: usize, phi: &crate::ir::Phi) -> bool {
        // A mask phi whose pointer arms no invocation can observe.
        if self
            .dead_ptr_arms
            .iter()
            .any(|&(block, value, _)| block == index && value == phi.value)
        {
            return true;
        }
        if self.ty(phi.value) != Ty::U32 {
            return false;
        }
        let is_materializable_ptr = |class: PtrClass| match class {
            PtrClass::Table(member) => self.table_addr_parts.contains_key(&member),
            PtrClass::Heap(member) | PtrClass::HeapHi(member) => {
                self.heap_parts.contains_key(&member)
            }
        };
        let mut saw_ptr = false;
        let mut saw_non_ptr = false;
        for &arg in &phi.args {
            if arg == phi.value {
                continue;
            }
            match self.root_ptrs.get(&arg) {
                Some(&class) if is_materializable_ptr(class) => {
                    saw_ptr = true;
                }
                Some(_) => return false,
                None => saw_non_ptr = true,
            }
        }
        if index == 0 && self.plan.entry_preheader {
            if let Some(&(_, arg)) = self.program.inputs.iter().find(|(reg, _)| *reg == phi.reg) {
                match self.root_ptrs.get(&arg) {
                    Some(&class) if is_materializable_ptr(class) => {
                        saw_ptr = true;
                    }
                    Some(_) => return false,
                    None => saw_non_ptr = true,
                }
            } else {
                saw_non_ptr = true;
            }
        }
        if !saw_ptr || !saw_non_ptr {
            return false;
        }
        // Refuse if the phi (or any copy/phi derived from it) is ever used as an
        // SMEM base or promoted to a Ty::Bool mask phi.
        let mut seen = std::collections::HashSet::new();
        let mut queue = std::collections::VecDeque::new();
        seen.insert(phi.value);
        queue.push_back(phi.value);
        while let Some(v) = queue.pop_front() {
            for blk in &self.program.blocks {
                for p in &blk.phis {
                    if !self.live.contains(&p.value) {
                        continue;
                    }
                    if p.args.contains(&v) {
                        if self.ty(p.value) == Ty::Bool {
                            return false;
                        }
                        if seen.insert(p.value) {
                            queue.push_back(p.value);
                        }
                    }
                }
                for inst in &blk.insts {
                    if !inst.reads.iter().any(|&(_, rv)| rv == v) {
                        continue;
                    }
                    if let Fields::Smem {
                        base: Operand::Scalar { code, dwords },
                        ..
                    } = inst.fields
                    {
                        for i in 0..dwords {
                            if inst.read(Reg::S(code + i)) == Some(v) {
                                return false;
                            }
                        }
                    }
                    if inst.name() == "s_mov_b32" {
                        for &(wreg, wv) in &inst.writes {
                            if wreg != Reg::Scc {
                                if self.ty(wv) == Ty::Bool {
                                    return false;
                                }
                                if seen.insert(wv) {
                                    queue.push_back(wv);
                                }
                            }
                        }
                    } else if inst.name() == "s_mov_b64" {
                        let data_writes: Vec<(Reg, Value)> = inst
                            .writes
                            .iter()
                            .copied()
                            .filter(|&(wreg, _)| wreg != Reg::Scc)
                            .collect();
                        if let Some(&Operand::Scalar { code, dwords: 2 }) = operands(inst).first()
                            && code != crate::gfx10::NULL
                            && data_writes.len() == 2
                            && let Some(hi) = code.checked_add(1)
                        {
                            for (src_code, &(_, wv)) in [code, hi].into_iter().zip(&data_writes) {
                                if inst.read(Reg::S(src_code)) == Some(v) {
                                    if self.ty(wv) == Ty::Bool {
                                        return false;
                                    }
                                    if seen.insert(wv) {
                                        queue.push_back(wv);
                                    }
                                }
                            }
                        } else {
                            for &(_, wv) in &data_writes {
                                if self.ty(wv) == Ty::Bool {
                                    return false;
                                }
                                if seen.insert(wv) {
                                    queue.push_back(wv);
                                }
                            }
                        }
                    } else if matches!(inst.fields, Fields::Sop { .. } | Fields::Valu(_)) {
                        // Follow ALU/copy descendants (e.g. `s_and_b32`, `s_add_u32`,
                        // `s_cselect_b32`, `v_readfirstlane_b32`) so a mixed root-pointer
                        // phi cannot slip into an SMEM base after arithmetic/masking.
                        for &(wreg, wv) in &inst.writes {
                            if matches!(wreg, Reg::S(_) | Reg::V(_))
                                && !is_exec_reg(wreg)
                                && self.ty(wv) != Ty::Bool
                                && seen.insert(wv)
                            {
                                queue.push_back(wv);
                            }
                        }
                    }
                }
            }
        }
        true
    }

    /// Whether `val` is an uninitialized entry ordinary SGPR (`s0..s105`) with
    /// `Ty::U32` and no root pointer class.
    pub(in crate::spirv::emit_stage) fn is_uninit_entry_ordinary_sgpr(&self, val: Value) -> bool {
        !self.values.contains(&val)
            && !self.root_ptrs.contains_key(&val)
            && self.ty(val) == Ty::U32
            && self
                .program
                .inputs
                .iter()
                .any(|&(reg, v)| v == val && matches!(reg, Reg::S(code) if code < crate::ir::VCC))
    }

    /// Resolve a phi arm operand to its SPIR-V id, substituting `0u` for an
    /// uninitialized entry `program.inputs` ordinary GPR in a non-mask phi or
    /// `false` for an uninitialized entry `Reg::Scc` input in a `Ty::Bool` SCC phi.
    pub(super) fn phi_arg_id(
        &self,
        phi: &crate::ir::Phi,
        arg: Value,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let arg = self.pc_rel.mixed_phi_arg(phi.value, arg);
        match self.root_ptrs.get(&arg) {
            Some(&PtrClass::Table(member_index)) => {
                if let Some(&(lo_id, _)) = self.table_addr_parts.get(&member_index) {
                    return Ok(lo_id);
                }
            }
            Some(&PtrClass::Heap(member_index)) => {
                if let Some(&(lo_id, _, _)) = self.heap_parts.get(&member_index) {
                    return Ok(lo_id);
                }
            }
            Some(&PtrClass::HeapHi(member_index)) => {
                if let Some(&(_, hi_id, _)) = self.heap_parts.get(&member_index) {
                    return Ok(hi_id);
                }
            }
            None => {}
        }
        if self.pc_rel.is_pc(phi.value)
            && self.ty(phi.value) == Ty::U32
            && self.scratch_undef_sgprs.contains(&arg)
        {
            return Ok(self.zero);
        }
        if self.values.contains(&arg) {
            return self.slot(arg, offset);
        }
        let is_uninit_entry_gpr = !self.root_ptrs.contains_key(&phi.value)
            && self.ty(phi.value) == Ty::U32
            && (self.is_uninit_entry_ordinary_sgpr(arg)
                || (!self.root_ptrs.contains_key(&arg)
                    && self.ty(arg) == Ty::U32
                    && self
                        .program
                        .inputs
                        .iter()
                        .any(|&(reg, val)| val == arg && matches!(reg, Reg::V(_)))));
        if is_uninit_entry_gpr {
            return Ok(self.zero);
        }
        let is_uninit_entry_scc = phi.reg == Reg::Scc
            && self.ty(phi.value) == Ty::Bool
            && self.ty(arg) == Ty::Bool
            && self
                .program
                .inputs
                .iter()
                .any(|&(reg, val)| reg == Reg::Scc && val == arg);
        if is_uninit_entry_scc {
            return Ok(self.false_id);
        }
        Err(ShaderError::Unsupported {
            offset,
            what: "phi argument is undefined",
        })
    }

    pub(super) fn phi(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        index: usize,
        phi: &crate::ir::Phi,
    ) -> Result<(), ShaderError> {
        let block = &self.program.blocks[index];
        if !self.live.contains(&phi.value) {
            return Ok(());
        }
        if self.root_ptrs.contains_key(&phi.value) {
            defined.insert(phi.value);
            return Ok(());
        }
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
        if index == 0
            && self.plan.entry_preheader
            && !self.root_ptr_data_phi_allowed(index, phi)
            && let Some(class) = self
                .program
                .inputs
                .iter()
                .filter(|(reg, _)| *reg == phi.reg)
                .find_map(|(_, arg)| self.root_ptrs.get(arg))
        {
            return Err(ShaderError::Unsupported {
                offset: block.offset,
                what: class.read_as_data(),
            });
        }
        if block.preds.len() != phi.args.len() || block.preds.is_empty() {
            return Err(ShaderError::Malformed("phi without matching predecessors"));
        }
        let ty = self.ty(phi.value);
        // A mask dword and an ordinary integer dword merge only as the
        // integer they are on the hardware (#379): the mask arm reaches an
        // integer phi as its packed lane bits (one ballot on the edge, in
        // `edge_casts_for_target`), never as 0/1. Every other boolean
        // mismatch (an integer arm into a boolean phi, a boolean SCC, VCC
        // or EXEC phi) stays refused by name.
        if index == 0
            && self.plan.entry_preheader
            && let Some((_, entry_arg)) = self
                .program
                .inputs
                .iter()
                .find(|(reg, arg)| *reg == phi.reg && self.values.contains(arg))
            && (self.ty(*entry_arg) == Ty::Bool) != (ty == Ty::Bool)
        {
            return Err(ShaderError::Unsupported {
                offset: block.offset,
                what: "phi mask",
            });
        }
        for (pos, &arg) in phi.args.iter().enumerate() {
            let eff_arg = self.pc_rel.mixed_phi_arg(phi.value, arg);
            if eff_arg != phi.value && !self.phi_mask_arm_allowed(phi, block, pos, eff_arg) {
                return Err(ShaderError::Unsupported {
                    offset: block.offset,
                    what: "phi mask",
                });
            }
        }
        let ty_id = self.type_id(ty);
        let self_id = self.slot(phi.value, block.offset)?;
        let mut edges: Vec<(u32, u32)> = Vec::new();
        let mut has_continue_phi = false;
        let ladder_preds = self.ladder_preds.borrow();
        let mut seen_ladder_labels = std::collections::HashSet::new();
        for (&pred, &arg) in block.preds.iter().zip(&phi.args) {
            if let Some(which) = self
                .plan
                .back_loop(pred, index)
                .or_else(|| self.plan.cross_back_loop(pred, index))
                && self.plan.needs_continue_phis(which)
            {
                let label = self.labels[self.plan.loops[which].continue_node];
                if seen_ladder_labels.insert(label) {
                    let id = *self
                        .continue_phis
                        .borrow_mut()
                        .entry((which, phi.value))
                        .or_insert_with(|| writer.id());
                    edges.push((id, label));
                    has_continue_phi = true;
                }
                continue;
            }
            if let Some(&(acc_id, pred_label)) = ladder_preds.get(&(index, pred, phi.value)) {
                if seen_ladder_labels.insert(pred_label) {
                    edges.push((acc_id, pred_label));
                }
            } else if let Some(merge) = self.plan.exit_merge(pred, index) {
                // The loop's exits reach this block through its synthetic
                // merge: one operand from it, whatever the number of edges.
                let label = self
                    .exit_trampolines
                    .borrow()
                    .get(&(merge, index))
                    .copied()
                    .unwrap_or(self.labels[merge]);
                if seen_ladder_labels.insert(label) {
                    let id = self
                        .merge_phis
                        .borrow()
                        .get(&(merge, phi.value))
                        .copied()
                        .ok_or(ShaderError::Malformed("loop merge phi"))?;
                    edges.push((id, label));
                }
            } else {
                let parent = self.plan.phi_parent(pred, index);
                let id = match self.casts.get(&(pred, index, phi.value)) {
                    Some(&id) => id,
                    None => self.phi_arg_id(phi, arg, block.offset)?,
                };
                edges.push((id, self.labels[parent]));
            }
        }
        if index == 0 && self.plan.entry_preheader {
            // The synthetic entry preheader is an extra predecessor of the
            // loop header. Its value is the register before the loop: a
            // program input, or an OpUndef written in the entry block.
            let id = *self.entry_args.get(&phi.value).expect("entry phi operand");
            edges.push((
                id,
                self.labels
                    [crate::cfg::Node::Entry.id(self.program.blocks.len(), self.plan.loops.len())],
            ));
        }
        if !has_continue_phi
            && self.can_alias_slot(phi.value, self_id)
            && let Some(canon) = Self::trivial_phi_value(Some(self_id), &edges)
                .or_else(|| self.lookup_cached_phi(ty_id, &edges))
        {
            self.slots.borrow_mut().insert(phi.value, canon);
            defined.insert(phi.value);
            return Ok(());
        }
        let mut operands = Vec::with_capacity(2 + edges.len() * 2);
        operands.push(ty_id);
        operands.push(self_id);
        for &(id, label) in &edges {
            operands.push(id);
            operands.push(label);
        }
        writer.op(OP_PHI, &operands);
        if !has_continue_phi {
            self.record_cached_phi(ty_id, &edges, self_id);
        }
        defined.insert(phi.value);
        Ok(())
    }

    /// Convert phi arguments on the edge, at the end of the predecessor.
    pub(super) fn edge_casts(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        index: usize,
    ) -> Result<(), ShaderError> {
        let mut successors = self.program.blocks[index].exit.successors();
        successors.sort_unstable();
        successors.dedup();
        for successor in successors {
            if self.plan.in_ladder[index].is_some()
                && let crate::cfg::Target::Continue(which) = self.plan.target(index, successor)
                && !self.plan.needs_continue_phis(which)
            {
                continue;
            }
            self.edge_casts_for_target(writer, defined, index, successor)?;
        }
        Ok(())
    }

    fn edge_casts_for_target(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        index: usize,
        successor: usize,
    ) -> Result<(), ShaderError> {
        let block = &self.program.blocks[successor];
        let mut wave64_hi_copies: Vec<(u32, &crate::ir::Phi, usize, Value)> = Vec::new();
        for phi in &block.phis {
            let Some(&cast) = self.casts.get(&(index, successor, phi.value)) else {
                continue;
            };
            let Some(position) = block.preds.iter().position(|&pred| pred == index) else {
                return Err(ShaderError::Malformed("phi predecessor"));
            };
            if self.dead_ptr_arms.contains(&(successor, phi.value, index)) {
                writer.op(OP_COPY_OBJECT, &[self.bool_type, cast, self.false_id]);
                continue;
            }
            let arg = self.pc_rel.mixed_phi_arg(phi.value, phi.args[position]);
            let wave64_uninit_partner_arm = self.program.wave64
                && self.ty(phi.value) == Ty::Bool
                && self.is_uninit_entry_ordinary_sgpr(arg)
                && matches!(phi.reg, Reg::S(code) if code < crate::ir::VCC && {
                    let partner_code = if code % 2 == 0 { code + 1 } else { code - 1 };
                    let partner = block
                        .phis
                        .iter()
                        .find(|p| p.reg == Reg::S(partner_code))
                        .and_then(|p| p.args.get(position).copied())
                        .or_else(|| {
                            crate::cfg::value_at_end(self.program, index, Reg::S(partner_code))
                        });
                    partner.is_some_and(|p| defined.contains(&p))
                });
            if !defined.contains(&arg) && !wave64_uninit_partner_arm {
                return Err(ShaderError::Unsupported {
                    offset: block.offset,
                    what: "phi argument is not defined",
                });
            }
            // A boolean arm of an integer ordinary-SGPR phi is the mask's
            // packed lane bits on the hardware (#379): ballot it (the
            // wave32 high dword from the tracked upper bits) rather than
            // the 0/1 scalar cast `put` applies elsewhere.
            if self.ty(arg) == Ty::Bool
                && self.ty(phi.value) == Ty::U32
                && matches!(phi.reg, Reg::S(code) if code < crate::ir::VCC || is_vcc_reg(phi.reg))
            {
                // The high half is the arm value the mask-high analysis
                // marks as a saved pair's high dword, whatever its code:
                // a lone odd dword (a wave32 b32 mask at an odd code) is
                // the low half, and a pair high with no partner phi beside
                // it is still the high half.
                // `vcc_hi` is not in `mask_high`; it is the high half
                // unless a 32-bit write left a mask of its own there.
                let is_hi = self.mask_high.contains(&arg)
                    || matches!(phi.reg, Reg::S(code) if code == crate::ir::VCC + 1)
                        && !self.is_lone_vcc_hi(arg);
                self.put_mask_ballot(
                    writer,
                    cast,
                    arg,
                    self.slot(arg, block.offset)?,
                    is_hi,
                    block.offset,
                )?;
            } else if self.ty(arg) == Ty::U32
                && self.ty(phi.value) == Ty::Bool
                && let Reg::S(code) = phi.reg
                && (code < crate::ir::VCC || is_vcc_reg(phi.reg) || is_exec_reg(phi.reg))
            {
                if self.program.wave64 {
                    if code % 2 == 0 {
                        let arm_hi = block
                            .phis
                            .iter()
                            .find(|p| p.reg == Reg::S(code + 1))
                            .and_then(|p| p.args.get(position).copied())
                            .or_else(|| {
                                crate::cfg::value_at_end(self.program, index, Reg::S(code + 1))
                            });
                        if let Some(hi) = arm_hi
                            && !defined.contains(&hi)
                            && !self.is_uninit_entry_ordinary_sgpr(hi)
                        {
                            return Err(ShaderError::Unsupported {
                                offset: block.offset,
                                what: "phi argument is not defined",
                            });
                        }
                        self.put_int_to_mask_phi_arm(writer, cast, arg, arm_hi, block.offset)?;
                    } else {
                        wave64_hi_copies.push((cast, phi, position, arg));
                    }
                } else {
                    self.put_int_to_mask_phi_arm(writer, cast, arg, None, block.offset)?;
                }
            } else {
                let src = self.slot(arg, block.offset)?;
                self.put(writer, cast, src, self.ty(arg), self.ty(phi.value));
            }
        }
        for (cast_hi, phi_hi, position, arg_hi) in wave64_hi_copies {
            let Reg::S(code) = phi_hi.reg else {
                unreachable!("wave64_hi_copies holds scalar phis");
            };
            let phi_lo = block.phis.iter().find(|p| p.reg == Reg::S(code - 1));
            if let Some(p_lo) = phi_lo
                && p_lo
                    .args
                    .get(position)
                    .is_some_and(|&arm_lo| self.ty(arm_lo) == Ty::U32)
                && let Some(&cast_lo) = self.casts.get(&(index, successor, p_lo.value))
            {
                writer.op(OP_COPY_OBJECT, &[self.bool_type, cast_hi, cast_lo]);
            } else if let Some(arm_lo) = phi_lo
                .and_then(|p_lo| p_lo.args.get(position).copied())
                .or_else(|| crate::cfg::value_at_end(self.program, index, Reg::S(code - 1)))
            {
                if !defined.contains(&arm_lo) && !self.is_uninit_entry_ordinary_sgpr(arm_lo) {
                    return Err(ShaderError::Unsupported {
                        offset: block.offset,
                        what: "phi argument is not defined",
                    });
                }
                self.put_int_to_mask_phi_arm(writer, cast_hi, arm_lo, Some(arg_hi), block.offset)?;
            } else {
                return Err(ShaderError::Unsupported {
                    offset: block.offset,
                    what: "phi mask",
                });
            }
        }
        Ok(())
    }

    fn merge_undef(&self, ty: Ty) -> u32 {
        let (u32_undef, f32_undef, bool_undef) = self.merge_undefs.expect("merge undefs allocated");
        match ty {
            Ty::U32 => u32_undef,
            Ty::F32 => f32_undef,
            Ty::Bool => bool_undef,
        }
    }

    fn terminator(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        index: usize,
    ) -> Result<(), ShaderError> {
        let block = &self.program.blocks[index];
        let which = self.loops_by_header[index];
        let n = self.program.blocks.len();
        let node_for = |to: usize| -> usize {
            self.plan
                .retarget
                .get(&(index, to))
                .copied()
                .unwrap_or_else(|| self.plan.target(index, to).node(n))
        };
        match block.exit {
            // An end block in front of the virtual exit (#369) branches
            // to the synthetic merge that returns; its instructions
            // are already emitted above, on this path only.
            Exit::End => match self.plan.return_merge(index) {
                Some(node) => writer.op(OP_BRANCH, &[self.labels[node]]),
                None => writer.op(OP_RETURN, &[]),
            },
            Exit::Jump(target) => {
                if let Some(which) = which
                    && self.plan.header_body[index].is_none()
                {
                    self.loop_merge(writer, which);
                }
                let node = node_for(target);
                writer.op(OP_BRANCH, &[self.labels[node]]);
            }
            Exit::Branch { taken, not_taken } => {
                let condition = self.branch_condition(writer, defined, index)?;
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
                let first = node_for(first);
                let second = node_for(second);
                let dead_end = (self.plan.dead_end[index] && first != second).then(|| writer.id());
                if let Some(which) = which
                    && self.plan.header_body[index].is_none()
                {
                    self.loop_merge(writer, which);
                } else if let Some(merge) = self.plan.selection[index]
                    && self.plan.switch_merge[index].is_none()
                {
                    writer.op(OP_SELECTION_MERGE, &[self.labels[merge], 0]);
                } else if let Some(merge) = dead_end {
                    writer.op(OP_SELECTION_MERGE, &[merge, 0]);
                }
                if first == second {
                    writer.op(OP_BRANCH, &[self.labels[first]]);
                } else {
                    writer.op(
                        OP_BRANCH_CONDITIONAL,
                        &[condition, self.labels[first], self.labels[second]],
                    );
                }
                if let Some(merge) = dead_end {
                    writer.op(OP_LABEL, &[merge]);
                    writer.op(OP_UNREACHABLE, &[]);
                }
            }
            Exit::Indirect => {
                return Err(ShaderError::Unsupported {
                    offset: block.offset,
                    what: "indirect branch",
                });
            }
        }
        Ok(())
    }

    /// End a split loop header and open its body block. A loop with a node
    /// test under an iteration bound counts in between, and returns once the
    /// count has passed the bound.
    pub(super) fn split_header(&self, writer: &mut Writer, which: usize, body: usize) {
        self.loop_merge(writer, which);
        let body = self.labels[body];
        if let Some(bound) = self.bvh_loop.as_ref().filter(|bound| bound.bounded[which]) {
            let [check, count, next, over, stop] = std::array::from_fn(|_| writer.id());
            writer.op(OP_BRANCH, &[check]);
            writer.op(OP_LABEL, &[check]);
            writer.op(OP_LOAD, &[self.u32_type, count, bound.variable]);
            let one = self.u32_constants[&1];
            writer.op(OP_IADD, &[self.u32_type, next, count, one]);
            writer.op(OP_STORE, &[bound.variable, next]);
            let limit = self.u32_constants[&bound.limit];
            // The count before this iteration's step, which also holds for a
            // bound of `u32::MAX`.
            writer.op(
                OP_U_GREATER_THAN_EQUAL,
                &[self.bool_type, over, count, limit],
            );
            writer.op(OP_SELECTION_MERGE, &[body, 0]);
            writer.op(OP_BRANCH_CONDITIONAL, &[over, stop, body]);
            writer.op(OP_LABEL, &[stop]);
            writer.op(OP_RETURN, &[]);
        } else {
            writer.op(OP_BRANCH, &[body]);
        }
        writer.op(OP_LABEL, &[body]);
        self.reset_block_caches();
    }

    pub(super) fn loop_merge(&self, writer: &mut Writer, which: usize) {
        let lp = &self.plan.loops[which];
        writer.op(
            OP_LOOP_MERGE,
            &[self.labels[lp.merge], self.labels[lp.continue_node], 0],
        );
    }
}
