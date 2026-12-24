//! The wave instruction arms: EXEC/VCC mask moves and logic, the mask writes
//! of compares, `s_cbranch_execz/execnz/vccz/vccnz`, the S6b reductions
//! (`v_mbcnt`, `v_readfirstlane`, `v_readlane`) and S7c's DPP wrappers
//! (RFC 0006, RFC 0007 section 6).
use super::*;

impl StageEmit<'_> {
    pub(super) fn branch_condition(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        index: usize,
    ) -> Result<u32, ShaderError> {
        let block = &self.program.blocks[index];
        let branch = block
            .insts
            .iter()
            .rev()
            .find(|inst| inst.name().starts_with("s_cbranch_"))
            .ok_or(ShaderError::Malformed("branch without an instruction"))?;
        let name = branch.name();
        let value = match name {
            "s_cbranch_scc0" | "s_cbranch_scc1" => branch.read(Reg::Scc),
            // RFC 0006 section 4.3: `execz`/`execnz` test the wave's mask,
            // not this invocation's bit. `vccz`/`vccnz` are the same test on
            // the VCC lane bit (S6b). Ballot the lane bit and branch on the
            // bitfield's zero test; the existing invert in `terminator`
            // swaps the labels for the `z` forms.
            "s_cbranch_execz" | "s_cbranch_execnz" => branch.read(Reg::S(crate::ir::EXEC)),
            "s_cbranch_vccz" | "s_cbranch_vccnz" => branch.read(Reg::S(crate::ir::VCC)),
            _ => None,
        }
        .ok_or(ShaderError::Unsupported {
            offset: branch.machine.offset,
            what: "branch condition",
        })?;
        if self.program.wave64
            && matches!(name, "s_cbranch_vccz" | "s_cbranch_vccnz")
            && let (Some(lo), Some(hi)) = (
                branch.read(Reg::S(crate::ir::VCC)),
                branch.read(Reg::S(crate::ir::VCC + 1)),
            )
            && (self.ty(lo) == Ty::Bool) != (self.ty(hi) == Ty::Bool)
        {
            return Err(ShaderError::Unsupported {
                offset: branch.machine.offset,
                what: "raw mask write",
            });
        }
        if !defined.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset: branch.machine.offset,
                what: "branch condition is not defined",
            });
        }
        let lane = if matches!(name, "s_cbranch_vccz" | "s_cbranch_vccnz") {
            let operand = Operand::Scalar {
                code: crate::ir::VCC,
                dwords: if self.program.wave64 { 2 } else { 1 },
            };
            if self.program.wave64 {
                self.int_pair_mask_bool(writer, defined, branch, &operand, "branch condition")?
            } else {
                self.int_dword_mask_bool(writer, defined, branch, &operand, "branch condition")?
            }
        } else if matches!(name, "s_cbranch_execz" | "s_cbranch_execnz") {
            self.exec_lane_bool(writer, defined, branch)?
        } else {
            self.coerce(
                writer,
                self.slot(value, branch.machine.offset)?,
                self.ty(value),
                Ty::Bool,
            )
        };
        if matches!(
            name,
            "s_cbranch_execz" | "s_cbranch_execnz" | "s_cbranch_vccz" | "s_cbranch_vccnz"
        ) {
            // The ballot packs only launched lanes; on the console the
            // tested mask's bits for lanes the wave does not have would
            // also decide the branch, so they must be provably zero
            // (#379 review): an EXEC/VCC write that may enable an
            // unlaunched lane refuses the zero-test branch by name.
            if let Some(partial) = &self.unlaunched_masks.partial_active {
                let hi_reg = match name {
                    "s_cbranch_execz" | "s_cbranch_execnz" => Some(Reg::S(crate::ir::EXEC + 1)),
                    "s_cbranch_vccz" | "s_cbranch_vccnz" => Some(Reg::S(crate::ir::VCC + 1)),
                    _ => None,
                };
                let lo_unsafe = partial.get(&value) != Some(&UnlaunchedBits::Zero);
                let hi_unsafe = self.program.wave64
                    && hi_reg
                        .and_then(|reg| branch.read(reg))
                        .is_some_and(|hi_val| partial.get(&hi_val) != Some(&UnlaunchedBits::Zero));
                if lo_unsafe || hi_unsafe {
                    return Err(ShaderError::Unsupported {
                        offset: branch.machine.offset,
                        what: "unlaunched lane branch",
                    });
                }
            }
            return self.ballot_zero_test(writer, value, lane, branch.machine.offset);
        }
        Ok(lane)
    }

    /// `%nz = (mask[0] | mask[1]) != 0` for one ballot of `lane` (RFC 0006
    /// sections 4.3 and 4.6). In `Stage::Fragment`, masks that are neither
    /// `HelperOff` nor `WqmWide` first OR across the 4 lanes of the quad
    /// (`quad_any`) so helper-only active quads are never skipped by drivers
    /// that exclude never-covered helpers from `OpGroupNonUniformBallot`.
    fn ballot_zero_test(
        &self,
        writer: &mut Writer,
        value: Value,
        lane: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let exec_class = self
            .fragment_exec_classes
            .map_or(ExecClass::Unsafe, |classes| classes.class_of(value));
        self.ballot_zero_test_with_class(writer, exec_class, lane, offset)
    }

    pub(super) fn ballot_zero_test_with_class(
        &self,
        writer: &mut Writer,
        exec_class: ExecClass,
        lane: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let lane = if self.stage == Stage::Fragment
            && self.fragment_exec_classes.is_some()
            && !matches!(exec_class, ExecClass::HelperOff | ExecClass::WqmWide)
        {
            self.quad_any(writer, lane, offset)?
        } else {
            lane
        };
        let mask = self.ballot(writer, lane, offset)?;
        let any = self.ballot_any(writer, mask);
        let nonzero = writer.id();
        writer.op(OP_I_NOT_EQUAL, &[self.bool_type, nonzero, any, self.zero]);
        Ok(nonzero)
    }

    /// 4-op quad-OR of `lane` across all 4 lanes of the quad.
    fn quad_any(&self, writer: &mut Writer, lane: u32, offset: usize) -> Result<u32, ShaderError> {
        let scope = self.subgroup_scope(offset)?;
        let mut cur = lane;
        for axis in [self.zero, self.one] {
            let swap = writer.id();
            writer.op(
                OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                &[self.bool_type, swap, scope, cur, axis],
            );
            let or = writer.id();
            writer.op(OP_LOGICAL_OR, &[self.bool_type, or, cur, swap]);
            cur = or;
        }
        Ok(cur)
    }

    /// `check_partial_unlaunched` enforces both unlaunched-bits soundness and
    /// `Stage::Fragment` helper-lane ballot soundness; this checks the
    /// helper-off property alone for `write_mask_scc`.
    pub(super) fn check_fragment_helper_off(
        &self,
        value: Value,
        offset: usize,
    ) -> Result<(), ShaderError> {
        if self.stage == Stage::Fragment
            && self.helper_lane_policy == HelperLanePolicy::Strict
            && self
                .fragment_exec_classes
                .is_some_and(|classes| !classes.is_helper_off(value))
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "helper lane mask ballot",
            });
        }
        Ok(())
    }

    /// Load `!HelperInvocation` (`BuiltIn HelperInvocation` + `Volatile`) in
    /// `Stage::Fragment`.
    pub(super) fn not_helper_invocation(
        &self,
        writer: &mut Writer,
        offset: usize,
        what: &'static str,
    ) -> Result<u32, ShaderError> {
        const MEMORY_OPERAND_VOLATILE: u32 = 0x0001;
        let helper_var = self
            .helper_invocation
            .ok_or(ShaderError::Unsupported { offset, what })?;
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
        let not_helper = writer.id();
        writer.op(OP_LOGICAL_NOT, &[self.bool_type, not_helper, is_helper]);
        Ok(not_helper)
    }

    /// Mask `lane` with `!HelperInvocation` (`BuiltIn HelperInvocation` +
    /// `Volatile`) in `Stage::Fragment` before `OpGroupNonUniformBallot`, so
    /// integer-mask ballots exclude helper lanes on every Vulkan 1.3 driver.
    pub(super) fn ballot_data_mask(
        &self,
        writer: &mut Writer,
        lane: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let effective = if self.stage == Stage::Fragment {
            let not_helper =
                self.not_helper_invocation(writer, offset, "helper lane mask ballot")?;
            self.logical_and(writer, lane, not_helper)
        } else {
            lane
        };
        self.ballot(writer, effective, offset)
    }

    /// `%nz = (mask[0] | mask[1]) != 0` for one data ballot of `lane`.
    pub(super) fn ballot_data_zero_test(
        &self,
        writer: &mut Writer,
        lane: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let mask = self.ballot_data_mask(writer, lane, offset)?;
        let any = self.ballot_any(writer, mask);
        let nonzero = writer.id();
        writer.op(OP_I_NOT_EQUAL, &[self.bool_type, nonzero, any, self.zero]);
        Ok(nonzero)
    }

    /// One ballot of `lane`, as its `uvec4` id.
    pub(super) fn ballot(
        &self,
        writer: &mut Writer,
        lane: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let uvec4 = self.uvec4_type.ok_or(ShaderError::Unsupported {
            offset,
            what: "wave decision",
        })?;
        let scope = self.subgroup_scope(offset)?;
        let mask = writer.id();
        writer.op(OP_GROUP_NON_UNIFORM_BALLOT, &[uvec4, mask, scope, lane]);
        Ok(mask)
    }

    /// `mask[0] | mask[1]`: the low 64 lane bits, never the whole `uvec4` as
    /// a scalar.
    fn ballot_any(&self, writer: &mut Writer, mask: u32) -> u32 {
        let low = writer.id();
        writer.op(OP_COMPOSITE_EXTRACT, &[self.u32_type, low, mask, 0]);
        let high = writer.id();
        writer.op(OP_COMPOSITE_EXTRACT, &[self.u32_type, high, mask, 1]);
        let any = writer.id();
        writer.op(OP_BITWISE_OR, &[self.u32_type, any, low, high]);
        any
    }

    /// One 32-bit half of `mask` (component 0 or 1).
    pub(super) fn ballot_half(&self, writer: &mut Writer, mask: u32, half: u32) -> u32 {
        let component = writer.id();
        writer.op(
            OP_COMPOSITE_EXTRACT,
            &[self.u32_type, component, mask, half],
        );
        component
    }

    /// S7c: one DPP instruction around its unchanged base arithmetic
    /// (RFC 0007 sections 6.1-6.4). The shuffle moves the source value; the
    /// base op then runs on `src0` (zero when the fetch failed) and the
    /// old-destination, `bound_ctrl`, row/bank and EXEC selects decide which
    /// lanes take the result.
    pub(super) fn dpp(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let Fields::Valu(value) = &inst.fields else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "valu dpp",
            });
        };
        let Some(dpp) = value.dpp else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "valu dpp",
            });
        };
        let Some(base) = dpp_base(inst.name()) else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "valu dpp",
            });
        };
        // DPP moves a register value; a scalar or inline source has no
        // per-lane value to shuffle.
        let Some(Operand::Vector {
            reg: source_reg, ..
        }) = value.src.first().copied()
        else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "valu dpp",
            });
        };
        let source = inst
            .read(Reg::V(source_reg))
            .ok_or(ShaderError::Unsupported {
                offset,
                what: "dpp source",
            })?;
        if !defined.contains(&source) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "dpp source is not defined",
            });
        }
        let (src0_ty, dst_ty) = match base {
            DppBase::Mov => {
                let t = if value.abs != 0 || value.neg != 0 || value.clamp || value.omod != 0 {
                    Ty::F32
                } else {
                    self.ty(source)
                };
                (t, t)
            }
            DppBase::Alu(spec) => (spec.args[0], spec.result),
            DppBase::Half(_) | DppBase::Cndmask => (Ty::U32, Ty::U32),
            DppBase::Fmac | DppBase::Mac => (Ty::F32, Ty::F32),
        };
        let shuffled_input =
            self.coerce(writer, self.slot(source, offset)?, self.ty(source), src0_ty);

        // The source lane and the two static destination masks.
        let lane = self.subgroup_lane_id(writer, offset)?;
        let (src_lane, in_bounds, dest_en) = if self.quad_read(dpp) {
            let dest_en = match dpp {
                Dpp::Row {
                    row_mask,
                    bank_mask,
                    ..
                } => self.dpp_dest_enable(writer, lane, row_mask, bank_mask, offset)?,
                Dpp::Lanes { .. } => None,
            };
            (None, self.true_id, dest_en)
        } else {
            let (src_lane, in_bounds, dest_en) = self.dpp_lane(writer, lane, dpp, offset)?;
            (Some(src_lane), in_bounds, dest_en)
        };

        let Some(&(dst_reg, dst_value)) =
            inst.writes.iter().find(|(reg, _)| matches!(reg, Reg::V(_)))
        else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "valu dpp",
            });
        };
        let old_value = inst.read(dst_reg).ok_or(ShaderError::Unsupported {
            offset,
            what: "old value",
        })?;
        let old = if !defined.contains(&old_value)
            || (self.helper_lane_policy == HelperLanePolicy::Approximate
                && self.pc_rel.is_pc(old_value))
        {
            if self.helper_lane_policy == HelperLanePolicy::Approximate
                && self.pc_rel.is_pc(old_value)
            {
                self.coerce(writer, self.zero, Ty::U32, dst_ty)
            } else {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "old value is not defined",
                });
            }
        } else {
            self.coerce(
                writer,
                self.slot(old_value, offset)?,
                self.ty(old_value),
                dst_ty,
            )
        };

        // `fi = 0`: an inactive source lane is out of bounds. For Fragment
        // quad-local DPP, quad-broadcast `exec_lane` (valid inside WQM and
        // helper-off under EFEM without Ballot/Shuffle, #345, #469). For
        // cross-quad `fi = 0`, ballot `exec_lane` (a non-existent lane's bit
        // is 0 in a partial wave). `fi = 1` reads every lane the subgroup
        // holds, EXEC or not; in a partial wave the same ballot over `true` is
        // the set of lanes that exist, and a lane that does not is out of
        // bounds too (RFC 0007 section 6.5).
        let mut uniform_k: Option<HelperUniform> = None;
        let mut exists_only: Option<u32> = None;
        let active = if self.quad_read(dpp) {
            if dpp_fi(dpp) {
                None
            } else {
                let exec_lane = self.dpp_exec_lane(writer, defined, inst)?;
                Some(self.quad_dpp_read(writer, lane, Ty::Bool, exec_lane, dpp, offset)?)
            }
        } else if dpp_fi(dpp) && !self.dpp_exists {
            None
        } else if dpp_fi(dpp) {
            let src_lane = src_lane.expect("non-quad DPP computes src_lane");
            let mask = self.ballot(writer, self.true_id, offset)?;
            let scope = self.subgroup_scope(offset)?;
            let exists = writer.id();
            writer.op(
                OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT,
                &[self.bool_type, exists, scope, mask, src_lane],
            );
            let k_candidate = if self.stage == Stage::Fragment {
                if let Some(hu) = self
                    .fragment_exec_classes
                    .and_then(|c| c.helper_uniform(source))
                {
                    if self.unlaunched_masks.unlaunched_uniform(source) != Some(hu) {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "dpp unlaunched lane",
                        });
                    }
                    let dom_ok = match hu {
                        HelperUniform::Const(_) => true,
                        HelperUniform::Value(val) => defined.contains(&val),
                    };
                    if !dom_ok {
                        if self.helper_lane_policy == HelperLanePolicy::Strict {
                            return Err(ShaderError::Unsupported {
                                offset,
                                what: "dpp helper lane",
                            });
                        }
                        None
                    } else {
                        Some(hu)
                    }
                } else {
                    if self.helper_lane_policy == HelperLanePolicy::Strict {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "dpp helper lane",
                        });
                    }
                    None
                }
            } else {
                match self.unlaunched_masks.unlaunched_state(source) {
                    UnlaunchedUniformState::Uniform(k) => {
                        let dom_ok = match k {
                            HelperUniform::Const(_) => true,
                            HelperUniform::Value(val) => defined.contains(&val),
                        };
                        if !dom_ok {
                            return Err(ShaderError::Unsupported {
                                offset,
                                what: "dpp unlaunched lane",
                            });
                        }
                        Some(k)
                    }
                    UnlaunchedUniformState::Unwritten | UnlaunchedUniformState::Top => None,
                    UnlaunchedUniformState::Conflict => {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "dpp unlaunched lane",
                        });
                    }
                }
            };
            if let Some(k) = k_candidate {
                uniform_k = Some(k);
                exists_only = Some(exists);
                None
            } else {
                Some(exists)
            }
        } else {
            let exec_lane = self.dpp_exec_lane(writer, defined, inst)?;
            let src_lane = src_lane.expect("non-quad DPP computes src_lane");
            let mask = self.ballot(writer, exec_lane, offset)?;
            let scope = self.subgroup_scope(offset)?;
            let active = writer.id();
            writer.op(
                OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT,
                &[self.bool_type, active, scope, mask, src_lane],
            );
            Some(active)
        };
        let mut fetch = in_bounds;
        for condition in [dest_en, active].into_iter().flatten() {
            fetch = self.logical_and(writer, fetch, condition);
        }

        let scope = self.subgroup_scope(offset)?;
        let shuffled = if self.quad_read(dpp) {
            // A pixel quad is whole and its helper lanes take part in quad
            // operations, so a quad-local DPP (`fi = 1`, or `fi = 0` with
            // quad-broadcasted `exec_lane`) reads exactly what the console's
            // lane holds (RFC 0007 section 6.5, #345, #469).
            self.quad_dpp_read(writer, lane, src0_ty, shuffled_input, dpp, offset)?
        } else {
            let src_lane = src_lane.expect("non-quad DPP computes src_lane");
            let shuffled = writer.id();
            writer.op(
                OP_GROUP_NON_UNIFORM_SHUFFLE,
                &[
                    self.type_id(src0_ty),
                    shuffled,
                    scope,
                    shuffled_input,
                    src_lane,
                ],
            );
            shuffled
        };
        let shuffled = match (exists_only, uniform_k) {
            (Some(exists), Some(k)) => {
                let k_id = match k {
                    HelperUniform::Const(bits) => self.constant(src0_ty, bits, offset)?,
                    HelperUniform::Value(val) => {
                        let id = self.slot(val, offset)?;
                        self.coerce(writer, id, self.ty(val), src0_ty)
                    }
                };
                let id = writer.id();
                writer.op(
                    OP_SELECT,
                    &[self.type_id(src0_ty), id, exists, shuffled, k_id],
                );
                id
            }
            _ => shuffled,
        };
        let zero = self.constant(src0_ty, 0, offset)?;
        let src0 = if fetch == self.true_id {
            shuffled
        } else {
            let id = writer.id();
            writer.op(
                OP_SELECT,
                &[self.type_id(src0_ty), id, fetch, shuffled, zero],
            );
            id
        };

        let base = self.dpp_base_value(
            writer, defined, inst, site, base, src0, old, dst_reg, dst_value, offset,
        )?;
        // `bound_ctrl = 0` keeps the old destination on a failed fetch;
        // `bound_ctrl = 1` runs the base op with the zero source computed
        // above. A true fetch makes the select unnecessary.
        let new = if dpp_bound_ctrl(dpp) || fetch == self.true_id {
            base
        } else {
            let id = writer.id();
            writer.op(OP_SELECT, &[self.type_id(dst_ty), id, fetch, base, old]);
            id
        };
        let new = match dest_en {
            Some(dest_en) => {
                let id = writer.id();
                writer.op(OP_SELECT, &[self.type_id(dst_ty), id, dest_en, new, old]);
                id
            }
            None => new,
        };

        let dst = self.slot(dst_value, offset)?;
        if self.uses_exec {
            self.finish_vector(writer, defined, inst, dst_value, new, dst_ty)?;
        } else {
            // `finish_vector` only adds the EXEC select; without a modelled
            // mask the copy is the write itself.
            writer.op(OP_COPY_OBJECT, &[self.type_id(dst_ty), dst, new]);
            self.finish_vector(writer, defined, inst, dst_value, new, dst_ty)?;
        }
        Ok(())
    }

    /// A quad-local DPP of the pixel stage (`quad_perm`, `row_xmask:0..=3`,
    /// or quad-local DPP8), for both `fi = 1` and `fi = 0` (RFC 0007 section
    /// 6.5, #345, #469).
    fn quad_read(&self, dpp: Dpp) -> bool {
        self.stage == Stage::Fragment && is_quad_local_dpp(dpp)
    }

    fn quad_dpp_read(
        &self,
        writer: &mut Writer,
        lane: u32,
        ty: Ty,
        value: u32,
        dpp: Dpp,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        match dpp {
            Dpp::Row { ctrl, .. } if ctrl < 0x100 => {
                self.quad_perm_read(writer, lane, ty, value, u32::from(ctrl), offset)
            }
            Dpp::Row { ctrl, .. } if matches!(ctrl, 0x160..=0x163) => {
                let xor = u32::from(ctrl & 3);
                let eq_ctrl = (0..4).fold(0u32, |c, p| c | (((p ^ xor) & 3) << (2 * p)));
                self.quad_perm_read(writer, lane, ty, value, eq_ctrl, offset)
            }
            Dpp::Lanes { sel, .. } => {
                let lo_ctrl = (0..4).fold(0u32, |c, p| c | (((sel >> (3 * p)) & 3) << (2 * p)));
                let hi_ctrl =
                    (0..4).fold(0u32, |c, p| c | (((sel >> (3 * (p + 4))) & 3) << (2 * p)));
                self.quad_perm_pair_read(writer, lane, ty, value, lo_ctrl, hi_ctrl, offset)
            }
            _ => Err(ShaderError::Unsupported {
                offset,
                what: "dpp quad control",
            }),
        }
    }

    fn quad_perm_pair_read(
        &self,
        writer: &mut Writer,
        lane: u32,
        ty: Ty,
        value: u32,
        lo_ctrl: u32,
        hi_ctrl: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        if lo_ctrl == hi_ctrl {
            return self.quad_perm_read(writer, lane, ty, value, lo_ctrl, offset);
        }
        let scope = self.subgroup_scope(offset)?;
        let mut broadcast = [None; 4];
        for ctrl in [lo_ctrl, hi_ctrl] {
            for place in 0..4 {
                let source = ((ctrl >> (2 * place)) & 3) as usize;
                if broadcast[source].is_none() {
                    let index = self.constant(Ty::U32, source as u32, offset)?;
                    let id = writer.id();
                    writer.op(
                        OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
                        &[self.type_id(ty), id, scope, value, index],
                    );
                    broadcast[source] = Some(id);
                }
            }
        }
        let three = self.constant(Ty::U32, 3, offset)?;
        let place = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, place, lane, three]);
        let lo_val = self.select_quad_perm(writer, ty, place, lo_ctrl, &broadcast, offset)?;
        let hi_val = self.select_quad_perm(writer, ty, place, hi_ctrl, &broadcast, offset)?;
        let four = self.constant(Ty::U32, 4, offset)?;
        let hi_bit = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, hi_bit, lane, four]);
        let is_hi = writer.id();
        writer.op(OP_I_NOT_EQUAL, &[self.bool_type, is_hi, hi_bit, self.zero]);
        let res = writer.id();
        writer.op(OP_SELECT, &[self.type_id(ty), res, is_hi, hi_val, lo_val]);
        Ok(res)
    }

    fn select_quad_perm(
        &self,
        writer: &mut Writer,
        ty: Ty,
        place: u32,
        ctrl: u32,
        broadcast: &[Option<u32>; 4],
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let selector = |p: u32| ((ctrl >> (2 * p)) & 3) as usize;
        let read = |p: u32| broadcast[selector(p)].expect("broadcast above");
        let mut result = read(3);
        if (0..3).all(|p| selector(p) == selector(3)) {
            return Ok(result);
        }
        for at in (0..3).rev() {
            let at_constant = self.constant(Ty::U32, at, offset)?;
            let here = writer.id();
            writer.op(OP_I_EQUAL, &[self.bool_type, here, place, at_constant]);
            let next = writer.id();
            writer.op(OP_SELECT, &[self.type_id(ty), next, here, read(at), result]);
            result = next;
        }
        Ok(result)
    }

    /// `value` of the lane `quad_perm:[a,b,c,d]` names in each lane's own quad,
    /// from one `OpGroupNonUniformQuadBroadcast` per distinct selector and a
    /// select on the lane's place in its quad.
    fn quad_perm_read(
        &self,
        writer: &mut Writer,
        lane: u32,
        ty: Ty,
        value: u32,
        ctrl: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let scope = self.subgroup_scope(offset)?;
        let selector = |place: u32| (ctrl >> (2 * place)) & 3;
        let mut broadcast = [None; 4];
        for place in 0..4 {
            let source = selector(place) as usize;
            if broadcast[source].is_none() {
                let index = self.constant(Ty::U32, source as u32, offset)?;
                let id = writer.id();
                writer.op(
                    OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
                    &[self.type_id(ty), id, scope, value, index],
                );
                broadcast[source] = Some(id);
            }
        }
        if (0..3).all(|place| selector(place) == selector(3)) {
            return Ok(broadcast[selector(3) as usize].expect("broadcast above"));
        }
        let three = self.constant(Ty::U32, 3, offset)?;
        let place = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, place, lane, three]);
        self.select_quad_perm(writer, ty, place, ctrl, &broadcast, offset)
    }

    /// The per-lane source id, its in-bounds flag and (for DPP16) the
    /// destination-enable flag (RFC 0007 sections 6.2 and 6.3). DPP8 has no
    /// row or bank masks, so `dest_en` is `None`.
    fn dpp_lane(
        &self,
        writer: &mut Writer,
        lane: u32,
        dpp: Dpp,
        offset: usize,
    ) -> Result<(u32, u32, Option<u32>), ShaderError> {
        let fifteen = self.constant(Ty::U32, 15, offset)?;
        let row_mask = self.constant(Ty::U32, 0xFFFF_FFF0, offset)?;
        let row = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, row, lane, row_mask]);
        let in_row = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, in_row, lane, fifteen]);
        match dpp {
            Dpp::Row {
                ctrl,
                row_mask,
                bank_mask,
                ..
            } => {
                let Some(control) = dpp16(ctrl) else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "dpp control",
                    });
                };
                let (src, in_bounds) =
                    self.dpp16_lane(writer, lane, row, in_row, control, offset)?;
                let dest = self.dpp_dest_enable(writer, lane, row_mask, bank_mask, offset)?;
                Ok((src, in_bounds, dest))
            }
            Dpp::Lanes { sel, .. } => {
                // `s(l) = (l & ~7) | ((sel >> 3*(l&7)) & 7)`: eight groups of
                // eight lanes, with no row or bank mask.
                let seven = self.constant(Ty::U32, 7, offset)?;
                let three = self.constant(Ty::U32, 3, offset)?;
                let eight_mask = self.constant(Ty::U32, 0xFFFF_FFF8, offset)?;
                let selector = self.constant(Ty::U32, sel, offset)?;
                let group = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, group, lane, eight_mask]);
                let index = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, index, lane, seven]);
                let shift = writer.id();
                writer.op(OP_I_MUL, &[self.u32_type, shift, index, three]);
                let shifted = writer.id();
                writer.op(
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[self.u32_type, shifted, selector, shift],
                );
                let bits = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, bits, shifted, seven]);
                let src = writer.id();
                writer.op(OP_BITWISE_OR, &[self.u32_type, src, group, bits]);
                Ok((src, self.true_id, None))
            }
        }
    }

    fn quad_permute_lane(
        &self,
        writer: &mut Writer,
        lane: u32,
        ctrl: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let three = self.constant(Ty::U32, 3, offset)?;
        let quad_mask = self.constant(Ty::U32, 0xFFFF_FFFC, offset)?;
        let selector = self.constant(Ty::U32, ctrl, offset)?;
        let base = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, base, lane, quad_mask]);
        let index = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, index, lane, three]);
        let shift = writer.id();
        writer.op(
            OP_SHIFT_LEFT_LOGICAL,
            &[self.u32_type, shift, index, self.one],
        );
        let shifted = writer.id();
        writer.op(
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.u32_type, shifted, selector, shift],
        );
        let bits = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, bits, shifted, three]);
        let src = writer.id();
        writer.op(OP_BITWISE_OR, &[self.u32_type, src, base, bits]);
        Ok(src)
    }

    /// The §6.2 source lane and in-bounds flag for a classified DPP16 control.
    fn dpp16_lane(
        &self,
        writer: &mut Writer,
        lane: u32,
        row: u32,
        in_row: u32,
        control: Dpp16,
        offset: usize,
    ) -> Result<(u32, u32), ShaderError> {
        let fifteen = self.constant(Ty::U32, 15, offset)?;
        let (src, in_bounds) = match control {
            Dpp16::Quad(ctrl) => {
                // `quad_perm` permutes inside each four-lane quad, not the
                // 16-lane row: the base keeps lane bits 2-3 (RFC 0007
                // section 6.2).
                (
                    self.quad_permute_lane(writer, lane, ctrl, offset)?,
                    self.true_id,
                )
            }
            Dpp16::Shl(n) => {
                let amount = self.constant(Ty::U32, n, offset)?;
                let sum = writer.id();
                writer.op(OP_IADD, &[self.u32_type, sum, in_row, amount]);
                let wrapped = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, wrapped, sum, fifteen]);
                let src = writer.id();
                writer.op(OP_BITWISE_OR, &[self.u32_type, src, row, wrapped]);
                let in_bounds = if n == 0 {
                    self.true_id
                } else {
                    let sixteen = self.constant(Ty::U32, 16, offset)?;
                    let id = writer.id();
                    writer.op(OP_U_LESS_THAN, &[self.bool_type, id, sum, sixteen]);
                    id
                };
                (src, in_bounds)
            }
            Dpp16::Shr(n) | Dpp16::Ror(n) => {
                let amount = self.constant(Ty::U32, n, offset)?;
                let difference = writer.id();
                writer.op(OP_I_SUB, &[self.u32_type, difference, in_row, amount]);
                let wrapped = writer.id();
                writer.op(
                    OP_BITWISE_AND,
                    &[self.u32_type, wrapped, difference, fifteen],
                );
                let src = writer.id();
                writer.op(OP_BITWISE_OR, &[self.u32_type, src, row, wrapped]);
                let in_bounds = if n == 0 || matches!(control, Dpp16::Ror(_)) {
                    self.true_id
                } else {
                    let id = writer.id();
                    writer.op(
                        OP_U_GREATER_THAN_EQUAL,
                        &[self.bool_type, id, in_row, amount],
                    );
                    id
                };
                (src, in_bounds)
            }
            Dpp16::Mirror => {
                let flipped = writer.id();
                writer.op(OP_BITWISE_XOR, &[self.u32_type, flipped, in_row, fifteen]);
                let src = writer.id();
                writer.op(OP_BITWISE_OR, &[self.u32_type, src, row, flipped]);
                (src, self.true_id)
            }
            Dpp16::HalfMirror => {
                let seven = self.constant(Ty::U32, 7, offset)?;
                let flipped = writer.id();
                writer.op(OP_BITWISE_XOR, &[self.u32_type, flipped, in_row, seven]);
                let src = writer.id();
                writer.op(OP_BITWISE_OR, &[self.u32_type, src, row, flipped]);
                (src, self.true_id)
            }
            Dpp16::Share(n) => {
                let share = self.constant(Ty::U32, n, offset)?;
                let src = writer.id();
                writer.op(OP_BITWISE_OR, &[self.u32_type, src, row, share]);
                (src, self.true_id)
            }
            Dpp16::Xmask(n) => {
                let mask = self.constant(Ty::U32, n, offset)?;
                let flipped = writer.id();
                writer.op(OP_BITWISE_XOR, &[self.u32_type, flipped, in_row, mask]);
                let src = writer.id();
                writer.op(OP_BITWISE_OR, &[self.u32_type, src, row, flipped]);
                (src, self.true_id)
            }
        };
        Ok((src, in_bounds))
    }

    /// `%dest_en = row_en && bank_en`, or `None` when every lane is enabled.
    /// The encoder's `row_mask = 0xF` names rows a wave32 does not have, so it
    /// is reduced to the rows that exist before the decision (RFC 0007
    /// section 3.2).
    fn dpp_dest_enable(
        &self,
        writer: &mut Writer,
        lane: u32,
        row_mask: u8,
        bank_mask: u8,
        offset: usize,
    ) -> Result<Option<u32>, ShaderError> {
        let rows = if self.program.wave64 { 0xF } else { 0x3 };
        let row_mask = u32::from(row_mask) & rows;
        let bank_mask = u32::from(bank_mask);
        if row_mask == rows && bank_mask == 0xF {
            return Ok(None);
        }
        let four = self.constant(Ty::U32, 4, offset)?;
        let two = self.constant(Ty::U32, 2, offset)?;
        let fifteen = self.constant(Ty::U32, 15, offset)?;
        let row_bits = self.constant(Ty::U32, row_mask, offset)?;
        let bank_bits = self.constant(Ty::U32, bank_mask, offset)?;
        let row_index = writer.id();
        writer.op(
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.u32_type, row_index, lane, four],
        );
        let row_shifted = writer.id();
        writer.op(
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.u32_type, row_shifted, row_bits, row_index],
        );
        let row_bit = writer.id();
        writer.op(
            OP_BITWISE_AND,
            &[self.u32_type, row_bit, row_shifted, self.one],
        );
        let row_enabled = writer.id();
        writer.op(
            OP_I_NOT_EQUAL,
            &[self.bool_type, row_enabled, row_bit, self.zero],
        );
        let in_row = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, in_row, lane, fifteen]);
        let bank_index = writer.id();
        writer.op(
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.u32_type, bank_index, in_row, two],
        );
        let bank_shifted = writer.id();
        writer.op(
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.u32_type, bank_shifted, bank_bits, bank_index],
        );
        let bank_bit = writer.id();
        writer.op(
            OP_BITWISE_AND,
            &[self.u32_type, bank_bit, bank_shifted, self.one],
        );
        let bank_enabled = writer.id();
        writer.op(
            OP_I_NOT_EQUAL,
            &[self.bool_type, bank_enabled, bank_bit, self.zero],
        );
        let enabled = self.logical_and(writer, row_enabled, bank_enabled);
        Ok(Some(enabled))
    }

    /// The EXEC lane bit for a `fi = 0` DPP ballot; entry's `true` when the
    /// program never models or changes EXEC.
    fn dpp_exec_lane(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<u32, ShaderError> {
        if !self.uses_exec {
            return Ok(self.entry_exec_id.get().unwrap_or(self.true_id));
        }
        self.exec_lane_bool(writer, defined, inst)
    }

    /// The base operation's value with `src0` replaced by the fetched (or
    /// zero) source. This is the plain arm's arithmetic, not a second copy of
    /// it (RFC 0007 section 6.4).
    #[allow(clippy::too_many_arguments)]
    fn dpp_base_value(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
        base: DppBase,
        src0: u32,
        old: u32,
        dst_reg: Reg,
        dst_value: Value,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let sources = operands(inst);
        let Fields::Valu(valu) = &inst.fields else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "valu dpp",
            });
        };
        match base {
            DppBase::Mov => {
                let ty = if valu.abs != 0 || valu.neg != 0 || valu.clamp || valu.omod != 0 {
                    Ty::F32
                } else if let Some(Operand::Vector { reg, .. }) = valu.src.first().copied()
                    && let Some(val) = inst.read(Reg::V(reg))
                {
                    self.ty(val)
                } else {
                    Ty::U32
                };
                let val = self.apply_valu_src_mods(writer, src0, 0, ty, ty == Ty::F32, inst)?;
                if ty == Ty::F32 {
                    self.apply_f32_output_mods(writer, val, valu, None, offset)
                } else {
                    Ok(val)
                }
            }
            DppBase::Alu(spec) => {
                if sources.len() < spec.args.len() {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "valu dpp",
                    });
                }
                let mut args = Vec::with_capacity(spec.args.len());
                let mod_src0 = self.apply_valu_src_mods(
                    writer,
                    src0,
                    0,
                    spec.args[0],
                    spec.args[0] == Ty::F32,
                    inst,
                )?;
                args.push(mod_src0);
                for (i, (source, want)) in sources.iter().zip(spec.args).enumerate().skip(1) {
                    args.push(self.valu_operand(writer, defined, i, *source, *want, inst)?);
                }
                if spec.reverse {
                    args.swap(0, 1);
                }
                let result = writer.id();
                self.emit_alu_op_core(
                    writer,
                    defined,
                    inst,
                    site,
                    inst.name(),
                    spec,
                    Some(valu),
                    &args,
                    Some(old),
                    None,
                    dst_reg,
                    dst_value,
                    result,
                    offset,
                )?;
                if spec.result == Ty::F32 {
                    self.apply_f32_output_mods(writer, result, valu, None, offset)
                } else {
                    Ok(result)
                }
            }
            DppBase::Half(op) => {
                self.dpp_half_base_value(writer, defined, inst, op, src0, old, offset)
            }
            DppBase::Cndmask => {
                if sources.len() < 3 {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "valu dpp",
                    });
                }
                let mod_src0 = self.apply_valu_src_mods(writer, src0, 0, Ty::U32, true, inst)?;
                let right_raw = self.operand(writer, defined, sources[1], Ty::U32, inst)?;
                let right = self.apply_valu_src_mods(writer, right_raw, 1, Ty::U32, true, inst)?;
                let condition = self.cndmask_condition(writer, defined, inst, sources[2])?;
                let result = writer.id();
                writer.op(
                    OP_SELECT,
                    &[self.u32_type, result, condition, right, mod_src0],
                );
                Ok(result)
            }
            DppBase::Fmac => {
                if sources.len() < 2 {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "valu dpp",
                    });
                }
                let mod_src0 = self.apply_valu_src_mods(writer, src0, 0, Ty::F32, true, inst)?;
                let right = self.valu_operand(writer, defined, 1, sources[1], Ty::F32, inst)?;
                let result = writer.id();
                writer.op(
                    OP_EXT_INST,
                    &[self.f32_type, result, self.glsl, 50, mod_src0, right, old],
                );
                self.apply_f32_output_mods(writer, result, valu, None, offset)
            }
            DppBase::Mac => {
                if sources.len() < 2 {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "valu dpp",
                    });
                }
                let mod_src0 = self.apply_valu_src_mods(writer, src0, 0, Ty::F32, true, inst)?;
                let right = self.valu_operand(writer, defined, 1, sources[1], Ty::F32, inst)?;
                let Some(&(Some(product), sum)) = self.legacy_mads.get(&site) else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "legacy mad ids",
                    });
                };
                let result = writer.id();
                self.legacy_mad(writer, mod_src0, right, old, product, sum, result, offset)?;
                self.apply_f32_output_mods(writer, result, valu, None, offset)
            }
        }
    }

    /// One boolean `and`, for the DPP fetch and destination decisions.
    pub(super) fn logical_and(&self, writer: &mut Writer, left: u32, right: u32) -> u32 {
        let id = writer.id();
        writer.op(OP_LOGICAL_AND, &[self.bool_type, id, left, right]);
        id
    }

    /// `%subgroup = OpConstant %uint 3`: the group scope of every wave op.
    fn subgroup_scope(&self, offset: usize) -> Result<u32, ShaderError> {
        self.u32_constants
            .get(&SCOPE_SUBGROUP)
            .copied()
            .ok_or(ShaderError::Unsupported {
                offset,
                what: "subgroup scope",
            })
    }

    /// `SubgroupLocalInvocationId`, loaded from its `Input` variable.
    pub(super) fn subgroup_lane_id(
        &self,
        writer: &mut Writer,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let variable = self.subgroup_lane.ok_or(ShaderError::Unsupported {
            offset,
            what: "subgroup lane id",
        })?;
        let id = writer.id();
        writer.op(OP_LOAD, &[self.u32_type, id, variable]);
        // A mesh group of several waves: the lane is the remainder of the
        // thread index by the wave width (RFC 0014 section 5.2).
        if let Some(mask) = self.mesh.and_then(|mesh| mesh.plan.lane_mask()) {
            let mask = self.constant(Ty::U32, mask, offset)?;
            let lane = writer.id();
            writer.op(OP_BITWISE_AND, &[self.u32_type, lane, id, mask]);
            return Ok(lane);
        }
        Ok(id)
    }

    /// The lane index of the first active invocation, for `v_readfirstlane`.
    /// With no modelled mask every non-fragment lane is active (lane 0), while
    /// fragment `HelperOff` ballots `!HelperInvocation`; otherwise the EXEC
    /// ballot's lowest set bit. The ISA reads the first active lane, not literal
    /// lane 0, and a narrowed wave must agree.
    fn first_active_lane(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        mode: ReadfirstlaneMode,
    ) -> Result<u32, ShaderError> {
        const MEMORY_OPERAND_VOLATILE: u32 = 0x0001;
        let is_fragment_helper_off = matches!(
            mode,
            ReadfirstlaneMode::HelperOffNoQuad | ReadfirstlaneMode::HelperOffQuad
        );
        if !self.uses_exec && !is_fragment_helper_off {
            return Ok(self.zero);
        }
        let offset = inst.machine.offset;
        let lane = if !self.uses_exec {
            let helper_var = self.helper_invocation.ok_or(ShaderError::Unsupported {
                offset,
                what: "fragment readfirstlane helper invocation",
            })?;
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
            let not_helper = writer.id();
            writer.op(OP_LOGICAL_NOT, &[self.bool_type, not_helper, is_helper]);
            not_helper
        } else {
            self.exec_lane_bool(writer, defined, inst)?
        };
        let mask = self.ballot(writer, lane, offset)?;
        let scope = self.subgroup_scope(offset)?;
        let first = writer.id();
        writer.op(
            OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB,
            &[self.u32_type, first, scope, mask],
        );
        // FindLSB of an empty ballot is undefined in SPIR-V; the ISA reads
        // lane 0 when EXEC is zero. Select it explicitly so a scalar result
        // used after a restore is exact.
        let any = self.ballot_any(writer, mask);
        let nonzero = writer.id();
        writer.op(OP_I_NOT_EQUAL, &[self.bool_type, nonzero, any, self.zero]);
        let selected = writer.id();
        writer.op(
            OP_SELECT,
            &[self.u32_type, selected, nonzero, first, self.zero],
        );
        Ok(selected)
    }

    /// Quad-safe WQM `v_readfirstlane_b32`: extracts each active quad's first
    /// active lane value onto all 4 lanes of that quad (including its covered
    /// lane) via `OpGroupNonUniformQuadBroadcast`, then ballots quad activity
    /// so `OpGroupNonUniformBroadcast` always reads from a covered invocation
    /// even when only helper invocations remain active in `EXEC`.
    fn quad_broadcast_from_covered(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        value: u32,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let lane_active = self.exec_lane_bool(writer, defined, inst)?;
        let scope = self.subgroup_scope(offset)?;
        let mut acts = [0u32; 4];
        let mut vals = [0u32; 4];
        for q in 0..4u32 {
            let q_const = self.constant(Ty::U32, q, offset)?;
            let a_q = writer.id();
            writer.op(
                OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
                &[self.bool_type, a_q, scope, lane_active, q_const],
            );
            acts[q as usize] = a_q;
            let v_q = writer.id();
            writer.op(
                OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
                &[self.u32_type, v_q, scope, value, q_const],
            );
            vals[q as usize] = v_q;
        }
        let sel_23 = writer.id();
        writer.op(
            OP_SELECT,
            &[self.u32_type, sel_23, acts[2], vals[2], vals[3]],
        );
        let sel_123 = writer.id();
        writer.op(
            OP_SELECT,
            &[self.u32_type, sel_123, acts[1], vals[1], sel_23],
        );
        let q_first_val = writer.id();
        writer.op(
            OP_SELECT,
            &[self.u32_type, q_first_val, acts[0], vals[0], sel_123],
        );
        let or_23 = writer.id();
        writer.op(OP_LOGICAL_OR, &[self.bool_type, or_23, acts[2], acts[3]]);
        let or_123 = writer.id();
        writer.op(OP_LOGICAL_OR, &[self.bool_type, or_123, acts[1], or_23]);
        let q_active = writer.id();
        writer.op(OP_LOGICAL_OR, &[self.bool_type, q_active, acts[0], or_123]);

        let q_ballot = self.ballot(writer, q_active, offset)?;
        let first_covered = writer.id();
        writer.op(
            OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB,
            &[self.u32_type, first_covered, scope, q_ballot],
        );
        let any = self.ballot_any(writer, q_ballot);
        let nonzero = writer.id();
        writer.op(OP_I_NOT_EQUAL, &[self.bool_type, nonzero, any, self.zero]);
        let selected_lane = writer.id();
        writer.op(
            OP_SELECT,
            &[
                self.u32_type,
                selected_lane,
                nonzero,
                first_covered,
                self.zero,
            ],
        );
        let broadcast = writer.id();
        writer.op(
            OP_GROUP_NON_UNIFORM_BROADCAST,
            &[self.u32_type, broadcast, scope, q_first_val, selected_lane],
        );
        self.propagate_covered_to_quad(writer, broadcast, offset)
    }

    /// Plan §3.2 Step 6: propagates a covered invocation's `OpGroupNonUniformBroadcast`
    /// result across all 4 lanes of its quad via `OpGroupNonUniformQuadBroadcast`,
    /// keeping helper lanes defined even when subgroup broadcast omits helpers.
    fn propagate_covered_to_quad(
        &self,
        writer: &mut Writer,
        r_cov: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        const MEMORY_OPERAND_VOLATILE: u32 = 0x0001;
        let helper_var = self.helper_invocation.ok_or(ShaderError::Unsupported {
            offset,
            what: "fragment readfirstlane helper invocation",
        })?;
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
        let cov = writer.id();
        writer.op(OP_LOGICAL_NOT, &[self.bool_type, cov, is_helper]);
        let scope = self.subgroup_scope(offset)?;
        let mut c = [0u32; 4];
        let mut v = [0u32; 4];
        for q in 0..4u32 {
            let q_const = self.constant(Ty::U32, q, offset)?;
            let cq = writer.id();
            writer.op(
                OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
                &[self.bool_type, cq, scope, cov, q_const],
            );
            c[q as usize] = cq;
            let vq = writer.id();
            writer.op(
                OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
                &[self.u32_type, vq, scope, r_cov, q_const],
            );
            v[q as usize] = vq;
        }
        let sel_23 = writer.id();
        writer.op(OP_SELECT, &[self.u32_type, sel_23, c[2], v[2], v[3]]);
        let sel_123 = writer.id();
        writer.op(OP_SELECT, &[self.u32_type, sel_123, c[1], v[1], sel_23]);
        let propagated = writer.id();
        writer.op(OP_SELECT, &[self.u32_type, propagated, c[0], v[0], sel_123]);
        let final_id = writer.id();
        writer.op(
            OP_SELECT,
            &[self.u32_type, final_id, cov, r_cov, propagated],
        );
        Ok(final_id)
    }

    /// The 32-bit source of `v_mbcnt_lo/hi_u32_b32`. A raw VCC or EXEC half is
    /// a whole mask, so it is materialised with one ballot and its component
    /// selected; a saved pair's low dword is the same lane bit and ballots the
    /// same way. An ordinary dword (or inline literal) is used as is. The
    /// saved pair's high dword is not a whole mask and stays refused.
    fn mbcnt_source(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        source: Operand,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        if mask_flag(&source) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "mask flag operand",
            });
        }
        if let Some(bits) = inline_bits(&source) {
            return self.constant(Ty::U32, bits, offset);
        }
        let Operand::Scalar { code, .. } = source else {
            return self.operand(writer, defined, source, Ty::U32, inst);
        };
        // A wave32 program has one mask dword; the "high half" is not a
        // separate mask (RFC 0006 section 7).
        if !self.program.wave64 && code == crate::ir::EXEC + 1 {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask read",
            });
        }
        if is_exec_reg(Reg::S(code)) {
            if self.uses_exec {
                let value = inst.read(Reg::S(code)).ok_or(ShaderError::Unsupported {
                    offset,
                    what: "mbcnt source",
                })?;
                if !defined.contains(&value) {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "mbcnt source is not defined",
                    });
                }
            }
            return self.operand_int_or_mask_dword(writer, defined, inst, &source);
        }
        let value = inst.read(Reg::S(code)).ok_or(ShaderError::Unsupported {
            offset,
            what: "mbcnt source",
        })?;
        if self.ty(value) == Ty::Bool {
            if !self.program.wave64
                && (code == crate::ir::VCC + 1 || self.mask_high.contains(&value))
            {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "raw mask read",
                });
            }
            if !defined.contains(&value) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "mbcnt source is not defined",
                });
            }
            return self.operand_int_or_mask_dword(writer, defined, inst, &source);
        }
        if !defined.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "mbcnt source is not defined",
            });
        }
        Ok(self.coerce(writer, self.slot(value, offset)?, self.ty(value), Ty::U32))
    }

    /// Write a wave-uniform scalar result to every non-SCC destination. A
    /// broadcast in VCC or EXEC is a raw mask write, not a lane value.
    fn scalar_write(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        result: u32,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let mut wrote = false;
        for &(reg, value) in &inst.writes {
            if reg == Reg::Scc {
                continue;
            }
            if is_exec_reg(reg) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "raw mask write",
                });
            }
            let dst = self.slot(value, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.u32_type, dst, result]);
            defined.insert(value);
            wrote = true;
        }
        if wrote {
            Ok(())
        } else {
            Err(ShaderError::Unsupported {
                offset,
                what: inst.name(),
            })
        }
    }

    /// Whether `operand` is a two-dword scalar pair whose low dword the
    /// type table has as a per-invocation boolean: VCC, EXEC, or a saved
    /// mask pair. This is the classification the 64-bit select and xor use
    /// to tell a wave-mask pair from an ordinary integer pair (the same
    /// test `bool_pair` applies in the type pass); a pair starting at a
    /// mask's high dword also classifies here and is then refused by
    /// [`Self::mask_pair_ids`].
    /// Whether `operand` is a one-dword scalar whose value the type table
    /// has as a per-invocation boolean (the wave32 `s_cselect_b32` mask
    /// dword of #379's scope addition).
    pub(super) fn operand_is_mask_dword(&self, inst: &Inst, operand: &Operand) -> bool {
        let Operand::Scalar { code, .. } = *operand else {
            return false;
        };
        if code == crate::ir::EXEC + 1 || code == crate::ir::VCC + 1 {
            return false;
        }
        inst.read(Reg::S(code))
            .is_some_and(|value| self.ty(value) == Ty::Bool && !self.mask_high.contains(&value))
    }

    /// Read a 32-bit scalar/VALU ALU operand as `u32`: an ordinary integer or
    /// float coerces to `u32`, while a mask dword (`EXEC_LO/HI`, `VCC_LO/HI`,
    /// or `Ty::Bool` SGPR) materialises its wave bits (`wave32_upper_bits`
    /// for a wave32 high half, otherwise `OpGroupNonUniformBallot` +
    /// `ballot_half`).
    pub(super) fn operand_int_or_mask_dword(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        op: &Operand,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        if mask_flag(op) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "mask flag operand",
            });
        }
        if inline_bits(op).is_some() || mask_operand(op).is_some() {
            return self.operand(writer, defined, *op, Ty::U32, inst);
        }
        let Operand::Scalar { code, .. } = *op else {
            return self.operand(writer, defined, *op, Ty::U32, inst);
        };
        if is_exec_reg(Reg::S(code)) && !self.uses_exec {
            let is_hi = code == crate::ir::EXEC + 1;
            if !self.program.wave64 && is_hi {
                return Ok(self.zero);
            }
            let mask = self.ballot_data_mask(writer, self.true_id, offset)?;
            return Ok(self.ballot_half(writer, mask, u32::from(is_hi)));
        }
        let value = inst.read(Reg::S(code)).ok_or(ShaderError::Unsupported {
            offset,
            what: "operand value",
        })?;
        if !defined.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "operand is not defined",
            });
        }
        if let Some(class) = self.root_ptrs.get(&value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: class.read_as_data(),
            });
        }
        if is_exec_reg(Reg::S(code)) || self.ty(value) == Ty::Bool {
            let is_hi = code == crate::ir::EXEC + 1
                || code == crate::ir::VCC + 1
                || self.mask_high.contains(&value);
            if !self.program.wave64 && is_hi {
                if code == crate::ir::EXEC + 1 {
                    return self.wave32_exec_hi_bits(offset);
                }
                return self.wave32_upper_bits(writer, value, offset);
            }
            self.check_partial_unlaunched(value, offset)?;
            let lane = self.coerce(writer, self.slot(value, offset)?, self.ty(value), Ty::Bool);
            let mask = self.ballot_data_mask(writer, lane, offset)?;
            return Ok(self.ballot_half(writer, mask, u32::from(is_hi)));
        }
        Ok(self.coerce(writer, self.slot(value, offset)?, self.ty(value), Ty::U32))
    }

    /// Extract bit `lane & 31` of a 32-bit half-mask dword:
    /// `((dword >> (lane & 31)) & 1) != 0`.
    pub(super) fn int_half_bit(
        &self,
        writer: &mut Writer,
        dword: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let lane = self.subgroup_lane_id(writer, offset)?;
        let thirty_one = self.constant(Ty::U32, SHIFT_MASK, offset)?;
        let lane_low = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, lane_low, lane, thirty_one]);
        let shifted = writer.id();
        writer.op(
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.u32_type, shifted, dword, lane_low],
        );
        let bit = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, bit, shifted, self.one]);
        let result = writer.id();
        writer.op(OP_I_NOT_EQUAL, &[self.bool_type, result, bit, self.zero]);
        Ok(result)
    }

    /// Conversion of a 32-bit operand to a per-lane boolean for wave32 (`target_is_hi = false`)
    /// or a wave64 `EXEC_LO` / `EXEC_HI` half: inline `0`/`-1` fold to constant bools, a
    /// same-half `Ty::Bool` mask dword reads its slot directly, a cross-half `Ty::Bool`
    /// mask dword ballots and extracts bit `lane & 31`, and an ordinary `u32` scalar or
    /// constant extracts bit `lane` (wave32) or `lane & 31` (wave64).
    pub(super) fn int_dword_mask_bool_for_half(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        op: &Operand,
        target_is_hi: bool,
        what: &'static str,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        if mask_flag(op) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "mask flag operand",
            });
        }
        if mask_operand(op).is_some() {
            return Err(ShaderError::Unsupported { offset, what });
        }
        if matches!(*op, Operand::Const(128)) || matches!(*op, Operand::Literal(0)) {
            return Ok(self.false_id);
        }
        if matches!(*op, Operand::Const(193)) || matches!(*op, Operand::Literal(u32::MAX)) {
            return Ok(self.true_id);
        }
        if let Some(bits) = inline_bits(op) {
            let val = self.constant(Ty::U32, bits, offset)?;
            return if self.program.wave64 {
                self.int_half_bit(writer, val, offset)
            } else {
                self.int_pair_bit(writer, val, val, offset)
            };
        }
        let Operand::Scalar { code, .. } = *op else {
            return Err(ShaderError::Unsupported { offset, what });
        };
        if code == 125 {
            return Ok(self.false_id);
        }
        if !self.program.wave64 {
            if code == crate::ir::EXEC + 1 {
                return Err(ShaderError::Unsupported { offset, what });
            }
            if code == crate::ir::EXEC && !self.uses_exec {
                return Ok(self.true_id);
            }
            let value = inst
                .read(Reg::S(code))
                .ok_or(ShaderError::Unsupported { offset, what })?;
            if !defined.contains(&value) {
                return Err(ShaderError::Unsupported { offset, what });
            }
            if let Some(class) = self.root_ptrs.get(&value) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: class.read_as_data(),
                });
            }
            if self.ty(value) == Ty::Bool {
                if self.mask_high.contains(&value) || code == crate::ir::VCC + 1 {
                    return Err(ShaderError::Unsupported { offset, what });
                }
                return self.slot(value, offset);
            }
            if let Some(&bits) = self.const_u32.get(&value) {
                if bits == 0 {
                    return Ok(self.false_id);
                }
                if bits == u32::MAX {
                    return Ok(self.true_id);
                }
            }
            let dword = self.coerce(writer, self.slot(value, offset)?, self.ty(value), Ty::U32);
            return self.int_pair_bit(writer, dword, dword, offset);
        }
        if is_exec_reg(Reg::S(code)) && !self.uses_exec {
            return Ok(self.true_id);
        }
        let value = inst
            .read(Reg::S(code))
            .ok_or(ShaderError::Unsupported { offset, what })?;
        if !defined.contains(&value) {
            return Err(ShaderError::Unsupported { offset, what });
        }
        if let Some(class) = self.root_ptrs.get(&value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: class.read_as_data(),
            });
        }
        if self.ty(value) == Ty::Bool {
            let src_is_hi = code == crate::ir::EXEC + 1
                || code == crate::ir::VCC + 1
                || self.mask_high.contains(&value);
            if src_is_hi == target_is_hi {
                return self.slot(value, offset);
            }
            let dword = self.operand_int_or_mask_dword(writer, defined, inst, op)?;
            return self.int_half_bit(writer, dword, offset);
        }
        if let Some(&bits) = self.const_u32.get(&value) {
            if bits == 0 {
                return Ok(self.false_id);
            }
            if bits == u32::MAX {
                return Ok(self.true_id);
            }
        }
        let dword = self.coerce(writer, self.slot(value, offset)?, self.ty(value), Ty::U32);
        self.int_half_bit(writer, dword, offset)
    }

    /// Wave32 conversion of a 32-bit operand to a per-lane boolean:
    /// inline `0`/`-1` fold to constant bools, a wave32 low mask dword
    /// (`EXEC_LO`, `VCC_LO`, or `Ty::Bool && !mask_high`) reads its bool
    /// directly, and an ordinary `u32` scalar or constant extracts bit `lane`.
    pub(super) fn int_dword_mask_bool(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        op: &Operand,
        what: &'static str,
    ) -> Result<u32, ShaderError> {
        self.int_dword_mask_bool_for_half(writer, defined, inst, op, false, what)
    }

    pub(super) fn operand_is_mask_pair(&self, inst: &Inst, operand: &Operand) -> bool {
        let Operand::Scalar { code, dwords: 2 } = *operand else {
            return false;
        };
        inst.read(Reg::S(code))
            .is_some_and(|value| self.ty(value) == Ty::Bool)
    }

    /// Whether `operand` is an integer pair source for a mask conversion: an
    /// inline integer constant, or a register pair whose low dword the type
    /// table does not have as a boolean (the complement of
    /// [`Self::operand_is_mask_pair`]).
    pub(super) fn operand_is_int_pair(&self, inst: &Inst, operand: &Operand) -> bool {
        if crate::spirv::wide::inline_int64(operand).is_some() {
            return true;
        }
        let Operand::Scalar { code, dwords: 2 } = *operand else {
            return false;
        };
        inst.read(Reg::S(code))
            .is_some_and(|value| self.ty(value) != Ty::Bool)
    }

    /// One dword of an integer pair as a `u32` id (#379): an integer dword
    /// coerces (bitcast for `F32`), and a boolean dword materialises as its
    /// packed lane bits — one ballot's half in wave64, the tracked wave32
    /// upper bits in wave32 — refusing unlaunched partial-wave bits that are
    /// not provably zero, as the bit scans do. `what` names a missing or
    /// undefined dword; `undefined_what` names an undefined one where the
    /// caller distinguishes them (`v_cndmask_b32`).
    pub(super) fn pair_dword_int(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        code: u8,
        half: u32,
        what: &'static str,
        undefined_what: &'static str,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let register = code
            .checked_add(half as u8)
            .ok_or(ShaderError::Unsupported { offset, what })?;
        let value = inst
            .read(Reg::S(register))
            .ok_or(ShaderError::Unsupported { offset, what })?;
        if !defined.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: undefined_what,
            });
        }
        if !self.program.wave64 && register == crate::ir::EXEC + 1 {
            return self.wave32_exec_hi_bits(offset);
        }
        if self.ty(value) == Ty::Bool {
            if !self.program.wave64 && half == 1 {
                return self.wave32_upper_bits(writer, value, offset);
            }
            self.check_partial_unlaunched(value, offset)?;
            let lane = self.slot(value, offset)?;
            let mask = self.ballot_data_mask(writer, lane, offset)?;
            return Ok(self.ballot_half(writer, mask, half));
        }
        Ok(self.coerce(writer, self.slot(value, offset)?, self.ty(value), Ty::U32))
    }

    /// A 64-bit integer operand as its `(lo, hi)` `u32` ids, for the
    /// integer-to-mask conversion: an inline integer constant is the
    /// sign-extended pair, and a register pair must start at an even code
    /// (a pair starting at a high mask dword is refused by `what`, as are
    /// flags and literals, which have no 64-bit integer meaning here).
    pub(super) fn pair_int_ids(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        operand: &Operand,
        what: &'static str,
        undefined_what: &'static str,
    ) -> Result<(u32, u32), ShaderError> {
        let offset = inst.machine.offset;
        if crate::spirv::wide::inline_int64(operand).is_some() {
            return self.wide_pair(writer, defined, inst, *operand);
        }
        let Operand::Scalar { code, dwords: 2 } = *operand else {
            return Err(ShaderError::Unsupported { offset, what });
        };
        if code % 2 != 0 {
            return Err(ShaderError::Unsupported { offset, what });
        }
        let lo = self.pair_dword_int(writer, defined, inst, code, 0, what, undefined_what)?;
        let hi = self.pair_dword_int(writer, defined, inst, code, 1, what, undefined_what)?;
        Ok((lo, hi))
    }

    /// The per-invocation bool of bit `lane` of the integer pair `(lo, hi)`
    /// (#379's rule): `((pair >> lane) & 1) != 0`, the high dword supplying
    /// lanes 32-63 in wave64 and ignored in wave32.
    pub(super) fn int_pair_bit(
        &self,
        writer: &mut Writer,
        lo: u32,
        hi: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let lane = self.subgroup_lane_id(writer, offset)?;
        let shifted = if self.program.wave64 {
            let thirty_two = self.constant(Ty::U32, 32, offset)?;
            let is_hi = writer.id();
            writer.op(
                OP_U_GREATER_THAN_EQUAL,
                &[self.bool_type, is_hi, lane, thirty_two],
            );
            let thirty_one = self.constant(Ty::U32, 31, offset)?;
            let lane_low = writer.id();
            writer.op(OP_BITWISE_AND, &[self.u32_type, lane_low, lane, thirty_one]);
            let word = writer.id();
            writer.op(OP_SELECT, &[self.u32_type, word, is_hi, hi, lo]);
            let shifted = writer.id();
            writer.op(
                OP_SHIFT_RIGHT_LOGICAL,
                &[self.u32_type, shifted, word, lane_low],
            );
            shifted
        } else {
            let shifted = writer.id();
            writer.op(OP_SHIFT_RIGHT_LOGICAL, &[self.u32_type, shifted, lo, lane]);
            shifted
        };
        let bit = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, bit, shifted, self.one]);
        let result = writer.id();
        writer.op(OP_I_NOT_EQUAL, &[self.bool_type, result, bit, self.zero]);
        Ok(result)
    }

    /// Lower an incoming `Ty::U32` arm `(arm_lo, arm_hi)` of a promoted
    /// `Ty::Bool` ordinary-SGPR phi into `dst`. Known `0` / `-1` constants fold
    /// directly to `false_id` / `true_id` (zero subgroup reads); arbitrary
    /// integer arms extract bit `SubgroupLocalInvocationId` via `int_pair_bit`
    /// without any ballot.
    pub(super) fn put_int_to_mask_phi_arm(
        &self,
        writer: &mut Writer,
        dst: u32,
        arm_lo: Value,
        arm_hi: Option<Value>,
        offset: usize,
    ) -> Result<(), ShaderError> {
        if let Some(class) = self
            .root_ptrs
            .get(&arm_lo)
            .or_else(|| arm_hi.and_then(|hi| self.root_ptrs.get(&hi)))
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: class.read_as_data(),
            });
        }
        if self.pc_rel.is_pc(arm_lo) || arm_hi.is_some_and(|hi| self.pc_rel.is_pc(hi)) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "pc pointer read as data",
            });
        }
        let lo_is_bool = self.ty(arm_lo) == Ty::Bool;
        let hi_is_bool = arm_hi.is_some_and(|hi| self.ty(hi) == Ty::Bool);
        if self.program.wave64 && (lo_is_bool || hi_is_bool) {
            let hi = arm_hi.ok_or(ShaderError::Unsupported {
                offset,
                what: "phi mask",
            })?;
            let lane = self.subgroup_lane_id(writer, offset)?;
            let thirty_two = self.constant(Ty::U32, 32, offset)?;
            let is_hi = writer.id();
            writer.op(
                OP_U_GREATER_THAN_EQUAL,
                &[self.bool_type, is_hi, lane, thirty_two],
            );
            let thirty_one = self.constant(Ty::U32, 31, offset)?;
            let lane_low = writer.id();
            writer.op(OP_BITWISE_AND, &[self.u32_type, lane_low, lane, thirty_one]);
            let half_bit = |writer: &mut Writer, val: Value| -> Result<u32, ShaderError> {
                if self.ty(val) == Ty::Bool {
                    return self.slot(val, offset);
                }
                if let Some(&bits) = self.const_u32.get(&val) {
                    if bits == 0 {
                        return Ok(self.false_id);
                    }
                    if bits == u32::MAX {
                        return Ok(self.true_id);
                    }
                }
                let word = self.slot(val, offset)?;
                let shifted = writer.id();
                writer.op(
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[self.u32_type, shifted, word, lane_low],
                );
                let bit = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, bit, shifted, self.one]);
                let out = writer.id();
                writer.op(OP_I_NOT_EQUAL, &[self.bool_type, out, bit, self.zero]);
                Ok(out)
            };
            let lo_bool = half_bit(writer, arm_lo)?;
            let hi_bool = half_bit(writer, hi)?;
            let selected = self.select(writer, self.bool_type, is_hi, hi_bool, lo_bool);
            writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, selected]);
            return Ok(());
        }
        let lo_const = self.const_u32.get(&arm_lo).copied();
        let hi_const = arm_hi.and_then(|hi| self.const_u32.get(&hi).copied());
        let folded = if self.program.wave64 {
            match (lo_const, hi_const) {
                (Some(0), Some(0)) => Some(self.false_id),
                (Some(u32::MAX), Some(u32::MAX)) => Some(self.true_id),
                _ => None,
            }
        } else {
            match lo_const {
                Some(0) => Some(self.false_id),
                Some(u32::MAX) => Some(self.true_id),
                _ => None,
            }
        };
        if let Some(id) = folded {
            writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, id]);
            return Ok(());
        }
        let lo_id = self.slot(arm_lo, offset)?;
        let hi_id = if self.program.wave64 {
            let hi = arm_hi.ok_or(ShaderError::Unsupported {
                offset,
                what: "phi mask",
            })?;
            self.slot(hi, offset)?
        } else {
            lo_id
        };
        let bit = self.int_pair_bit(writer, lo_id, hi_id, offset)?;
        writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, bit]);
        Ok(())
    }

    /// The per-invocation bool a 64-bit operand has as a wave mask (#379):
    /// a mask pair's own lane bit, or bit `lane` of an integer pair (an
    /// inline constant that is all zero / all one in the wave's lanes folds
    /// to the constant bool). Anything else is refused by `what`.
    pub(super) fn int_pair_mask_bool(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        operand: &Operand,
        what: &'static str,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        if self.program.wave64
            && let Operand::Scalar {
                code: crate::ir::VCC,
                dwords: 2,
            } = *operand
            && let (Some(lo), Some(hi)) = (
                inst.read(Reg::S(crate::ir::VCC)),
                inst.read(Reg::S(crate::ir::VCC + 1)),
            )
            && (self.ty(lo) == Ty::Bool) != (self.ty(hi) == Ty::Bool)
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        if self.operand_is_mask_pair(inst, operand) {
            let ids = self.mask_pair_ids(writer, inst, operand, 2, defined, what)?;
            return Ok(ids[0]);
        }
        if let Some((lo, hi)) = crate::spirv::wide::inline_int64(operand) {
            if self.program.wave64 {
                if lo == 0 && hi == 0 {
                    return Ok(self.false_id);
                }
                if lo == u32::MAX && hi == u32::MAX {
                    return Ok(self.true_id);
                }
            } else {
                if lo == 0 {
                    return Ok(self.false_id);
                }
                if lo == u32::MAX {
                    return Ok(self.true_id);
                }
            }
        }
        if let Some(folded) = self.sgpr_fold_const_bool(defined, inst, operand) {
            return Ok(folded);
        }
        let (lo, hi) = self.pair_int_ids(writer, defined, inst, operand, what, what)?;
        self.int_pair_bit(writer, lo, hi, offset)
    }

    /// The ids of a mask-pair source (VCC, EXEC or a saved pair) when every
    /// dword is a per-invocation boolean. `dwords` is 1 for a b32 form.
    pub(super) fn mask_pair_ids(
        &self,
        writer: &mut Writer,
        inst: &Inst,
        operand: &Operand,
        dwords: u8,
        defined: &std::collections::HashSet<Value>,
        what: &'static str,
    ) -> Result<Vec<u32>, ShaderError> {
        let offset = inst.machine.offset;
        let code = match *operand {
            Operand::Scalar { code, dwords: n } if n == dwords => code,
            _ => return Err(ShaderError::Unsupported { offset, what }),
        };
        if code == crate::ir::EXEC && dwords == 2 && self.split_wave64_exec {
            let combined = self.exec_lane_bool(writer, defined, inst)?;
            return Ok(vec![combined, combined]);
        }
        // A mask pair starts at its low dword; the high dword is the other
        // lane half (wave64) or zero (wave32), not a whole mask.
        if code == crate::ir::VCC + 1 || code == crate::ir::EXEC + 1 {
            return Err(ShaderError::Unsupported { offset, what });
        }
        let mut ids = Vec::with_capacity(usize::from(dwords));
        // A wave32 program has one mask dword; the b64 operand's high dword
        // names a lane half that does not exist.
        let needed = if self.program.wave64 {
            dwords
        } else {
            dwords.min(1)
        };
        for i in 0..needed {
            let Some(register) = code.checked_add(i) else {
                return Err(ShaderError::Unsupported { offset, what });
            };
            let value = inst
                .read(Reg::S(register))
                .ok_or(ShaderError::Unsupported { offset, what })?;
            if self.ty(value) != Ty::Bool || !defined.contains(&value) {
                return Err(ShaderError::Unsupported { offset, what });
            }
            // The high dword of a saved pair is not a whole mask (zero in
            // wave32; the other lane half in wave64).
            if i == 0 && self.mask_high.contains(&value) {
                return Err(ShaderError::Unsupported { offset, what });
            }
            ids.push(self.slot(value, offset)?);
        }
        Ok(ids)
    }

    /// Whether the EXEC in force at `inst` (the value it reads, else the
    /// last EXEC write before it in its block, its block's EXEC phi, or
    /// block 0's entry EXEC) may have a bit set for a lane the subgroup
    /// does not hold, in a partial wave (#379 review). False in a provably
    /// whole wave, when the analysis proves the value's unlaunched bits
    /// zero, and when no EXEC value reaches the instruction.
    pub(super) fn exec_may_enable_unlaunched_at(&self, inst: &Inst, site: (usize, usize)) -> bool {
        let Some(partial) = &self.unlaunched_masks.partial_active else {
            return false;
        };
        let block = &self.program.blocks[site.0];
        let exec_at = |reg: Reg| {
            inst.read(reg).or_else(|| {
                block.insts[..site.1]
                    .iter()
                    .rev()
                    .find_map(|prev| prev.write(reg))
                    .or_else(|| {
                        block
                            .phis
                            .iter()
                            .find(|phi| phi.reg == reg)
                            .map(|phi| phi.value)
                    })
                    .or_else(|| {
                        (site.0 == 0)
                            .then(|| {
                                self.program
                                    .inputs
                                    .iter()
                                    .find(|(r, _)| *r == reg)
                                    .map(|&(_, value)| value)
                            })
                            .flatten()
                    })
            })
        };
        let lo_unsafe = exec_at(Reg::S(crate::ir::EXEC))
            .is_some_and(|value| partial.get(&value) != Some(&UnlaunchedBits::Zero));
        let hi_unsafe = self.program.wave64
            && exec_at(Reg::S(crate::ir::EXEC + 1))
                .is_some_and(|value| partial.get(&value) != Some(&UnlaunchedBits::Zero));
        lo_unsafe || hi_unsafe
    }

    /// Per-invocation `EXEC` boolean at `inst`.
    /// When `!self.split_wave64_exec`, returns `slot(EXEC)` directly (zero overhead).
    /// When `self.split_wave64_exec`, selects `slot(EXEC_HI)` for lanes `>= 32` and
    /// `slot(EXEC_LO)` for lanes `< 32` (short-circuiting if both slots are identical).
    pub(super) fn exec_lane_bool(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<u32, ShaderError> {
        let offset = inst.machine.offset;
        let lo = inst
            .read(Reg::S(crate::ir::EXEC))
            .ok_or(ShaderError::Unsupported {
                offset,
                what: "exec mask",
            })?;
        if !defined.contains(&lo) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "exec mask is not defined",
            });
        }
        let lo_id = self.coerce(writer, self.slot(lo, offset)?, self.ty(lo), Ty::Bool);
        if !self.split_wave64_exec {
            return Ok(lo_id);
        }
        let hi = inst
            .read(Reg::S(crate::ir::EXEC + 1))
            .ok_or(ShaderError::Unsupported {
                offset,
                what: "exec mask",
            })?;
        if !defined.contains(&hi) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "exec mask is not defined",
            });
        }
        let hi_id = self.coerce(writer, self.slot(hi, offset)?, self.ty(hi), Ty::Bool);
        if lo_id == hi_id {
            return Ok(lo_id);
        }
        let lane = self.subgroup_lane_id(writer, offset)?;
        let thirty_two = self.constant(Ty::U32, 32, offset)?;
        let is_hi = writer.id();
        writer.op(
            OP_U_GREATER_THAN_EQUAL,
            &[self.bool_type, is_hi, lane, thirty_two],
        );
        let combined = writer.id();
        writer.op(OP_SELECT, &[self.bool_type, combined, is_hi, hi_id, lo_id]);
        Ok(combined)
    }

    /// The EXEC boolean in force at `inst`. The IR records it as an implicit
    /// read; `None` when the program never changes or tests EXEC, in which
    /// case entry's `true` is its only value.
    pub(super) fn exec_mask(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<Option<u32>, ShaderError> {
        if !self.uses_exec {
            return Ok(None);
        }
        Ok(Some(self.exec_lane_bool(writer, defined, inst)?))
    }

    pub(super) fn wave_move_mask(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        // Between masks this is a copy of the per-invocation boolean:
        // `s_mov_b64 exec, vcc` and the save/restore pair of the
        // guard idiom. An arbitrary 64-bit pair (an address, say)
        // needs a pair type this emitter does not have yet.
        let sources = operands(inst);
        let Some(source) = sources.first() else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if mask_flag(source) || mask_operand(source).is_some() {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        // Into a mask destination (EXEC/VCC) an integer pair or an inline
        // constant converts per lane (#379): `s_mov_b64 exec, -1` is the
        // restore-full-EXEC idiom, all zero is the empty mask, and any
        // other value means bit `lane` to each invocation. An ordinary
        // destination keeps the mask-pair copy, and an integer source
        // there stays refused by name.
        if inst.writes.iter().any(|&(reg, value)| {
            is_exec_reg(reg) || (is_vcc_reg(reg) && self.ty(value) == Ty::Bool)
        }) {
            let source = self.int_pair_mask_bool(writer, defined, inst, source, name)?;
            for &(reg, value) in &inst.writes {
                if reg == Reg::Scc {
                    continue;
                }
                let dst = self.slot(value, offset)?;
                writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, source]);
                defined.insert(value);
            }
            return Ok(());
        }
        let data: Vec<(Reg, Value)> = inst
            .writes
            .iter()
            .copied()
            .filter(|(reg, _)| *reg != Reg::Scc)
            .collect();
        if data.first().is_some_and(|&(_, v)| self.ty(v) == Ty::Bool) {
            let source = self.mask_pair_ids(writer, inst, source, 2, defined, name)?;
            for &(_, value) in &data {
                let dst = self.slot(value, offset)?;
                writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, source[0]]);
                defined.insert(value);
            }
            return Ok(());
        }
        if data.len() != 2
            || data
                .iter()
                .any(|(reg, _)| !matches!(reg, Reg::S(_)) || is_exec_reg(*reg))
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        if data.iter().any(|&(_, value)| self.ty(value) == Ty::Bool) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        if let Operand::Scalar { code, dwords: 2 } = *source
            && code != crate::gfx10::NULL
            && !is_exec_reg(Reg::S(code))
            && code != crate::ir::VCC + 1
            && code.checked_add(1).is_some_and(|hi| !is_exec_reg(Reg::S(hi)))
        {
            let src_codes = [code, code + 1];
            let has_root_ptr = src_codes.iter().any(|&c| {
                inst.read(Reg::S(c))
                    .is_some_and(|v| self.root_ptrs.contains_key(&v))
            });
            if has_root_ptr {
                let mut copied: [Option<u32>; 2] = [None, None];
                for i in 0..2 {
                    let (dst_reg, dst_val) = data[i];
                    if let Some(src_val) = inst.read(Reg::S(src_codes[i]))
                        && let Some(class) = self.root_ptrs.get(&src_val)
                    {
                        if !defined.contains(&src_val) {
                            return Err(ShaderError::Unsupported {
                                offset,
                                what: "move source is not defined",
                            });
                        }
                        if !is_ordinary_root_ptr_dst(dst_reg, dst_val, self.types) {
                            return Err(ShaderError::Unsupported {
                                offset,
                                what: class.read_as_data(),
                            });
                        }
                    } else {
                        let op = Operand::Scalar {
                            code: src_codes[i],
                            dwords: 1,
                        };
                        copied[i] = Some(self.operand(writer, defined, op, Ty::U32, inst)?);
                    }
                }
                for i in 0..2 {
                    let (_, dst_val) = data[i];
                    if let Some(id) = copied[i] {
                        let dst = self.slot(dst_val, offset)?;
                        let dst_ty = self.ty(dst_val);
                        self.put(writer, dst, id, Ty::U32, dst_ty);
                    }
                    defined.insert(dst_val);
                }
                return Ok(());
            }
        }
        let (lo, hi) = match *source {
            Operand::Literal(bits) => (self.constant(Ty::U32, bits, offset)?, self.zero),
            Operand::Scalar { code: 125, .. } => (self.zero, self.zero),
            Operand::Scalar { code, .. }
                if is_exec_reg(Reg::S(code))
                    || code.checked_add(1).is_some_and(|hi| is_exec_reg(Reg::S(hi)))
                    || code == crate::ir::VCC + 1 =>
            {
                return Err(ShaderError::Unsupported { offset, what: name });
            }
            _ => self.wide_pair(writer, defined, inst, *source)?,
        };
        for (&(_, value), id) in data.iter().zip([lo, hi]) {
            let dst = self.slot(value, offset)?;
            let dst_ty = self.ty(value);
            self.put(writer, dst, id, Ty::U32, dst_ty);
            defined.insert(value);
        }
        Ok(())
    }

    /// Write SCC for a mask operation (`SCC = (mask != 0)` across the
    /// wave) when SCC is live.
    pub(super) fn write_mask_scc(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        lane_mask: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let Some(&(_, scc)) = inst.writes.iter().find(|(reg, _)| *reg == Reg::Scc) else {
            return Ok(());
        };
        if !self.live.contains(&scc) {
            return Ok(());
        }
        // Every unlaunched bit in the 64-bit hardware mask (`32..64` in wave32,
        // and `t..wave_width` when the workgroup is a partial wave) must be
        // provably zero for `ballot_zero_test` of the launched lanes to equal SCC.
        let is_saveexec = is_exec_write_form(inst.name());
        let is_b32_mask = is_exec_write_b32(inst.name())
            || (!self.program.wave64
                && (inst.name().ends_with("_b32") || inst.name() == "s_ashr_i32"));
        if !self.program.wave64 && !is_b32_mask {
            let result_hi = if is_saveexec {
                inst.writes
                    .iter()
                    .filter(|(reg, _)| is_exec_reg(*reg))
                    .map(|(_, val)| *val)
                    .last()
            } else {
                inst.writes
                    .iter()
                    .filter(|(reg, _)| *reg != Reg::Scc)
                    .map(|(_, val)| *val)
                    .last()
            };
            let upper_zero = result_hi.is_some_and(|val| {
                self.unlaunched_masks.wave32_upper.get(&val) == Some(&UnlaunchedBits::Zero)
            });
            if !upper_zero {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "scc after arithmetic",
                });
            }
        }
        let needed = if self.program.wave64 && !is_b32_mask {
            2
        } else {
            1
        };
        if let Some(partial) = &self.unlaunched_masks.partial_active {
            let mut active_writes = inst
                .writes
                .iter()
                .filter(|(reg, _)| *reg != Reg::Scc && (!is_saveexec || is_exec_reg(*reg)))
                .map(|(_, val)| *val);
            let checked: Vec<Value> = active_writes.by_ref().take(needed).collect();
            let all_zero = checked.len() == needed
                && checked
                    .iter()
                    .all(|val| partial.get(val) == Some(&UnlaunchedBits::Zero));
            if !all_zero {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "scc after arithmetic",
                });
            }
        }
        if self.stage == Stage::Fragment
            && let Some(classes) = self.fragment_exec_classes
        {
            if crate::spirv::exec::may_have_demote_at(
                self.program,
                self.uses_exec,
                self.wqm,
                self.current_site.get(),
            ) {
                if self.helper_lane_policy == HelperLanePolicy::Strict {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "helper lane mask ballot",
                    });
                }
                let nz = self.ballot_data_zero_test(writer, lane_mask, offset)?;
                let flag = self.slot(scc, offset)?;
                writer.op(OP_COPY_OBJECT, &[self.bool_type, flag, nz]);
                defined.insert(scc);
                return Ok(());
            }
            let exec_class = mask_scc_exec_class(inst, self.program.wave64, classes);
            let nz = self.ballot_zero_test_with_class(writer, exec_class, lane_mask, offset)?;
            let flag = self.slot(scc, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.bool_type, flag, nz]);
            defined.insert(scc);
            return Ok(());
        }
        let nz = self.ballot_data_zero_test(writer, lane_mask, offset)?;
        let flag = self.slot(scc, offset)?;
        writer.op(OP_COPY_OBJECT, &[self.bool_type, flag, nz]);
        defined.insert(scc);
        Ok(())
    }

    /// Write SCC for a wave64 32-bit `EXEC_LO` / `EXEC_HI` mask write when
    /// live, inspecting strictly the written 32-lane half (`ballot.x` or
    /// `ballot.y`) so opposite-half don't-care bits cannot corrupt `SCC`.
    pub(super) fn write_half_mask_scc(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        result: Value,
        lane_mask: u32,
        is_hi: bool,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let Some(&(_, scc)) = inst.writes.iter().find(|(reg, _)| *reg == Reg::Scc) else {
            return Ok(());
        };
        if !self.live.contains(&scc) {
            return Ok(());
        }
        if let Some(partial) = &self.unlaunched_masks.partial_active
            && partial.get(&result) != Some(&UnlaunchedBits::Zero)
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "scc after arithmetic",
            });
        }
        let mask = self.ballot_data_mask(writer, lane_mask, offset)?;
        let half = self.ballot_half(writer, mask, u32::from(is_hi));
        let nz = writer.id();
        writer.op(OP_I_NOT_EQUAL, &[self.bool_type, nz, half, self.zero]);
        let flag = self.slot(scc, offset)?;
        writer.op(OP_COPY_OBJECT, &[self.bool_type, flag, nz]);
        defined.insert(scc);
        Ok(())
    }

    pub(super) fn sgpr_const_64_bits(
        &self,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        operand: &Operand,
    ) -> Option<(u32, u32)> {
        crate::spirv::wide::inline_int64(operand).or_else(|| match *operand {
            Operand::Literal(bits) => Some((bits, 0)),
            Operand::Scalar { code: 125, .. } => Some((0, 0)),
            Operand::Scalar { code, dwords: 2 }
                if code % 2 == 0 && !is_exec_reg(Reg::S(code)) && !is_vcc_reg(Reg::S(code)) =>
            {
                let lo_val = inst.read(Reg::S(code)).filter(|v| defined.contains(v))?;
                let hi_val = code
                    .checked_add(1)
                    .and_then(|c| inst.read(Reg::S(c)))
                    .filter(|v| defined.contains(v))?;
                let lo = self.const_u32.get(&lo_val).copied()?;
                let hi = self.const_u32.get(&hi_val).copied()?;
                Some((lo, hi))
            }
            _ => None,
        })
    }

    fn sgpr_fold_const_bool(
        &self,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        operand: &Operand,
    ) -> Option<u32> {
        let Operand::Scalar { code, dwords: 2 } = *operand else {
            return None;
        };
        if code == 125 {
            return Some(self.false_id);
        }
        let (lo, hi) = self.sgpr_const_64_bits(defined, inst, operand)?;
        if self.program.wave64 {
            match (lo, hi) {
                (0, 0) => Some(self.false_id),
                (u32::MAX, u32::MAX) => Some(self.true_id),
                _ => None,
            }
        } else {
            match lo {
                0 => Some(self.false_id),
                u32::MAX => Some(self.true_id),
                _ => None,
            }
        }
    }

    pub(super) fn emit_saveexec_bool(
        &self,
        writer: &mut Writer,
        op: SaveExecOp,
        left: u32,
        right: u32,
    ) -> u32 {
        let result = writer.id();
        match op {
            SaveExecOp::And => {
                writer.op(OP_LOGICAL_AND, &[self.bool_type, result, left, right]);
            }
            SaveExecOp::Or => {
                writer.op(OP_LOGICAL_OR, &[self.bool_type, result, left, right]);
            }
            SaveExecOp::Xor => {
                writer.op(OP_LOGICAL_NOT_EQUAL, &[self.bool_type, result, left, right]);
            }
            SaveExecOp::Xnor => {
                writer.op(OP_LOGICAL_EQUAL, &[self.bool_type, result, left, right]);
            }
            SaveExecOp::AndN2 | SaveExecOp::OrN2 => {
                let not_rhs = writer.id();
                writer.op(OP_LOGICAL_NOT, &[self.bool_type, not_rhs, right]);
                let opcode = if op == SaveExecOp::AndN2 {
                    OP_LOGICAL_AND
                } else {
                    OP_LOGICAL_OR
                };
                writer.op(opcode, &[self.bool_type, result, left, not_rhs]);
            }
            SaveExecOp::Nand | SaveExecOp::Nor => {
                let inner = writer.id();
                let opcode = if op == SaveExecOp::Nand {
                    OP_LOGICAL_AND
                } else {
                    OP_LOGICAL_OR
                };
                writer.op(opcode, &[self.bool_type, inner, left, right]);
                writer.op(OP_LOGICAL_NOT, &[self.bool_type, result, inner]);
            }
            SaveExecOp::AndN1 | SaveExecOp::OrN1 => {
                let not_lhs = writer.id();
                writer.op(OP_LOGICAL_NOT, &[self.bool_type, not_lhs, left]);
                let opcode = if op == SaveExecOp::AndN1 {
                    OP_LOGICAL_AND
                } else {
                    OP_LOGICAL_OR
                };
                writer.op(opcode, &[self.bool_type, result, not_lhs, right]);
            }
        }
        result
    }

    pub(super) fn emit_bool_logic(
        &self,
        writer: &mut Writer,
        name: &str,
        left: u32,
        right: u32,
    ) -> u32 {
        let op = match name {
            "s_and_b32" | "s_and_b64" => SaveExecOp::And,
            "s_or_b32" | "s_or_b64" => SaveExecOp::Or,
            "s_xor_b32" | "s_xor_b64" => SaveExecOp::Xor,
            "s_xnor_b32" | "s_xnor_b64" => SaveExecOp::Xnor,
            "s_andn2_b32" | "s_andn2_b64" => SaveExecOp::AndN2,
            "s_orn2_b32" | "s_orn2_b64" => SaveExecOp::OrN2,
            "s_nand_b32" | "s_nand_b64" => SaveExecOp::Nand,
            "s_nor_b32" | "s_nor_b64" => SaveExecOp::Nor,
            _ => unreachable!("unsupported boolean logic opcode: {name}"),
        };
        self.emit_saveexec_bool(writer, op, left, right)
    }

    pub(super) fn wave_not_mask(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let sources = operands(inst);
        let Some(source) = sources.first() else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if mask_flag(source) || mask_operand(source).is_some() {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        let data: Vec<(Reg, Value)> = inst
            .writes
            .iter()
            .filter(|(reg, _)| *reg != Reg::Scc)
            .copied()
            .collect();
        if data
            .iter()
            .any(|&(reg, val)| is_exec_reg(reg) || self.ty(val) == Ty::Bool)
        {
            let source = self.int_pair_mask_bool(writer, defined, inst, source, name)?;
            let result = writer.id();
            writer.op(OP_LOGICAL_NOT, &[self.bool_type, result, source]);
            self.write_mask_scc(writer, defined, inst, result, offset)?;
            for &(_, value) in &data {
                let dst = self.slot(value, offset)?;
                writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, result]);
                defined.insert(value);
            }
            return Ok(());
        }
        if data.len() != 2
            || data
                .iter()
                .any(|(reg, _)| is_exec_reg(*reg) || !matches!(reg, Reg::S(_)))
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        let (lo, hi) = self.wide_pair(writer, defined, inst, *source)?;
        let res_lo = writer.id();
        writer.op(OP_NOT, &[self.u32_type, res_lo, lo]);
        let res_hi = writer.id();
        writer.op(OP_NOT, &[self.u32_type, res_hi, hi]);
        for (&(_, value), &id) in data.iter().zip(&[res_lo, res_hi]) {
            let dst = self.slot(value, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.u32_type, dst, id]);
            defined.insert(value);
        }
        if let Some(&(_, scc)) = inst.writes.iter().find(|(reg, _)| *reg == Reg::Scc)
            && self.live.contains(&scc)
        {
            let any = writer.id();
            writer.op(OP_BITWISE_OR, &[self.u32_type, any, res_lo, res_hi]);
            let flag = self.slot(scc, offset)?;
            writer.op(OP_I_NOT_EQUAL, &[self.bool_type, flag, any, self.zero]);
            defined.insert(scc);
        }
        Ok(())
    }

    pub(super) fn wave_logic_mask(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let sources = operands(inst);
        if sources.len() < 2 {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        for source in &sources[..2] {
            if mask_flag(source) || mask_operand(source).is_some() {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "raw mask write",
                });
            }
        }
        let data: Vec<(Reg, Value)> = inst
            .writes
            .iter()
            .filter(|(reg, _)| *reg != Reg::Scc)
            .copied()
            .collect();
        let is_bool_dst = data
            .iter()
            .any(|&(reg, val)| is_exec_reg(reg) || self.ty(val) == Ty::Bool);
        if matches!(self.stage, Stage::Vertex | Stage::Fragment)
            && data.len() == 2
            && data
                .iter()
                .all(|(reg, _)| matches!(reg, Reg::S(_)) && !is_exec_reg(*reg) && !is_vcc_reg(*reg))
            && self.ty(data[0].1) == Ty::Bool
        {
            let left_mask = self.operand_is_mask_pair(inst, &sources[0]);
            let right_mask = self.operand_is_mask_pair(inst, &sources[1]);
            let const_bool = |op: &Operand| match op {
                Operand::Const(128) => Some(self.false_id),
                Operand::Const(193) => Some(self.true_id),
                _ => None,
            };
            let fold_ops = if left_mask && let Some(const_id) = const_bool(&sources[1]) {
                Some((&sources[0], true, const_id))
            } else if right_mask && let Some(const_id) = const_bool(&sources[0]) {
                Some((&sources[1], false, const_id))
            } else {
                None
            };
            if let Some((mask_op, mask_is_left, const_id)) = fold_ops {
                let mask_id = self.mask_pair_ids(writer, inst, mask_op, 2, defined, name)?[0];
                let (left_id, right_id) = if mask_is_left {
                    (mask_id, const_id)
                } else {
                    (const_id, mask_id)
                };
                let result = self.emit_bool_logic(writer, name, left_id, right_id);
                self.write_mask_scc(writer, defined, inst, result, offset)?;
                for &(_, value) in &data {
                    let dst = self.slot(value, offset)?;
                    writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, result]);
                    defined.insert(value);
                }
                return Ok(());
            }
        }
        // Logic ops over two ordinary integer pairs (#379 clarification:
        // cselect results are integer pairs and feed these, and `s_xor_b64`
        // keeps its `logic_b64_int` literal refusal): dword-wise integer
        // arithmetic with `SCC = (D != 0)`.
        if !is_bool_dst
            && !self.operand_is_mask_pair(inst, &sources[0])
            && !self.operand_is_mask_pair(inst, &sources[1])
            && (name == "s_xor_b64"
                || (self.operand_is_int_pair(inst, &sources[0])
                    && self.operand_is_int_pair(inst, &sources[1])))
        {
            return self.logic_b64_int(writer, defined, inst, &sources[..2]);
        }
        // An integer/mask mix (#379, #416) or two integer pairs into EXEC/VCC
        // (#491): integer sources convert per lane and the logic runs on the
        // two booleans. An ordinary integer destination materialises the
        // result mask as one ballot; a mask destination takes the boolean
        // itself. SCC keeps the mask rule (`write_mask_scc`).
        let left_mask = self.operand_is_mask_pair(inst, &sources[0]);
        let right_mask = self.operand_is_mask_pair(inst, &sources[1]);
        let mixed = (left_mask && self.operand_is_int_pair(inst, &sources[1]))
            || (right_mask && self.operand_is_int_pair(inst, &sources[0]));
        let both_int_to_mask = is_bool_dst
            && !left_mask
            && !right_mask
            && self.operand_is_int_pair(inst, &sources[0])
            && self.operand_is_int_pair(inst, &sources[1]);
        if mixed || both_int_to_mask {
            let left = self.int_pair_mask_bool(writer, defined, inst, &sources[0], name)?;
            let right = self.int_pair_mask_bool(writer, defined, inst, &sources[1], name)?;
            let result = self.emit_bool_logic(writer, name, left, right);
            self.write_mask_scc(writer, defined, inst, result, offset)?;
            let dest_ty = data
                .first()
                .map(|&(_, value)| self.ty(value))
                .unwrap_or(Ty::U32);
            if dest_ty == Ty::Bool {
                for &(_, value) in &data {
                    let dst = self.slot(value, offset)?;
                    writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, result]);
                    defined.insert(value);
                }
            } else if dest_ty == Ty::U32 && matches!(data.len(), 1 | 2) {
                let mask_unlaunched = (self.stage == Stage::Compute && name == "s_xor_b64")
                    || self.helper_lane_policy == HelperLanePolicy::Approximate;
                if mask_unlaunched {
                    self.check_fragment_helper_off(data[0].1, offset)?;
                    if self.program.wave64 && data.len() == 2 {
                        self.check_fragment_helper_off(data[1].1, offset)?;
                    }
                } else {
                    // The ballot packs only launched lanes; the console's
                    // destination dword also holds the result's bits for
                    // lanes the wave does not have, so those bits must be
                    // provably zero in the analysis (#379 review).
                    self.check_partial_unlaunched(data[0].1, offset)?;
                    if self.program.wave64 && data.len() == 2 {
                        self.check_partial_unlaunched(data[1].1, offset)?;
                    }
                }
                let mask = self.ballot_data_mask(writer, result, offset)?;
                let lo = self.ballot_half(writer, mask, 0);
                let hi = if data.len() == 2 {
                    if self.program.wave64 {
                        Some(self.ballot_half(writer, mask, 1))
                    } else if mask_unlaunched {
                        if self.unlaunched_masks.partial_active.is_none()
                            && self.unlaunched_masks.wave32_upper.get(&data[1].1)
                                == Some(&UnlaunchedBits::AllOnes)
                        {
                            Some(self.constant(Ty::U32, u32::MAX, offset)?)
                        } else {
                            Some(self.zero)
                        }
                    } else {
                        Some(self.wave32_upper_bits(writer, data[1].1, offset)?)
                    }
                } else {
                    None
                };
                for (index, &(_, value)) in data.iter().enumerate() {
                    let dst = self.slot(value, offset)?;
                    let id = if index == 0 {
                        lo
                    } else {
                        hi.expect("two writes")
                    };
                    writer.op(OP_COPY_OBJECT, &[self.u32_type, dst, id]);
                    defined.insert(value);
                }
            } else {
                return Err(ShaderError::Unsupported { offset, what: name });
            }
            return Ok(());
        }
        let left = self.mask_pair_ids(writer, inst, &sources[0], 2, defined, name)?;
        let right = self.mask_pair_ids(writer, inst, &sources[1], 2, defined, name)?;
        let result = self.emit_bool_logic(writer, name, left[0], right[0]);
        self.write_mask_scc(writer, defined, inst, result, offset)?;
        for &(reg, value) in &inst.writes {
            if reg == Reg::Scc {
                continue;
            }
            let dst = self.slot(value, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, result]);
            defined.insert(value);
        }
        Ok(())
    }

    /// The 64-bit logic ops over ordinary integer pairs: each dword applies
    /// the bitwise operation in 32-bit arithmetic, and a live SCC is
    /// `(D != 0)` over both result dwords (the ISA's rule), computed
    /// directly rather than by ballot. Writing the integer result into
    /// EXEC would spread packed bits across lanes, so that destination
    /// is a raw mask write; a mask source never reaches here (the caller
    /// routes mixes to the per-lane conversion).
    fn logic_b64_int(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        sources: &[Operand],
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let data: Vec<(Reg, Value)> = inst
            .writes
            .iter()
            .filter(|(reg, _)| *reg != Reg::Scc)
            .copied()
            .collect();
        if data.len() != 2
            || data
                .iter()
                .any(|(reg, _)| is_exec_reg(*reg) || !matches!(reg, Reg::S(_)))
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        let (alo, ahi) = self.wide_pair(writer, defined, inst, sources[0])?;
        let (blo, bhi) = self.wide_pair(writer, defined, inst, sources[1])?;
        let name = inst.name();
        let mut results = Vec::with_capacity(2);
        for (a, b) in [(alo, blo), (ahi, bhi)] {
            let id = writer.id();
            match name {
                "s_and_b64" => writer.op(OP_BITWISE_AND, &[self.u32_type, id, a, b]),
                "s_or_b64" => writer.op(OP_BITWISE_OR, &[self.u32_type, id, a, b]),
                "s_andn2_b64" | "s_orn2_b64" => {
                    let not_b = writer.id();
                    writer.op(OP_NOT, &[self.u32_type, not_b, b]);
                    let opcode = if name == "s_andn2_b64" {
                        OP_BITWISE_AND
                    } else {
                        OP_BITWISE_OR
                    };
                    writer.op(opcode, &[self.u32_type, id, a, not_b]);
                }
                "s_nand_b64" | "s_nor_b64" | "s_xnor_b64" => {
                    let inner = writer.id();
                    let opcode = match name {
                        "s_nand_b64" => OP_BITWISE_AND,
                        "s_nor_b64" => OP_BITWISE_OR,
                        _ => OP_BITWISE_XOR,
                    };
                    writer.op(opcode, &[self.u32_type, inner, a, b]);
                    writer.op(OP_NOT, &[self.u32_type, id, inner]);
                }
                _ => writer.op(OP_BITWISE_XOR, &[self.u32_type, id, a, b]),
            }
            results.push(id);
        }
        for (&(_, value), &id) in data.iter().zip(&results) {
            let dst = self.slot(value, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.u32_type, dst, id]);
            defined.insert(value);
        }
        if let Some(&(_, scc)) = inst.writes.iter().find(|(reg, _)| *reg == Reg::Scc)
            && self.live.contains(&scc)
        {
            let any = writer.id();
            writer.op(OP_BITWISE_OR, &[self.u32_type, any, results[0], results[1]]);
            let flag = self.slot(scc, offset)?;
            writer.op(OP_I_NOT_EQUAL, &[self.bool_type, flag, any, self.zero]);
            defined.insert(scc);
        }
        Ok(())
    }

    /// Exact 4-bit nibble-OR on one 32-bit unsigned word: for each nibble `q`,
    /// sets all 4 bits `[4q..4q+3]` to `0xF` if any bit in `[4q..4q+3]` is `1`,
    /// else `0x0`. Zero cross-nibble bleed and zero 32-bit overflow.
    fn scalar_wqm_u32(&self, w: &mut Writer, val: u32, offset: usize) -> Result<u32, ShaderError> {
        let c1 = self.constant(Ty::U32, 1, offset)?;
        let c2 = self.constant(Ty::U32, 2, offset)?;
        let c15 = self.constant(Ty::U32, 15, offset)?;
        let c_mask = self.constant(Ty::U32, 0x1111_1111, offset)?;
        let s1 = w.id();
        w.op(OP_SHIFT_RIGHT_LOGICAL, &[self.u32_type, s1, val, c1]);
        let t1 = w.id();
        w.op(OP_BITWISE_OR, &[self.u32_type, t1, val, s1]);
        let s2 = w.id();
        w.op(OP_SHIFT_RIGHT_LOGICAL, &[self.u32_type, s2, t1, c2]);
        let t2 = w.id();
        w.op(OP_BITWISE_OR, &[self.u32_type, t2, t1, s2]);
        let nib = w.id();
        w.op(OP_BITWISE_AND, &[self.u32_type, nib, t2, c_mask]);
        let out = w.id();
        w.op(OP_I_MUL, &[self.u32_type, out, nib, c15]);
        Ok(out)
    }

    pub(super) fn wave_wqm(
        &self,
        w: &mut Writer,
        def: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let (off, name) = (inst.machine.offset, inst.name());
        let dwords = if name.ends_with("b32") { 1 } else { 2 };
        let sources = operands(inst);
        let src = sources.first().ok_or(ShaderError::Unsupported {
            offset: off,
            what: name,
        })?;
        if mask_flag(src) || mask_operand(src).is_some() {
            return Err(ShaderError::Unsupported {
                offset: off,
                what: "raw mask write",
            });
        }
        match wqm::wqm_mode(inst, self.program, self.types, self.mask_high) {
            wqm::WqmMode::ScalarInt => {
                let results = if dwords == 1 {
                    let in_u32 = self.operand(w, def, *src, Ty::U32, inst)?;
                    vec![self.scalar_wqm_u32(w, in_u32, off)?]
                } else {
                    let (lo, hi) = self.wide_pair(w, def, inst, *src)?;
                    vec![
                        self.scalar_wqm_u32(w, lo, off)?,
                        self.scalar_wqm_u32(w, hi, off)?,
                    ]
                };
                if let Some(&(_, scc)) = inst.writes.iter().find(|(reg, _)| *reg == Reg::Scc)
                    && self.live.contains(&scc)
                {
                    let any = if results.len() == 2 {
                        let id = w.id();
                        w.op(OP_BITWISE_OR, &[self.u32_type, id, results[0], results[1]]);
                        id
                    } else {
                        results[0]
                    };
                    let flag = self.slot(scc, off)?;
                    w.op(OP_I_NOT_EQUAL, &[self.bool_type, flag, any, self.zero]);
                    def.insert(scc);
                }
                let data: Vec<(Reg, Value)> = inst
                    .writes
                    .iter()
                    .copied()
                    .filter(|(reg, _)| *reg != Reg::Scc)
                    .collect();
                if data.len() != results.len()
                    || data
                        .iter()
                        .any(|(reg, _)| is_exec_reg(*reg) || !matches!(reg, Reg::S(_)))
                {
                    return Err(ShaderError::Unsupported {
                        offset: off,
                        what: "raw mask write",
                    });
                }
                for (&(_, val), &id) in data.iter().zip(&results) {
                    w.op(OP_COPY_OBJECT, &[self.u32_type, self.slot(val, off)?, id]);
                    def.insert(val);
                }
                Ok(())
            }
            wqm::WqmMode::IntToMask => {
                if name == "s_wqm_b32" && self.program.wave64 {
                    return Err(ShaderError::Unsupported {
                        offset: off,
                        what: "wave64 wqm b32",
                    });
                }
                let folded = if dwords == 1 {
                    match *src {
                        Operand::Const(128) => Some(false),
                        Operand::Const(193) => Some(true),
                        _ => None,
                    }
                } else {
                    crate::spirv::wide::inline_int64(src).and_then(|(lo, hi)| {
                        if self.program.wave64 {
                            if lo == 0 && hi == 0 {
                                Some(false)
                            } else if lo == u32::MAX && hi == u32::MAX {
                                Some(true)
                            } else {
                                None
                            }
                        } else if lo == 0 {
                            Some(false)
                        } else if lo == u32::MAX {
                            Some(true)
                        } else {
                            None
                        }
                    })
                };
                if let Some(is_true) = folded {
                    let bool_id = if is_true { self.true_id } else { self.false_id };
                    if let Some(&(_, scc)) = inst.writes.iter().find(|(reg, _)| *reg == Reg::Scc)
                        && self.live.contains(&scc)
                    {
                        let flag = self.slot(scc, off)?;
                        w.op(OP_COPY_OBJECT, &[self.bool_type, flag, bool_id]);
                        def.insert(scc);
                    }
                    for &(reg, val) in &inst.writes {
                        if reg != Reg::Scc {
                            w.op(
                                OP_COPY_OBJECT,
                                &[self.bool_type, self.slot(val, off)?, bool_id],
                            );
                            def.insert(val);
                        }
                    }
                    return Ok(());
                }
                let (out_lo, out_hi) = if dwords == 1 {
                    let in_u32 = self.operand_int_or_mask_dword(w, def, inst, src)?;
                    let out = self.scalar_wqm_u32(w, in_u32, off)?;
                    (out, out)
                } else {
                    let (lo, hi) = self.pair_int_ids(w, def, inst, src, name, name)?;
                    (
                        self.scalar_wqm_u32(w, lo, off)?,
                        self.scalar_wqm_u32(w, hi, off)?,
                    )
                };
                if let Some(&(_, scc)) = inst.writes.iter().find(|(reg, _)| *reg == Reg::Scc)
                    && self.live.contains(&scc)
                {
                    let any = if dwords == 2 {
                        let id = w.id();
                        w.op(OP_BITWISE_OR, &[self.u32_type, id, out_lo, out_hi]);
                        id
                    } else {
                        out_lo
                    };
                    let flag = self.slot(scc, off)?;
                    w.op(OP_I_NOT_EQUAL, &[self.bool_type, flag, any, self.zero]);
                    def.insert(scc);
                }
                let result = self.int_pair_bit(w, out_lo, out_hi, off)?;
                for &(reg, val) in &inst.writes {
                    if reg != Reg::Scc {
                        w.op(
                            OP_COPY_OBJECT,
                            &[self.bool_type, self.slot(val, off)?, result],
                        );
                        def.insert(val);
                    }
                }
                Ok(())
            }
            wqm::WqmMode::LaneBool => {
                let ids = self.mask_pair_ids(w, inst, src, dwords, def, name)?;
                let src_val = if let Operand::Scalar { code, .. } = *src {
                    inst.read(Reg::S(code))
                } else {
                    None
                };
                let result = if src_val.is_some_and(|v| self.wqm.all_active.contains(&v)) {
                    self.true_id
                } else {
                    self.quad_any(w, ids[0], off)?
                };
                // In Fragment, compute SCC from the helper-masked un-widened source
                // `ids[0]` before quad-swapping so helper-lane bits cannot spread
                // across the quad and flip SCC from 0 to 1.
                let scc_mask = if self.stage == Stage::Fragment {
                    ids[0]
                } else {
                    result
                };
                self.write_mask_scc(w, def, inst, scc_mask, off)?;
                for &(reg, val) in &inst.writes {
                    if reg != Reg::Scc {
                        w.op(
                            OP_COPY_OBJECT,
                            &[self.bool_type, self.slot(val, off)?, result],
                        );
                        def.insert(val);
                    }
                }
                Ok(())
            }
        }
    }

    pub(super) fn wave_saveexec(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let Some((op, is_b32)) = saveexec_op(name) else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        // The b32 form writes EXEC_LO only; a wave64 program keeps
        // lanes 32-63, which one boolean per invocation cannot hold.
        if is_b32 && self.program.wave64 {
            return Err(ShaderError::Unsupported {
                offset,
                what: "wave64 saveexec b32",
            });
        }
        // saved = old EXEC ; EXEC = F(S0, old EXEC). The saved pair
        // is only meaningful when it is later restored, which this
        // boolean pair carries.
        let dwords = if is_b32 { 1 } else { 2 };
        let sources = operands(inst);
        let Some(source) = sources.first() else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if mask_flag(source) || mask_operand(source).is_some() {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        // The source as a per-lane bool (#379): a mask pair (or the wave32
        // b32 form's lone mask dword) as before, an integer pair as bit
        // `lane` of the pair, and the b32 form's lone integer dword as bit
        // `lane` of that dword.
        let source_bool = if dwords == 1 {
            self.int_dword_mask_bool(writer, defined, inst, source, "saveexec source")?
        } else {
            self.int_pair_mask_bool(writer, defined, inst, source, "saveexec source")?
        };
        let old_id = self.exec_lane_bool(writer, defined, inst)?;
        let next = self.emit_saveexec_bool(writer, op, source_bool, old_id);
        self.write_mask_scc(writer, defined, inst, next, offset)?;
        for &(reg, value) in &inst.writes {
            if reg == Reg::Scc {
                continue;
            }
            let id = if is_exec_reg(reg) { next } else { old_id };
            let dst = self.slot(value, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, id]);
            defined.insert(value);
        }
        Ok(())
    }

    /// `s_andn{1,2}_wrexec_b{32,64}` (RDNA 2 ISA, SOP1 opcodes 57, 58, 70 and
    /// 71): `EXEC = ~S0 & EXEC` (andn1) or `S0 & ~EXEC` (andn2), the same
    /// result into the destination, `SCC = (EXEC != 0)`. Unlike the saveexec
    /// series the destination does not keep the old EXEC: it is the new mask,
    /// which is what makes the form the retire step of a waterfall loop.
    pub(super) fn wave_wrexec(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        if name.ends_with("b32") && self.program.wave64 {
            return Err(ShaderError::Unsupported {
                offset,
                what: "wave64 wrexec b32",
            });
        }
        let dwords = if name.ends_with("b32") { 1 } else { 2 };
        let sources = operands(inst);
        let Some(source) = sources.first() else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if mask_flag(source) || mask_operand(source).is_some() {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        let source = if dwords == 1 {
            self.int_dword_mask_bool(writer, defined, inst, source, "wrexec source")?
        } else {
            self.int_pair_mask_bool(writer, defined, inst, source, "wrexec source")?
        };
        let old_id = self.exec_lane_bool(writer, defined, inst)?;
        let op = if name.starts_with("s_andn1_") {
            SaveExecOp::AndN1
        } else {
            SaveExecOp::AndN2
        };
        let next = self.emit_saveexec_bool(writer, op, source, old_id);
        self.write_mask_scc(writer, defined, inst, next, offset)?;
        for &(reg, value) in &inst.writes {
            if reg == Reg::Scc {
                continue;
            }
            let dst = self.slot(value, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, next]);
            defined.insert(value);
        }
        Ok(())
    }

    pub(super) fn wave_readfirstlane(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let sources = operands(inst);
        let Some(source) = sources.first().copied() else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let site = self.current_site.get();
        let mode = fragment_readfirstlane_mode(
            self.stage,
            self.program,
            self.wqm,
            self.fragment_exec_classes,
            site,
        );
        let value = self.operand(writer, defined, source, Ty::U32, inst)?;
        let broadcast = match mode {
            ReadfirstlaneMode::QuadSafeWqm => {
                self.quad_broadcast_from_covered(writer, defined, inst, value)?
            }
            ReadfirstlaneMode::HelperOffQuad => {
                let lane = self.first_active_lane(writer, defined, inst, mode)?;
                let scope = self.subgroup_scope(offset)?;
                let id = writer.id();
                writer.op(
                    OP_GROUP_NON_UNIFORM_BROADCAST,
                    &[self.u32_type, id, scope, value, lane],
                );
                self.propagate_covered_to_quad(writer, id, offset)?
            }
            ReadfirstlaneMode::Standard | ReadfirstlaneMode::HelperOffNoQuad => {
                let lane = self.first_active_lane(writer, defined, inst, mode)?;
                let scope = self.subgroup_scope(offset)?;
                // RFC 0006 S6b: broadcast the value of the first active lane.
                // With full EXEC that is lane 0; under a narrowed EXEC it is
                // the ballot's lowest set bit, which is what the ISA reads.
                let id = writer.id();
                writer.op(
                    OP_GROUP_NON_UNIFORM_BROADCAST,
                    &[self.u32_type, id, scope, value, lane],
                );
                id
            }
        };
        self.scalar_write(writer, defined, inst, broadcast)?;
        Ok(())
    }

    pub(super) fn wave_readlane(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let sources = operands(inst);
        if sources.len() < 2 {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        // The lane index is a scalar operand; a VGPR would give each
        // invocation a different broadcast id, which is undefined.
        if matches!(sources[1], Operand::Vector { .. }) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "v_readlane lane",
            });
        }
        let mut root_ptr_dst = false;
        for &(reg, value) in &inst.writes {
            if reg != Reg::Scc && self.root_ptrs.contains_key(&value) {
                defined.insert(value);
                root_ptr_dst = true;
            }
        }
        if root_ptr_dst {
            return Ok(());
        }
        let value = self.operand(writer, defined, sources[0], Ty::U32, inst)?;
        let lane = self.operand(writer, defined, sources[1], Ty::U32, inst)?;
        // The ISA indexes the wave's lanes; a wave32 value has 32.
        let mask = if self.program.wave64 { 63 } else { 31 };
        let mask = self.constant(Ty::U32, mask, offset)?;
        let masked_lane = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, masked_lane, lane, mask]);
        let scope = self.subgroup_scope(offset)?;
        let broadcast = writer.id();
        writer.op(
            OP_GROUP_NON_UNIFORM_BROADCAST,
            &[self.u32_type, broadcast, scope, value, masked_lane],
        );
        self.scalar_write(writer, defined, inst, broadcast)?;
        Ok(())
    }

    /// `v_writelane_b32 vdst, s0, s1`: writes scalar `s0` into lane
    /// `s1 & (W - 1)` of `vdst`, ignoring `EXEC` (RDNA 2 §12.7); every other
    /// lane preserves `old(vdst)`.
    pub(super) fn wave_writelane(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let sources = operands(inst);
        if sources.len() < 2 {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let Some(&(dst_reg, dst_value)) =
            inst.writes.iter().find(|(reg, _)| matches!(reg, Reg::V(_)))
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let Reg::V(dst_vgpr) = dst_reg else {
            unreachable!();
        };
        if matches!(sources[0], Operand::Vector { .. }) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "v_writelane source",
            });
        }
        if matches!(sources[1], Operand::Vector { .. }) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "v_writelane lane",
            });
        }
        let root_ptr_src = match sources[0] {
            Operand::Scalar { code, dwords: 1 } => inst
                .read(Reg::S(code))
                .filter(|src_val| self.root_ptrs.contains_key(src_val)),
            _ => None,
        };
        let val = if let Some(src_val) = root_ptr_src {
            if !defined.contains(&src_val) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "move source is not defined",
                });
            }
            self.zero
        } else {
            self.operand(writer, defined, sources[0], Ty::U32, inst)?
        };
        let lane_src = self.operand(writer, defined, sources[1], Ty::U32, inst)?;
        let old = if root_ptr_src.is_some() {
            match inst.read(Reg::V(dst_vgpr)) {
                Some(ov) if defined.contains(&ov) => {
                    self.coerce(writer, self.slot(ov, offset)?, self.ty(ov), Ty::U32)
                }
                _ => self.zero,
            }
        } else {
            self.old_dst(writer, defined, inst, dst_vgpr)?
        };
        let lane = self.subgroup_lane_id(writer, offset)?;
        let mask = self.constant(Ty::U32, if self.program.wave64 { 63 } else { 31 }, offset)?;
        let target_lane = writer.id();
        writer.op(
            OP_BITWISE_AND,
            &[self.u32_type, target_lane, lane_src, mask],
        );
        let is_lane = writer.id();
        writer.op(OP_I_EQUAL, &[self.bool_type, is_lane, lane, target_lane]);
        let dst_ty = self.ty(dst_value);
        let dst = self.slot(dst_value, offset)?;
        if dst_ty == Ty::U32 {
            writer.op(OP_SELECT, &[self.u32_type, dst, is_lane, val, old]);
        } else {
            let selected = writer.id();
            writer.op(OP_SELECT, &[self.u32_type, selected, is_lane, val, old]);
            self.put(writer, dst, selected, Ty::U32, dst_ty);
        }
        defined.insert(dst_value);
        Ok(())
    }

    pub(super) fn wave_mbcnt(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let sources = operands(inst);
        if sources.len() < 2 {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let source = self.mbcnt_source(writer, defined, inst, sources[0])?;
        let addend = self.operand(writer, defined, sources[1], Ty::U32, inst)?;
        let lane = self.subgroup_lane_id(writer, offset)?;
        // The ISA's ThreadMask is `(1 << LaneId) - 1`, taken in the
        // low or high 32-bit half: lanes 32-63 count every low bit,
        // lanes 0-31 count no high bit, and HI adds its half's below-
        // lane count to S1. That is the standard `lo; hi` lane-index
        // idiom, and with a mask as S0 it is the active-lane index.
        let thirty_one = self.constant(Ty::U32, 31, offset)?;
        let low = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, low, lane, thirty_one]);
        let shifted = writer.id();
        writer.op(
            OP_SHIFT_LEFT_LOGICAL,
            &[self.u32_type, shifted, self.one, low],
        );
        let all = self.constant(Ty::U32, u32::MAX, offset)?;
        let below = writer.id();
        writer.op(OP_IADD, &[self.u32_type, below, shifted, all]);
        let thirty_two = self.constant(Ty::U32, 32, offset)?;
        let high = writer.id();
        writer.op(
            OP_U_GREATER_THAN_EQUAL,
            &[self.bool_type, high, lane, thirty_two],
        );
        let thread_mask = writer.id();
        if name.ends_with("lo_u32_b32") {
            writer.op(OP_SELECT, &[self.u32_type, thread_mask, high, all, below]);
        } else {
            writer.op(
                OP_SELECT,
                &[self.u32_type, thread_mask, high, below, self.zero],
            );
        }
        let masked = writer.id();
        writer.op(
            OP_BITWISE_AND,
            &[self.u32_type, masked, source, thread_mask],
        );
        let count = writer.id();
        writer.op(OP_BIT_COUNT, &[self.u32_type, count, masked]);
        let sum = writer.id();
        writer.op(OP_IADD, &[self.u32_type, sum, count, addend]);
        let Some(&(reg, result)) = inst.writes.iter().find(|(reg, _)| *reg != Reg::Scc) else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let dst = self.slot(result, offset)?;
        let target = if matches!(reg, Reg::V(_)) && self.uses_exec {
            writer.id()
        } else {
            dst
        };
        writer.op(OP_COPY_OBJECT, &[self.u32_type, target, sum]);
        self.finish_vector(writer, defined, inst, result, target, Ty::U32)?;
        Ok(())
    }

    pub(super) fn ds_wave_shuffle(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let Fields::Ds {
            addr,
            data,
            offset0,
            offset1,
            gds,
            ..
        } = &inst.fields
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if *gds {
            return Err(ShaderError::Unsupported {
                offset,
                what: "gds",
            });
        }
        let read_vec_u32 =
            |writer: &mut Writer, reg: u8, what: &'static str| -> Result<u32, ShaderError> {
                let value = inst
                    .read(Reg::V(reg))
                    .ok_or(ShaderError::Unsupported { offset, what })?;
                if !defined.contains(&value) {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "shuffle source is not defined",
                    });
                }
                if self.ty(value) == Ty::Bool {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "raw mask read",
                    });
                }
                let id = self.slot(value, offset)?;
                Ok(self.coerce(writer, id, self.ty(value), Ty::U32))
            };
        let Some(&(_, dst_value)) = inst.writes.first() else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "shuffle destination",
            });
        };

        let offset16 = (u32::from(*offset1) << 8) | u32::from(*offset0);
        if self.stage == Stage::Fragment && name == "ds_swizzle_b32" && (offset16 & 0x8000) != 0 {
            if (offset16 & 0x7F00) != 0 {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "ds_swizzle mode",
                });
            }
            let Some(Operand::Vector { reg, .. }) = addr else {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "ds_swizzle source",
                });
            };
            let src_val = read_vec_u32(writer, *reg, "ds_swizzle source")?;
            let lane = self.subgroup_lane_id(writer, offset)?;
            let exec_lane = self.dpp_exec_lane(writer, defined, inst)?;
            let ctrl = offset16 & 0xFF;
            let shuffled = self.quad_perm_read(writer, lane, Ty::U32, src_val, ctrl, offset)?;
            let valid = self.quad_perm_read(writer, lane, Ty::Bool, exec_lane, ctrl, offset)?;
            let result = writer.id();
            writer.op(
                OP_SELECT,
                &[self.u32_type, result, valid, shuffled, self.zero],
            );
            let dst_ty = self.ty(dst_value);
            let dst = self.slot(dst_value, offset)?;
            if !self.uses_exec {
                self.put(writer, dst, result, Ty::U32, dst_ty);
            }
            let coerced = if self.uses_exec {
                self.coerce(writer, result, Ty::U32, dst_ty)
            } else {
                dst
            };
            return self.finish_vector(writer, defined, inst, dst_value, coerced, dst_ty);
        }

        let scope = self.subgroup_scope(offset)?;
        let exec_lane = self.dpp_exec_lane(writer, defined, inst)?;
        let mask = self.ballot(writer, exec_lane, offset)?;

        let (src_val, src_lane) = match name {
            "ds_swizzle_b32" => {
                let Some(Operand::Vector { reg, .. }) = addr else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "ds_swizzle source",
                    });
                };
                let src_val = read_vec_u32(writer, *reg, "ds_swizzle source")?;
                let lane = self.subgroup_lane_id(writer, offset)?;
                let src_lane = if (offset16 & 0x8000) != 0 {
                    if (offset16 & 0x7F00) != 0 {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "ds_swizzle mode",
                        });
                    }
                    self.quad_permute_lane(writer, lane, offset16 & 0xFF, offset)?
                } else {
                    let and_mask = offset16 & 0x1F;
                    let or_mask = (offset16 >> 5) & 0x1F;
                    let xor_mask = (offset16 >> 10) & 0x1F;
                    let and_c = self.constant(Ty::U32, and_mask, offset)?;
                    let mut idx = writer.id();
                    writer.op(OP_BITWISE_AND, &[self.u32_type, idx, lane, and_c]);
                    if or_mask != 0 {
                        let or_c = self.constant(Ty::U32, or_mask, offset)?;
                        let next = writer.id();
                        writer.op(OP_BITWISE_OR, &[self.u32_type, next, idx, or_c]);
                        idx = next;
                    }
                    if xor_mask != 0 {
                        let xor_c = self.constant(Ty::U32, xor_mask, offset)?;
                        let next = writer.id();
                        writer.op(OP_BITWISE_XOR, &[self.u32_type, next, idx, xor_c]);
                        idx = next;
                    }
                    if self.program.wave64 {
                        let upper_mask = self.constant(Ty::U32, 32, offset)?;
                        let upper = writer.id();
                        writer.op(OP_BITWISE_AND, &[self.u32_type, upper, lane, upper_mask]);
                        let next = writer.id();
                        writer.op(OP_BITWISE_OR, &[self.u32_type, next, upper, idx]);
                        idx = next;
                    }
                    idx
                };
                (src_val, src_lane)
            }
            "ds_bpermute_b32" => {
                let Some(Operand::Vector { reg: addr_reg, .. }) = addr else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "ds_bpermute address",
                    });
                };
                let Some(Operand::Vector { reg: data_reg, .. }) = data.first() else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "ds_bpermute source",
                    });
                };
                let vaddr = read_vec_u32(writer, *addr_reg, "ds_bpermute address")?;
                let src_val = read_vec_u32(writer, *data_reg, "ds_bpermute source")?;
                let byte_addr = if offset16 != 0 {
                    let imm_c = self.constant(Ty::U32, offset16, offset)?;
                    let sum = writer.id();
                    writer.op(OP_IADD, &[self.u32_type, sum, vaddr, imm_c]);
                    sum
                } else {
                    vaddr
                };
                let two = self.constant(Ty::U32, 2, offset)?;
                let raw_lane = writer.id();
                writer.op(
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[self.u32_type, raw_lane, byte_addr, two],
                );
                let local_mask = self.constant(Ty::U32, 31, offset)?;
                let local_src = writer.id();
                writer.op(
                    OP_BITWISE_AND,
                    &[self.u32_type, local_src, raw_lane, local_mask],
                );
                let src_lane = if self.program.wave64 {
                    let lane = self.subgroup_lane_id(writer, offset)?;
                    let half_mask = self.constant(Ty::U32, 0xFFFF_FFE0, offset)?;
                    let half_base = writer.id();
                    writer.op(OP_BITWISE_AND, &[self.u32_type, half_base, lane, half_mask]);
                    let combined = writer.id();
                    writer.op(
                        OP_BITWISE_OR,
                        &[self.u32_type, combined, half_base, local_src],
                    );
                    combined
                } else {
                    local_src
                };
                (src_val, src_lane)
            }
            _ => return Err(ShaderError::Unsupported { offset, what: name }),
        };

        let valid = writer.id();
        writer.op(
            OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT,
            &[self.bool_type, valid, scope, mask, src_lane],
        );
        let shuffled = writer.id();
        writer.op(
            OP_GROUP_NON_UNIFORM_SHUFFLE,
            &[self.u32_type, shuffled, scope, src_val, src_lane],
        );
        let result = writer.id();
        writer.op(
            OP_SELECT,
            &[self.u32_type, result, valid, shuffled, self.zero],
        );

        let dst_ty = self.ty(dst_value);
        let dst = self.slot(dst_value, offset)?;
        if !self.uses_exec {
            self.put(writer, dst, result, Ty::U32, dst_ty);
        }
        let coerced = if self.uses_exec {
            self.coerce(writer, result, Ty::U32, dst_ty)
        } else {
            dst
        };
        self.finish_vector(writer, defined, inst, dst_value, coerced, dst_ty)
    }

    pub(super) fn fragment_exec_class_at(&self, site: (usize, usize)) -> ExecClass {
        self.fragment_exec_classes
            .map_or(ExecClass::Unsafe, |classes| {
                classes.exec_class_at(self.program, site)
            })
    }

    /// Quad-local `v_permlane16_b32` lowering via `OpGroupNonUniformQuadBroadcast`.
    #[allow(clippy::too_many_arguments)]
    fn quad_permlane_read(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        src0_val: u32,
        quad: PermlaneQuadLocal,
        fi: bool,
        offset: usize,
    ) -> Result<(u32, Option<u32>), ShaderError> {
        let scope = self.subgroup_scope(offset)?;
        let exec_lane = if !fi {
            Some(self.dpp_exec_lane(writer, defined, inst)?)
        } else {
            None
        };
        let count = if quad.quad_uniform { 4 } else { 16 };
        let mut bcast_val = [None; 4];
        let mut bcast_exec = [None; 4];
        for place in 0..count {
            let q = quad.lane_in_quad(place) as usize;
            if bcast_val[q].is_none() {
                let index = self.constant(Ty::U32, q as u32, offset)?;
                let id = writer.id();
                writer.op(
                    OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
                    &[self.u32_type, id, scope, src0_val, index],
                );
                bcast_val[q] = Some(id);
                if let Some(exec) = exec_lane {
                    let eid = writer.id();
                    writer.op(
                        OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
                        &[self.bool_type, eid, scope, exec, index],
                    );
                    bcast_exec[q] = Some(eid);
                }
            }
        }
        if quad.quad_uniform {
            let q3 = quad.lane_in_quad(3) as usize;
            let mut val = bcast_val[q3].expect("broadcast above");
            let mut valid = bcast_exec[q3];
            if (0..3).all(|place| quad.lane_in_quad(place) as usize == q3) {
                return Ok((val, valid));
            }
            let lane = self.subgroup_lane_id(writer, offset)?;
            let three = self.constant(Ty::U32, 3, offset)?;
            let place = self.binary(writer, OP_BITWISE_AND, lane, three);
            for at in (0..3u32).rev() {
                let q = quad.lane_in_quad(at) as usize;
                let at_const = self.constant(Ty::U32, at, offset)?;
                let here = self.compare(writer, OP_I_EQUAL, place, at_const);
                val = self.select(
                    writer,
                    self.u32_type,
                    here,
                    bcast_val[q].expect("broadcast above"),
                    val,
                );
                if let Some(v_cur) = valid {
                    let v_at = bcast_exec[q].expect("exec broadcast above");
                    valid = Some(self.select(writer, self.bool_type, here, v_at, v_cur));
                }
            }
            return Ok((val, valid));
        }

        let lane = self.subgroup_lane_id(writer, offset)?;
        let two = self.constant(Ty::U32, 2, offset)?;
        let three = self.constant(Ty::U32, 3, offset)?;
        let seven = self.constant(Ty::U32, 7, offset)?;
        let eight = self.constant(Ty::U32, 8, offset)?;
        let fifteen = self.constant(Ty::U32, 15, offset)?;
        let s1_val = self.constant(Ty::U32, quad.s1, offset)?;
        let s2_val = self.constant(Ty::U32, quad.s2, offset)?;
        let lane_in_row = self.binary(writer, OP_BITWISE_AND, lane, fifteen);
        let hi_bit = self.binary(writer, OP_BITWISE_AND, lane_in_row, eight);
        let hi_half = self.compare(writer, OP_I_NOT_EQUAL, hi_bit, self.zero);
        let sel_word = self.select(writer, self.u32_type, hi_half, s2_val, s1_val);
        let nibble_idx = self.binary(writer, OP_BITWISE_AND, lane_in_row, seven);
        let shift = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, nibble_idx, two);
        let shifted = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, sel_word, shift);
        let sel = self.binary(writer, OP_BITWISE_AND, shifted, three);

        let mut present = [0usize; 4];
        let mut count_present = 0;
        for q in 0..4 {
            if bcast_val[q].is_some() {
                present[count_present] = q;
                count_present += 1;
            }
        }
        let last_q = present[count_present - 1];
        let mut val = bcast_val[last_q].expect("broadcast above");
        let mut valid = bcast_exec[last_q];
        for &q in present[..count_present - 1].iter().rev() {
            let q_const = self.constant(Ty::U32, q as u32, offset)?;
            let here = self.compare(writer, OP_I_EQUAL, sel, q_const);
            val = self.select(
                writer,
                self.u32_type,
                here,
                bcast_val[q].expect("broadcast above"),
                val,
            );
            if let Some(v_cur) = valid {
                let v_q = bcast_exec[q].expect("exec broadcast above");
                valid = Some(self.select(writer, self.bool_type, here, v_q, v_cur));
            }
        }
        Ok((val, valid))
    }

    /// Lower `v_permlane16_b32` and `v_permlanex16_b32` (RDNA 2 ISA §12.12).
    pub(super) fn permlane_inst(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let Fields::Valu(v) = &inst.fields else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let Some(Operand::Vector {
            reg: dst_reg,
            dwords: 1,
        }) = v.dst
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if v.src.len() != 3 {
            return Err(ShaderError::Unsupported { offset, what: name });
        }
        let Some(&(_, dst_value)) = inst.writes.iter().find(|(reg, _)| *reg == Reg::V(dst_reg))
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };

        let fi = (v.opsel & 1) != 0;
        let bound_ctrl = (v.opsel & 2) != 0;
        let quad_local = (self.stage == Stage::Fragment)
            .then(|| permlane_quad_local(inst, self.const_u32))
            .flatten();
        let mut partial_exists = false;
        let mut uniform_fallback: Option<HelperUniform> = None;

        if self.stage == Stage::Fragment {
            if quad_local.is_some() {
                if self.helper_lane_policy == HelperLanePolicy::Strict
                    && !fi
                    && self.exec_may_enable_unlaunched_at(inst, site)
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "permlane unlaunched lane",
                    });
                }
            } else if fi {
                if self.helper_lane_policy == HelperLanePolicy::Strict
                    && self.unlaunched_masks.partial_active.is_some()
                    && self
                        .unlaunched_masks
                        .exec_may_enable_unlaunched_outside_fills_with(
                            self.program,
                            &self.wave_reduce.exempt_exec_values,
                        )
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "permlane unlaunched lane",
                    });
                }
            } else {
                if self.helper_lane_policy == HelperLanePolicy::Strict
                    && self.exec_may_enable_unlaunched_at(inst, site)
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "permlane unlaunched lane",
                    });
                }
                if self.helper_lane_policy == HelperLanePolicy::Strict
                    && self.fragment_exec_class_at(site) != ExecClass::HelperOff
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "permlane helper lane",
                    });
                }
            }
        } else {
            if fi && self.unlaunched_masks.partial_active.is_some() {
                if self.helper_lane_policy == HelperLanePolicy::Strict
                    && self.exec_may_enable_unlaunched_at(inst, site)
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "permlane unlaunched lane",
                    });
                }
                partial_exists = true;
            }
            if self.helper_lane_policy == HelperLanePolicy::Strict
                && !fi
                && self.exec_may_enable_unlaunched_at(inst, site)
            {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "permlane unlaunched lane",
                });
            }
        }

        let Operand::Vector {
            reg: src0_reg,
            dwords: 1,
        } = v.src[0]
        else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "permlane operand",
            });
        };
        let src0_ir = inst
            .read(Reg::V(src0_reg))
            .ok_or(ShaderError::Unsupported {
                offset,
                what: "permlane operand",
            })?;

        if self.stage == Stage::Fragment {
            if quad_local.is_some() {
                let exec_class = self.fragment_exec_class_at(site);
                let exec_faithful = exec_class != ExecClass::Unsafe
                    || inst
                        .read(Reg::S(crate::ir::EXEC))
                        .is_some_and(|v| self.helper_faithful.is_mask(v));
                if self.helper_lane_policy == HelperLanePolicy::Strict {
                    if fi {
                        if !self.helper_faithful.is_full_at(src0_ir, site.0) {
                            return Err(ShaderError::Unsupported {
                                offset,
                                what: "permlane helper lane",
                            });
                        }
                    } else if exec_class != ExecClass::HelperOff
                        && !(exec_faithful && self.helper_faithful.is_full_at(src0_ir, site.0))
                    {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "permlane helper lane",
                        });
                    }
                }
            } else if fi {
                let uniform = self
                    .fragment_exec_classes
                    .and_then(|c| c.helper_uniform(src0_ir))
                    .filter(|k| match k {
                        HelperUniform::Const(_) => true,
                        HelperUniform::Value(val) => defined.contains(val),
                    });
                if let Some(k) = uniform {
                    let unlaunched_matches = match self.unlaunched_masks.unlaunched_state(src0_ir) {
                        UnlaunchedUniformState::Top | UnlaunchedUniformState::Unwritten => true,
                        UnlaunchedUniformState::Uniform(uk) if uk == k => true,
                        UnlaunchedUniformState::Uniform(_) | UnlaunchedUniformState::Conflict => {
                            if self.helper_lane_policy == HelperLanePolicy::Strict {
                                return Err(ShaderError::Unsupported {
                                    offset,
                                    what: "permlane unlaunched lane",
                                });
                            }
                            false
                        }
                    };
                    partial_exists = self.unlaunched_masks.partial_active.is_some();
                    if unlaunched_matches {
                        uniform_fallback = Some(k);
                    }
                } else if self.helper_lane_policy == HelperLanePolicy::Strict {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "permlane helper lane",
                    });
                } else {
                    partial_exists = self.unlaunched_masks.partial_active.is_some();
                }
            }
        } else if fi && partial_exists {
            match self.unlaunched_masks.unlaunched_state(src0_ir) {
                UnlaunchedUniformState::Uniform(k) => {
                    let dom_ok = match k {
                        HelperUniform::Const(_) => true,
                        HelperUniform::Value(val) => defined.contains(&val),
                    };
                    if dom_ok {
                        uniform_fallback = Some(k);
                    } else if self.helper_lane_policy == HelperLanePolicy::Strict {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "permlane unlaunched lane",
                        });
                    }
                }
                UnlaunchedUniformState::Unwritten | UnlaunchedUniformState::Top => {}
                UnlaunchedUniformState::Conflict => {
                    if self.helper_lane_policy == HelperLanePolicy::Strict {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "permlane unlaunched lane",
                        });
                    }
                }
            }
        }

        if !defined.contains(&src0_ir) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "shuffle source is not defined",
            });
        }
        if self.ty(src0_ir) == Ty::Bool {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask read",
            });
        }
        let src0_id = self.slot(src0_ir, offset)?;
        let src0_val = self.coerce(writer, src0_id, self.ty(src0_ir), Ty::U32);

        let result = if let Some(quad) = quad_local {
            let (shuffled, quad_valid) =
                self.quad_permlane_read(writer, defined, inst, src0_val, quad, fi, offset)?;
            if fi {
                shuffled
            } else {
                let valid = quad_valid.expect("fi=0 quad broadcast exec");
                let fallback = if bound_ctrl {
                    self.zero
                } else {
                    self.permlane_old_dst_fallback(writer, defined, inst, dst_reg)?
                };
                self.select(writer, self.u32_type, valid, shuffled, fallback)
            }
        } else {
            let mut read_selector = |s: Operand| -> Result<u32, ShaderError> {
                if matches!(s, Operand::Vector { .. }) {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "permlane selector",
                    });
                }
                if matches!(s, Operand::Scalar { code, .. } if code == crate::gfx10::NULL) {
                    return Ok(self.zero);
                }
                self.operand(writer, defined, s, Ty::U32, inst)
            };
            let s1_val = read_selector(v.src[1])?;
            let s2_val = read_selector(v.src[2])?;

            let scope = self.subgroup_scope(offset)?;
            let lane = self.subgroup_lane_id(writer, offset)?;
            let two = self.constant(Ty::U32, 2, offset)?;
            let seven = self.constant(Ty::U32, 7, offset)?;
            let eight = self.constant(Ty::U32, 8, offset)?;
            let fifteen = self.constant(Ty::U32, 15, offset)?;
            let row_mask = self.constant(Ty::U32, 0xFFFF_FFF0, offset)?;

            let lane_in_row = self.binary(writer, OP_BITWISE_AND, lane, fifteen);
            let row_base = self.binary(writer, OP_BITWISE_AND, lane, row_mask);
            let src_row_base = if name == "v_permlanex16_b32" {
                let sixteen = self.constant(Ty::U32, 16, offset)?;
                self.binary(writer, OP_BITWISE_XOR, row_base, sixteen)
            } else {
                row_base
            };
            let hi_bit = self.binary(writer, OP_BITWISE_AND, lane_in_row, eight);
            let hi_half = self.compare(writer, OP_I_NOT_EQUAL, hi_bit, self.zero);
            let sel_word = self.select(writer, self.u32_type, hi_half, s2_val, s1_val);
            let nibble_idx = self.binary(writer, OP_BITWISE_AND, lane_in_row, seven);
            let shift = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, nibble_idx, two);
            let shifted = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, sel_word, shift);
            let sel = self.binary(writer, OP_BITWISE_AND, shifted, fifteen);
            let src_lane = self.binary(writer, OP_BITWISE_OR, src_row_base, sel);

            let shuffled = writer.id();
            writer.op(
                OP_GROUP_NON_UNIFORM_SHUFFLE,
                &[self.u32_type, shuffled, scope, src0_val, src_lane],
            );

            if fi {
                if partial_exists {
                    let exists_mask = self.ballot(writer, self.true_id, offset)?;
                    let exists = writer.id();
                    writer.op(
                        OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT,
                        &[self.bool_type, exists, scope, exists_mask, src_lane],
                    );
                    let fallback = match uniform_fallback {
                        None => self.zero,
                        Some(HelperUniform::Const(bits)) => self.constant(Ty::U32, bits, offset)?,
                        Some(HelperUniform::Value(val)) => {
                            let id = self.slot(val, offset)?;
                            self.coerce(writer, id, self.ty(val), Ty::U32)
                        }
                    };
                    self.select(writer, self.u32_type, exists, shuffled, fallback)
                } else {
                    shuffled
                }
            } else {
                let exec_lane = self.dpp_exec_lane(writer, defined, inst)?;
                let mask = self.ballot(writer, exec_lane, offset)?;
                let valid = writer.id();
                writer.op(
                    OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT,
                    &[self.bool_type, valid, scope, mask, src_lane],
                );
                let fallback = if bound_ctrl {
                    self.zero
                } else {
                    self.permlane_old_dst_fallback(writer, defined, inst, dst_reg)?
                };
                self.select(writer, self.u32_type, valid, shuffled, fallback)
            }
        };

        let dst_ty = self.ty(dst_value);
        let dst = self.slot(dst_value, offset)?;
        if !self.uses_exec {
            self.put(writer, dst, result, Ty::U32, dst_ty);
        }
        let coerced = if self.uses_exec {
            self.coerce(writer, result, Ty::U32, dst_ty)
        } else {
            dst
        };
        self.finish_vector(writer, defined, inst, dst_value, coerced, dst_ty)
    }

    fn is_unwritten_entry_vgpr(&self, value: Value) -> bool {
        self.program
            .inputs
            .iter()
            .any(|(reg, v)| *v == value && matches!(reg, Reg::V(_)))
            && !self.thread_ids.iter().any(|(id, _)| *id == value)
            && !self.group_ids.iter().any(|(id, _)| *id == value)
            && !self.graphics.defined_vgprs.contains(&value)
    }

    fn permlane_old_dst_fallback(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        dst_reg: u8,
    ) -> Result<u32, ShaderError> {
        if self.helper_lane_policy == HelperLanePolicy::Approximate
            && self.keeps_old
            && inst
                .read(Reg::V(dst_reg))
                .is_some_and(|old| self.is_unwritten_entry_vgpr(old))
        {
            return Ok(self.zero);
        }
        self.old_dst(writer, defined, inst, dst_reg)
    }
}

pub(in crate::spirv) fn is_permlane(name: &str) -> bool {
    matches!(name, "v_permlane16_b32" | "v_permlanex16_b32")
}

pub(in crate::spirv) fn permlane_keeps_old(inst: &Inst) -> bool {
    is_permlane(inst.name()) && matches!(&inst.fields, Fields::Valu(v) if (v.opsel & 3) == 0)
}

/// A DPP16 control word's form (RFC 0007 section 3.2). Every other 9-bit
/// control is unknown and refused, never defaulted to a permutation.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Dpp16 {
    /// `quad_perm:[a,b,c,d]`: the eight bits are four 2-bit selectors.
    Quad(u32),
    Shl(u32),
    Shr(u32),
    Ror(u32),
    Mirror,
    HalfMirror,
    Share(u32),
    Xmask(u32),
}

fn dpp16(ctrl: u16) -> Option<Dpp16> {
    match ctrl {
        0x000..=0x0FF => Some(Dpp16::Quad(u32::from(ctrl))),
        0x101..=0x10F => Some(Dpp16::Shl(u32::from(ctrl & 0xF))),
        0x111..=0x11F => Some(Dpp16::Shr(u32::from(ctrl & 0xF))),
        0x121..=0x12F => Some(Dpp16::Ror(u32::from(ctrl & 0xF))),
        0x140 => Some(Dpp16::Mirror),
        0x141 => Some(Dpp16::HalfMirror),
        0x150..=0x15F => Some(Dpp16::Share(u32::from(ctrl & 0xF))),
        0x160..=0x16F => Some(Dpp16::Xmask(u32::from(ctrl & 0xF))),
        _ => None,
    }
}

/// The DPP base ops of RFC 0007 section 6.7. The list is a table: adding an
/// opcode means adding it here and reusing its plain arm.
#[derive(Clone, Copy)]
pub(crate) enum DppBase {
    Mov,
    Alu(AluSpec),
    Half(crate::spirv::half::HalfOp),
    Cndmask,
    Fmac,
    Mac,
}

pub(crate) fn dpp_base(name: &str) -> Option<DppBase> {
    match name {
        "v_mov_b32" => Some(DppBase::Mov),
        "v_cndmask_b32" => Some(DppBase::Cndmask),
        "v_fmac_f32" => Some(DppBase::Fmac),
        "v_mac_f32" => Some(DppBase::Mac),
        // All VOP1/VOP2 non-literal alu_spec ops (excludes VOP3-only ops,
        // literal-taking *mk/*ak ops, legacy GCN aliases, and scalar s_* ops).
        "v_add_f32"
        | "v_sub_f32"
        | "v_subrev_f32"
        | "v_mul_legacy_f32"
        | "v_mul_f32"
        | "v_mul_i32_i24"
        | "v_mul_u32_u24"
        | "v_min_f32"
        | "v_max_f32"
        | "v_min_i32"
        | "v_max_i32"
        | "v_min_u32"
        | "v_max_u32"
        | "v_lshrrev_b32"
        | "v_ashrrev_i32"
        | "v_lshlrev_b32"
        | "v_and_b32"
        | "v_or_b32"
        | "v_xor_b32"
        | "v_xnor_b32"
        | "v_add_nc_u32"
        | "v_sub_nc_u32"
        | "v_subrev_nc_u32"
        | "v_cvt_pkrtz_f16_f32"
        | "v_cvt_f32_i32"
        | "v_cvt_f32_u32"
        | "v_cvt_u32_f32"
        | "v_cvt_i32_f32"
        | "v_cvt_f16_f32"
        | "v_cvt_f32_f16"
        | "v_cvt_rpi_i32_f32"
        | "v_cvt_flr_i32_f32"
        | "v_cvt_f32_ubyte0"
        | "v_cvt_f32_ubyte1"
        | "v_cvt_f32_ubyte2"
        | "v_cvt_f32_ubyte3"
        | "v_fract_f32"
        | "v_trunc_f32"
        | "v_ceil_f32"
        | "v_rndne_f32"
        | "v_floor_f32"
        | "v_exp_f32"
        | "v_log_f32"
        | "v_rcp_f32"
        | "v_rcp_iflag_f32"
        | "v_rsq_f32"
        | "v_sqrt_f32"
        | "v_sin_f32"
        | "v_cos_f32"
        | "v_not_b32"
        | "v_bfrev_b32"
        | "v_ffbh_u32"
        | "v_ffbl_b32"
        | "v_ffbh_i32"
        | "v_frexp_exp_i32_f32"
        | "v_frexp_mant_f32" => alu_spec(name).map(DppBase::Alu),
        _ => crate::spirv::half::half_op(name)
            .filter(|&op| crate::spirv::half::half_dpp_float_srcs(op).is_some())
            .map(DppBase::Half),
    }
}

fn dpp_fi(dpp: Dpp) -> bool {
    match dpp {
        Dpp::Row { fi, .. } | Dpp::Lanes { fi, .. } => fi,
    }
}

fn dpp_bound_ctrl(dpp: Dpp) -> bool {
    match dpp {
        Dpp::Row { bound_ctrl, .. } => bound_ctrl,
        // DPP8 has no `bound_ctrl` field: a failed fetch keeps the old
        // destination, as the hardware's `fi`-only form does.
        Dpp::Lanes { .. } => false,
    }
}

/// The reference source lane and in-bounds flag for a DPP16 control, used by
/// the unit tests to pin the table for every lane (RFC 0007 section 6.2).
#[cfg(test)]
pub(crate) fn dpp16_source(ctrl: u16, lane: u32) -> Option<(u32, bool)> {
    let row = lane & !15;
    let in_row = lane & 15;
    Some(match dpp16(ctrl)? {
        Dpp16::Quad(ctrl) => ((lane & !3) | ((ctrl >> (2 * (lane & 3))) & 3), true),
        Dpp16::Shl(n) => (row | ((in_row + n) & 15), in_row + n < 16),
        Dpp16::Shr(n) => (row | (in_row.wrapping_sub(n) & 15), in_row >= n),
        Dpp16::Ror(n) => (row | (in_row.wrapping_sub(n) & 15), true),
        Dpp16::Mirror => (row | (in_row ^ 15), true),
        Dpp16::HalfMirror => (row | (in_row ^ 7), true),
        Dpp16::Share(n) => (row | n, true),
        Dpp16::Xmask(n) => (row | (in_row ^ n), true),
    })
}

/// The reference DPP8 source lane: eight groups of eight (RFC 0007 section
/// 6.2).
#[cfg(test)]
pub(crate) fn dpp8_source(sel: u32, lane: u32) -> u32 {
    (lane & !7) | ((sel >> (3 * (lane & 7))) & 7)
}

pub(super) fn combine_exec_classes(a: ExecClass, b: ExecClass) -> ExecClass {
    match (a, b) {
        (ExecClass::HelperOff, ExecClass::HelperOff) => ExecClass::HelperOff,
        (ExecClass::WqmWide, ExecClass::WqmWide) => ExecClass::WqmWide,
        _ => ExecClass::Unsafe,
    }
}

pub(super) fn mask_scc_exec_class(
    inst: &Inst,
    wave64: bool,
    classes: &FragmentExecClasses,
) -> ExecClass {
    if matches!(inst.name(), "s_wqm_b32" | "s_wqm_b64") {
        let sources = operands(inst);
        return match sources.first().copied() {
            Some(Operand::Const(128)) => ExecClass::HelperOff,
            Some(Operand::Scalar { code, dwords }) => {
                let Some(lo) = inst.read(Reg::S(code)) else {
                    return ExecClass::Unsafe;
                };
                let lo_class = classes.class_of(lo);
                if wave64 && dwords == 2 {
                    let Some(hi) = code.checked_add(1).and_then(|c| inst.read(Reg::S(c))) else {
                        return ExecClass::Unsafe;
                    };
                    combine_exec_classes(lo_class, classes.class_of(hi))
                } else {
                    lo_class
                }
            }
            Some(Operand::Const(code @ (251 | 252))) => {
                let reg = if code == 251 {
                    crate::ir::VCC
                } else {
                    crate::ir::EXEC
                };
                let Some(lo) = inst.read(Reg::S(reg)) else {
                    return ExecClass::Unsafe;
                };
                let lo_class = classes.class_of(lo);
                if wave64 {
                    let Some(hi) = inst.read(Reg::S(reg + 1)) else {
                        return ExecClass::Unsafe;
                    };
                    combine_exec_classes(lo_class, classes.class_of(hi))
                } else {
                    lo_class
                }
            }
            _ => ExecClass::Unsafe,
        };
    }
    let is_saveexec = is_exec_write_form(inst.name());
    let is_b32_mask = is_exec_write_b32(inst.name())
        || (!wave64 && (inst.name().ends_with("_b32") || inst.name() == "s_ashr_i32"));
    let needed = if wave64 && !is_b32_mask { 2 } else { 1 };
    let mut acc: Option<ExecClass> = None;
    for &(_, val) in inst
        .writes
        .iter()
        .filter(|(reg, _)| *reg != Reg::Scc && (!is_saveexec || is_exec_reg(*reg)))
        .take(needed)
    {
        let cls = classes.class_of(val);
        acc = Some(match acc {
            None => cls,
            Some(prev) => combine_exec_classes(prev, cls),
        });
    }
    acc.unwrap_or(ExecClass::Unsafe)
}

impl StageEmit<'_> {
    pub(super) fn wave_reduce_step(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
    ) -> Result<bool, ShaderError> {
        let Some(region) = self.wave_reduce.region_at(site.0, site.1) else {
            return Ok(false);
        };
        if !self.wave_reduce.is_emit_site(region, site.0, site.1) {
            return Ok(true);
        }
        let offset = inst.machine.offset;

        let pair_to_bool =
            |writer: &mut Writer, lo: Value, hi: Option<Value>| -> Result<u32, ShaderError> {
                if !defined.contains(&lo) || self.ty(lo) != Ty::Bool || self.mask_high.contains(&lo)
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "wave reduce mask",
                    });
                }
                let lo_id = self.coerce(writer, self.slot(lo, offset)?, Ty::Bool, Ty::Bool);
                if !self.program.wave64 {
                    if hi.is_some() {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "wave reduce mask",
                        });
                    }
                    return Ok(lo_id);
                }
                let Some(hi_val) = hi else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "wave reduce mask",
                    });
                };
                if !defined.contains(&hi_val)
                    || self.ty(hi_val) != Ty::Bool
                    || self.wqm.pair_hi.get(&lo) != Some(&hi_val)
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "wave reduce mask",
                    });
                }
                if !self.split_wave64_exec {
                    return Ok(lo_id);
                }
                let hi_id = self.coerce(writer, self.slot(hi_val, offset)?, Ty::Bool, Ty::Bool);
                if hi_id == lo_id {
                    return Ok(lo_id);
                }
                let lane = self.subgroup_lane_id(writer, offset)?;
                let thirty_two = self.constant(Ty::U32, 32, offset)?;
                let is_hi = writer.id();
                writer.op(
                    OP_U_GREATER_THAN_EQUAL,
                    &[self.bool_type, is_hi, lane, thirty_two],
                );
                Ok(self.select(writer, self.bool_type, is_hi, hi_id, lo_id))
            };

        let emit_scalar_op =
            |writer: &mut Writer, op: crate::spirv::wave_reduce::ReduceOp, a: u32, b: u32| -> u32 {
                use crate::spirv::wave_reduce::ReduceOp;
                match op {
                    ReduceOp::BitwiseOr => self.binary(writer, OP_BITWISE_OR, a, b),
                    ReduceOp::BitwiseAnd => self.binary(writer, OP_BITWISE_AND, a, b),
                    ReduceOp::UMin | ReduceOp::SMin | ReduceOp::UMax | ReduceOp::SMax => {
                        let glsl_op = match op {
                            ReduceOp::UMin => GLSL_U_MIN,
                            ReduceOp::SMin => 39,
                            ReduceOp::UMax => 41,
                            ReduceOp::SMax => 42,
                            _ => unreachable!(),
                        };
                        let dst = writer.id();
                        writer.op(OP_EXT_INST, &[self.u32_type, dst, self.glsl, glsl_op, a, b]);
                        dst
                    }
                }
            };

        let quad_swap_reduce = |writer: &mut Writer,
                                op: crate::spirv::wave_reduce::ReduceOp,
                                x: u32,
                                scope: u32,
                                zero: u32,
                                one: u32|
         -> u32 {
            let x_h = writer.id();
            writer.op(
                OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                &[self.u32_type, x_h, scope, x, zero],
            );
            let x_q0 = emit_scalar_op(writer, op, x, x_h);
            let x_v = writer.id();
            writer.op(
                OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                &[self.u32_type, x_v, scope, x_q0, one],
            );
            emit_scalar_op(writer, op, x_q0, x_v)
        };

        let mut active_bool = pair_to_bool(writer, region.active_mask_lo, region.active_mask_hi)?;
        if let Some((and_lo, and_hi)) = region.active_mask_and {
            let and_bool = pair_to_bool(writer, and_lo, and_hi)?;
            if and_bool != active_bool {
                let combined = writer.id();
                writer.op(
                    OP_LOGICAL_AND,
                    &[self.bool_type, combined, active_bool, and_bool],
                );
                active_bool = combined;
            }
        }
        let vx_u32 = match region.input {
            crate::spirv::wave_reduce::ReduceInput::Const(c) => {
                self.constant(Ty::U32, c, offset)?
            }
            crate::spirv::wave_reduce::ReduceInput::Vgpr(v)
            | crate::spirv::wave_reduce::ReduceInput::Sgpr(v) => {
                let in_ty = self.ty(v);
                if !defined.contains(&v)
                    || in_ty == Ty::Bool
                    || self.mask_high.contains(&v)
                    || self.root_ptrs.contains_key(&v)
                    || self.vgpr_lane_ptrs.contains_key(&v)
                {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "wave reduce input",
                    });
                }
                let id = self.slot(v, offset)?;
                self.coerce(writer, id, in_ty, Ty::U32)
            }
        };
        let id_u32 = self.constant(Ty::U32, region.op.identity(), offset)?;
        let val = self.select(writer, self.u32_type, active_bool, vx_u32, id_u32);
        let scope = self.constant(Ty::U32, SCOPE_SUBGROUP, offset)?;
        let zero = self.constant(Ty::U32, 0, offset)?;
        let one = self.constant(Ty::U32, 1, offset)?;

        const MEMORY_OPERAND_VOLATILE: u32 = 0x0001;
        let helper_var = self.helper_invocation.ok_or(ShaderError::Unsupported {
            offset,
            what: "wave reduce helper invocation",
        })?;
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

        let r = match region.case {
            crate::spirv::wave_reduce::ReductionCase::CoveredOnlyA1 => {
                let r = writer.id();
                writer.op(
                    region.op.spirv_opcode(),
                    &[self.u32_type, r, scope, GROUP_OP_REDUCE, val],
                );
                r
            }
            crate::spirv::wave_reduce::ReductionCase::QuadPreReduceA2 => {
                let qall = quad_swap_reduce(writer, region.op, val, scope, zero, one);
                // Mask helper invocations back to the op's neutral identity after
                // quad pre-reduction so all-helper dummy quads launched on multi-quad
                // subgroups (e.g. 4x2 raster blocks) contribute zero noise.
                let qall_covered = self.select(writer, self.u32_type, is_helper, id_u32, qall);
                let r = writer.id();
                writer.op(
                    region.op.spirv_opcode(),
                    &[self.u32_type, r, scope, GROUP_OP_REDUCE, qall_covered],
                );
                r
            }
        };
        let r_safe = self.select(writer, self.u32_type, is_helper, id_u32, r);
        let r_all = quad_swap_reduce(writer, region.op, r_safe, scope, zero, one);

        for &v_out in region.live_out_vgprs.iter().chain(&region.live_out_sgprs) {
            let dst_ty = self.ty(v_out);
            if dst_ty == Ty::Bool
                || self.mask_high.contains(&v_out)
                || self.root_ptrs.contains_key(&v_out)
                || self.vgpr_lane_ptrs.contains_key(&v_out)
            {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "wave reduce live out",
                });
            }
            let coerced = self.coerce(writer, r_all, Ty::U32, dst_ty);
            let dst = self.slot(v_out, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.type_id(dst_ty), dst, coerced]);
            defined.insert(v_out);
        }

        for &v_dead in &region.dead_temp_vgprs {
            let dst_ty = self.ty(v_dead);
            if dst_ty == Ty::Bool
                || self.mask_high.contains(&v_dead)
                || self.root_ptrs.contains_key(&v_dead)
                || self.vgpr_lane_ptrs.contains_key(&v_dead)
            {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "wave reduce dead temp",
                });
            }
            let dummy_id = self.coerce(writer, zero, Ty::U32, dst_ty);
            let dst = self.slot(v_dead, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.type_id(dst_ty), dst, dummy_id]);
            defined.insert(v_dead);
        }

        if !defined.contains(&region.active_exec_lo)
            || self.ty(region.active_exec_lo) != Ty::Bool
            || self.mask_high.contains(&region.active_exec_lo)
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "wave reduce exec mask",
            });
        }
        let exec_lo_id = self.coerce(
            writer,
            self.slot(region.active_exec_lo, offset)?,
            Ty::Bool,
            Ty::Bool,
        );
        let exec_hi_id = if self.program.wave64 {
            let Some(hi) = region.active_exec_hi else {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "wave reduce exec mask",
                });
            };
            if !defined.contains(&hi)
                || self.ty(hi) != Ty::Bool
                || self.wqm.pair_hi.get(&region.active_exec_lo) != Some(&hi)
            {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "wave reduce exec mask",
                });
            }
            if self.split_wave64_exec {
                self.coerce(writer, self.slot(hi, offset)?, Ty::Bool, Ty::Bool)
            } else {
                exec_lo_id
            }
        } else {
            if region.active_exec_hi.is_some() {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "wave reduce exec mask",
                });
            }
            exec_lo_id
        };
        for &(is_hi, dst_val) in region
            .exit_exec_writes
            .iter()
            .chain(&region.saved_live_out_writes)
        {
            if self.ty(dst_val) != Ty::Bool || (!is_hi && self.mask_high.contains(&dst_val)) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "wave reduce exec write",
                });
            }
            let src_id = if self.split_wave64_exec && is_hi {
                exec_hi_id
            } else {
                exec_lo_id
            };
            let dst = self.slot(dst_val, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.bool_type, dst, src_id]);
            defined.insert(dst_val);
        }

        Ok(true)
    }
}
