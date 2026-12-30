//! DPP8/DPP16 lane shuffles, quad-local DPP reads, and DPP base-op classification.
use super::*;

impl StageEmit<'_> {
    /// S7c: one DPP instruction around its unchanged base arithmetic
    /// (RFC 0007 sections 6.1-6.4). The shuffle moves the source value; the
    /// base op then runs on `src0` (zero when the fetch failed) and the
    /// old-destination, `bound_ctrl`, row/bank and EXEC selects decide which
    /// lanes take the result.
    pub(in crate::spirv::emit_stage) fn dpp(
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
            DppBase::Fmac | DppBase::FmacLegacy | DppBase::Mac => (Ty::F32, Ty::F32),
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

        if !self.uses_exec {
            // `finish_vector` only adds the EXEC select; without a modelled
            // mask the copy is the write itself.
            self.copy_value(writer, dst_value, new, dst_ty, offset)?;
        }
        self.finish_vector(writer, defined, inst, dst_value, new, dst_ty)?;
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
    pub(super) fn quad_perm_read(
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

    pub(super) fn quad_permute_lane(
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
    pub(super) fn dpp_exec_lane(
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
            DppBase::FmacLegacy => {
                if sources.len() < 2 {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "valu dpp",
                    });
                }
                let mod_src0 = self.apply_valu_src_mods(writer, src0, 0, Ty::F32, true, inst)?;
                let right = self.valu_operand(writer, defined, 1, sources[1], Ty::F32, inst)?;
                let result = writer.id();
                self.emit_legacy_fma(writer, mod_src0, right, old, result, offset)?;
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
    FmacLegacy,
    Mac,
}

pub(crate) fn dpp_base(name: &str) -> Option<DppBase> {
    match name {
        "v_mov_b32" => Some(DppBase::Mov),
        "v_cndmask_b32" => Some(DppBase::Cndmask),
        "v_fmac_f32" => Some(DppBase::Fmac),
        "v_fmac_legacy_f32" => Some(DppBase::FmacLegacy),
        "v_mac_f32" => Some(DppBase::Mac),
        // All VOP1/VOP2 non-literal alu_spec ops (excludes VOP3-only ops,
        // literal-taking *mk/*ak ops, legacy GCN aliases, and scalar s_* ops).
        "v_add_f32"
        | "v_sub_f32"
        | "v_subrev_f32"
        | "v_mul_legacy_f32"
        | "v_mul_f32"
        | "v_mul_i32_i24"
        | "v_mul_hi_i32_i24"
        | "v_mul_u32_u24"
        | "v_mul_hi_u32_u24"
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
        | "v_frexp_mant_f32"
        | "v_sat_pk_u8_i16" => alu_spec(name).map(DppBase::Alu),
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
