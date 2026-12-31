//! Wave lane reads/writes, `v_mbcnt`, and DS wave shuffle/swizzle/bpermute lowering.
use super::*;

/// Static call-site count threshold for outlining non-quad
/// `v_readfirstlane_b32` helpers.
pub(in crate::spirv::emit_stage) const RFL_STANDARD_OUTLINE_THRESHOLD: usize = 3;

/// Static call-site count threshold for outlining quad-broadcast
/// `v_readfirstlane_b32` helpers (`HelperOffQuad` / `QuadSafeWqm`).
pub(in crate::spirv::emit_stage) const RFL_QUAD_OUTLINE_THRESHOLD: usize = 2;

/// Outlined `v_readfirstlane_b32` helper functions `(function_id, fn_type_id)`,
/// populated only when the matching variant meets its outlining threshold.
#[derive(Clone, Copy, Default)]
pub(in crate::spirv::emit_stage) struct ReadfirstlaneHelpers {
    /// `fn(value: u32, lane_active: bool) -> u32`
    pub(in crate::spirv::emit_stage) standard: Option<(u32, u32)>,
    /// `fn(value: u32) -> u32` (loads `!HelperInvocation`)
    pub(in crate::spirv::emit_stage) helper_off_no_exec: Option<(u32, u32)>,
    /// `fn(value: u32, lane_active: bool) -> u32` (`HelperOffQuad`)
    pub(in crate::spirv::emit_stage) helper_off_quad: Option<(u32, u32)>,
    /// `fn(value: u32) -> u32` (`HelperOffQuad`, loads `!HelperInvocation`)
    pub(in crate::spirv::emit_stage) helper_off_quad_no_exec: Option<(u32, u32)>,
    /// `fn(value: u32, lane_active: bool) -> u32` (`QuadSafeWqm`)
    pub(in crate::spirv::emit_stage) quad_safe_wqm: Option<(u32, u32)>,
}

impl StageEmit<'_> {
    fn emit_first_active_lane_from_bool(
        &self,
        writer: &mut Writer,
        lane: u32,
        offset: usize,
    ) -> Result<(u32, u32), ShaderError> {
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
        let nonzero = self.subgroup_any(writer, lane, offset)?;
        let selected = writer.id();
        writer.op(
            OP_SELECT,
            &[self.u32_type, selected, nonzero, first, self.zero],
        );
        Ok((selected, nonzero))
    }

    fn emit_readfirstlane_standard_body(
        &self,
        writer: &mut Writer,
        value: u32,
        lane_active: u32,
        offset: usize,
    ) -> Result<(u32, u32), ShaderError> {
        let (lane, nonzero) = self.emit_first_active_lane_from_bool(writer, lane_active, offset)?;
        let scope = self.subgroup_scope(offset)?;
        let id = writer.id();
        writer.op(
            OP_GROUP_NON_UNIFORM_BROADCAST,
            &[self.u32_type, id, scope, value, lane],
        );
        Ok((id, nonzero))
    }

    pub(in crate::spirv::emit_stage) fn emit_readfirstlane_helpers(
        &self,
        writer: &mut Writer,
    ) -> Result<(), ShaderError> {
        let helpers = self.rfl_helpers;
        let small = self.helper_fn_control(HelperClass::SmallBranchless);
        let heavy = self.helper_fn_control(HelperClass::Heavy);

        if let Some((fn_id, fn_type)) = helpers.standard {
            writer.op(OP_FUNCTION, &[self.u32_type, fn_id, small, fn_type]);
            let value_param = writer.id();
            writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, value_param]);
            let lane_param = writer.id();
            writer.op(OP_FUNCTION_PARAMETER, &[self.bool_type, lane_param]);
            let entry = writer.id();
            writer.op(OP_LABEL, &[entry]);
            let (res, _) =
                self.emit_readfirstlane_standard_body(writer, value_param, lane_param, 0)?;
            writer.op(OP_RETURN_VALUE, &[res]);
            writer.op(OP_FUNCTION_END, &[]);
        }
        if let Some((fn_id, fn_type)) = helpers.helper_off_no_exec {
            writer.op(OP_FUNCTION, &[self.u32_type, fn_id, small, fn_type]);
            let value_param = writer.id();
            writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, value_param]);
            let entry = writer.id();
            writer.op(OP_LABEL, &[entry]);
            let not_helper =
                self.not_helper_invocation(writer, 0, "fragment readfirstlane helper invocation")?;
            let (res, _) =
                self.emit_readfirstlane_standard_body(writer, value_param, not_helper, 0)?;
            writer.op(OP_RETURN_VALUE, &[res]);
            writer.op(OP_FUNCTION_END, &[]);
        }
        if let Some((fn_id, fn_type)) = helpers.helper_off_quad {
            writer.op(OP_FUNCTION, &[self.u32_type, fn_id, heavy, fn_type]);
            let value_param = writer.id();
            writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, value_param]);
            let lane_param = writer.id();
            writer.op(OP_FUNCTION_PARAMETER, &[self.bool_type, lane_param]);
            let entry = writer.id();
            writer.op(OP_LABEL, &[entry]);
            let (bcast, _) =
                self.emit_readfirstlane_standard_body(writer, value_param, lane_param, 0)?;
            let res = self.propagate_covered_to_quad(writer, bcast, 0)?;
            writer.op(OP_RETURN_VALUE, &[res]);
            writer.op(OP_FUNCTION_END, &[]);
        }
        if let Some((fn_id, fn_type)) = helpers.helper_off_quad_no_exec {
            writer.op(OP_FUNCTION, &[self.u32_type, fn_id, heavy, fn_type]);
            let value_param = writer.id();
            writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, value_param]);
            let entry = writer.id();
            writer.op(OP_LABEL, &[entry]);
            let not_helper =
                self.not_helper_invocation(writer, 0, "fragment readfirstlane helper invocation")?;
            let (bcast, _) =
                self.emit_readfirstlane_standard_body(writer, value_param, not_helper, 0)?;
            let res = self.propagate_covered_to_quad(writer, bcast, 0)?;
            writer.op(OP_RETURN_VALUE, &[res]);
            writer.op(OP_FUNCTION_END, &[]);
        }
        if let Some((fn_id, fn_type)) = helpers.quad_safe_wqm {
            writer.op(OP_FUNCTION, &[self.u32_type, fn_id, heavy, fn_type]);
            let value_param = writer.id();
            writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, value_param]);
            let lane_param = writer.id();
            writer.op(OP_FUNCTION_PARAMETER, &[self.bool_type, lane_param]);
            let entry = writer.id();
            writer.op(OP_LABEL, &[entry]);
            let res = self.quad_broadcast_from_covered_inner(writer, lane_param, value_param, 0)?;
            writer.op(OP_RETURN_VALUE, &[res]);
            writer.op(OP_FUNCTION_END, &[]);
        }
        Ok(())
    }

    /// The lane index of the first active invocation, for `v_readfirstlane`.
    /// With no modelled mask every non-fragment lane is active (lane 0), while
    /// fragment `HelperOff` ballots `!HelperInvocation`; otherwise the EXEC
    /// ballot's lowest set bit. The ISA reads the first active lane, not literal
    /// lane 0, and a narrowed wave must agree.
    fn first_active_lane_with_nonzero(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        mode: ReadfirstlaneMode,
    ) -> Result<(u32, Option<u32>), ShaderError> {
        let is_fragment_helper_off = matches!(
            mode,
            ReadfirstlaneMode::HelperOffNoQuad | ReadfirstlaneMode::HelperOffQuad
        );
        if !self.uses_exec && !is_fragment_helper_off {
            return Ok((self.zero, None));
        }
        let offset = inst.machine.offset;
        let lane = if !self.uses_exec {
            self.not_helper_invocation(writer, offset, "fragment readfirstlane helper invocation")?
        } else {
            self.exec_lane_bool(writer, defined, inst)?
        };
        let (selected, nonzero) = self.emit_first_active_lane_from_bool(writer, lane, offset)?;
        Ok((selected, Some(nonzero)))
    }

    fn first_active_lane(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        mode: ReadfirstlaneMode,
    ) -> Result<u32, ShaderError> {
        Ok(self
            .first_active_lane_with_nonzero(writer, defined, inst, mode)?
            .0)
    }

    /// Quad-safe WQM `v_readfirstlane_b32`: extracts each active quad's first
    /// active lane value onto all 4 lanes of that quad (including its covered
    /// lane) via `OpGroupNonUniformQuadBroadcast`, then ballots quad activity
    /// so `OpGroupNonUniformBroadcast` always reads from a covered invocation
    /// even when only helper invocations remain active in `EXEC`.
    fn quad_broadcast_from_covered_inner(
        &self,
        writer: &mut Writer,
        lane_active: u32,
        value: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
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

        let (selected_lane, _) = self.emit_first_active_lane_from_bool(writer, q_active, offset)?;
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
            self.copy_value(writer, value, result, Ty::U32, offset)?;
            defined.insert(value);
            wrote = true;
        }
        if wrote || is_null_dst(inst) {
            Ok(())
        } else {
            Err(ShaderError::Unsupported {
                offset,
                what: inst.name(),
            })
        }
    }

    pub(in crate::spirv::emit_stage) fn wave_readfirstlane(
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
        let guarded_zero = self.pc_rel.is_guarded_rfl(site);
        if guarded_zero && (!matches!(mode, ReadfirstlaneMode::Standard) || !self.uses_exec) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "pc pointer read as data",
            });
        }
        let value = self.operand(writer, defined, source, Ty::U32, inst)?;
        let broadcast = match mode {
            ReadfirstlaneMode::QuadSafeWqm => {
                let lane_active = self.exec_lane_bool(writer, defined, inst)?;
                if let Some((fn_id, _)) = self.rfl_helpers.quad_safe_wqm {
                    let id = writer.id();
                    writer.op(
                        OP_FUNCTION_CALL,
                        &[self.u32_type, id, fn_id, value, lane_active],
                    );
                    id
                } else {
                    self.quad_broadcast_from_covered_inner(writer, lane_active, value, offset)?
                }
            }
            ReadfirstlaneMode::HelperOffQuad => {
                if self.uses_exec {
                    let lane_active = self.exec_lane_bool(writer, defined, inst)?;
                    if let Some((fn_id, _)) = self.rfl_helpers.helper_off_quad {
                        let id = writer.id();
                        writer.op(
                            OP_FUNCTION_CALL,
                            &[self.u32_type, id, fn_id, value, lane_active],
                        );
                        id
                    } else {
                        let (bcast, _) = self.emit_readfirstlane_standard_body(
                            writer,
                            value,
                            lane_active,
                            offset,
                        )?;
                        self.propagate_covered_to_quad(writer, bcast, offset)?
                    }
                } else if let Some((fn_id, _)) = self.rfl_helpers.helper_off_quad_no_exec {
                    let id = writer.id();
                    writer.op(OP_FUNCTION_CALL, &[self.u32_type, id, fn_id, value]);
                    id
                } else {
                    let lane = self.first_active_lane(writer, defined, inst, mode)?;
                    let scope = self.subgroup_scope(offset)?;
                    let id = writer.id();
                    writer.op(
                        OP_GROUP_NON_UNIFORM_BROADCAST,
                        &[self.u32_type, id, scope, value, lane],
                    );
                    self.propagate_covered_to_quad(writer, id, offset)?
                }
            }
            ReadfirstlaneMode::Standard | ReadfirstlaneMode::HelperOffNoQuad => {
                let is_fragment_helper_off = matches!(mode, ReadfirstlaneMode::HelperOffNoQuad);
                if !guarded_zero && self.uses_exec {
                    let lane_active = self.exec_lane_bool(writer, defined, inst)?;
                    if let Some((fn_id, _)) = self.rfl_helpers.standard {
                        let id = writer.id();
                        writer.op(
                            OP_FUNCTION_CALL,
                            &[self.u32_type, id, fn_id, value, lane_active],
                        );
                        id
                    } else {
                        self.emit_readfirstlane_standard_body(writer, value, lane_active, offset)?
                            .0
                    }
                } else if !guarded_zero && !self.uses_exec && is_fragment_helper_off {
                    if let Some((fn_id, _)) = self.rfl_helpers.helper_off_no_exec {
                        let id = writer.id();
                        writer.op(OP_FUNCTION_CALL, &[self.u32_type, id, fn_id, value]);
                        id
                    } else {
                        let lane = self.not_helper_invocation(
                            writer,
                            offset,
                            "fragment readfirstlane helper invocation",
                        )?;
                        self.emit_readfirstlane_standard_body(writer, value, lane, offset)?
                            .0
                    }
                } else {
                    let (lane, nonzero) =
                        self.first_active_lane_with_nonzero(writer, defined, inst, mode)?;
                    let scope = self.subgroup_scope(offset)?;
                    // RFC 0006 S6b: broadcast the value of the first active lane.
                    // With full EXEC that is lane 0; under a narrowed EXEC it is
                    // the ballot's lowest set bit, which is what the ISA reads.
                    let id = writer.id();
                    writer.op(
                        OP_GROUP_NON_UNIFORM_BROADCAST,
                        &[self.u32_type, id, scope, value, lane],
                    );
                    if guarded_zero {
                        let active = nonzero.ok_or(ShaderError::Unsupported {
                            offset,
                            what: "pc pointer read as data",
                        })?;
                        let guarded = writer.id();
                        writer.op(OP_SELECT, &[self.u32_type, guarded, active, id, self.zero]);
                        guarded
                    } else {
                        id
                    }
                }
            }
        };
        self.scalar_write(writer, defined, inst, broadcast)?;
        Ok(())
    }

    pub(in crate::spirv::emit_stage) fn wave_readlane(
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
    pub(in crate::spirv::emit_stage) fn wave_writelane(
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

    pub(in crate::spirv::emit_stage) fn wave_mbcnt(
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
        if !(matches!(reg, Reg::V(_)) && self.uses_exec) {
            self.copy_value(writer, result, sum, Ty::U32, offset)?;
        }
        self.finish_vector(writer, defined, inst, result, sum, Ty::U32)?;
        Ok(())
    }

    pub(in crate::spirv::emit_stage) fn ds_wave_shuffle(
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
}
