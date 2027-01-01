//! Wave ballots, branch conditions, helper-lane guards, and subgroup lane/scope helpers.
use super::*;

impl StageEmit<'_> {
    pub(in crate::spirv::emit_stage) fn branch_condition(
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

    pub(in crate::spirv::emit_stage) fn ballot_zero_test_with_class(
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
        self.subgroup_any(writer, lane, offset)
    }

    /// 4-op quad-OR of `lane` across all 4 lanes of the quad.
    pub(in crate::spirv::emit_stage) fn quad_any(
        &self,
        writer: &mut Writer,
        lane: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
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
    pub(in crate::spirv::emit_stage) fn check_fragment_helper_off(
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
    pub(in crate::spirv::emit_stage) fn not_helper_invocation(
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

    /// Per-lane boolean passed to a data ballot: masks `lane` with
    /// `!HelperInvocation` (`BuiltIn HelperInvocation` + `Volatile`) in
    /// `Stage::Fragment` so data ballots/votes exclude helper lanes on every
    /// Vulkan 1.3 driver.
    pub(in crate::spirv::emit_stage) fn ballot_data_lane(
        &self,
        writer: &mut Writer,
        lane: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        if self.stage == Stage::Fragment {
            let not_helper =
                self.not_helper_invocation(writer, offset, "helper lane mask ballot")?;
            Ok(self.logical_and(writer, lane, not_helper))
        } else {
            Ok(lane)
        }
    }

    /// Mask `lane` with `!HelperInvocation` (`BuiltIn HelperInvocation` +
    /// `Volatile`) in `Stage::Fragment` before `OpGroupNonUniformBallot`, so
    /// integer-mask ballots exclude helper lanes on every Vulkan 1.3 driver.
    pub(in crate::spirv::emit_stage) fn ballot_data_mask(
        &self,
        writer: &mut Writer,
        lane: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let effective = self.ballot_data_lane(writer, lane, offset)?;
        self.ballot(writer, effective, offset)
    }

    /// `%nz = (mask[0] | mask[1]) != 0` for one subgroup ballot of `lane`
    /// representing `(exec_lo, exec_hi)`. In `Stage::Fragment`, masks that are
    /// neither `HelperOff` nor `WqmWide` first OR across the 4 lanes of each
    /// quad (`quad_any`) so helper lanes inside a covered quad keep their
    /// reads even when drivers exclude never-covered helpers from ballot.
    pub(in crate::spirv::emit_stage) fn wave_any_active_for_exec(
        &self,
        writer: &mut Writer,
        exec_lo: Option<Value>,
        exec_hi: Option<Value>,
        lane: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let exec_class = match (self.fragment_exec_classes, exec_lo, exec_hi) {
            (Some(classes), Some(lo), Some(hi)) if self.program.wave64 => {
                combine_exec_classes(classes.class_of(lo), classes.class_of(hi))
            }
            (Some(classes), Some(lo), _) => classes.class_of(lo),
            _ => ExecClass::Unsafe,
        };
        self.ballot_zero_test_with_class(writer, exec_class, lane, offset)
    }

    /// `%nz = OpGroupNonUniformAny(Subgroup, effective)` for one data mask.
    pub(in crate::spirv::emit_stage) fn ballot_data_zero_test(
        &self,
        writer: &mut Writer,
        lane: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let effective = self.ballot_data_lane(writer, lane, offset)?;
        self.subgroup_any(writer, effective, offset)
    }

    /// One ballot of `lane`, as its `uvec4` id.
    pub(in crate::spirv::emit_stage) fn ballot(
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
        self.ballot_preds.borrow_mut().insert(mask, lane);
        Ok(mask)
    }

    /// `OpGroupNonUniformAny` over `lane` at `Subgroup` scope.
    pub(super) fn subgroup_any(
        &self,
        writer: &mut Writer,
        lane: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let scope = self.subgroup_scope(offset)?;
        let any = writer.id();
        writer.op(
            OP_GROUP_NON_UNIFORM_ANY,
            &[self.bool_type, any, scope, lane],
        );
        Ok(any)
    }

    /// One 32-bit half of `mask` (component 0 or 1).
    pub(in crate::spirv::emit_stage) fn ballot_half(
        &self,
        writer: &mut Writer,
        mask: u32,
        half: u32,
    ) -> u32 {
        let component = writer.id();
        writer.op(
            OP_COMPOSITE_EXTRACT,
            &[self.u32_type, component, mask, half],
        );
        self.ballot_halves
            .borrow_mut()
            .insert(component, (mask, half));
        component
    }

    /// One boolean `and`, for the DPP fetch and destination decisions.
    pub(in crate::spirv::emit_stage) fn logical_and(
        &self,
        writer: &mut Writer,
        left: u32,
        right: u32,
    ) -> u32 {
        let id = writer.id();
        writer.op(OP_LOGICAL_AND, &[self.bool_type, id, left, right]);
        id
    }

    /// `%subgroup = OpConstant %uint 3`: the group scope of every wave op.
    pub(super) fn subgroup_scope(&self, offset: usize) -> Result<u32, ShaderError> {
        self.u32_constants
            .get(&SCOPE_SUBGROUP)
            .copied()
            .ok_or(ShaderError::Unsupported {
                offset,
                what: "subgroup scope",
            })
    }

    /// `SubgroupLocalInvocationId` (with any multi-wave mesh lane mask already
    /// applied), hoisted once into the entry block.
    pub(in crate::spirv::emit_stage) fn subgroup_lane_id(
        &self,
        _writer: &mut Writer,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        self.hoisted_lane_id.get().ok_or(ShaderError::Unsupported {
            offset,
            what: "subgroup lane id",
        })
    }

    /// `hoisted_lane_id & 31`, lazily scheduled to be spliced into the entry
    /// block right after `hoisted_lane_id`. Guarantees a shift count in `0..32`
    /// even when the hardware subgroup width exceeds 32.
    fn hoisted_lane_low(&self, writer: &mut Writer, offset: usize) -> Result<u32, ShaderError> {
        if let Some(id) = self.hoisted_lane_low.get() {
            return Ok(id);
        }
        let lane = self.subgroup_lane_id(writer, offset)?;
        let thirty_one = self.constant(Ty::U32, SHIFT_MASK, offset)?;
        let lane_low = writer.id();
        self.hoisted_lane_ops.borrow_mut().push((
            OP_BITWISE_AND,
            vec![self.u32_type, lane_low, lane, thirty_one],
        ));
        self.hoisted_lane_low.set(Some(lane_low));
        Ok(lane_low)
    }

    /// `1u32 << (hoisted_lane_id & 31)`, lazily scheduled into the entry block
    /// right after `hoisted_lane_id`.
    pub(in crate::spirv::emit_stage) fn lane_bit_mask(
        &self,
        writer: &mut Writer,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        if let Some(id) = self.hoisted_lane_bit_mask.get() {
            return Ok(id);
        }
        let lane_low = self.hoisted_lane_low(writer, offset)?;
        let mask = writer.id();
        self.hoisted_lane_ops.borrow_mut().push((
            OP_SHIFT_LEFT_LOGICAL,
            vec![self.u32_type, mask, self.one, lane_low],
        ));
        self.hoisted_lane_bit_mask.set(Some(mask));
        Ok(mask)
    }

    /// `hoisted_lane_id >= 32` for wave64, lazily scheduled into the entry
    /// block right after `hoisted_lane_id`.
    pub(in crate::spirv::emit_stage) fn lane_is_hi(
        &self,
        writer: &mut Writer,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        if let Some(id) = self.hoisted_lane_is_hi.get() {
            return Ok(id);
        }
        let lane = self.subgroup_lane_id(writer, offset)?;
        let thirty_two = self.constant(Ty::U32, 32, offset)?;
        let is_hi = writer.id();
        self.hoisted_lane_ops.borrow_mut().push((
            OP_U_GREATER_THAN_EQUAL,
            vec![self.bool_type, is_hi, lane, thirty_two],
        ));
        self.hoisted_lane_is_hi.set(Some(is_hi));
        Ok(is_hi)
    }

    /// `(word & lane_bit_mask) != 0` using the entry-block hoisted mask.
    pub(in crate::spirv::emit_stage) fn test_lane_bit(
        &self,
        writer: &mut Writer,
        word: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let mask = self.lane_bit_mask(writer, offset)?;
        let bit = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, bit, word, mask]);
        let result = writer.id();
        writer.op(OP_I_NOT_EQUAL, &[self.bool_type, result, bit, self.zero]);
        Ok(result)
    }
}
