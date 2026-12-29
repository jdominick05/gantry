//! Execution and WQM side-effect guards for memory instructions.
use super::*;

impl StageEmit<'_> {
    /// Whether the 64-bit `base` names anything. A base of 0 does not: D3D12
    /// reads a null root view as 0, so an access through one is skipped.
    pub(in crate::spirv::emit_stage) fn bound_base(
        &self,
        writer: &mut Writer,
        base: u32,
    ) -> Result<u32, ShaderError> {
        let &zero = self
            .u64_constants
            .get(&0)
            .ok_or(ShaderError::Malformed("null base constant missing"))?;
        let bound = writer.id();
        writer.op(OP_I_NOT_EQUAL, &[self.bool_type, bound, base, zero]);
        Ok(bound)
    }

    pub(in crate::spirv::emit_stage) fn memory_guard(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<Option<u32>, ShaderError> {
        if !self.uses_exec {
            return Ok(self
                .efem_entry_exec
                .then(|| self.entry_exec_id.get().expect("efem entry_exec")));
        }
        if self.checked_exec_guard_value(defined, inst)?.is_none() {
            return Ok(None);
        }
        Ok(Some(self.exec_lane_bool(writer, defined, inst)?))
    }

    pub(in crate::spirv::emit_stage) fn side_effect_guard(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<Option<u32>, ShaderError> {
        if !self.uses_exec {
            return Ok(self
                .efem_entry_exec
                .then(|| self.entry_exec_id.get().expect("efem entry_exec")));
        }
        let Some(value) = self.checked_exec_guard_value(defined, inst)? else {
            return Ok(None);
        };
        let offset = inst.machine.offset;
        if self.stage == Stage::Fragment {
            let atomic_returns = is_returning_atomic(inst);
            let atomic_dst = atomic_returns.then(|| returning_atomic_dst(inst)).flatten();
            return Ok(Some(self.fragment_side_effect_guard_with_dst(
                writer,
                defined,
                value,
                atomic_returns,
                atomic_dst,
                offset,
            )?));
        }
        Ok(Some(self.exec_lane_bool(writer, defined, inst)?))
    }

    fn checked_exec_guard_value(
        &self,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<Option<Value>, ShaderError> {
        if !self.uses_exec {
            return Ok(None);
        }
        let offset = inst.machine.offset;
        let value = inst
            .read(Reg::S(crate::ir::EXEC))
            .ok_or(ShaderError::Unsupported {
                offset,
                what: "exec mask",
            })?;
        if !defined.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "exec mask is not defined",
            });
        }
        if self.program.wave64 {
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
        }
        if !(memory_guard_needed(self.program, inst) || self.efem_entry_exec) {
            return Ok(None);
        }
        Ok(Some(value))
    }

    pub(in crate::spirv::emit_stage) fn fragment_side_effect_guard_id(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        exec_value: Value,
        atomic_returns: bool,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        self.fragment_side_effect_guard_with_dst(
            writer,
            defined,
            exec_value,
            atomic_returns,
            None,
            offset,
        )
    }

    pub(in crate::spirv::emit_stage) fn fragment_side_effect_guard_with_dst(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        exec_value: Value,
        atomic_returns: bool,
        atomic_dst: Option<Value>,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        if self
            .wqm
            .exec_known_zero_sites
            .contains(&(offset, exec_value))
        {
            return Ok(self.false_id);
        }
        let mut fallback_guard = || -> Result<u32, ShaderError> {
            if self.helper_lane_policy == HelperLanePolicy::Strict {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "side effect in wqm",
                });
            }
            let exec_id = self.slot(exec_value, offset)?;
            let not_helper = self.not_helper_invocation(writer, offset, "side effect in wqm")?;
            Ok(self.logical_and(writer, exec_id, not_helper))
        };
        match self.wqm.origin_of(exec_value) {
            WqmOrigin::Exact => self.slot(exec_value, offset),
            WqmOrigin::WidenedFrom(exact) => {
                if !defined.contains(&exact)
                    || (atomic_returns && !self.wqm.returning_atomic_allowed(&[exact], atomic_dst))
                {
                    return fallback_guard();
                }
                let exact_id = self.slot(exact, offset)?;
                if self.wqm.wqm_exact_root.get(&exec_value) == Some(&exact) {
                    Ok(exact_id)
                } else {
                    let exec_id = self.slot(exec_value, offset)?;
                    let guard = writer.id();
                    writer.op(OP_LOGICAL_AND, &[self.bool_type, guard, exec_id, exact_id]);
                    Ok(guard)
                }
            }
            WqmOrigin::WidenedChain(chain) => {
                let vals = chain.values();
                if vals.iter().any(|m| !defined.contains(m))
                    || (atomic_returns && !self.wqm.returning_atomic_allowed(vals, atomic_dst))
                {
                    return fallback_guard();
                }
                let mut guard = self.slot(exec_value, offset)?;
                for &m in vals {
                    let m_id = self.slot(m, offset)?;
                    let next = writer.id();
                    writer.op(OP_LOGICAL_AND, &[self.bool_type, next, guard, m_id]);
                    guard = next;
                }
                Ok(guard)
            }
            WqmOrigin::Top | WqmOrigin::Unknown => fallback_guard(),
        }
    }
}
