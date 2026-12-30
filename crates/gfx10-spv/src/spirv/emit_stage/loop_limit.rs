//! Per-entry iteration bounds for all structured compute loops
//! ([`EmitOptions::with_loop_limit`]) and optional hit telemetry
//! ([`EmitOptions::with_loop_limit_report`]).
//!
//! Each bounded loop header carries an SSA `OpPhi` counter that starts at `0`
//! on every entry from outside the loop and increments by `1` across the
//! loop's single synthetic continue block. Sequential loops and nested loops
//! therefore count independently and never accumulate toward one limit.
//!
//! When [`EmitOptions::with_bvh_loop_limit`] is also active on a traversal
//! loop:
//! - if the BVH limit is less than or equal to the general loop limit, the
//!   cumulative BVH counter already triggers at or before the general limit on
//!   every entry, so no per-entry counter is emitted for that loop;
//! - if the general loop limit is strictly tighter than the BVH limit, each
//!   counter increments once per iteration and a single branch leaves when
//!   either limit is reached.

use super::*;

/// Setup-phase plan for [`EmitOptions::with_loop_limit`].
pub(super) struct LoopLimitPlan {
    /// Per-entry iteration limit (`NonZeroU32::get()`).
    pub(super) limit: u32,
    /// By loop ordinal `0..plan.loops.len()`: whether this loop emits a
    /// per-entry `OpPhi` counter.
    pub(super) per_entry: Vec<bool>,
    /// Optional telemetry target `(lo_member, hi_member, word_offset)`.
    pub(super) report: Option<(usize, usize, u32)>,
}

/// Reserved SPIR-V ids for the single per-module telemetry report helper
/// `void loop_limit_report(u32 ordinal_plus_1)`.
#[derive(Clone, Copy)]
pub(super) struct LoopLimitReportIds {
    pub(super) function: u32,
    pub(super) function_type: u32,
    pub(super) lo_member: usize,
    pub(super) hi_member: usize,
    pub(super) word_offset: u32,
}

/// Emitter-phase ids for [`EmitOptions::with_loop_limit`].
pub(super) struct LoopLimitIds {
    pub(super) limit: u32,
    pub(super) per_entry: Vec<bool>,
    pub(super) report: Option<LoopLimitReportIds>,
}

/// Why `program` cannot take the general compute loop bound.
///
/// An invocation that passes a loop bound returns at once (`OpReturn`). In a
/// workgroup with multiple waves, another wave may already be waiting at an
/// `s_barrier` (`OpControlBarrier(Workgroup)`) and would deadlock forever, and
/// breaking out of a loop with incomplete/undefined loop-carried state is not
/// sound in general. Wave ordering ops (`ds_gws*`, `ds_ordered*`) synchronize
/// across waves/workgroups the same way.
pub(super) fn loop_bound_refusal(program: &Program) -> Option<&'static str> {
    program
        .blocks
        .iter()
        .flat_map(|block| &block.insts)
        .find_map(|inst| {
            let name = inst.name();
            if name == "s_barrier" {
                Some("loop bound with a barrier")
            } else if name.starts_with("ds_gws") || name.starts_with("ds_ordered") {
                Some("loop bound with a wave ordering operation")
            } else {
                None
            }
        })
}

/// Plan per-entry loop bounds for `plan.loops`, splitting headers and
/// registering required constants in `u32_bits` / `u64_bits`.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_loop_limit(
    program: &Program,
    stage: Stage,
    plan: &mut crate::cfg::Plan,
    options: &EmitOptions,
    bvh_loop_limit: Option<&(u32, Vec<bool>)>,
    root_mode: &RootMode<'_>,
    u32_bits: &mut Vec<u32>,
    u64_bits: &mut Vec<u64>,
) -> Result<(Option<LoopLimitPlan>, LoopBound), ShaderError> {
    let Some(limit_nz) = options.loop_limit() else {
        return Ok((None, LoopBound::Off));
    };
    if stage != Stage::Compute {
        return Ok((None, LoopBound::Refused("loop bound outside compute")));
    }
    if let Some(reason) = loop_bound_refusal(program) {
        return Ok((None, LoopBound::Refused(reason)));
    }
    let num_loops = plan.loops.len();
    let bound = LoopBound::Loops(u32::try_from(num_loops).unwrap_or(u32::MAX));
    if num_loops == 0 {
        return Ok((None, bound));
    }

    let report = match options.loop_limit_report() {
        None => None,
        Some(rep) => {
            let pair = match root_mode {
                RootMode::Legacy(_) => None,
                RootMode::Root(StageRoot { block, .. }) => {
                    block.constant_member_pair(rep.field, rep.lo_dword)
                }
            };
            let Some((lo, hi)) = pair else {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "loop limit report",
                });
            };
            Some((lo, hi, rep.word_offset))
        }
    };

    let limit = limit_nz.get();
    let per_entry: Vec<bool> = (0..num_loops)
        .map(|which| {
            let covered_by_bvh =
                bvh_loop_limit.is_some_and(|(bvh_lim, bvh_bounded)| {
                    bvh_bounded[which] && *bvh_lim <= limit
                });
            !covered_by_bvh
        })
        .collect();

    for which in 0..num_loops {
        let header = plan.loops[which].header;
        if plan.header_body[header].is_none() {
            plan.header_body[header] = Some(plan.label_count());
        }
    }

    if per_entry.iter().any(|&needed| needed) {
        u32_bits.extend([0, 1, limit]);
    }
    if let Some((_, _, word_offset)) = report {
        u32_bits.extend([SCOPE_DEVICE, MEMORY_SEMANTICS_RELAXED, 1]);
        for which in 0..num_loops {
            u32_bits.push(u32::try_from(which + 1).unwrap_or(u32::MAX));
        }
        let count_off = u64::from(word_offset) * 4;
        let ord_off = count_off + 4;
        u64_bits.extend([0, 32, count_off, ord_off]);
    }

    Ok((
        Some(LoopLimitPlan {
            limit,
            per_entry,
            report,
        }),
        bound,
    ))
}

impl StageEmit<'_> {
    /// Emit the single per-module telemetry helper
    /// `void loop_limit_report(u32 ordinal_plus_1)`.
    ///
    /// Reads the 64-bit buffer device address from the push-constant block at
    /// `(lo_member, hi_member)`. When non-zero, performs a Device-scope relaxed
    /// `OpAtomicIAdd` (`+1`) at `bda + 4 * word_offset` and a Device-scope
    /// relaxed `OpAtomicUMax` (`ordinal_plus_1`) at `bda + 4 * word_offset + 4`.
    pub(super) fn emit_loop_limit_report_helper(
        &self,
        writer: &mut Writer,
        report: LoopLimitReportIds,
    ) {
        let ku32 = |v: u32| self.u32_constants[&v];
        let ku64 = |v: u64| self.u64_constants[&v];

        writer.op(
            OP_FUNCTION,
            &[
                self.void_type,
                report.function,
                self.helper_fn_control(HelperClass::Heavy),
                report.function_type,
            ],
        );
        let ord_param = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, ord_param]);

        let entry = writer.id();
        let record = writer.id();
        let done = writer.id();
        writer.op(OP_LABEL, &[entry]);

        let lo_ptr = writer.id();
        writer.op(
            OP_ACCESS_CHAIN,
            &[
                self.push_member_pointer,
                lo_ptr,
                self.push,
                self.index_constants[report.lo_member],
            ],
        );
        let lo = writer.id();
        writer.op(OP_LOAD, &[self.u32_type, lo, lo_ptr]);
        let hi_ptr = writer.id();
        writer.op(
            OP_ACCESS_CHAIN,
            &[
                self.push_member_pointer,
                hi_ptr,
                self.push,
                self.index_constants[report.hi_member],
            ],
        );
        let hi = writer.id();
        writer.op(OP_LOAD, &[self.u32_type, hi, hi_ptr]);
        let lo64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, lo64, lo]);
        let hi64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, hi64, hi]);
        let hi_shifted = writer.id();
        writer.op(
            OP_SHIFT_LEFT_LOGICAL,
            &[self.u64_type, hi_shifted, hi64, ku64(32)],
        );
        let bda = writer.id();
        writer.op(OP_BITWISE_OR, &[self.u64_type, bda, lo64, hi_shifted]);
        let has_bda = writer.id();
        writer.op(OP_I_NOT_EQUAL, &[self.bool_type, has_bda, bda, ku64(0)]);
        writer.op(OP_SELECTION_MERGE, &[done, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[has_bda, record, done]);

        writer.op(OP_LABEL, &[record]);
        let count_off = u64::from(report.word_offset) * 4;
        let count_addr = if count_off == 0 {
            bda
        } else {
            let addr = writer.id();
            writer.op(OP_IADD, &[self.u64_type, addr, bda, ku64(count_off)]);
            addr
        };
        let count_ptr = writer.id();
        writer.op(
            OP_CONVERT_U_TO_PTR,
            &[self.value_pointer, count_ptr, count_addr],
        );
        let scope = ku32(SCOPE_DEVICE);
        let relaxed = ku32(MEMORY_SEMANTICS_RELAXED);
        let old_count = writer.id();
        writer.op(
            OP_ATOMIC_I_ADD,
            &[
                self.u32_type,
                old_count,
                count_ptr,
                scope,
                relaxed,
                ku32(1),
            ],
        );
        let ord_addr = writer.id();
        writer.op(OP_IADD, &[self.u64_type, ord_addr, bda, ku64(count_off + 4)]);
        let ord_ptr = writer.id();
        writer.op(OP_CONVERT_U_TO_PTR, &[self.value_pointer, ord_ptr, ord_addr]);
        let old_ord = writer.id();
        writer.op(
            OP_ATOMIC_U_MAX,
            &[
                self.u32_type,
                old_ord,
                ord_ptr,
                scope,
                relaxed,
                ord_param,
            ],
        );
        writer.op(OP_BRANCH, &[done]);

        writer.op(OP_LABEL, &[done]);
        writer.op(OP_RETURN, &[]);
        writer.op(OP_FUNCTION_END, &[]);
    }

    /// Emit the per-entry `OpPhi` iteration counter at the start of loop
    /// `which`'s header block, immediately after its `OpLabel`.
    pub(super) fn emit_loop_counter_phi(&self, writer: &mut Writer, which: usize) {
        if !self
            .loop_limit
            .as_ref()
            .is_some_and(|bound| bound.per_entry[which])
        {
            return;
        }
        let lp = &self.plan.loops[which];
        let header_label = self.labels[lp.header];
        let cont_label = self.labels[lp.continue_node];
        let outside_preds = writer.preds_of(header_label);
        debug_assert!(
            !outside_preds.is_empty(),
            "loop header {header_label} has no outside predecessor"
        );
        let iter = writer.id();
        let iter_next = writer.id();
        let zero = self.u32_constants[&0];
        let mut operands = Vec::with_capacity(2 + (outside_preds.len() + 1) * 2);
        operands.push(self.u32_type);
        operands.push(iter);
        for pred_label in outside_preds {
            operands.push(zero);
            operands.push(pred_label);
        }
        operands.push(iter_next);
        operands.push(cont_label);
        writer.op(OP_PHI, &operands);
        self.loop_counters
            .borrow_mut()
            .insert(which, (iter, iter_next));
    }

    /// Emit the loop iteration check inside `split_header` for loop `which`.
    /// Returns `true` if a bound check was emitted (in which case control has
    /// already been routed to `body`), or `false` if this loop has no bound.
    pub(super) fn emit_loop_bound_check(
        &self,
        writer: &mut Writer,
        which: usize,
        body: u32,
    ) -> bool {
        let bvh = self.bvh_loop.as_ref().filter(|bound| bound.bounded[which]);
        let gen_bound = self
            .loop_limit
            .as_ref()
            .filter(|bound| bound.per_entry[which]);
        if bvh.is_none() && gen_bound.is_none() {
            return false;
        }
        let check = writer.id();
        writer.op(OP_BRANCH, &[check]);
        writer.op(OP_LABEL, &[check]);
        let one = self.u32_constants[&1];

        let bvh_over = bvh.map(|bound| {
            let count = writer.id();
            let next = writer.id();
            let over = writer.id();
            writer.op(OP_LOAD, &[self.u32_type, count, bound.variable]);
            writer.op(OP_IADD, &[self.u32_type, next, count, one]);
            writer.op(OP_STORE, &[bound.variable, next]);
            let limit = self.u32_constants[&bound.limit];
            // The count before this iteration's step, which also holds for a
            // bound of `u32::MAX`.
            writer.op(
                OP_U_GREATER_THAN_EQUAL,
                &[self.bool_type, over, count, limit],
            );
            over
        });

        let gen_over = gen_bound.map(|bound| {
            let (iter, iter_next) = self
                .loop_counters
                .borrow_mut()
                .remove(&which)
                .expect("loop counter phi emitted in header");
            let over = writer.id();
            let limit = self.u32_constants[&bound.limit];
            // Count before this iteration's step, so `limit` body iterations
            // run and entry `limit + 1` leaves; also holds for `u32::MAX`.
            writer.op(
                OP_U_GREATER_THAN_EQUAL,
                &[self.bool_type, over, iter, limit],
            );
            writer.op(OP_IADD, &[self.u32_type, iter_next, iter, one]);
            over
        });

        let over = match (bvh_over, gen_over) {
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (Some(a), Some(b)) => {
                let both = writer.id();
                writer.op(OP_LOGICAL_OR, &[self.bool_type, both, a, b]);
                both
            }
            (None, None) => unreachable!(),
        };

        let stop = writer.id();
        writer.op(OP_SELECTION_MERGE, &[body, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[over, stop, body]);
        writer.op(OP_LABEL, &[stop]);
        if let Some(report) = self.loop_limit.as_ref().and_then(|l| l.report) {
            let ord = self.u32_constants[&u32::try_from(which + 1).unwrap_or(u32::MAX)];
            let call = writer.id();
            writer.op(OP_FUNCTION_CALL, &[self.void_type, call, report.function, ord]);
        }
        writer.op(OP_RETURN, &[]);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(words: &[u32]) -> Program {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        crate::ir::build(&code, false, 8).expect("decode")
    }

    #[test]
    fn loop_bound_refusal_names_barriers_and_wave_ordering_ops() {
        let plain = decode(&[0x7E00_0280, 0xBF81_0000]);
        assert_eq!(loop_bound_refusal(&plain), None);

        let barrier = decode(&[0xBF8A_0000, 0xBF81_0000]);
        assert_eq!(
            loop_bound_refusal(&barrier),
            Some("loop bound with a barrier")
        );

        let ordered = decode(&[0x7E00_0280, 0xD8FC_0000, 0x0000_0001, 0xBF81_0000]);
        assert_eq!(ordered.blocks[0].insts[1].name(), "ds_ordered_count");
        assert_eq!(
            loop_bound_refusal(&ordered),
            Some("loop bound with a wave ordering operation")
        );
    }
}
