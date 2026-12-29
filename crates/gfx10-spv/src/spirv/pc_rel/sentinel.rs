//! Pointer lanes that only a sentinel test proves overwritten.
//!
//! A shader may set a VGPR to a constant under a saved mask, merge it with the
//! paths that skipped that code and test it with `v_cmpx_eq`. The mask the
//! test leaves then covers every lane that ran the guarded code, which the
//! structural EXEC relations cannot see. A later write under that mask (and
//! the edge an `s_cbranch_execz` on it takes) holds no pointer lane.

use std::collections::HashMap;

use super::PcRelPlan;
use super::exec::{ExecDom, ExecState, cur_exec_of_inst};
use super::local_consts::PcDefSite;
use crate::gfx10::{Fields, Operand};
use crate::ir::{Exit, Inst, Program, Reg, Value};
use crate::spirv::emit_stage::valu_plain_no_mods;

pub(super) struct Sentinel<'a> {
    pub(super) program: &'a Program,
    pub(super) plan: &'a PcRelPlan,
    pub(super) def_site: &'a HashMap<Value, PcDefSite>,
    pub(super) is_loop_header: &'a [bool],
}

impl Sentinel<'_> {
    /// Whether `value` holds no PC pointer: it is not one, and it is not a
    /// mixed phi unless that phi is in `clean`, which substitutes its pointer
    /// arms. A write that keeps old pointer lanes is refused elsewhere.
    pub(super) fn pc_free(
        &self,
        value: Value,
        clean: &HashMap<Value, HashMap<Value, Value>>,
    ) -> bool {
        !self.plan.is_pc(value) && (!self.plan.is_mixed_phi(value) || clean.contains_key(&value))
    }

    /// Whether the edge from `from` to `to` is the one an `s_cbranch_execz`
    /// takes when no lane of `writers` can still hold the pointer `followed`.
    pub(super) fn empty_edge(
        &self,
        exec_dom: &mut ExecDom,
        from: usize,
        to: usize,
        followed: Value,
        writers: &[ExecState],
    ) -> bool {
        let block = &self.program.blocks[from];
        let Exit::Branch { taken, not_taken } = block.exit else {
            return false;
        };
        if taken != to || not_taken == to {
            return false;
        }
        block.insts.last().is_some_and(|branch| {
            branch.name() == "s_cbranch_execz"
                && cur_exec_of_inst(self.program, branch)
                    .is_some_and(|mask| self.covers(exec_dom, followed, mask, writers))
        })
    }

    /// Whether `mask`, left by a `v_cmpx_eq` against a constant in the block
    /// whose phi is `followed`, covers every lane of `writers` that reaches it.
    /// On each edge that brings a pointer, the tested phi must take that
    /// constant from a `v_mov_b32` under a mask that contains `writers` and
    /// lies within the test's own.
    pub(super) fn covers(
        &self,
        exec_dom: &mut ExecDom,
        followed: Value,
        mask: ExecState,
        writers: &[ExecState],
    ) -> bool {
        let Some(&PcDefSite::Phi(block, pointer)) = self.def_site.get(&followed) else {
            return false;
        };
        let Some(&site @ PcDefSite::Inst(test_block, test)) = self.def_site.get(&mask.lo) else {
            return false;
        };
        if test_block != block
            || self.is_loop_header[block]
            || mask
                .hi
                .is_some_and(|hi| self.def_site.get(&hi) != Some(&site))
        {
            return false;
        }
        let test = &self.program.blocks[block].insts[test];
        if !matches!(test.name(), "v_cmpx_eq_u32" | "v_cmpx_eq_i32") {
            return false;
        }
        let Some((constant, reg)) = constant_and_vgpr(test) else {
            return false;
        };
        let Some(&PcDefSite::Phi(mark_block, mark)) = test
            .read(Reg::V(reg))
            .and_then(|tested| self.def_site.get(&tested))
        else {
            return false;
        };
        let Some(under) = cur_exec_of_inst(self.program, test) else {
            return false;
        };
        let phis = &self.program.blocks[block].phis;
        if mark_block != block || phis[pointer].args.len() != phis[mark].args.len() {
            return false;
        }
        let none = HashMap::new();
        phis[pointer]
            .args
            .iter()
            .zip(&phis[mark].args)
            .all(|(&arm, &marked)| {
                if arm == followed || self.pc_free(arm, &none) {
                    return true;
                }
                let Some(&PcDefSite::Inst(mov_block, mov)) = self.def_site.get(&marked) else {
                    return false;
                };
                let mov = &self.program.blocks[mov_block].insts[mov];
                if mov.name() != "v_mov_b32"
                    || !valu_plain_no_mods(mov)
                    || !matches!(&mov.fields, Fields::Valu(v) if v.src == [constant])
                {
                    return false;
                }
                cur_exec_of_inst(self.program, mov).is_some_and(|saved| {
                    exec_dom.exec_dominates(under, saved)
                        && writers.iter().all(|&we| exec_dom.exec_dominates(saved, we))
                })
            })
    }
}

/// The two sources of an unmodified compare of a constant and a VGPR.
fn constant_and_vgpr(inst: &Inst) -> Option<(Operand, u8)> {
    let Fields::Valu(v) = &inst.fields else {
        return None;
    };
    if !valu_plain_no_mods(inst) {
        return None;
    }
    match v.src[..] {
        [
            k @ (Operand::Const(_) | Operand::Literal(_)),
            Operand::Vector { reg, dwords: 1 },
        ]
        | [
            Operand::Vector { reg, dwords: 1 },
            k @ (Operand::Const(_) | Operand::Literal(_)),
        ] => Some((k, reg)),
        _ => None,
    }
}
