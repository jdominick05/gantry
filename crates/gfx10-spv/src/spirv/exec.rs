use super::alu_spec::Ty;
use super::half::HalfOp;
use super::helper_lane::{ExecClass, FragmentExecClasses, HelperUniform};
use super::memory_helpers::{is_lds, lds_addtid};
use super::wqm::{WqmMode, WqmState, wqm_mode};
use super::{is_exec_reg, is_vcc_reg};
use crate::gfx10::{Dpp, Fields, NULL, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use std::collections::{HashMap, HashSet};

/// Whether a wave64 program writes `EXEC_LO` or `EXEC_HI` independently
/// (an instruction writes strictly one of `Reg::S(EXEC)` or `Reg::S(EXEC + 1)`).
pub(super) fn has_split_wave64_exec(program: &Program) -> bool {
    if !program.wave64 {
        return false;
    }
    program.blocks.iter().flat_map(|b| &b.insts).any(|inst| {
        let lo = inst
            .writes
            .iter()
            .any(|(r, _)| *r == Reg::S(crate::ir::EXEC));
        let hi = inst
            .writes
            .iter()
            .any(|(r, _)| *r == Reg::S(crate::ir::EXEC + 1));
        lo ^ hi
    })
}

/// RDNA 2 `s_*_saveexec_b{32,64}` operator (`new_EXEC = F(S0, old_EXEC)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SaveExecOp {
    And,   // S0 & EXEC
    Or,    // S0 | EXEC
    Xor,   // S0 ^ EXEC
    AndN2, // S0 & ~EXEC
    OrN2,  // S0 | ~EXEC
    Nand,  // ~(S0 & EXEC)
    Nor,   // ~(S0 | EXEC)
    Xnor,  // ~(S0 ^ EXEC)
    AndN1, // ~S0 & EXEC
    OrN1,  // ~S0 | EXEC
}

pub(super) fn saveexec_op(name: &str) -> Option<(SaveExecOp, bool)> {
    let (base, is_b32) = if let Some(base) = name.strip_suffix("_b32") {
        (base, true)
    } else if let Some(base) = name.strip_suffix("_b64") {
        (base, false)
    } else {
        return None;
    };
    let op = match base {
        "s_and_saveexec" => SaveExecOp::And,
        "s_or_saveexec" => SaveExecOp::Or,
        "s_xor_saveexec" => SaveExecOp::Xor,
        "s_andn2_saveexec" => SaveExecOp::AndN2,
        "s_orn2_saveexec" => SaveExecOp::OrN2,
        "s_nand_saveexec" => SaveExecOp::Nand,
        "s_nor_saveexec" => SaveExecOp::Nor,
        "s_xnor_saveexec" => SaveExecOp::Xnor,
        "s_andn1_saveexec" => SaveExecOp::AndN1,
        "s_orn1_saveexec" => SaveExecOp::OrN1,
        _ => return None,
    };
    Some((op, is_b32))
}

/// Whether `inst` executes with every lane of `EXEC` active (`EXEC_LO` in wave32,
/// and both `EXEC_LO` and `EXEC_HI` in wave64).
pub(super) fn exec_is_all_active(
    program: &Program,
    inst: &Inst,
    uses_exec: bool,
    lo_all_active: &HashSet<Value>,
    hi_all_active: &HashSet<Value>,
) -> bool {
    if !uses_exec {
        return true;
    }
    let lo_ok = inst
        .read(Reg::S(crate::ir::EXEC))
        .is_some_and(|v| lo_all_active.contains(&v));
    let hi_ok = !program.wave64
        || inst
            .read(Reg::S(crate::ir::EXEC + 1))
            .is_some_and(|v| hi_all_active.contains(&v));
    lo_ok && hi_ok
}

/// Whether any instruction changes or tests EXEC. The IR records an implicit
/// EXEC read on every vector instruction, so this looks at writes and at the
/// scalar instructions that read a mask on purpose, not at every read.
pub(super) fn program_uses_exec(program: &Program) -> bool {
    program
        .blocks
        .iter()
        .flat_map(|block| &block.insts)
        .any(|inst| {
            inst.writes.iter().any(|(reg, _)| is_exec_reg(*reg))
                || (matches!(inst.fields, Fields::Sop { .. } | Fields::Sopp { .. })
                    && inst.reads.iter().any(|(reg, _)| is_exec_reg(*reg)))
                || matches!(inst.name(), "s_cbranch_execz" | "s_cbranch_execnz")
        })
}

/// Whether the program executes an LDS instruction that needs the Workgroup
/// array: an S7a load/store, an S7b atomic or an S7b add-tid access. A module
/// with one declares the array (RFC 0007 section 5.1) and one that has no
/// allocation is refused ("lds size"). `ds_nop` is a no-op and asks for no
/// storage; the other `ds_*` families are refused by name in the body.
pub(super) fn program_uses_lds(program: &Program) -> bool {
    program
        .blocks
        .iter()
        .flat_map(|block| &block.insts)
        .any(|inst| is_lds(inst.name()))
}

/// Whether the program executes an `s_barrier`. One `s_barrier` becomes one
/// `OpControlBarrier` in place, with execution and memory scope `Workgroup`
/// and `AcquireRelease | WorkgroupMemory` (RFC 0007 section 5.6). A barrier
/// asks for no LDS storage, no group operation and no subgroup width.
pub(super) fn program_uses_barrier(program: &Program) -> bool {
    program
        .blocks
        .iter()
        .flat_map(|block| &block.insts)
        .any(|inst| inst.name() == "s_barrier")
}

/// Whether the program has one of S7b's add-tid forms. Their address uses
/// `SubgroupLocalInvocationId`, so the module requests the exact wave width
/// even though it emits no group operation (RFC 0007 section 5.6).
pub(super) fn program_uses_lds_addtid(program: &Program) -> bool {
    program
        .blocks
        .iter()
        .flat_map(|block| &block.insts)
        .any(|inst| lds_addtid(inst.name()).is_some())
}

/// Whether the program carries a DPP cross-lane modifier. DPP is a
/// VOP3/VOP3P extension on a base VALU opcode (RFC 0007 section 3.2), so the
/// decoder keeps it in `Fields::Valu.dpp`; every such module needs the
/// `GroupNonUniformShuffle` capability, `SubgroupLocalInvocationId` and the
/// exact wave width.
pub(super) fn program_uses_dpp(program: &Program) -> bool {
    program_uses_dpp_exempt(program, |_, _| false)
}

pub(super) fn program_uses_dpp_exempt(
    program: &Program,
    exempt: impl Fn(usize, usize) -> bool,
) -> bool {
    program.blocks.iter().enumerate().any(|(bi, block)| {
        block
            .insts
            .iter()
            .enumerate()
            .any(|(ii, inst)| !exempt(bi, ii) && dpp_of(inst).is_some())
    })
}

/// Whether a DPP instruction with `fi = 0` needs the EXEC ballot. With
/// `fi = 1` the source lane's register value is read whether or not it is
/// active, so no ballot is emitted (RFC 0007 section 6.3). With `quad_exact`
/// (the pixel stage), quad-local `fi = 0` DPP lowers via
/// `OpGroupNonUniformQuadBroadcast` on both `src0` and `exec_lane` and needs
/// no ballot either (#345, #469).
pub(super) fn program_dpp_ballots_exempt(
    program: &Program,
    quad_exact: bool,
    exempt: impl Fn(usize, usize) -> bool,
) -> bool {
    program.blocks.iter().enumerate().any(|(bi, block)| {
        block.insts.iter().enumerate().any(|(ii, inst)| {
            !exempt(bi, ii)
                && matches!(
                    dpp_of(inst),
                    Some(dpp @ (Dpp::Row { fi: false, .. } | Dpp::Lanes { fi: false, .. }))
                        if !(quad_exact && is_quad_local_dpp(dpp))
                )
        })
    })
}

/// Whether `program` contains any `fi = 0` DPP instruction (whether cross-quad
/// or quad-local).
pub(super) fn program_has_fi0_dpp_exempt(
    program: &Program,
    exempt: impl Fn(usize, usize) -> bool,
) -> bool {
    program.blocks.iter().enumerate().any(|(bi, b)| {
        b.insts.iter().enumerate().any(|(ii, inst)| {
            !exempt(bi, ii)
                && matches!(
                    dpp_of(inst),
                    Some(Dpp::Row { fi: false, .. } | Dpp::Lanes { fi: false, .. })
                )
        })
    })
}

/// Whether `dpp` stays strictly within each 4-lane quad: `quad_perm`
/// (`0x000..=0x0FF`), `row_xmask:0..=3` (`0x160..=0x163`), or quad-local DPP8
/// (`forall i in 0..8, (((sel >> (3*i)) & 7) >> 2) == (i >> 2)`).
pub(super) fn is_quad_local_dpp(dpp: Dpp) -> bool {
    match dpp {
        Dpp::Row { ctrl, .. } => matches!(ctrl, 0x000..=0x0FF | 0x160..=0x163),
        Dpp::Lanes { sel, .. } => (0..8).all(|i| (((sel >> (3 * i)) & 7) >> 2) == (i >> 2)),
    }
}

/// Whether `dpp` is a `fi = 1` quad-local DPP: its source lane is always in
/// the destination lane's own quad.
pub(super) fn is_fi_quad_local_dpp(dpp: Dpp) -> bool {
    matches!(dpp, Dpp::Row { fi: true, .. } | Dpp::Lanes { fi: true, .. }) && is_quad_local_dpp(dpp)
}

/// Whether any DPP instruction reads an inactive source (`fi = 1`). In a whole
/// wave every lane exists and the read is exact; a partial wave has source
/// lanes that do not (RFC 0007 section 6.5). With `quad_exact` (the pixel
/// stage) a quad-local DPP is left out: a quad is whole, and its lanes are read
/// with quad operations, which include the helper lanes of the quad.
pub(super) fn program_dpp_fetches_inactive_exempt(
    program: &Program,
    quad_exact: bool,
    exempt: impl Fn(usize, usize) -> bool,
) -> Option<usize> {
    program.blocks.iter().enumerate().find_map(|(bi, block)| {
        block.insts.iter().enumerate().find_map(|(ii, inst)| {
            (!exempt(bi, ii)
                && matches!(
                    dpp_of(inst),
                    Some(Dpp::Row { fi: true, .. } | Dpp::Lanes { fi: true, .. })
                )
                && !(quad_exact && dpp_of(inst).is_some_and(is_fi_quad_local_dpp)))
            .then_some(inst.machine.offset)
        })
    })
}

/// Whether any quad-local DPP (`fi = 0` or `fi = 1`) is read with quad
/// operations in `Stage::Fragment` (RFC 0007 section 6.5, #345, #469).
pub(super) fn program_dpp_quad_reads_exempt(
    program: &Program,
    exempt: impl Fn(usize, usize) -> bool,
) -> bool {
    program.blocks.iter().enumerate().any(|(bi, block)| {
        block
            .insts
            .iter()
            .enumerate()
            .any(|(ii, inst)| !exempt(bi, ii) && dpp_of(inst).is_some_and(is_quad_local_dpp))
    })
}

/// The scalar operand value an SOP instruction reads.
pub(super) fn scalar_operand_value(inst: &Inst, op: &Operand) -> Option<Value> {
    match *op {
        Operand::Scalar { code, .. } => inst.read(Reg::S(code)),
        Operand::Const(251) => inst.read(Reg::S(crate::ir::VCC)),
        Operand::Const(252) => inst.read(Reg::S(crate::ir::EXEC)),
        _ => None,
    }
}

/// Closed pruned greatest fixpoint:
/// 1. Start `active_phis` with all non-empty phis (or block-0 phis with an
///    `ep` seed edge).
/// 2. Compute `set` as least fixpoint of `step` from `seeds âˆª active_phis`
///    (and `phi_all`).
/// 3. Compute `reached` as least fixpoint from concrete non-phi `seeds` ONLY,
///    checking premises of `step` against `reached` (never `set`), inserting
///    outputs only if in `set`, plus adding `p.value` (for `p âˆˆ active_phis`)
///    when any arg (or `ep` input) is in `reached` and `p.value âˆˆ set`.
/// 4. Prune any `p âˆˆ active_phis` where `!reached.contains(&p.value)` or
///    `!phi_all(bi, p, &set)`, and repeat until no phi is pruned.
pub(super) fn pruned_greatest_fixpoint(
    program: &Program,
    ep: bool,
    seeds: &HashSet<Value>,
    mut step: impl FnMut(&Inst, &HashSet<Value>, &mut Vec<Value>),
) -> HashSet<Value> {
    let ehas = |reg: Reg, set: &HashSet<Value>| {
        program
            .inputs
            .iter()
            .any(|&(r, v)| r == reg && set.contains(&v))
    };
    let phi_all = |bi: usize, p: &crate::ir::Phi, set: &HashSet<Value>| {
        (!(ep && bi == 0) || ehas(p.reg, set))
            && !p.args.is_empty()
            && p.args.iter().all(|a| *a == p.value || set.contains(a))
    };
    let mut active_phis: HashSet<Value> = program
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(bi, b)| {
            b.phis
                .iter()
                .filter(move |p| !p.args.is_empty() || (ep && bi == 0 && ehas(p.reg, seeds)))
        })
        .map(|p| p.value)
        .collect();
    let mut set = HashSet::new();
    let mut reached = HashSet::new();
    let mut out = Vec::new();
    loop {
        set.clear();
        set.extend(seeds.iter().copied());
        set.extend(active_phis.iter().copied());
        while {
            let mut ch = false;
            for (bi, b) in program.blocks.iter().enumerate() {
                for p in &b.phis {
                    if active_phis.contains(&p.value) && phi_all(bi, p, &set) {
                        ch |= set.insert(p.value);
                    }
                }
                for inst in &b.insts {
                    out.clear();
                    step(inst, &set, &mut out);
                    for v in out.drain(..) {
                        ch |= set.insert(v);
                    }
                }
            }
            ch
        } {}

        reached.clear();
        reached.extend(seeds.iter().copied());
        while {
            let mut ch = false;
            for (bi, b) in program.blocks.iter().enumerate() {
                for p in &b.phis {
                    if active_phis.contains(&p.value)
                        && set.contains(&p.value)
                        && (p.args.iter().any(|a| reached.contains(a))
                            || (ep && bi == 0 && ehas(p.reg, &reached)))
                    {
                        ch |= reached.insert(p.value);
                    }
                }
                for inst in &b.insts {
                    out.clear();
                    step(inst, &reached, &mut out);
                    for v in out.drain(..) {
                        if set.contains(&v) {
                            ch |= reached.insert(v);
                        }
                    }
                }
            }
            ch
        } {}

        let mut pruned = false;
        for (bi, b) in program.blocks.iter().enumerate() {
            for p in &b.phis {
                if active_phis.contains(&p.value)
                    && (!reached.contains(&p.value) || !phi_all(bi, p, &set))
                {
                    pruned |= active_phis.remove(&p.value);
                }
            }
        }
        if !pruned {
            return set;
        }
    }
}

/// Whether an EXEC value of the program may have the bit of an unlaunched lane
/// set. `partial` is the `PartialActive` state of `unlaunched_mask_state`; an
/// EXEC value is safe only when the analysis proves its unlaunched bits zero.
/// If none can, no instruction ever writes a register of an unlaunched lane, so
/// what a DPP `fi = 1` reads there is whatever the register file held, which
/// the ISA leaves undefined (RFC 0007 section 6.5).
pub(super) fn exec_may_enable_unlaunched(
    program: &Program,
    partial: &HashMap<Value, UnlaunchedBits>,
) -> bool {
    let unsafe_value = |value: &Value| partial.get(value) != Some(&UnlaunchedBits::Zero);
    program
        .inputs
        .iter()
        .filter(|(reg, _)| is_exec_reg(*reg))
        .any(|(_, value)| unsafe_value(value))
        || program.blocks.iter().any(|block| {
            block
                .phis
                .iter()
                .any(|phi| is_exec_reg(phi.reg) && unsafe_value(&phi.value))
                || block.insts.iter().any(|inst| {
                    inst.writes
                        .iter()
                        .any(|(reg, value)| is_exec_reg(*reg) && unsafe_value(value))
                })
        })
}

/// The DPP modifier of a VALU instruction, if it has one.
pub(super) fn dpp_of(inst: &Inst) -> Option<Dpp> {
    match &inst.fields {
        Fields::Valu(value) => value.dpp,
        _ => None,
    }
}

/// Whether any SDWA instruction preserves old destination VGPR bits (`dst_unused == 2`).
pub(super) fn program_uses_sdwa_preserve(program: &Program) -> bool {
    program.blocks.iter().any(|block| {
        block.insts.iter().any(|inst| {
            matches!(
                &inst.fields,
                Fields::Valu(value)
                    if value
                        .sdwa
                        .is_some_and(|sdwa| sdwa.dst_sel != 6 && sdwa.dst_unused == 2)
            )
        })
    })
}

/// Whether the program has a whole-wave operation. `s_cbranch_execz` and
/// `s_cbranch_execnz` test the wave's EXEC mask, `s_cbranch_vccz`/`vccnz` test
/// the wave's VCC mask, and `v_mbcnt`, `v_readlane_b32` and
/// `v_readfirstlane_b32` read the wave's lane bits or one lane's value. Every
/// other branch form is scalar-uniform. A module with any of them materialises
/// the lane bit with `OpGroupNonUniformBallot` and requests the exact wave
/// width (RFC 0006 sections 4.3 and 4.6, S6a/S6b).
/// Whether a `s_xor_b64` or `s_cselect_b64` writes a wave-mask result:
/// its destination values are per-invocation booleans (the type pass's
/// Bool case for these two names). The integer-pair forms of the same
/// names write ordinary `u32` dwords and are not wave state, so the
/// mask analyses below gate on this rather than on the name alone.
fn writes_mask_pair_result(inst: &Inst, types: &HashMap<Value, super::alu_spec::Ty>) -> bool {
    matches!(
        inst.name(),
        "s_xor_b64" | "s_cselect_b64" | "s_wqm_b64" | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64"
    ) && inst
        .writes
        .iter()
        .filter(|(reg, _)| *reg != Reg::Scc)
        .any(|&(_, value)| types.get(&value).copied() == Some(super::alu_spec::Ty::Bool))
}

/// Whether a `s_cselect_b64` is the mask-pair/inline-0-or--1 form (#379
/// scope addition): its result is a mask boolean (materialised by ballot
/// into an ordinary destination), so the unlaunched analyses model it
/// like the mask-pair form.
fn cselect_const_form(
    inst: &Inst,
    types: &HashMap<Value, super::alu_spec::Ty>,
    const_u32: &HashMap<Value, u32>,
) -> bool {
    if inst.name() != "s_cselect_b64" {
        return false;
    }
    let sources = super::operands(inst);
    if sources.len() < 2 {
        return false;
    }
    let is_mask = |operand: &Operand| {
        matches!(operand, Operand::Scalar { code, dwords: 2 }
        if inst.read(Reg::S(*code)).is_some_and(|v| {
            types.get(&v).copied() == Some(super::alu_spec::Ty::Bool)
        }))
    };
    let const_all = |operand: &Operand| {
        let bits = super::wide::inline_int64(operand).or_else(|| match *operand {
            Operand::Scalar { code: 125, .. } => Some((0, 0)),
            Operand::Scalar { code, dwords: 2 }
                if code % 2 == 0 && !is_exec_reg(Reg::S(code)) && !is_vcc_reg(Reg::S(code)) =>
            {
                let lo = inst
                    .read(Reg::S(code))
                    .and_then(|v| const_u32.get(&v).copied())?;
                let hi = code
                    .checked_add(1)
                    .and_then(|c| inst.read(Reg::S(c)))
                    .and_then(|v| const_u32.get(&v).copied())?;
                Some((lo, hi))
            }
            _ => None,
        });
        bits.is_some_and(|(lo, hi)| (lo == 0 && hi == 0) || (lo == u32::MAX && hi == u32::MAX))
    };
    (is_mask(&sources[0]) && const_all(&sources[1]))
        || (is_mask(&sources[1]) && const_all(&sources[0]))
}

/// Whether a `s_xor_b64` mixes a wave-mask pair with an integer pair or
/// inline constant (#416): in Compute/Mesh its ordinary destination is
/// materialised by ballot, so the unlaunched and wave-decision analyses
/// model it like the mask-pair form.
fn xor_mixed_form(inst: &Inst, types: &HashMap<Value, super::alu_spec::Ty>) -> bool {
    if inst.name() != "s_xor_b64" {
        return false;
    }
    let sources = super::operands(inst);
    if sources.len() < 2 {
        return false;
    }
    let is_mask = |operand: &Operand| super::bool_pair(inst, operand, types);
    let is_int = |operand: &Operand| {
        super::wide::inline_int64(operand).is_some()
            || matches!(operand, Operand::Scalar { code, dwords: 2 }
                if inst.read(Reg::S(*code)).is_some_and(|v| types.get(&v).copied() != Some(super::alu_spec::Ty::Bool)))
    };
    (is_mask(&sources[0]) && is_int(&sources[1])) || (is_mask(&sources[1]) && is_int(&sources[0]))
}

pub(super) fn inst_checks_mask_scc(
    inst: &Inst,
    program: &Program,
    types: &HashMap<Value, super::alu_spec::Ty>,
    mask_high: &HashSet<Value>,
) -> bool {
    let writes_mask_b32 = |inst: &Inst| -> bool {
        if program.wave64 {
            matches!(
                inst.name(),
                "s_not_b32"
                    | "s_and_b32"
                    | "s_or_b32"
                    | "s_xor_b32"
                    | "s_andn2_b32"
                    | "s_orn2_b32"
                    | "s_nand_b32"
                    | "s_nor_b32"
                    | "s_xnor_b32"
            ) && inst.writes.iter().any(|&(reg, _)| is_exec_reg(reg))
        } else {
            inst.writes.iter().any(|&(reg, val)| {
                is_exec_reg(reg)
                    || (matches!(reg, Reg::S(_))
                        && types.get(&val).copied() == Some(super::alu_spec::Ty::Bool))
            })
        }
    };
    let writes_mask_b64_dst = |inst: &Inst| -> bool {
        inst.writes.iter().any(|&(reg, val)| {
            is_exec_reg(reg)
                || (matches!(reg, Reg::S(_))
                    && types.get(&val).copied() == Some(super::alu_spec::Ty::Bool))
        })
    };
    let writes_mask_b64 = |inst: &Inst| -> bool {
        writes_mask_b64_dst(inst) || {
            let sources = super::operands(inst);
            sources.len() >= 2
                && (super::bool_pair(inst, &sources[0], types)
                    || super::bool_pair(inst, &sources[1], types))
        }
    };
    (matches!(
        inst.name(),
        "s_and_b64"
            | "s_or_b64"
            | "s_xor_b64"
            | "s_andn2_b64"
            | "s_orn2_b64"
            | "s_nand_b64"
            | "s_nor_b64"
            | "s_xnor_b64"
            | "s_not_b64"
            | "s_wqm_b32"
            | "s_wqm_b64"
    ) || is_exec_write_form(inst.name())
        || (matches!(inst.name(), "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64")
            && writes_mask_b64_dst(inst))
        || (matches!(
            inst.name(),
            "s_not_b32"
                | "s_and_b32"
                | "s_or_b32"
                | "s_xor_b32"
                | "s_andn2_b32"
                | "s_orn2_b32"
                | "s_nand_b32"
                | "s_nor_b32"
                | "s_xnor_b32"
                | "s_lshl_b32"
                | "s_lshr_b32"
                | "s_ashr_i32"
        ) && writes_mask_b32(inst)))
        && (!matches!(
            inst.name(),
            "s_and_b64"
                | "s_or_b64"
                | "s_xor_b64"
                | "s_andn2_b64"
                | "s_orn2_b64"
                | "s_nand_b64"
                | "s_nor_b64"
                | "s_xnor_b64"
                | "s_not_b64"
        ) || writes_mask_b64(inst))
        && (!matches!(inst.name(), "s_wqm_b32" | "s_wqm_b64")
            || wqm_mode(inst, program, types, mask_high) == WqmMode::LaneBool)
}

fn mask_scc_live_in(
    program: &Program,
    types: &HashMap<Value, super::alu_spec::Ty>,
    mask_high: &HashSet<Value>,
) -> bool {
    program.blocks.iter().any(|block| {
        block.insts.iter().any(|inst| {
            let is_mask_cmp = matches!(inst.name(), "s_cmp_eq_u64" | "s_cmp_lg_u64") && {
                let sources = super::operands(inst);
                sources.iter().take(2).any(|op| {
                    matches!(op, Operand::Const(251 | 252)) || super::bool_pair(inst, op, types)
                })
            };
            (inst_checks_mask_scc(inst, program, types, mask_high) || is_mask_cmp)
                && inst
                    .writes
                    .iter()
                    .find(|(reg, _)| *reg == Reg::Scc)
                    .is_some_and(|&(_, scc)| scc_value_is_read(program, scc))
        })
    })
}

pub(super) fn program_has_wave_decision(
    program: &Program,
    mbcnt_is_lane: bool,
    is_graphics: bool,
) -> bool {
    program_has_wave_decision_for_stage(program, mbcnt_is_lane, is_graphics, false)
}

pub(super) fn program_has_wave_decision_for_stage(
    program: &Program,
    mbcnt_is_lane: bool,
    is_graphics: bool,
    fragment_quad_swizzle: bool,
) -> bool {
    program_has_wave_decision_for_stage_exempt(
        program,
        mbcnt_is_lane,
        is_graphics,
        fragment_quad_swizzle,
        |_, _| false,
    )
}

pub(super) fn program_has_wave_decision_for_stage_exempt(
    program: &Program,
    mbcnt_is_lane: bool,
    is_graphics: bool,
    fragment_quad_swizzle: bool,
    exempt: impl Fn(usize, usize) -> bool,
) -> bool {
    let mask_high = mask_high_values(program, is_graphics);
    let types = super::alu_spec::value_types(program, &HashSet::new(), is_graphics, &mask_high);
    let mask_scc_live = mask_scc_live_in(program, &types, &mask_high);
    mask_scc_live
        || program.blocks.iter().enumerate().any(|(bi, block)| {
            matches!(
                block.insts.last().map(Inst::name),
                Some("s_cbranch_execz" | "s_cbranch_execnz" | "s_cbranch_vccz" | "s_cbranch_vccnz")
            ) || block.insts.iter().enumerate().any(|(ii, inst)| {
                !exempt(bi, ii)
                    && is_wave_op(inst.name())
                    && !(mbcnt_is_lane && inst.name().starts_with("v_mbcnt_"))
                    && !(fragment_quad_swizzle
                        && inst.name() == "ds_swizzle_b32"
                        && super::helper_lane::ds_swizzle_quad_perm(inst).is_some())
            })
        })
        || bitscan_reads_mask(program, &types)
}

pub(super) fn needs_fragment_helper_invocation(
    program: &Program,
    int_mask: &IntegerMaskUse,
    types: &HashMap<Value, super::alu_spec::Ty>,
    mask_high: &HashSet<Value>,
) -> bool {
    let mbcnt_reads_mask = program.blocks.iter().flat_map(|b| &b.insts).any(|inst| {
        inst.name().starts_with("v_mbcnt_")
            && matches!(
                super::operands(inst).first(),
                Some(&Operand::Scalar { code, .. })
                    if is_exec_reg(Reg::S(code))
                        || inst
                            .read(Reg::S(code))
                            .and_then(|v| types.get(&v).copied())
                            == Some(super::alu_spec::Ty::Bool)
            )
    });
    int_mask.ballot
        || bitscan_reads_mask(program, types)
        || mask_scc_live_in(program, types, mask_high)
        || mbcnt_reads_mask
}

/// Whether `OpDemoteToHelperInvocation` can have already executed on any path
/// reaching `site = (block_index, inst_index)` in `Stage::Fragment`.
///
/// In `Stage::Fragment`, `exp ... done` under a narrowed EXEC (`!wqm.all_active`)
/// demotes lanes where EXEC is false. Once any lane can be demoted, a whole quad
/// can consist solely of demoted helper lanes while a scalar mask bit still holds
/// true on that quad, making a subgroup ballot with helpers excluded disagree
/// with hardware `SCC`.
pub(super) fn may_have_demote_at(
    program: &Program,
    uses_exec: bool,
    wqm: &WqmState,
    site: (usize, usize),
) -> bool {
    if !uses_exec {
        return false;
    }
    let is_demote = |inst: &Inst| {
        inst.name() == "exp"
            && matches!(inst.fields, Fields::Exp { done: true, .. })
            && inst
                .read(Reg::S(crate::ir::EXEC))
                .is_some_and(|v| !wqm.all_active.contains(&v))
    };
    let mut demote_blocks = vec![false; program.blocks.len()];
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            if is_demote(inst) {
                if bi == site.0 && ii < site.1 {
                    return true;
                }
                demote_blocks[bi] = true;
            }
        }
    }
    if !demote_blocks.iter().any(|&b| b) {
        return false;
    }
    let mut reachable = vec![false; program.blocks.len()];
    let mut stack = Vec::new();
    for (bi, &has_demote) in demote_blocks.iter().enumerate() {
        if has_demote {
            for succ in program.blocks[bi].exit.successors() {
                if succ < reachable.len() && !reachable[succ] {
                    reachable[succ] = true;
                    stack.push(succ);
                }
            }
        }
    }
    while let Some(bi) = stack.pop() {
        if bi == site.0 {
            return true;
        }
        for succ in program.blocks[bi].exit.successors() {
            if succ < reachable.len() && !reachable[succ] {
                reachable[succ] = true;
                stack.push(succ);
            }
        }
    }
    false
}

/// Whether a 64-bit bit scan (`s_bcnt1_i32_b64`, `s_ff1_i32_b64`,
/// `s_flbit_i32_{b64,i64}`) reads a wave mask (`exec`, `vcc` or a saved mask
/// pair): the whole-wave value needs one ballot of the per-lane boolean. A
/// scan of an ordinary scalar pair stays lane-local.
fn bitscan_reads_mask(program: &Program, types: &HashMap<Value, super::alu_spec::Ty>) -> bool {
    let scans: Vec<&Inst> = program
        .blocks
        .iter()
        .flat_map(|block| &block.insts)
        .filter(|inst| super::wide::is_mask_bitscan(inst.name()))
        .collect();
    if scans.is_empty() {
        return false;
    }
    scans
        .iter()
        .any(|inst| match super::operands(inst).first() {
            Some(&Operand::Scalar { code, .. }) => {
                is_exec_reg(Reg::S(code))
                    || (0..2u8).any(|i| {
                        code.checked_add(i)
                            .and_then(|reg| inst.read(Reg::S(reg)))
                            .and_then(|value| types.get(&value).copied())
                            == Some(super::alu_spec::Ty::Bool)
                    })
            }
            _ => false,
        })
}

pub(super) fn scc_value_is_read(program: &Program, scc: Value) -> bool {
    program.blocks.iter().any(|block| {
        block.phis.iter().any(|phi| phi.args.contains(&scc))
            || block
                .insts
                .iter()
                .any(|inst| inst.reads.iter().any(|(_, v)| *v == scc))
    })
}

/// The S6b whole-mask and cross-lane reductions. They read the wave's lanes
/// as a value (or one lane's value), not this invocation's boolean.
fn is_wave_op(name: &str) -> bool {
    matches!(
        name,
        "v_mbcnt_lo_u32_b32"
            | "v_mbcnt_hi_u32_b32"
            | "v_readfirstlane_b32"
            | "v_readlane_b32"
            | "ds_swizzle_b32"
            | "ds_bpermute_b32"
    )
}

/// Whether the program uses an integer 64-bit pair (or an inline integer
/// constant) as a wave mask, or joins a mask dword with an integer dword at
/// a phi (#379). A value used as a mask means bit `lane` of the integer for
/// each invocation, so the lowering reads `SubgroupLocalInvocationId`
/// (`lane`); a mask dword materialised as its packed integer bits ballots
/// (`ballot`). An inline constant that is all zero or all one in the wave's
/// lanes folds to a constant boolean and needs neither. This mirrors the
/// conversion points in `emit_stage::wave`/`alu`: an integer source is a
/// register pair whose low dword the type pass does not have as a boolean,
/// or an inline integer constant. A paired dword that *is* a boolean (a
/// mixed-type pair) materialises with one ballot of that dword.
pub(super) struct IntegerMaskUse {
    pub(super) lane: bool,
    pub(super) ballot: bool,
}

pub(super) fn collect_const_u32(program: &Program, uses_exec: bool) -> HashMap<Value, u32> {
    let entry_exec = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::S(crate::ir::EXEC))
        .map(|&(_, val)| val);
    let entry_exec_hi = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::S(crate::ir::EXEC + 1))
        .map(|&(_, val)| val);
    let mut const_u32: HashMap<Value, u32> = HashMap::new();
    let mut changed = true;
    while changed {
        changed = false;
        for (bi, block) in program.blocks.iter().enumerate() {
            if bi > 0 {
                for phi in &block.phis {
                    let Reg::S(dst) = phi.reg else {
                        continue;
                    };
                    if is_vcc_reg(Reg::S(dst)) || is_exec_reg(Reg::S(dst)) || dst == crate::ir::M0 {
                        continue;
                    }
                    let mut common: Option<u32> = None;
                    let mut ok = !phi.args.is_empty();
                    for &arg in &phi.args {
                        if arg == phi.value {
                            continue;
                        }
                        let Some(&bits) = const_u32.get(&arg) else {
                            ok = false;
                            break;
                        };
                        match common {
                            None => common = Some(bits),
                            Some(prev) if prev == bits => {}
                            Some(_) => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok
                        && let Some(bits) = common
                        && const_u32.insert(phi.value, bits) != Some(bits)
                    {
                        changed = true;
                    }
                }
            }
            for inst in &block.insts {
                let name = inst.name();
                if name == "s_movk_i32"
                    && let [(Reg::S(dst), dst_val)] = inst.writes.as_slice()
                    && !is_vcc_reg(Reg::S(*dst))
                    && !is_exec_reg(Reg::S(*dst))
                    && *dst != crate::ir::M0
                    && let Fields::Sop { imm: Some(imm), .. } = &inst.fields
                {
                    let bits = i32::from(*imm as i16) as u32;
                    if const_u32.insert(*dst_val, bits) != Some(bits) {
                        changed = true;
                    }
                    continue;
                }
                if name == "v_mov_b32"
                    && let [(Reg::V(_), dst_val)] = inst.writes.as_slice()
                    && !super::valu_unsupported_modifier(inst)
                    && matches!(
                        &inst.fields,
                        Fields::Valu(v) if super::half_live::valu_no_mods_no_dpp(v)
                    )
                    && (!uses_exec
                        || (inst.read(Reg::S(crate::ir::EXEC)) == entry_exec
                            && (!program.wave64
                                || inst.read(Reg::S(crate::ir::EXEC + 1)) == entry_exec_hi)))
                    && let Some(src) = super::operands(inst).first().copied()
                {
                    let known = super::inline_bits(&src).or_else(|| match src {
                        Operand::Literal(bits) => Some(bits),
                        Operand::Scalar { code, .. } if code == crate::gfx10::NULL => Some(0),
                        Operand::Scalar { code, dwords: 1 }
                            if !is_exec_reg(Reg::S(code))
                                && !is_vcc_reg(Reg::S(code))
                                && code != crate::ir::M0 =>
                        {
                            inst.read(Reg::S(code))
                                .and_then(|v| const_u32.get(&v).copied())
                        }
                        Operand::Vector { reg, dwords: 1 } => inst
                            .read(Reg::V(reg))
                            .and_then(|v| const_u32.get(&v).copied()),
                        _ => None,
                    });
                    if let Some(bits) = known
                        && const_u32.insert(*dst_val, bits) != Some(bits)
                    {
                        changed = true;
                    }
                    continue;
                }
                if name == "s_mov_b32"
                    && let [(Reg::S(dst), dst_val)] = inst.writes.as_slice()
                    && !is_vcc_reg(Reg::S(*dst))
                    && !is_exec_reg(Reg::S(*dst))
                    && *dst != crate::ir::M0
                    && let Some(src) = super::operands(inst).first().copied()
                {
                    let known = super::inline_bits(&src).or_else(|| match src {
                        Operand::Literal(bits) => Some(bits),
                        Operand::Scalar { code, .. } if code == crate::gfx10::NULL => Some(0),
                        Operand::Scalar { code, dwords: 1 }
                            if !is_exec_reg(Reg::S(code))
                                && !is_vcc_reg(Reg::S(code))
                                && code != crate::ir::M0 =>
                        {
                            inst.read(Reg::S(code))
                                .and_then(|v| const_u32.get(&v).copied())
                        }
                        _ => None,
                    });
                    if let Some(bits) = known
                        && const_u32.insert(*dst_val, bits) != Some(bits)
                    {
                        changed = true;
                    }
                    continue;
                }
                if name == "s_mov_b64"
                    && let [(Reg::S(dst_lo), lo_val), (Reg::S(dst_hi), hi_val)] =
                        inst.writes.as_slice()
                    && *dst_lo < crate::ir::VCC
                    && *dst_hi < crate::ir::VCC
                    && *dst_hi == dst_lo.saturating_add(1)
                    && let Some(src) = super::operands(inst).first().copied()
                {
                    let pair = super::wide::inline_int64(&src).or_else(|| match src {
                        Operand::Literal(bits) => Some((bits, 0)),
                        Operand::Scalar { code: 125, .. } => Some((0, 0)),
                        Operand::Scalar { code, dwords: 2 }
                            if code % 2 == 0
                                && !is_exec_reg(Reg::S(code))
                                && code != crate::ir::VCC + 1 =>
                        {
                            let lo = inst
                                .read(Reg::S(code))
                                .and_then(|v| const_u32.get(&v).copied());
                            let hi = code
                                .checked_add(1)
                                .and_then(|c| inst.read(Reg::S(c)))
                                .and_then(|v| const_u32.get(&v).copied());
                            lo.zip(hi)
                        }
                        _ => None,
                    });
                    if let Some((lo_bits, hi_bits)) = pair {
                        if const_u32.insert(*lo_val, lo_bits) != Some(lo_bits) {
                            changed = true;
                        }
                        if const_u32.insert(*hi_val, hi_bits) != Some(hi_bits) {
                            changed = true;
                        }
                    }
                }
            }
        }
    }
    const_u32
}

pub(super) fn integer_mask_use(program: &Program, is_graphics: bool) -> IntegerMaskUse {
    use super::alu_spec::Ty;
    let mask_high = mask_high_values(program, is_graphics);
    let types = super::alu_spec::value_types(program, &HashSet::new(), is_graphics, &mask_high);
    let ty_of = |value: Value| types.get(&value).copied().unwrap_or(Ty::U32);
    let is_mask_pair = |inst: &Inst, operand: &Operand| -> bool {
        let Operand::Scalar { code, dwords: 2 } = *operand else {
            return false;
        };
        inst.read(Reg::S(code))
            .is_some_and(|value| ty_of(value) == Ty::Bool)
    };
    let is_mask_dword_any = |inst: &Inst, operand: &Operand| -> bool {
        let Operand::Scalar { code, .. } = *operand else {
            return false;
        };
        is_exec_reg(Reg::S(code))
            || inst
                .read(Reg::S(code))
                .is_some_and(|value| ty_of(value) == Ty::Bool)
    };
    let is_int_dword = |inst: &Inst, operand: &Operand| -> bool {
        let Operand::Scalar { code, .. } = *operand else {
            return false;
        };
        !is_exec_reg(Reg::S(code))
            && inst
                .read(Reg::S(code))
                .is_some_and(|value| ty_of(value) != Ty::Bool)
    };
    let inline_needs_lane = |operand: &Operand| -> bool {
        super::wide::inline_int64(operand).is_some_and(|(lo, hi)| {
            if program.wave64 {
                !((lo == 0 && hi == 0) || (lo == u32::MAX && hi == u32::MAX))
            } else {
                lo != 0 && lo != u32::MAX
            }
        })
    };
    let inline_needs_lane_b32 = |operand: &Operand| -> bool {
        super::inline_bits(operand).is_some()
            && !matches!(*operand, Operand::Const(128) | Operand::Const(193))
    };
    // A register pair (or, when `single`, its lone low dword in wave32)
    // whose low dword is not a boolean.
    let is_int_pair = |inst: &Inst, operand: &Operand, single: bool| -> bool {
        let Operand::Scalar { code, dwords } = *operand else {
            return false;
        };
        if dwords != if single { 1 } else { 2 } {
            return false;
        }
        inst.read(Reg::S(code))
            .is_some_and(|value| ty_of(value) != Ty::Bool)
    };
    let pair_hi_bool = |inst: &Inst, operand: &Operand| -> bool {
        program.wave64
            && matches!(operand, Operand::Scalar { code, dwords: 2 }
                if inst.read(Reg::S(code + 1)).is_some_and(|v| ty_of(v) == Ty::Bool))
    };
    let uses_exec = program_uses_exec(program);
    let keeps_old = program_keeps_old(program);
    let live = live_values(program, uses_exec, keeps_old, &HashSet::new());
    let const_u32 = collect_const_u32(program, uses_exec);
    let sgpr_const_32 = |inst: &Inst, operand: &Operand| -> Option<u32> {
        super::inline_bits(operand).or_else(|| match *operand {
            Operand::Literal(bits) => Some(bits),
            Operand::Scalar { code: 125, .. } => Some(0),
            Operand::Scalar { code, .. }
                if !is_exec_reg(Reg::S(code))
                    && !is_vcc_reg(Reg::S(code))
                    && code != crate::ir::M0 =>
            {
                inst.read(Reg::S(code))
                    .and_then(|v| const_u32.get(&v).copied())
            }
            _ => None,
        })
    };
    let sgpr_const_64 = |inst: &Inst, operand: &Operand| -> Option<(u32, u32)> {
        super::wide::inline_int64(operand).or_else(|| match *operand {
            Operand::Literal(bits) => Some((bits, 0)),
            Operand::Scalar { code: 125, .. } => Some((0, 0)),
            Operand::Scalar { code, dwords: 2 }
                if code % 2 == 0 && !is_exec_reg(Reg::S(code)) && !is_vcc_reg(Reg::S(code)) =>
            {
                let lo = inst
                    .read(Reg::S(code))
                    .and_then(|v| const_u32.get(&v).copied());
                let hi = code
                    .checked_add(1)
                    .and_then(|c| inst.read(Reg::S(c)))
                    .and_then(|v| const_u32.get(&v).copied());
                lo.zip(hi)
            }
            _ => None,
        })
    };
    let is_fold_const_32 = |inst: &Inst, operand: &Operand| -> bool {
        sgpr_const_32(inst, operand).is_some_and(|bits| bits == 0 || bits == u32::MAX)
    };
    let is_fold_const_64 = |inst: &Inst, operand: &Operand| -> bool {
        sgpr_const_64(inst, operand).is_some_and(|(lo, hi)| {
            if program.wave64 {
                (lo == 0 && hi == 0) || (lo == u32::MAX && hi == u32::MAX)
            } else {
                lo == 0 || lo == u32::MAX
            }
        })
    };
    let mut result = IntegerMaskUse {
        lane: has_split_wave64_exec(program),
        ballot: false,
    };
    let w64_cross_half_bool = |inst: &Inst, operand: &Operand, target_is_hi: bool| -> bool {
        if !program.wave64 {
            return false;
        }
        let Operand::Scalar { code, .. } = *operand else {
            return false;
        };
        let Some(val) = inst.read(Reg::S(code)) else {
            return false;
        };
        if ty_of(val) != Ty::Bool {
            return false;
        }
        let src_is_hi =
            code == crate::ir::EXEC + 1 || code == crate::ir::VCC + 1 || mask_high.contains(&val);
        src_is_hi != target_is_hi
    };
    for inst in program.blocks.iter().flat_map(|block| &block.insts) {
        let name = inst.name();
        let sources = super::operands(inst);
        let first_int_lane = |result: &mut IntegerMaskUse, inst: &Inst, operand: &Operand| {
            if !is_fold_const_64(inst, operand)
                && (inline_needs_lane(operand) || is_int_pair(inst, operand, false))
            {
                result.lane = true;
                result.ballot |= pair_hi_bool(inst, operand);
            }
        };
        let mark_lane = |result: &mut IntegerMaskUse| {
            result.lane = true;
        };
        let mark_ballot = |result: &mut IntegerMaskUse| {
            result.ballot = true;
        };
        let dest_is_mask = |inst: &Inst| -> bool {
            inst.writes.iter().any(|&(reg, val)| {
                is_exec_reg(reg) || (matches!(reg, Reg::S(_)) && ty_of(val) == Ty::Bool)
            })
        };
        match name {
            "s_mov_b32" => {
                if dest_is_mask(inst) {
                    if program.wave64 && inst.writes.iter().any(|&(reg, _)| is_exec_reg(reg)) {
                        let target_is_hi = inst
                            .writes
                            .iter()
                            .any(|&(reg, _)| reg == Reg::S(crate::ir::EXEC + 1));
                        if let Some(source) = sources.first()
                            && w64_cross_half_bool(inst, source, target_is_hi)
                        {
                            mark_ballot(&mut result);
                        }
                    } else if !program.wave64
                        && let Some(source) = sources.first()
                        && !is_fold_const_32(inst, source)
                        && (is_int_dword(inst, source) || inline_needs_lane_b32(source))
                    {
                        mark_lane(&mut result);
                    }
                } else if inst
                    .writes
                    .iter()
                    .find(|(reg, _)| *reg != Reg::Scc)
                    .is_some_and(|&(_, value)| ty_of(value) != Ty::Bool)
                    && sources
                        .first()
                        .is_some_and(|source| is_mask_dword_any(inst, source))
                {
                    mark_ballot(&mut result);
                }
            }
            "v_mov_b32" => {
                if super::emit_stage::valu_plain_no_mods(inst)
                    && sources
                        .first()
                        .is_some_and(|source| is_mask_dword_any(inst, source))
                {
                    mark_ballot(&mut result);
                }
            }
            "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32"
            | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32" | "s_not_b32" | "s_ff1_i32_b32"
            | "s_bcnt1_i32_b32" | "s_flbit_i32_b32" => {
                if dest_is_mask(inst) {
                    if program.wave64
                        && inst.writes.iter().any(|&(reg, _)| is_exec_reg(reg))
                        && !matches!(
                            name,
                            "s_ff1_i32_b32" | "s_bcnt1_i32_b32" | "s_flbit_i32_b32"
                        )
                    {
                        let target_is_hi = inst
                            .writes
                            .iter()
                            .any(|&(reg, _)| reg == Reg::S(crate::ir::EXEC + 1));
                        let count = if name == "s_not_b32" { 1 } else { 2 };
                        if sources
                            .iter()
                            .take(count)
                            .any(|s| w64_cross_half_bool(inst, s, target_is_hi))
                        {
                            mark_ballot(&mut result);
                        }
                    } else if !program.wave64
                        && matches!(
                            name,
                            "s_and_b32"
                                | "s_or_b32"
                                | "s_xor_b32"
                                | "s_andn2_b32"
                                | "s_orn2_b32"
                                | "s_nand_b32"
                                | "s_nor_b32"
                                | "s_xnor_b32"
                        )
                        && sources.iter().take(2).any(|s| {
                            !is_fold_const_32(inst, s)
                                && (is_int_dword(inst, s) || inline_needs_lane_b32(s))
                        })
                    {
                        mark_lane(&mut result);
                    }
                } else {
                    let count = if matches!(
                        name,
                        "s_ff1_i32_b32" | "s_bcnt1_i32_b32" | "s_flbit_i32_b32"
                    ) {
                        1
                    } else {
                        2
                    };
                    let ordinary_bool = !program.wave64
                        && matches!(
                            name,
                            "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32"
                        )
                        && inst
                            .writes
                            .iter()
                            .find(|(reg, _)| *reg != Reg::Scc)
                            .is_some_and(|&(reg, value)| {
                                matches!(reg, Reg::S(dst) if dst < crate::ir::VCC)
                                    && ty_of(value) == Ty::Bool
                            });
                    let live_scc = inst.write(Reg::Scc).is_some_and(|scc| live.contains(&scc));
                    if (!ordinary_bool || live_scc)
                        && sources
                            .iter()
                            .take(count)
                            .any(|s| is_mask_dword_any(inst, s))
                    {
                        mark_ballot(&mut result);
                    }
                }
            }
            "s_mov_b64" | "s_not_b64" => {
                if dest_is_mask(inst)
                    && let Some(source) = sources.first()
                {
                    first_int_lane(&mut result, inst, source);
                }
            }
            "s_bfm_b32" | "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" => {
                let writes_exec_b32 = inst.writes.iter().any(|&(reg, _)| {
                    if program.wave64 {
                        is_exec_reg(reg)
                    } else {
                        reg == Reg::S(crate::ir::EXEC)
                    }
                });
                if writes_exec_b32 {
                    mark_lane(&mut result);
                    if sources.iter().take(2).any(|s| is_mask_dword_any(inst, s)) {
                        mark_ballot(&mut result);
                    }
                }
            }
            "s_bitset0_b32" | "s_bitset1_b32" => {
                if inst.writes.iter().any(|&(reg, _)| {
                    if program.wave64 {
                        is_exec_reg(reg)
                    } else {
                        reg == Reg::S(crate::ir::EXEC)
                    }
                }) {
                    mark_lane(&mut result);
                }
            }
            "s_bitset0_b64" | "s_bitset1_b64" => {
                if dest_is_mask(inst) {
                    mark_lane(&mut result);
                }
            }
            "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" | "s_bfm_b64" => {
                if dest_is_mask(inst) {
                    mark_lane(&mut result);
                    let dword_ballot = if name == "s_bfm_b64" {
                        sources.iter().take(2).any(|s| is_mask_dword_any(inst, s))
                    } else {
                        sources.get(1).is_some_and(|s| is_mask_dword_any(inst, s))
                    };
                    if dword_ballot {
                        mark_ballot(&mut result);
                    }
                }
                if name != "s_bfm_b64"
                    && let Some(source) = sources.first()
                    && (is_mask_pair(inst, source) || pair_hi_bool(inst, source))
                {
                    mark_ballot(&mut result);
                }
            }
            "s_wqm_b32" => {
                if dest_is_mask(inst)
                    && !program.wave64
                    && let Some(source) = sources.first()
                    && !is_fold_const_32(inst, source)
                    && (is_int_dword(inst, source) || inline_needs_lane_b32(source))
                {
                    mark_lane(&mut result);
                }
            }
            "s_wqm_b64" => {
                if dest_is_mask(inst)
                    && let Some(source) = sources.first()
                {
                    first_int_lane(&mut result, inst, source);
                }
            }
            "s_andn1_wrexec_b64" | "s_andn2_wrexec_b64" => {
                if let Some(source) = sources.first() {
                    first_int_lane(&mut result, inst, source);
                }
            }
            "s_andn1_wrexec_b32" | "s_andn2_wrexec_b32" => {
                if !program.wave64
                    && let Some(source) = sources.first()
                    && !is_fold_const_32(inst, source)
                    && (is_int_dword(inst, source) || inline_needs_lane_b32(source))
                {
                    mark_lane(&mut result);
                }
            }
            name if saveexec_op(name).is_some() => {
                let is_b32 = saveexec_op(name).is_some_and(|(_, b32)| b32);
                if is_b32 {
                    if !program.wave64
                        && let Some(source) = sources.first()
                        && !is_fold_const_32(inst, source)
                        && (is_int_dword(inst, source) || inline_needs_lane_b32(source))
                    {
                        mark_lane(&mut result);
                    }
                } else if let Some(source) = sources.first() {
                    first_int_lane(&mut result, inst, source);
                }
            }
            "s_cbranch_vccz" | "s_cbranch_vccnz" => {
                if inst
                    .read(Reg::S(crate::ir::VCC))
                    .is_some_and(|v| ty_of(v) != Ty::Bool)
                {
                    mark_lane(&mut result);
                }
            }
            "v_cndmask_b32" => {
                if let Some(source) = sources.get(2) {
                    if program.wave64 {
                        first_int_lane(&mut result, inst, source);
                    } else if is_int_pair(inst, source, true) {
                        mark_lane(&mut result);
                    }
                }
            }
            "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => {
                if let Some(source) = sources.get(2) {
                    if program.wave64 {
                        first_int_lane(&mut result, inst, source);
                    } else if is_int_dword(inst, source) || inline_needs_lane_b32(source) {
                        mark_lane(&mut result);
                    }
                }
            }
            "s_cmp_eq_u64" | "s_cmp_lg_u64" => {
                for source in sources.iter().take(2) {
                    if matches!(source, Operand::Const(251 | 252))
                        || matches!(*source, Operand::Scalar { code, dwords: 2 }
                            if inst
                                .read(Reg::S(code))
                                .is_some_and(|v| ty_of(v) == Ty::Bool)
                                || (program.wave64
                                    && code
                                        .checked_add(1)
                                        .and_then(|c| inst.read(Reg::S(c)))
                                        .is_some_and(|v| ty_of(v) == Ty::Bool)))
                    {
                        mark_ballot(&mut result);
                    }
                }
            }
            "s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64" | "s_orn2_b64"
            | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64" => {
                if sources.len() >= 2 {
                    let left_mask = is_mask_pair(inst, &sources[0]);
                    let right_mask = is_mask_pair(inst, &sources[1]);
                    let mixed = (left_mask
                        && (inline_needs_lane(&sources[1])
                            || is_int_pair(inst, &sources[1], false)
                            || super::wide::inline_int64(&sources[1]).is_some()))
                        || (right_mask
                            && (inline_needs_lane(&sources[0])
                                || is_int_pair(inst, &sources[0], false)
                                || super::wide::inline_int64(&sources[0]).is_some()));
                    let both_int_to_mask = dest_is_mask(inst) && !left_mask && !right_mask;
                    if mixed || both_int_to_mask {
                        first_int_lane(&mut result, inst, &sources[0]);
                        first_int_lane(&mut result, inst, &sources[1]);
                        // An ordinary (integer) destination materialises the
                        // result mask with one ballot.
                        if mixed
                            && inst
                                .writes
                                .iter()
                                .find(|(reg, _)| *reg != Reg::Scc)
                                .is_some_and(|&(_, value)| ty_of(value) != Ty::Bool)
                        {
                            mark_ballot(&mut result);
                        }
                    }
                }
            }
            "s_cselect_b64" => {
                // Mask pair with a constant 0 or -1 (inline or SGPR-held):
                // no lane read (the constant folds), but an ordinary
                // destination materialises by ballot. Two integer pairs into a
                // mask destination extract bit `lane`.
                if sources.len() >= 2 {
                    let left_mask = is_mask_pair(inst, &sources[0]);
                    let right_mask = is_mask_pair(inst, &sources[1]);
                    let form = (left_mask && is_fold_const_64(inst, &sources[1]))
                        || (right_mask && is_fold_const_64(inst, &sources[0]));
                    if form
                        && inst
                            .writes
                            .iter()
                            .find(|(reg, _)| *reg != Reg::Scc)
                            .is_some_and(|&(_, value)| ty_of(value) != Ty::Bool)
                    {
                        mark_ballot(&mut result);
                    }
                    if dest_is_mask(inst) && !(left_mask && right_mask) && !form {
                        first_int_lane(&mut result, inst, &sources[0]);
                        first_int_lane(&mut result, inst, &sources[1]);
                    }
                }
            }
            "s_cselect_b32" => {
                if dest_is_mask(inst) {
                    if program.wave64 && inst.writes.iter().any(|&(reg, _)| is_exec_reg(reg)) {
                        let target_is_hi = inst
                            .writes
                            .iter()
                            .any(|&(reg, _)| reg == Reg::S(crate::ir::EXEC + 1));
                        if sources
                            .iter()
                            .take(2)
                            .any(|s| w64_cross_half_bool(inst, s, target_is_hi))
                        {
                            mark_ballot(&mut result);
                        }
                    } else if !program.wave64
                        && sources.iter().take(2).any(|s| {
                            !is_fold_const_32(inst, s)
                                && (is_int_dword(inst, s) || inline_needs_lane_b32(s))
                        })
                    {
                        mark_lane(&mut result);
                    }
                } else {
                    let ordinary_bool = !program.wave64
                        && inst
                            .writes
                            .iter()
                            .find(|(reg, _)| *reg != Reg::Scc)
                            .is_some_and(|&(reg, value)| {
                                matches!(reg, Reg::S(dst) if dst < crate::ir::VCC)
                                    && ty_of(value) == Ty::Bool
                            });
                    if !ordinary_bool && sources.iter().take(2).any(|s| is_mask_dword_any(inst, s))
                    {
                        mark_ballot(&mut result);
                    }
                }
            }
            _ => {}
        }
    }
    // A live ordinary-SGPR phi whose result is an integer dword but one of
    // whose arms is a mask dword: the mask arm reaches the phi as its packed
    // lane bits (one ballot on that edge). A promoted `Ty::Bool` ordinary-SGPR
    // phi with a `Ty::U32` arm folds known `0`/`-1` constants with zero
    // subgroup reads and otherwise extracts bit `lane` (`lane = true`, never
    // `ballot = true`).
    for block in &program.blocks {
        for phi in &block.phis {
            let Reg::S(code) = phi.reg else {
                continue;
            };
            if !live.contains(&phi.value) || (code >= crate::ir::VCC && !is_vcc_reg(phi.reg)) {
                continue;
            }
            if ty_of(phi.value) == Ty::U32 {
                // In wave32, the odd high half (`s5` of a `s[4:5]` `_b64` mask
                // pair) beside a promoted/bool `s4` phi lowers any `mask_high`
                // boolean arm straight to `0` (`put_mask_ballot` with `is_hi`)
                // and emits zero ballots; keep lone odd phis setting `ballot`.
                let paired_w32_hi = !program.wave64
                    && code % 2 == 1
                    && block
                        .phis
                        .iter()
                        .any(|p| p.reg == Reg::S(code - 1) && ty_of(p.value) == Ty::Bool)
                    && phi.args.iter().all(|&arg| {
                        arg == phi.value || ty_of(arg) != Ty::Bool || mask_high.contains(&arg)
                    });
                if !paired_w32_hi
                    && phi
                        .args
                        .iter()
                        .any(|&arg| arg != phi.value && ty_of(arg) == Ty::Bool)
                {
                    result.ballot = true;
                }
            } else if ty_of(phi.value) == Ty::Bool {
                if program.wave64
                    && code % 2 == 1
                    && block.phis.iter().any(|p| p.reg == Reg::S(code - 1))
                {
                    continue;
                }
                let partner_reg = if code % 2 == 0 {
                    Reg::S(code + 1)
                } else {
                    Reg::S(code - 1)
                };
                let phi_partner = program
                    .wave64
                    .then(|| block.phis.iter().find(|p| p.reg == partner_reg))
                    .flatten();
                for (pos, &arg) in phi.args.iter().enumerate() {
                    if arg == phi.value || ty_of(arg) != Ty::U32 {
                        continue;
                    }
                    let arg_const = const_u32.get(&arg).copied();
                    let is_fold_const = if program.wave64 {
                        let partner =
                            phi_partner
                                .and_then(|h| h.args.get(pos).copied())
                                .or_else(|| {
                                    block.preds.get(pos).and_then(|&pred| {
                                        crate::cfg::value_at_end(program, pred, partner_reg)
                                    })
                                });
                        let partner_bool = partner.is_some_and(|v| ty_of(v) == Ty::Bool);
                        let partner_const = partner.and_then(|v| const_u32.get(&v).copied());
                        !partner_bool
                            && matches!(
                                (arg_const, partner_const),
                                (Some(0), Some(0)) | (Some(u32::MAX), Some(u32::MAX))
                            )
                    } else {
                        matches!(arg_const, Some(0) | Some(u32::MAX))
                    };
                    if !is_fold_const {
                        result.lane = true;
                    }
                }
            }
        }
    }
    result
}

/// Values the emitter actually reads. The IR records an implicit EXEC read on
/// every vector instruction, and the old value of every written VGPR (lanes
/// outside EXEC keep it, and a DPP destination masked off or not fetched keeps
/// it); when EXEC is not modelled (`uses_exec` false) a value read only that
/// way must not keep a phi alive, and the same holds for `keeps_old` false. A
/// phi is live when a real read or another live phi names it.
pub(super) fn live_values(
    program: &Program,
    uses_exec: bool,
    keeps_old: bool,
    static_sampler_sites: &HashSet<(usize, usize)>,
) -> HashSet<Value> {
    live_values_with_dead_old_dst(
        program,
        uses_exec,
        keeps_old,
        static_sampler_sites,
        &HashMap::new(),
        &HashMap::new(),
    )
}

pub(super) fn live_values_with_dead_old_dst(
    program: &Program,
    uses_exec: bool,
    keeps_old: bool,
    static_sampler_sites: &HashSet<(usize, usize)>,
    dead_old_dst: &HashMap<(usize, usize, u8), Option<Value>>,
    disjoint_mixed_phis: &HashMap<Value, HashMap<Value, Value>>,
) -> HashSet<Value> {
    let mut live = HashSet::new();
    let operand_uses_sgpr = |operand: &Operand, sgpr: u8| {
        matches!(
            *operand,
            Operand::Scalar { code, dwords }
                if sgpr >= code && u16::from(sgpr) < u16::from(code) + u16::from(dwords)
        )
    };
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            let overridden_sampler = static_sampler_sites
                .contains(&(bi, ii))
                .then(|| {
                    if matches!(
                        super::parse_mimg(inst.name()),
                        Some(
                            super::MimgOp::Sample(_)
                                | super::MimgOp::Gather4(_)
                                | super::MimgOp::GetLod
                        )
                    ) && let Fields::Image {
                        rsrc,
                        addr,
                        sampler: Some(Operand::Scalar { code, dwords: 4 }),
                        ..
                    } = &inst.fields
                    {
                        Some((*code, rsrc, addr.as_slice()))
                    } else {
                        None
                    }
                })
                .flatten();
            let movrel_src_vgpr = if inst.name() == "v_movreld_b32"
                && let Fields::Valu(v) = &inst.fields
                && let Some(Operand::Vector { reg, .. }) = v.src.first()
            {
                Some(*reg)
            } else {
                None
            };
            let movrel_dst_vgpr = if inst.name() == "v_movrels_b32"
                && let Fields::Valu(v) = &inst.fields
                && let Some(Operand::Vector { reg, .. }) = v.dst
            {
                Some(reg)
            } else {
                None
            };
            for (reg, value) in &inst.reads {
                match *reg {
                    Reg::V(r) if inst.name() == "v_movrels_b32" && Some(r) != movrel_dst_vgpr => {}
                    Reg::V(r) if inst.name() == "v_movreld_b32" && Some(r) != movrel_src_vgpr => {}
                    Reg::S(code)
                        if !uses_exec
                            && (code == crate::ir::EXEC || code == crate::ir::EXEC + 1) => {}
                    Reg::S(code)
                        if !(uses_exec && is_exec_reg(*reg))
                            && overridden_sampler.is_some_and(|(s_base, rsrc, addr)| {
                                code >= s_base
                                    && code < s_base.saturating_add(4)
                                    && !operand_uses_sgpr(rsrc, code)
                                    && !addr.iter().any(|op| operand_uses_sgpr(op, code))
                            }) => {}
                    Reg::V(reg)
                        if (!keeps_old || dead_old_dst.contains_key(&(bi, ii, reg)))
                            && !uses_destination(program, inst, reg)
                            && inst
                                .writes
                                .iter()
                                .any(|(w, _)| matches!(w, Reg::V(written) if *written == reg)) =>
                    {
                        if keeps_old && let Some(Some(repl)) = dead_old_dst.get(&(bi, ii, reg)) {
                            live.insert(*repl);
                        }
                    }
                    _ => {
                        live.insert(*value);
                        if keeps_old
                            && let Reg::V(reg) = *reg
                            && let Some(Some(repl)) = dead_old_dst.get(&(bi, ii, reg))
                            && inst
                                .writes
                                .iter()
                                .any(|(w, _)| matches!(w, Reg::V(written) if *written == reg))
                        {
                            live.insert(*repl);
                        }
                    }
                }
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for block in &program.blocks {
            for phi in &block.phis {
                if live.contains(&phi.value) {
                    let repls = disjoint_mixed_phis.get(&phi.value);
                    for &arg in &phi.args {
                        let effective = repls.and_then(|m| m.get(&arg).copied()).unwrap_or(arg);
                        changed |= live.insert(effective);
                    }
                }
            }
        }
    }
    live
}

/// Values in the high dword of a saved mask pair. In wave32 the high dword is
/// zero on the hardware (and in wave64 it is the other lane half), so it is
/// not a whole 32-bit mask; a single-dword use of it is refused.
pub(super) fn mask_high_values(program: &Program, is_graphics: bool) -> HashSet<Value> {
    let types = super::alu_spec::value_types_raw(program, &HashSet::new(), is_graphics);
    let mut high = HashSet::new();
    for block in &program.blocks {
        for inst in &block.insts {
            // A carry-out into an ordinary SGPR pair: its second scalar
            // dword is the pair's high half, as for a compare.
            if super::wide::is_carry_op(inst.name()) {
                let mask: Vec<&(Reg, Value)> = inst
                    .writes
                    .iter()
                    .filter(|(reg, _)| matches!(reg, Reg::S(_)))
                    .collect();
                if let [(low, _), (_, value)] = mask.as_slice()
                    && !is_vcc_reg(*low)
                {
                    high.insert(*value);
                }
                continue;
            }
            if !is_vcc_compare(inst)
                && !matches!(
                    inst.name(),
                    "s_mov_b64"
                        | "s_not_b64"
                        | "s_and_b64"
                        | "s_or_b64"
                        | "s_xor_b64"
                        | "s_andn2_b64"
                        | "s_orn2_b64"
                        | "s_nand_b64"
                        | "s_nor_b64"
                        | "s_xnor_b64"
                        | "s_andn1_wrexec_b64"
                        | "s_andn2_wrexec_b64"
                        | "s_wqm_b64"
                        | "s_cselect_b64"
                )
                && !matches!(saveexec_op(inst.name()), Some((_, false)))
            {
                continue;
            }
            // The integer-pair forms of `s_xor_b64`/`s_cselect_b64`/etc. write
            // ordinary dwords; only the mask-pair forms have a high half
            // that is not a whole mask.
            if matches!(
                inst.name(),
                "s_xor_b64"
                    | "s_cselect_b64"
                    | "s_wqm_b64"
                    | "s_nand_b64"
                    | "s_nor_b64"
                    | "s_xnor_b64"
            ) && !writes_mask_pair_result(inst, &types)
            {
                continue;
            }
            if matches!(inst.name(), "s_mov_b64" | "s_not_b64")
                && !super::operands(inst)
                    .first()
                    .is_some_and(|op| super::bool_pair(inst, op, &types))
            {
                continue;
            }
            if matches!(
                inst.name(),
                "s_and_b64" | "s_or_b64" | "s_andn2_b64" | "s_orn2_b64"
            ) && !super::operands(inst)
                .iter()
                .take(2)
                .any(|op| super::bool_pair(inst, op, &types))
            {
                continue;
            }
            // A pair written to an ordinary SGPR pair has a user-visible high
            // half; a write to VCC or EXEC stays inside the mask model.
            let ordinary = inst.writes.first().is_some_and(|(reg, _)| {
                matches!(reg, Reg::S(_)) && !is_vcc_reg(*reg) && !is_exec_reg(*reg)
            });
            if !ordinary {
                continue;
            }
            if let Some(&(_, value)) = inst.writes.get(1) {
                high.insert(value);
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for block in &program.blocks {
            for phi in &block.phis {
                if phi.args.iter().any(|arg| high.contains(arg)) {
                    changed |= high.insert(phi.value);
                }
            }
        }
    }
    high
}

/// Whether a memory instruction needs the S4c guarded helper: a mask is
/// modelled and it is not the entry value (all lanes active). An EXEC phi at
/// a guard's merge is the mask of the arm the wave took once the branch is a
/// uniform ballot test, so it is predicated like any other mask.
pub(super) fn memory_guard_needed(program: &Program, inst: &Inst) -> bool {
    let Some(lo) = inst.read(Reg::S(crate::ir::EXEC)) else {
        return false;
    };
    let lo_is_entry = program
        .inputs
        .iter()
        .any(|(reg, input)| *reg == Reg::S(crate::ir::EXEC) && *input == lo);
    if !lo_is_entry {
        return true;
    }
    if !program.wave64 {
        return false;
    }
    !inst.read(Reg::S(crate::ir::EXEC + 1)).is_some_and(|hi| {
        program
            .inputs
            .iter()
            .any(|(reg, input)| *reg == Reg::S(crate::ir::EXEC + 1) && *input == hi)
    })
}

/// The values that can differ between the lanes of one wave (RFC 0013 section
/// 11.4). Every other value is wave-uniform: an SGPR holds one value for the
/// whole wave, so only what a lane computed can make it differ.
///
/// A value is lane-varying when it is a VGPR (or a VGPR input), a lane mask
/// (`EXEC`, `VCC`, an ordinary `Ty::Bool` mask dword or its `mask_high` high
/// half), anything a vector instruction wrote to an SGPR other than
/// `v_readfirstlane_b32` and `v_readlane_b32` with a uniform lane select, a
/// scalar result with a lane-varying operand (except wave-uniform `Reg::Scc`,
/// mask-to-integer bit scans/popcounts, and `Ty::U32` ballot materializations
/// whose SPIR-V emission produces one wave-uniform `u32`), or a phi with a
/// lane-varying argument (except a `Ty::Bool` / `mask_high` arm balloted into a
/// `Ty::U32` ordinary-SGPR phi).
pub(super) fn lane_varying_values(
    program: &Program,
    types: &HashMap<Value, Ty>,
    mask_high: &HashSet<Value>,
) -> HashSet<Value> {
    let is_mask_value = |reg: Reg, value: Value| -> bool {
        is_exec_reg(reg)
            || (reg != Reg::Scc
                && (types.get(&value).copied() == Some(Ty::Bool) || mask_high.contains(&value)))
    };
    let mut varying = HashSet::new();
    for &(reg, value) in &program.inputs {
        if matches!(reg, Reg::V(_)) || is_mask_value(reg, value) {
            varying.insert(value);
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for block in &program.blocks {
            for phi in &block.phis {
                if phi.reg == Reg::Scc || varying.contains(&phi.value) {
                    continue;
                }
                let ballot_arm_phi = matches!(phi.reg, Reg::S(code) if code < crate::ir::VCC)
                    && types.get(&phi.value).copied() != Some(Ty::Bool)
                    && !mask_high.contains(&phi.value);
                let arg_varying = phi.args.iter().any(|&arg| {
                    varying.contains(&arg)
                        && !(ballot_arm_phi
                            && (types.get(&arg).copied() == Some(Ty::Bool)
                                || mask_high.contains(&arg)))
                });
                if matches!(phi.reg, Reg::V(_)) || is_mask_value(phi.reg, phi.value) || arg_varying
                {
                    varying.insert(phi.value);
                    changed = true;
                }
            }
            for inst in &block.insts {
                let name = inst.name();
                let scalar_family = matches!(
                    inst.fields,
                    Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }
                );
                let lane_select_only = matches!(name, "v_readfirstlane_b32" | "v_readlane_b32");
                let mask_to_u32 = matches!(
                    name,
                    "s_bcnt1_i32_b32"
                        | "s_bcnt1_i32_b64"
                        | "s_ff1_i32_b32"
                        | "s_ff1_i32_b64"
                        | "s_flbit_i32_b32"
                        | "s_flbit_i32_b64"
                        | "s_flbit_i32_i64"
                        | "s_mov_b32"
                        | "s_cselect_b32"
                        | "s_cselect_b64"
                        | "s_and_b32"
                        | "s_or_b32"
                        | "s_xor_b32"
                        | "s_andn2_b32"
                        | "s_orn2_b32"
                        | "s_nand_b32"
                        | "s_nor_b32"
                        | "s_xnor_b32"
                        | "s_not_b32"
                        | "s_and_b64"
                        | "s_or_b64"
                        | "s_xor_b64"
                        | "s_andn2_b64"
                        | "s_orn2_b64"
                        | "s_nand_b64"
                        | "s_nor_b64"
                        | "s_xnor_b64"
                );
                for &(reg, value) in &inst.writes {
                    if reg == Reg::Scc || varying.contains(&value) {
                        continue;
                    }
                    let u32_scalar_dst = matches!(reg, Reg::S(_))
                        && !is_exec_reg(reg)
                        && types.get(&value).copied() != Some(Ty::Bool)
                        && !mask_high.contains(&value);
                    let operand_varying = inst.reads.iter().any(|&(r, v)| {
                        if lane_select_only && (matches!(r, Reg::V(_)) || is_exec_reg(r)) {
                            return false;
                        }
                        if mask_to_u32 && u32_scalar_dst && is_mask_value(r, v) {
                            return false;
                        }
                        varying.contains(&v)
                    });
                    let lane_value = matches!(reg, Reg::V(_))
                        || is_mask_value(reg, value)
                        || !(scalar_family || lane_select_only)
                        || operand_varying;
                    if lane_value && varying.insert(value) {
                        changed = true;
                    }
                }
            }
        }
    }
    varying
}

/// The scalar mask forms that write EXEC and an SGPR destination in one
/// instruction: `s_*_saveexec_*` and `s_andn{1,2}_wrexec_*`.
pub(super) fn is_exec_write_form(name: &str) -> bool {
    saveexec_op(name).is_some()
        || matches!(
            name,
            "s_andn1_wrexec_b32"
                | "s_andn1_wrexec_b64"
                | "s_andn2_wrexec_b32"
                | "s_andn2_wrexec_b64"
        )
}

/// The one-dword (wave32) forms of [`is_exec_write_form`].
pub(super) fn is_exec_write_b32(name: &str) -> bool {
    is_exec_write_form(name) && name.ends_with("b32")
}

/// Whether this is a compare into VCC or an SGPR pair (not `v_cmpx`), whose
/// result is written under EXEC: inactive lanes are zeroed.
pub(super) fn is_vcc_compare(inst: &Inst) -> bool {
    let name = inst.name();
    name.starts_with("v_cmp") && !name.starts_with("v_cmpx")
}

/// Whether `inst` reads the old value of VGPR `reg` as an operand, not only
/// as the value EXEC-masked lanes keep when it is written. That covers every
/// register operand the IR records (VALU sources, a FLAT address or store
/// data, ...): `global_load_dword v1, v1, ...` reads v1 as its address.
/// `v_fmac` and `v_mac` also accumulate into their destination.
pub(super) fn uses_destination(program: &Program, inst: &Inst, reg: u8) -> bool {
    reads_old_destination_reg(inst, reg)
        || crate::ir::operand_reads(program, inst).contains(&Reg::V(reg))
}

/// Whether `inst`'s lowering reads the old value of VGPR `reg` as the
/// destination's previous contents: identical to [`reads_old_destination`],
/// except multi-dword `d16` buffer loads (`buffer_load_format_d16_xyz`) only
/// preserve [`super::typed_buffer::buffer_d16_kept_reg`].
pub(super) fn reads_old_destination_reg(inst: &Inst, reg: u8) -> bool {
    if let Some(kept) = super::typed_buffer::buffer_d16_kept_reg(inst) {
        return kept == reg;
    }
    reads_old_destination(inst)
}

/// Whether `inst`'s lowering reads its destination's old value as the
/// destination's previous contents: an accumulator (`v_fmac_f32`, `v_mac_f32`,
/// `v_fmac_f16`, `v_pk_fmac_f16`), a kept half (a scalar 16-bit op or
/// `v_fma_mix*_f16` writing one half, the f16 `v_interp_p2_f16` kept half, or
/// a `d16` buffer load preserving an untouched half), or an SDWA `dst_unused`
/// preserve. Packed 16-bit ops and the 32-bit pack conversions
/// (`v_mad_{u32_u16,i32_i16}`, `v_cvt_pk_*`, `v_cvt_pknorm_*`) replace the
/// whole dword and do not read it, unlike the wider [`uses_destination`]
/// above, which also counts a named source operand.
/// Whether any instruction writes a partial-width 16-bit half without being a
/// true arithmetic accumulator (`v_cvt_f16_f32`, `v_interp_p2_f16`, and
/// non-accumulator scalar 16-bit `HalfOp`s).
fn program_uses_partial_half_write(program: &Program) -> bool {
    program.blocks.iter().flat_map(|b| &b.insts).any(|inst| {
        let name = inst.name();
        if name == "v_interp_p2_f16" {
            return true;
        }
        if name == "v_cvt_f16_f32" {
            return reads_old_destination(inst);
        }
        matches!(
            super::half::half_op(name),
            Some(
                HalfOp::F16 { packed: false, .. }
                    | HalfOp::Int { packed: false, .. }
                    | HalfOp::Rcp
                    | HalfOp::Rsq
                    | HalfOp::Mix { .. }
                    | HalfOp::CvtF16 { .. }
                    | HalfOp::CvtInt { .. }
            )
        ) && reads_old_destination(inst)
    })
}

/// Whether any instruction in `program` preserves an old VGPR destination
/// (`uses_exec`, DPP, relative moves, SDWA preserve, `d16` buffer/LDS reads,
/// `v_writelane_b32`, `permlane_keeps_old`, or non-accumulator partial-half
/// writes) — explicitly excluding true accumulators (`v_fmac_*`, `v_mac_*`,
/// `v_pk_fmac_f16`).
pub(super) fn program_keeps_old(program: &Program) -> bool {
    program_uses_exec(program)
        || program_uses_dpp(program)
        || program.blocks.iter().flat_map(|b| &b.insts).any(|inst| {
            matches!(
                inst.name(),
                "v_movrels_b32" | "v_movreld_b32" | "v_writelane_b32"
            ) || super::emit_stage::permlane_keeps_old(inst)
        })
        || program_uses_sdwa_preserve(program)
        || super::typed_buffer::program_uses_buffer_d16(program)
        || super::memory_helpers::program_uses_lds_d16_read(program)
        || program_uses_partial_half_write(program)
}

pub(super) fn reads_old_destination(inst: &Inst) -> bool {
    if matches!(
        inst.name(),
        "v_fmac_f32" | "v_mac_f32" | "v_fmac_f16" | "v_interp_p2_f16" | "v_writelane_b32"
    ) || super::memory_helpers::lds_d16_read(inst.name())
    {
        return true;
    }
    if super::typed_buffer::buffer_d16_kept_reg(inst).is_some() {
        return true;
    }
    if let Fields::Valu(value) = &inst.fields
        && let Some(sdwa) = value.sdwa
    {
        return sdwa.dst_sel != 6 && sdwa.dst_unused == 2;
    }
    if super::emit_stage::permlane_keeps_old(inst) {
        return true;
    }
    if inst.name() == "v_cvt_f16_f32" {
        return true;
    }
    match super::half::half_op(inst.name()) {
        Some(HalfOp::F16 { packed, .. } | HalfOp::Int { packed, .. }) => !packed,
        Some(
            HalfOp::Fmac
            | HalfOp::Rcp
            | HalfOp::Rsq
            | HalfOp::PkFmac
            | HalfOp::Mix { .. }
            | HalfOp::CvtF16 { .. }
            | HalfOp::CvtInt { .. },
        ) => true,
        Some(HalfOp::MadU32 { .. } | HalfOp::CvtPk { .. } | HalfOp::PkNorm { .. }) | None => false,
    }
}

/// Whether the value `inst` writes to a VGPR can still carry that register's
/// old value: the lowering reads the old destination
/// ([`reads_old_destination`], in every lane, whatever EXEC holds), EXEC is
/// modelled and not known all-active at `inst` (lanes outside the mask keep
/// the old value, including a masked load's destination), or the instruction
/// carries a DPP that can leave a lane unwritten (a partial destination
/// mask, or `bound_ctrl` 0 keeping the old destination on a failed fetch).
/// A DPP16 with full row/bank masks and `bound_ctrl` set replaces every
/// lane (`dpp_dest_enable` is `None` and the base result is selected
/// unconditionally in the lowering), so it does not flow; DPP8 always can
/// (a failed fetch in a partial wave keeps the old destination). This is
/// the one keep-old predicate the undefined-input gate (#351) and the
/// barycentric guard share for tainting a written value from its old
/// destination.
pub(super) fn old_value_flows(
    program: &Program,
    inst: &Inst,
    uses_exec: bool,
    all_active: &HashSet<Value>,
    hi_all_active: &HashSet<Value>,
) -> bool {
    if reads_old_destination(inst) {
        return true;
    }
    let exec_all = exec_is_all_active(program, inst, uses_exec, all_active, hi_all_active);
    if !exec_all {
        return true;
    }
    let Fields::Valu(value) = &inst.fields else {
        return false;
    };
    match value.dpp {
        Some(Dpp::Row {
            row_mask,
            bank_mask,
            bound_ctrl,
            ..
        }) => {
            let rows: u8 = if program.wave64 { 0xF } else { 0x3 };
            !(bound_ctrl && row_mask & rows == rows && bank_mask == 0xF)
        }
        Some(Dpp::Lanes { .. }) => true,
        None => false,
    }
}

/// Values with a definition in the module: push SGPRs, thread ids, group ids,
/// instruction results and phis. An implicit input (EXEC, a VGPR read before
/// written) is not one by default; with EXEC modelled, the stage emitter defines
/// the ones that matter and adds them here. A live phi that needs any other is
/// refused instead of naming an undefined id.
pub(super) fn defined_values(
    program: &Program,
    sgprs: &[(u8, Value)],
    thread_ids: &[(Value, u8)],
    group_ids: &[(Value, u8)],
) -> HashSet<Value> {
    let mut values = HashSet::new();
    for (_, value) in sgprs {
        values.insert(*value);
    }
    for &(value, _) in thread_ids {
        values.insert(value);
    }
    for &(value, _) in group_ids {
        values.insert(value);
    }
    for block in &program.blocks {
        for inst in &block.insts {
            for (_, value) in &inst.writes {
                values.insert(*value);
            }
        }
        for phi in &block.phis {
            values.insert(phi.value);
        }
    }
    values
}

/// Abstract state of unlaunched mask bits (either wave32 upper 32 bits `32..64`
/// or unlaunched lanes `t..wave_width` in a partial wave). `SCC = (mask != 0)`
/// matches the subgroup ballot only when every unlaunched bit is `Zero`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum UnlaunchedBits {
    Zero,
    AllOnes,
    Unknown,
}

/// Abstract state maps for unlaunched mask bits across a shader.
pub(super) struct UnlaunchedMaskState {
    pub(super) wave32_upper: HashMap<Value, UnlaunchedBits>,
    /// Tracked hardware `EXEC_HI` (`32..64`) state at each `(block_idx, inst_idx)`
    /// in wave32, immune to `ir.rs` leaving `Reg::S(EXEC + 1)` unwritten on
    /// `_b64` `saveexec`/`wrexec` instructions.
    pub(super) wave32_exec_hi_at: HashMap<(usize, usize), UnlaunchedBits>,
    pub(super) partial_active: Option<HashMap<Value, UnlaunchedBits>>,
    pub(super) set_inactive: SetInactiveAnalysis,
}

/// Abstract unlaunched-lane data state for a VGPR SSA `Value` in a partial wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum UnlaunchedUniformState {
    Top,
    Unwritten,
    Uniform(HelperUniform),
    Conflict,
}

/// Strictly scoped pure `set.inactive` uniform fill recognition and
/// `unlaunched_uniform` tracking across a shader.
#[derive(Default)]
pub(super) struct SetInactiveAnalysis {
    pub(super) pure_fill_exec_values: HashSet<Value>,
    /// Maps VGPR `Value` written inside a pure `set.inactive` fill to
    /// `(K, is_or_saveexec)`.
    pub(super) pure_fill_writes: HashMap<Value, (HelperUniform, bool)>,
    pub(super) unlaunched_states: HashMap<Value, UnlaunchedUniformState>,
    pub(super) unlaunched_uniform: HashMap<Value, HelperUniform>,
}

impl UnlaunchedMaskState {
    /// Whether any EXEC input, phi, or write *outside* strictly scoped pure
    /// `set.inactive` uniform fills (plus `extra_exempt`) may enable an unlaunched lane.
    pub(super) fn exec_may_enable_unlaunched_outside_fills_with(
        &self,
        program: &Program,
        extra_exempt: &HashSet<Value>,
    ) -> bool {
        let Some(partial) = &self.partial_active else {
            return false;
        };
        let unsafe_value = |value: &Value| partial.get(value) != Some(&UnlaunchedBits::Zero);
        program
            .inputs
            .iter()
            .filter(|(reg, _)| is_exec_reg(*reg))
            .any(|(_, value)| unsafe_value(value))
            || program.blocks.iter().any(|block| {
                block
                    .phis
                    .iter()
                    .any(|phi| is_exec_reg(phi.reg) && unsafe_value(&phi.value))
                    || block.insts.iter().any(|inst| {
                        inst.writes.iter().any(|(reg, value)| {
                            is_exec_reg(*reg)
                                && !self.set_inactive.pure_fill_exec_values.contains(value)
                                && !extra_exempt.contains(value)
                                && unsafe_value(value)
                        })
                    })
            })
    }

    /// Whether a mask value (and optional high dword in Wave64) has zero unlaunched bits.
    pub(super) fn pair_values_unlaunched_zero(
        &self,
        program: &Program,
        lo: Value,
        hi: Option<Value>,
    ) -> bool {
        self.partial_active.as_ref().is_none_or(|partial| {
            partial.get(&lo) == Some(&UnlaunchedBits::Zero)
                && (!program.wave64
                    || hi.is_some_and(|hv| partial.get(&hv) == Some(&UnlaunchedBits::Zero)))
        })
    }

    pub(super) fn unlaunched_state(&self, value: Value) -> UnlaunchedUniformState {
        if self.partial_active.is_none() {
            return UnlaunchedUniformState::Unwritten;
        }
        self.set_inactive
            .unlaunched_states
            .get(&value)
            .copied()
            .unwrap_or(UnlaunchedUniformState::Conflict)
    }

    pub(super) fn unlaunched_uniform(&self, value: Value) -> Option<HelperUniform> {
        self.set_inactive.unlaunched_uniform.get(&value).copied()
    }

    /// Whether the `EXEC` register read by `inst` at `site` has provably zero
    /// unlaunched bits (`32..64` in wave32 and `t..wave_width` in partial waves).
    pub(super) fn read_exec_unlaunched_zero(
        &self,
        program: &Program,
        inst: &Inst,
        site: (usize, usize),
    ) -> bool {
        let partial_ok = self.partial_active.as_ref().is_none_or(|partial| {
            let lo_ok = inst
                .read(Reg::S(crate::ir::EXEC))
                .is_some_and(|v| partial.get(&v) == Some(&UnlaunchedBits::Zero));
            let hi_ok = !program.wave64
                || inst
                    .read(Reg::S(crate::ir::EXEC + 1))
                    .is_some_and(|v| partial.get(&v) == Some(&UnlaunchedBits::Zero));
            lo_ok && hi_ok
        });
        let w32_hi_ok =
            program.wave64 || self.wave32_exec_hi_at.get(&site) == Some(&UnlaunchedBits::Zero);
        partial_ok && w32_hi_ok
    }

    /// Whether a 2-dword mask operand `(code, lo, hi)` at `site` has provably
    /// zero unlaunched bits (matching hardware `SCC` on 64-bit compares/ballots).
    pub(super) fn pair_is_unlaunched_zero(
        &self,
        program: &Program,
        site: (usize, usize),
        code: u8,
        lo: Value,
        hi: Option<Value>,
    ) -> bool {
        let partial_ok = self.partial_active.as_ref().is_none_or(|partial| {
            partial.get(&lo) == Some(&UnlaunchedBits::Zero)
                && (!program.wave64
                    || hi.is_some_and(|hv| partial.get(&hv) == Some(&UnlaunchedBits::Zero)))
        });
        let w32_hi_ok = program.wave64
            || if is_exec_reg(Reg::S(code)) {
                self.wave32_exec_hi_at.get(&site) == Some(&UnlaunchedBits::Zero)
            } else {
                hi.is_some_and(|hv| self.wave32_upper.get(&hv) == Some(&UnlaunchedBits::Zero))
            };
        partial_ok && w32_hi_ok
    }

    /// Whether a mask-writing SOP instruction at `site` writes a mask whose
    /// unlaunched bits are provably zero (matching `wave.rs::write_mask_scc`).
    pub(super) fn mask_write_unlaunched_zero(
        &self,
        program: &Program,
        inst: &Inst,
        site: (usize, usize),
    ) -> bool {
        let name = inst.name();
        let is_saveexec = is_exec_write_form(name);
        let is_b32_mask = is_exec_write_b32(name)
            || (!program.wave64 && (name.ends_with("_b32") || name == "s_ashr_i32"));
        if !program.wave64 && !is_b32_mask {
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
            if result_hi
                .is_none_or(|val| self.wave32_upper.get(&val) != Some(&UnlaunchedBits::Zero))
            {
                return false;
            }
        }
        let needed = if program.wave64 && !is_b32_mask { 2 } else { 1 };
        if let Some(partial) = &self.partial_active {
            let checked: Vec<Value> = inst
                .writes
                .iter()
                .filter(|(reg, _)| *reg != Reg::Scc && (!is_saveexec || is_exec_reg(*reg)))
                .map(|(_, val)| *val)
                .take(needed)
                .collect();
            if checked.len() != needed
                || !checked
                    .iter()
                    .all(|val| partial.get(val) == Some(&UnlaunchedBits::Zero))
            {
                return false;
            }
        }
        if !program.wave64 && is_saveexec && !is_b32_mask {
            return self.wave32_exec_hi_at.get(&site) == Some(&UnlaunchedBits::Zero);
        }
        true
    }
}

#[derive(Clone, Copy)]
enum UnlaunchedPass {
    Wave32Upper,
    PartialActive {
        lo_unlaunched: bool,
        quad_aligned: bool,
    },
}

fn join_unlaunched(a: Option<UnlaunchedBits>, b: Option<UnlaunchedBits>) -> Option<UnlaunchedBits> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(x), Some(y)) if x == y => Some(x),
        _ => Some(UnlaunchedBits::Unknown),
    }
}

fn not_unlaunched(a: UnlaunchedBits) -> UnlaunchedBits {
    match a {
        UnlaunchedBits::Zero => UnlaunchedBits::AllOnes,
        UnlaunchedBits::AllOnes => UnlaunchedBits::Zero,
        UnlaunchedBits::Unknown => UnlaunchedBits::Unknown,
    }
}

fn and_unlaunched(a: UnlaunchedBits, b: UnlaunchedBits) -> UnlaunchedBits {
    match (a, b) {
        (UnlaunchedBits::Zero, _) | (_, UnlaunchedBits::Zero) => UnlaunchedBits::Zero,
        (UnlaunchedBits::AllOnes, x) | (x, UnlaunchedBits::AllOnes) => x,
        _ => UnlaunchedBits::Unknown,
    }
}

fn or_unlaunched(a: UnlaunchedBits, b: UnlaunchedBits) -> UnlaunchedBits {
    match (a, b) {
        (UnlaunchedBits::Zero, x) | (x, UnlaunchedBits::Zero) => x,
        (UnlaunchedBits::AllOnes, _) | (_, UnlaunchedBits::AllOnes) => UnlaunchedBits::AllOnes,
        _ => UnlaunchedBits::Unknown,
    }
}

fn xor_unlaunched(a: UnlaunchedBits, b: UnlaunchedBits) -> UnlaunchedBits {
    match (a, b) {
        (UnlaunchedBits::Zero, x) | (x, UnlaunchedBits::Zero) => x,
        (UnlaunchedBits::AllOnes, UnlaunchedBits::AllOnes) => UnlaunchedBits::Zero,
        _ => UnlaunchedBits::Unknown,
    }
}

fn eval_saveexec_unlaunched(
    op: SaveExecOp,
    src: UnlaunchedBits,
    old: UnlaunchedBits,
) -> UnlaunchedBits {
    match op {
        SaveExecOp::And => and_unlaunched(src, old),
        SaveExecOp::Or => or_unlaunched(src, old),
        SaveExecOp::Xor => xor_unlaunched(src, old),
        SaveExecOp::AndN2 => and_unlaunched(src, not_unlaunched(old)),
        SaveExecOp::OrN2 => or_unlaunched(src, not_unlaunched(old)),
        SaveExecOp::Nand => not_unlaunched(and_unlaunched(src, old)),
        SaveExecOp::Nor => not_unlaunched(or_unlaunched(src, old)),
        SaveExecOp::Xnor => not_unlaunched(xor_unlaunched(src, old)),
        SaveExecOp::AndN1 => and_unlaunched(not_unlaunched(src), old),
        SaveExecOp::OrN1 => or_unlaunched(not_unlaunched(src), old),
    }
}

fn eval_mask_unlaunched(
    name: &str,
    a: Option<UnlaunchedBits>,
    b: Option<UnlaunchedBits>,
) -> Option<UnlaunchedBits> {
    match name {
        // `s_wqm` preserves unlaunched bits only when nibbles cannot straddle
        // the launched boundary (Wave32Upper at bit 32, Fragment quads, or
        // Compute/Mesh with `total_threads % 4 == 0`); non-quad-aligned partial
        // waves are handled explicitly by `wqm_unlaunched` in `run_unlaunched_pass`.
        "s_mov_b64" | "s_wqm_b64" => a,
        "s_not_b64" => a.map(not_unlaunched),
        "s_and_b64" => a.zip(b).map(|(x, y)| and_unlaunched(x, y)),
        "s_or_b64" => a.zip(b).map(|(x, y)| or_unlaunched(x, y)),
        "s_xor_b64" => a.zip(b).map(|(x, y)| xor_unlaunched(x, y)),
        "s_andn2_b64" => a.zip(b).map(|(x, y)| and_unlaunched(x, not_unlaunched(y))),
        "s_orn2_b64" => a.zip(b).map(|(x, y)| or_unlaunched(x, not_unlaunched(y))),
        "s_nand_b64" => a.zip(b).map(|(x, y)| not_unlaunched(and_unlaunched(x, y))),
        "s_nor_b64" => a.zip(b).map(|(x, y)| not_unlaunched(or_unlaunched(x, y))),
        "s_xnor_b64" => a.zip(b).map(|(x, y)| not_unlaunched(xor_unlaunched(x, y))),
        // A mask `s_cselect_b64` picks either source by SCC: its
        // unlaunched bits are known only when both sources agree.
        "s_cselect_b64" => Some(match (a, b) {
            (Some(x), Some(y)) if x == y => x,
            _ => UnlaunchedBits::Unknown,
        }),
        _ => Some(UnlaunchedBits::Unknown),
    }
}

fn is_const_zero_dword(
    const_u32: &HashMap<Value, u32>,
    inst: &Inst,
    op: &Operand,
    high: bool,
) -> bool {
    if high {
        if let Some((_, hi)) = super::wide::inline_int64(op) {
            return hi == 0;
        }
        return matches!(*op, Operand::Scalar { code, dwords: 2 }
            if inst.read(Reg::S(code + 1)).is_some_and(|v| const_u32.get(&v) == Some(&0)));
    }
    if let Some(bits) = super::inline_bits(op) {
        return bits == 0;
    }
    matches!(*op, Operand::Scalar { code, .. }
        if inst.read(Reg::S(code)).is_some_and(|v| const_u32.get(&v) == Some(&0)))
}

/// The instructions the unlaunched-bit passes model. `s_wqm_b64` is modelled by
/// both passes (the wave32 upper dword of a widened mask is the source's, since
/// bit 32 is quad-aligned), while `s_wqm_b32` is modelled by the partial-wave
/// pass alone (the only one tracking the low dword). When `!quad_aligned`,
/// nibble-OR can cross the launched boundary and enable unlaunched bits unless
/// the source dword is provably zero.
fn is_modeled_unlaunched_inst(inst: &Inst, pass: UnlaunchedPass, wave64: bool) -> bool {
    let name = inst.name();
    let writes_exec = inst.writes.iter().any(|&(r, _)| is_exec_reg(r));
    name == "s_wqm_b64"
        || (((!wave64 && name == "s_wqm_b32")
            || ((!wave64 || writes_exec)
                && matches!(
                    name,
                    "s_and_b32"
                        | "s_or_b32"
                        | "s_xor_b32"
                        | "s_andn2_b32"
                        | "s_orn2_b32"
                        | "s_nand_b32"
                        | "s_nor_b32"
                        | "s_xnor_b32"
                        | "s_not_b32"
                        | "s_cselect_b32"
                        | "s_bitset0_b32"
                ))
            || (wave64 && writes_exec && name == "s_bitset1_b32"))
            && matches!(pass, UnlaunchedPass::PartialActive { .. }))
        || name.starts_with("v_cmpx_")
        || is_vcc_compare_name(name)
        || super::wide::is_carry_op(name)
        || saveexec_op(name).is_some()
        || matches!(
            name,
            "s_mov_b32"
                | "s_mov_b64"
                | "s_not_b64"
                | "s_and_b64"
                | "s_or_b64"
                | "s_xor_b64"
                | "s_andn2_b64"
                | "s_orn2_b64"
                | "s_nand_b64"
                | "s_nor_b64"
                | "s_xnor_b64"
                | "s_andn1_wrexec_b32"
                | "s_andn1_wrexec_b64"
                | "s_andn2_wrexec_b32"
                | "s_andn2_wrexec_b64"
                | "s_cselect_b64"
        )
}

fn is_vcc_compare_name(name: &str) -> bool {
    name.starts_with("v_cmp") && !name.starts_with("v_cmpx")
}

fn run_unlaunched_pass(
    program: &Program,
    const_u32: &HashMap<Value, u32>,
    mask_high: &HashSet<Value>,
    entry_preheader: bool,
    pass: UnlaunchedPass,
    is_graphics: bool,
) -> (
    HashMap<Value, UnlaunchedBits>,
    HashMap<(usize, usize), UnlaunchedBits>,
) {
    // Only the mask-pair forms of `s_xor_b64`/`s_cselect_b64` are modelled
    // below; their integer-pair forms keep the seeded Unknown state.
    let types = super::alu_spec::value_types(program, &HashSet::new(), is_graphics, mask_high);
    let mut state: HashMap<Value, UnlaunchedBits> = HashMap::new();
    for &(reg, value) in &program.inputs {
        let initial = if is_exec_reg(reg) {
            UnlaunchedBits::Zero
        } else {
            UnlaunchedBits::Unknown
        };
        state.insert(value, initial);
    }
    for (&value, &bits) in const_u32 {
        let known = match bits {
            0 => UnlaunchedBits::Zero,
            u32::MAX => UnlaunchedBits::AllOnes,
            _ => UnlaunchedBits::Unknown,
        };
        state.insert(value, known);
    }
    let track_hi_valid = program.wave64 && matches!(pass, UnlaunchedPass::PartialActive { .. });
    let hi_valid: HashSet<Value> = if track_hi_valid {
        let mut hi_seeds: HashSet<Value> = const_u32.keys().copied().collect();
        for &(reg, value) in &program.inputs {
            if reg == Reg::S(crate::ir::EXEC + 1) {
                hi_seeds.insert(value);
            }
        }
        pruned_greatest_fixpoint(program, entry_preheader, &hi_seeds, |inst, premise, out| {
            let name = inst.name();
            if name.starts_with("v_cmpx_") {
                for &(reg, val) in &inst.writes {
                    if reg == Reg::S(crate::ir::EXEC + 1) {
                        out.push(val);
                    }
                }
                return;
            }
            if is_vcc_compare_name(name) || super::wide::is_carry_op(name) {
                if let Some((_, val)) = inst
                    .writes
                    .iter()
                    .copied()
                    .filter(|(reg, _)| matches!(reg, Reg::S(_)))
                    .nth(1)
                {
                    out.push(val);
                }
                return;
            }
            let Fields::Sop { src, .. } = &inst.fields else {
                return;
            };
            match name {
                "s_mov_b32" => {
                    if let [(Reg::S(dst), dst_val)] = inst.writes.as_slice() {
                        if *dst == crate::ir::EXEC + 1 {
                            out.push(*dst_val);
                        } else if !is_exec_reg(Reg::S(*dst))
                            && !is_vcc_reg(Reg::S(*dst))
                            && let Some(Operand::Scalar { code, .. }) = src.first()
                            && let Some(src_val) = inst.read(Reg::S(*code))
                            && premise.contains(&src_val)
                        {
                            out.push(*dst_val);
                        }
                    }
                }
                "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32"
                | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32" | "s_not_b32" | "s_cselect_b32"
                | "s_bitset0_b32" => {
                    for &(reg, val) in &inst.writes {
                        if reg == Reg::S(crate::ir::EXEC + 1) {
                            out.push(val);
                        }
                    }
                }
                "s_mov_b64" | "s_wqm_b64" | "s_not_b64" | "s_and_b64" | "s_or_b64"
                | "s_xor_b64" | "s_andn2_b64" | "s_orn2_b64" | "s_nand_b64" | "s_nor_b64"
                | "s_xnor_b64" | "s_cselect_b64" => {
                    if !matches!(
                        name,
                        "s_xor_b64" | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64" | "s_cselect_b64"
                    ) || writes_mask_pair_result(inst, &types)
                        || cselect_const_form(inst, &types, const_u32)
                        || xor_mixed_form(inst, &types)
                    {
                        if let Some((_, val)) = inst
                            .writes
                            .iter()
                            .copied()
                            .filter(|(reg, _)| *reg != Reg::Scc)
                            .nth(1)
                        {
                            out.push(val);
                        }
                    }
                }
                name if matches!(saveexec_op(name), Some((_, false)))
                    || matches!(name, "s_andn1_wrexec_b64" | "s_andn2_wrexec_b64") =>
                {
                    if let Some((_, val)) = inst
                        .writes
                        .iter()
                        .copied()
                        .filter(|(reg, _)| *reg != Reg::Scc && !is_exec_reg(*reg))
                        .nth(1)
                    {
                        out.push(val);
                    }
                    for &(reg, val) in &inst.writes {
                        if reg == Reg::S(crate::ir::EXEC + 1) {
                            out.push(val);
                        }
                    }
                }
                _ => {}
            }
        })
    } else {
        HashSet::new()
    };

    for block in &program.blocks {
        for inst in &block.insts {
            if is_modeled_unlaunched_inst(inst, pass, program.wave64)
                && (!matches!(
                    inst.name(),
                    "s_xor_b64" | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64" | "s_cselect_b64"
                ) || writes_mask_pair_result(inst, &types)
                    || cselect_const_form(inst, &types, const_u32)
                    || xor_mixed_form(inst, &types))
            {
                continue;
            }
            for &(_, value) in &inst.writes {
                state.entry(value).or_insert(UnlaunchedBits::Unknown);
            }
        }
    }

    let read_pair_dword = |state: &HashMap<Value, UnlaunchedBits>,
                           exec_hi_override: Option<UnlaunchedBits>,
                           inst: &Inst,
                           op: &Operand,
                           high: bool|
     -> Option<Option<UnlaunchedBits>> {
        if let UnlaunchedPass::PartialActive {
            lo_unlaunched: false,
            ..
        } = pass
            && !high
        {
            return Some(Some(UnlaunchedBits::Zero));
        }
        if high
            && let Some(hi) = exec_hi_override
            && (matches!(*op, Operand::Const(252))
                || matches!(
                    *op,
                    Operand::Scalar { code, dwords: 2 } if code == crate::ir::EXEC
                ))
        {
            return Some(Some(hi));
        }
        // An inline integer constant's dword: all-zero bits are provably
        // zero at every unlaunched position, all-ones likewise; a mixed
        // constant is unknown there.
        if let Some((lo, hi)) = super::wide::inline_int64(op) {
            let bits = if high { hi } else { lo };
            return Some(Some(match bits {
                0 => UnlaunchedBits::Zero,
                u32::MAX => UnlaunchedBits::AllOnes,
                _ => UnlaunchedBits::Unknown,
            }));
        }
        let reg = match *op {
            Operand::Scalar { code, dwords: 2 } => {
                if !high {
                    inst.read(Reg::S(code))
                } else if code == crate::ir::EXEC {
                    inst.read(Reg::S(crate::ir::EXEC + 1))
                        .or_else(|| inst.read(Reg::S(crate::ir::EXEC)))
                } else {
                    inst.read(Reg::S(code + 1))
                }
            }
            Operand::Scalar { code, dwords: 1 } if !high => inst.read(Reg::S(code)),
            Operand::Const(252) => {
                if high {
                    inst.read(Reg::S(crate::ir::EXEC + 1))
                        .or_else(|| inst.read(Reg::S(crate::ir::EXEC)))
                } else {
                    inst.read(Reg::S(crate::ir::EXEC))
                }
            }
            Operand::Const(251) => {
                if high {
                    inst.read(Reg::S(crate::ir::VCC + 1))
                } else {
                    inst.read(Reg::S(crate::ir::VCC))
                }
            }
            _ => None,
        };
        reg.map(|val| {
            if high && track_hi_valid && !hi_valid.contains(&val) {
                Some(UnlaunchedBits::Unknown)
            } else {
                state.get(&val).copied()
            }
        })
    };
    let read_dword_unlaunched = |state: &HashMap<Value, UnlaunchedBits>,
                                 exec_hi_override: Option<UnlaunchedBits>,
                                 inst: &Inst,
                                 op: &Operand|
     -> Option<UnlaunchedBits> {
        if let UnlaunchedPass::PartialActive {
            lo_unlaunched: false,
            ..
        } = pass
        {
            return Some(UnlaunchedBits::Zero);
        }
        if let Some(bits) = super::inline_bits(op) {
            return Some(match bits {
                0 => UnlaunchedBits::Zero,
                u32::MAX => UnlaunchedBits::AllOnes,
                _ => UnlaunchedBits::Unknown,
            });
        }
        if let Some(hi) = exec_hi_override
            && matches!(*op, Operand::Scalar { code, .. } if code == crate::ir::EXEC + 1)
        {
            return Some(hi);
        }
        let reg = match *op {
            Operand::Scalar { code, .. } => inst.read(Reg::S(code)),
            Operand::Const(252) => inst.read(Reg::S(crate::ir::EXEC)),
            Operand::Const(251) => inst.read(Reg::S(crate::ir::VCC)),
            _ => return Some(UnlaunchedBits::Unknown),
        };
        reg.and_then(|val| state.get(&val).copied())
            .or(Some(UnlaunchedBits::Unknown))
    };
    let read_w64_half_unlaunched = |state: &HashMap<Value, UnlaunchedBits>,
                                    inst: &Inst,
                                    op: &Operand,
                                    target_is_hi: bool|
     -> UnlaunchedBits {
        if let Some(bits) = super::inline_bits(op) {
            return match bits {
                0 => UnlaunchedBits::Zero,
                u32::MAX => UnlaunchedBits::AllOnes,
                _ => UnlaunchedBits::Unknown,
            };
        }
        let Operand::Scalar { code, .. } = *op else {
            return UnlaunchedBits::Unknown;
        };
        if code == crate::gfx10::NULL {
            return UnlaunchedBits::Zero;
        }
        let Some(val) = inst.read(Reg::S(code)) else {
            return UnlaunchedBits::Unknown;
        };
        if let Some(&bits) = const_u32.get(&val) {
            return match bits {
                0 => UnlaunchedBits::Zero,
                u32::MAX => UnlaunchedBits::AllOnes,
                _ => UnlaunchedBits::Unknown,
            };
        }
        if types.get(&val) == Some(&Ty::Bool) || is_exec_reg(Reg::S(code)) {
            let src_is_hi = code == crate::ir::EXEC + 1
                || code == crate::ir::VCC + 1
                || mask_high.contains(&val);
            if src_is_hi == target_is_hi {
                state.get(&val).copied().unwrap_or(UnlaunchedBits::Unknown)
            } else {
                UnlaunchedBits::Unknown
            }
        } else {
            UnlaunchedBits::Unknown
        }
    };
    let set_state = |state: &mut HashMap<Value, UnlaunchedBits>,
                     val: Value,
                     next: Option<UnlaunchedBits>,
                     changed: &mut bool| {
        if let Some(next) = next
            && state.get(&val).copied() != Some(next)
        {
            state.insert(val, next);
            *changed = true;
        }
    };

    let track_exec_hi = !program.wave64;
    let mut exec_hi_out: Vec<Option<UnlaunchedBits>> = vec![None; program.blocks.len()];
    let mut exec_hi_at_site: HashMap<(usize, usize), UnlaunchedBits> = HashMap::new();

    let mut changed = true;
    while changed {
        changed = false;
        for (block_idx, block) in program.blocks.iter().enumerate() {
            for phi in &block.phis {
                let mut next: Option<UnlaunchedBits> = None;
                if entry_preheader && block_idx == 0 {
                    let entry_state = program
                        .inputs
                        .iter()
                        .find(|(reg, _)| *reg == phi.reg)
                        .and_then(|&(_, val)| state.get(&val).copied())
                        .or(Some(UnlaunchedBits::Unknown));
                    next = join_unlaunched(next, entry_state);
                }
                for &arg in &phi.args {
                    next = join_unlaunched(next, state.get(&arg).copied());
                }
                set_state(&mut state, phi.value, next, &mut changed);
            }
            let mut cur_exec_hi_opt = if track_exec_hi {
                let mut joined = if block_idx == 0 {
                    Some(UnlaunchedBits::Zero)
                } else {
                    None
                };
                for &pred in &block.preds {
                    joined = join_unlaunched(joined, exec_hi_out[pred]);
                }
                joined
            } else {
                None
            };
            for (inst_idx, inst) in block.insts.iter().enumerate() {
                let before_hi = cur_exec_hi_opt.unwrap_or(UnlaunchedBits::Unknown);
                if track_exec_hi
                    && matches!(pass, UnlaunchedPass::Wave32Upper)
                    && cur_exec_hi_opt.is_some()
                    && exec_hi_at_site.get(&(block_idx, inst_idx)).copied() != Some(before_hi)
                {
                    exec_hi_at_site.insert((block_idx, inst_idx), before_hi);
                    changed = true;
                }
                let exec_hi_override = track_exec_hi.then_some(before_hi);
                let name = inst.name();
                if name.starts_with("v_cmpx_") {
                    let incoming_lo = inst
                        .read(Reg::S(crate::ir::EXEC))
                        .and_then(|v| state.get(&v).copied())
                        .or(Some(UnlaunchedBits::Unknown));
                    let incoming_hi = exec_hi_override.or_else(|| {
                        inst.read(Reg::S(crate::ir::EXEC + 1))
                            .or_else(|| inst.read(Reg::S(crate::ir::EXEC)))
                            .and_then(|v| state.get(&v).copied())
                            .or(Some(UnlaunchedBits::Unknown))
                    });
                    for &(reg, val) in &inst.writes {
                        match (pass, reg) {
                            (UnlaunchedPass::Wave32Upper, r) if is_exec_reg(r) => {
                                set_state(&mut state, val, incoming_hi, &mut changed);
                            }
                            (UnlaunchedPass::PartialActive { lo_unlaunched, .. }, Reg::S(c))
                                if c == crate::ir::EXEC =>
                            {
                                let next = if lo_unlaunched {
                                    incoming_lo
                                } else {
                                    Some(UnlaunchedBits::Zero)
                                };
                                set_state(&mut state, val, next, &mut changed);
                            }
                            (UnlaunchedPass::PartialActive { .. }, Reg::S(c))
                                if c == crate::ir::EXEC + 1 =>
                            {
                                set_state(&mut state, val, incoming_hi, &mut changed);
                            }
                            _ => {}
                        }
                    }
                    continue;
                }
                if is_vcc_compare_name(name) || super::wide::is_carry_op(name) {
                    let exec_lo = inst
                        .read(Reg::S(crate::ir::EXEC))
                        .and_then(|v| state.get(&v).copied())
                        .or(Some(UnlaunchedBits::Unknown));
                    let exec_hi = exec_hi_override.or_else(|| {
                        inst.read(Reg::S(crate::ir::EXEC + 1))
                            .or_else(|| inst.read(Reg::S(crate::ir::EXEC)))
                            .and_then(|v| state.get(&v).copied())
                            .or(Some(UnlaunchedBits::Unknown))
                    });
                    let mask_writes: Vec<(Reg, Value)> = inst
                        .writes
                        .iter()
                        .copied()
                        .filter(|(reg, _)| matches!(reg, Reg::S(_)))
                        .collect();
                    match pass {
                        UnlaunchedPass::Wave32Upper => {
                            for &(_, val) in &mask_writes {
                                set_state(
                                    &mut state,
                                    val,
                                    Some(UnlaunchedBits::Unknown),
                                    &mut changed,
                                );
                            }
                        }
                        UnlaunchedPass::PartialActive { lo_unlaunched, .. } => {
                            // Per RDNA2 ISA, `v_cmp_*` and `v_*_co*` compute
                            // `EXEC & op` and zero inactive/unlaunched lanes.
                            for (idx, &(_, val)) in mask_writes.iter().enumerate() {
                                let next = if idx == 0 && !lo_unlaunched {
                                    Some(UnlaunchedBits::Zero)
                                } else {
                                    let exec_bits = if idx == 0 { exec_lo } else { exec_hi };
                                    exec_bits.map(|x| and_unlaunched(x, UnlaunchedBits::Unknown))
                                };
                                set_state(&mut state, val, next, &mut changed);
                            }
                        }
                    }
                    continue;
                }
                let writes_exec_hi = inst
                    .writes
                    .iter()
                    .any(|(reg, _)| *reg == Reg::S(crate::ir::EXEC + 1));
                let Fields::Sop { src, .. } = &inst.fields else {
                    if track_exec_hi && writes_exec_hi {
                        cur_exec_hi_opt = cur_exec_hi_opt.map(|_| UnlaunchedBits::Unknown);
                    }
                    continue;
                };
                if matches!(
                    name,
                    "s_xor_b64" | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64" | "s_cselect_b64"
                ) && !writes_mask_pair_result(inst, &types)
                    && !cselect_const_form(inst, &types, const_u32)
                    && !xor_mixed_form(inst, &types)
                {
                    if track_exec_hi && writes_exec_hi {
                        cur_exec_hi_opt = cur_exec_hi_opt.map(|_| UnlaunchedBits::Unknown);
                    }
                    continue;
                }
                match name {
                    "s_mov_b32" => {
                        if track_exec_hi && writes_exec_hi {
                            cur_exec_hi_opt = cur_exec_hi_opt.map(|_| UnlaunchedBits::Unknown);
                        }
                        if const_u32
                            .get(&inst.writes.first().map(|w| w.1).unwrap_or(Value(u32::MAX)))
                            .is_some()
                        {
                            continue;
                        }
                        if let [(Reg::S(dst), dst_val)] = inst.writes.as_slice() {
                            if is_exec_reg(Reg::S(*dst)) || is_vcc_reg(Reg::S(*dst)) {
                                let next = match pass {
                                    UnlaunchedPass::PartialActive { lo_unlaunched, .. }
                                        if program.wave64 && is_exec_reg(Reg::S(*dst)) =>
                                    {
                                        let target_is_hi = *dst == crate::ir::EXEC + 1;
                                        if !target_is_hi && !lo_unlaunched {
                                            Some(UnlaunchedBits::Zero)
                                        } else {
                                            Some(src.first().map_or(UnlaunchedBits::Unknown, |s| {
                                                read_w64_half_unlaunched(
                                                    &state,
                                                    inst,
                                                    s,
                                                    target_is_hi,
                                                )
                                            }))
                                        }
                                    }
                                    UnlaunchedPass::PartialActive { .. }
                                        if !program.wave64
                                            && (*dst == crate::ir::EXEC
                                                || *dst == crate::ir::VCC) =>
                                    {
                                        src.first()
                                            .and_then(|s| {
                                                read_dword_unlaunched(
                                                    &state,
                                                    exec_hi_override,
                                                    inst,
                                                    s,
                                                )
                                            })
                                            .or(Some(UnlaunchedBits::Unknown))
                                    }
                                    _ => Some(UnlaunchedBits::Unknown),
                                };
                                set_state(&mut state, *dst_val, next, &mut changed);
                            } else if let Some(Operand::Scalar { code, .. }) = src.first()
                                && let Some(src_val) = inst.read(Reg::S(*code))
                            {
                                let next = if let Some(hi) = exec_hi_override
                                    && *code == crate::ir::EXEC + 1
                                {
                                    Some(hi)
                                } else if matches!(pass, UnlaunchedPass::Wave32Upper)
                                    && (*code == crate::ir::EXEC || *code == crate::ir::VCC)
                                {
                                    Some(UnlaunchedBits::Unknown)
                                } else {
                                    state.get(&src_val).copied()
                                };
                                set_state(&mut state, *dst_val, next, &mut changed);
                            } else if !program.wave64
                                && matches!(pass, UnlaunchedPass::PartialActive { .. })
                                && let Some(s) = src.first()
                            {
                                let next = read_dword_unlaunched(&state, exec_hi_override, inst, s);
                                set_state(&mut state, *dst_val, next, &mut changed);
                            } else {
                                set_state(
                                    &mut state,
                                    *dst_val,
                                    Some(UnlaunchedBits::Unknown),
                                    &mut changed,
                                );
                            }
                        }
                    }
                    "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32"
                    | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32" | "s_not_b32" | "s_cselect_b32" => {
                        let writes_exec = inst.writes.iter().any(|&(r, _)| is_exec_reg(r));
                        if (!program.wave64 || writes_exec)
                            && let UnlaunchedPass::PartialActive { lo_unlaunched, .. } = pass
                        {
                            let target_is_hi = inst
                                .writes
                                .iter()
                                .any(|&(r, _)| r == Reg::S(crate::ir::EXEC + 1));
                            let next = if !target_is_hi && !lo_unlaunched {
                                Some(UnlaunchedBits::Zero)
                            } else {
                                let (a, b) = if program.wave64 {
                                    (
                                        src.first().map(|s| {
                                            read_w64_half_unlaunched(&state, inst, s, target_is_hi)
                                        }),
                                        src.get(1).map(|s| {
                                            read_w64_half_unlaunched(&state, inst, s, target_is_hi)
                                        }),
                                    )
                                } else {
                                    (
                                        src.first().and_then(|s| {
                                            read_dword_unlaunched(&state, exec_hi_override, inst, s)
                                        }),
                                        src.get(1).and_then(|s| {
                                            read_dword_unlaunched(&state, exec_hi_override, inst, s)
                                        }),
                                    )
                                };
                                match name {
                                    "s_not_b32" => a.map(not_unlaunched),
                                    "s_and_b32" => a.zip(b).map(|(x, y)| and_unlaunched(x, y)),
                                    "s_or_b32" => a.zip(b).map(|(x, y)| or_unlaunched(x, y)),
                                    "s_xor_b32" => a.zip(b).map(|(x, y)| xor_unlaunched(x, y)),
                                    "s_andn2_b32" => {
                                        a.zip(b).map(|(x, y)| and_unlaunched(x, not_unlaunched(y)))
                                    }
                                    "s_orn2_b32" => {
                                        a.zip(b).map(|(x, y)| or_unlaunched(x, not_unlaunched(y)))
                                    }
                                    "s_nand_b32" => {
                                        a.zip(b).map(|(x, y)| not_unlaunched(and_unlaunched(x, y)))
                                    }
                                    "s_nor_b32" => {
                                        a.zip(b).map(|(x, y)| not_unlaunched(or_unlaunched(x, y)))
                                    }
                                    "s_xnor_b32" => {
                                        a.zip(b).map(|(x, y)| not_unlaunched(xor_unlaunched(x, y)))
                                    }
                                    _ => join_unlaunched(a, b),
                                }
                            };
                            for &(reg, val) in &inst.writes {
                                if reg != Reg::Scc {
                                    set_state(&mut state, val, next, &mut changed);
                                }
                            }
                        }
                        if track_exec_hi && writes_exec_hi {
                            cur_exec_hi_opt = cur_exec_hi_opt.map(|_| UnlaunchedBits::Unknown);
                        }
                    }
                    "s_bitset0_b32" | "s_bitset1_b32" => {
                        let writes_exec = inst.writes.iter().any(|&(r, _)| is_exec_reg(r));
                        if (!program.wave64 || writes_exec)
                            && let UnlaunchedPass::PartialActive { lo_unlaunched, .. } = pass
                        {
                            let target_is_hi = inst
                                .writes
                                .iter()
                                .any(|&(r, _)| r == Reg::S(crate::ir::EXEC + 1));
                            let next = if !target_is_hi && !lo_unlaunched {
                                Some(UnlaunchedBits::Zero)
                            } else if name == "s_bitset0_b32"
                                && let Fields::Sop {
                                    dst: Some(dst_op), ..
                                } = &inst.fields
                            {
                                let old = if program.wave64 {
                                    read_w64_half_unlaunched(&state, inst, dst_op, target_is_hi)
                                } else {
                                    read_dword_unlaunched(&state, exec_hi_override, inst, dst_op)
                                        .unwrap_or(UnlaunchedBits::Unknown)
                                };
                                Some(match old {
                                    UnlaunchedBits::Zero => UnlaunchedBits::Zero,
                                    UnlaunchedBits::AllOnes | UnlaunchedBits::Unknown => {
                                        UnlaunchedBits::Unknown
                                    }
                                })
                            } else {
                                Some(UnlaunchedBits::Unknown)
                            };
                            for &(reg, val) in &inst.writes {
                                if reg != Reg::Scc {
                                    set_state(&mut state, val, next, &mut changed);
                                }
                            }
                        }
                        if track_exec_hi && writes_exec_hi {
                            cur_exec_hi_opt = cur_exec_hi_opt.map(|_| UnlaunchedBits::Unknown);
                        }
                    }
                    "s_mov_b64" | "s_wqm_b64" | "s_not_b64" | "s_and_b64" | "s_or_b64"
                    | "s_xor_b64" | "s_andn2_b64" | "s_orn2_b64" | "s_nand_b64" | "s_nor_b64"
                    | "s_xnor_b64" | "s_cselect_b64" => {
                        let a_hi = src.first().and_then(|s| {
                            read_pair_dword(&state, exec_hi_override, inst, s, true).flatten()
                        });
                        let b_hi = src.get(1).and_then(|s| {
                            read_pair_dword(&state, exec_hi_override, inst, s, true).flatten()
                        });
                        let wqm_quad_aligned = match pass {
                            UnlaunchedPass::Wave32Upper => true,
                            UnlaunchedPass::PartialActive { quad_aligned, .. } => quad_aligned,
                        };
                        let res_hi = if name == "s_wqm_b64" && !wqm_quad_aligned {
                            if src
                                .first()
                                .is_some_and(|s| is_const_zero_dword(const_u32, inst, s, true))
                            {
                                Some(UnlaunchedBits::Zero)
                            } else {
                                Some(UnlaunchedBits::Unknown)
                            }
                        } else {
                            eval_mask_unlaunched(name, a_hi, b_hi)
                        };
                        let res_lo = match pass {
                            UnlaunchedPass::Wave32Upper => Some(UnlaunchedBits::Unknown),
                            UnlaunchedPass::PartialActive {
                                lo_unlaunched: false,
                                ..
                            } => Some(UnlaunchedBits::Zero),
                            UnlaunchedPass::PartialActive {
                                lo_unlaunched: true,
                                quad_aligned,
                            } => {
                                if name == "s_wqm_b64" && !quad_aligned {
                                    if src.first().is_some_and(|s| {
                                        is_const_zero_dword(const_u32, inst, s, false)
                                    }) {
                                        Some(UnlaunchedBits::Zero)
                                    } else {
                                        Some(UnlaunchedBits::Unknown)
                                    }
                                } else {
                                    let a_lo = src.first().and_then(|s| {
                                        read_pair_dword(&state, exec_hi_override, inst, s, false)
                                            .flatten()
                                    });
                                    let b_lo = src.get(1).and_then(|s| {
                                        read_pair_dword(&state, exec_hi_override, inst, s, false)
                                            .flatten()
                                    });
                                    eval_mask_unlaunched(name, a_lo, b_lo)
                                }
                            }
                        };
                        let non_scc: Vec<(Reg, Value)> = inst
                            .writes
                            .iter()
                            .copied()
                            .filter(|(reg, _)| *reg != Reg::Scc)
                            .collect();
                        match pass {
                            UnlaunchedPass::Wave32Upper => {
                                if let Some((last_reg, last_val)) = non_scc.last().copied() {
                                    if is_exec_reg(last_reg) {
                                        for (_, val) in non_scc {
                                            set_state(&mut state, val, res_hi, &mut changed);
                                        }
                                    } else {
                                        set_state(&mut state, last_val, res_hi, &mut changed);
                                        for (_, val) in non_scc[..non_scc.len().saturating_sub(1)]
                                            .iter()
                                            .copied()
                                        {
                                            set_state(
                                                &mut state,
                                                val,
                                                Some(UnlaunchedBits::Unknown),
                                                &mut changed,
                                            );
                                        }
                                    }
                                }
                            }
                            UnlaunchedPass::PartialActive { .. } => {
                                if non_scc.len() == 2 {
                                    set_state(&mut state, non_scc[0].1, res_lo, &mut changed);
                                    set_state(&mut state, non_scc[1].1, res_hi, &mut changed);
                                } else if non_scc.len() == 1 {
                                    set_state(&mut state, non_scc[0].1, res_lo, &mut changed);
                                } else {
                                    for (_, val) in non_scc {
                                        set_state(
                                            &mut state,
                                            val,
                                            Some(UnlaunchedBits::Unknown),
                                            &mut changed,
                                        );
                                    }
                                }
                            }
                        }
                        if track_exec_hi && inst.writes.iter().any(|(reg, _)| is_exec_reg(*reg)) {
                            cur_exec_hi_opt =
                                cur_exec_hi_opt.map(|_| res_hi.unwrap_or(UnlaunchedBits::Unknown));
                        }
                    }
                    "s_wqm_b32" => {
                        // The wave32 form: preserves unlaunched bits iff the
                        // launched wave boundary is quad-aligned; otherwise
                        // only a provably all-zero source stays `Zero`.
                        if !program.wave64
                            && let UnlaunchedPass::PartialActive {
                                lo_unlaunched,
                                quad_aligned,
                            } = pass
                        {
                            let next = if !lo_unlaunched {
                                Some(UnlaunchedBits::Zero)
                            } else if quad_aligned {
                                src.first().and_then(|s| {
                                    read_dword_unlaunched(&state, exec_hi_override, inst, s)
                                })
                            } else if src
                                .first()
                                .is_some_and(|s| is_const_zero_dword(const_u32, inst, s, false))
                            {
                                Some(UnlaunchedBits::Zero)
                            } else {
                                Some(UnlaunchedBits::Unknown)
                            };
                            for &(reg, val) in &inst.writes {
                                if reg != Reg::Scc {
                                    set_state(&mut state, val, next, &mut changed);
                                }
                            }
                        }
                    }
                    "s_andn1_wrexec_b32" | "s_andn1_wrexec_b64" | "s_andn2_wrexec_b32"
                    | "s_andn2_wrexec_b64" => {
                        // `result = kept & ~dropped`: andn1 keeps EXEC and
                        // drops the source, andn2 keeps the source and
                        // drops EXEC. The result goes to the destination
                        // and to EXEC alike; the b32 forms leave the high
                        // dword alone.
                        let old_exec_lo = inst
                            .read(Reg::S(crate::ir::EXEC))
                            .and_then(|v| state.get(&v).copied());
                        let old_exec_hi = exec_hi_override.or_else(|| {
                            inst.read(Reg::S(crate::ir::EXEC + 1))
                                .or_else(|| inst.read(Reg::S(crate::ir::EXEC)))
                                .and_then(|v| state.get(&v).copied())
                        });
                        let src_lo = src.first().and_then(|s| {
                            read_pair_dword(&state, exec_hi_override, inst, s, false).flatten()
                        });
                        let src_hi = src.first().and_then(|s| {
                            read_pair_dword(&state, exec_hi_override, inst, s, true).flatten()
                        });
                        let combine = |kept: Option<UnlaunchedBits>,
                                       dropped: Option<UnlaunchedBits>|
                         -> Option<UnlaunchedBits> {
                            kept.zip(dropped)
                                .map(|(k, d)| and_unlaunched(k, not_unlaunched(d)))
                        };
                        let (result_lo, result_hi) = if name.starts_with("s_andn1_") {
                            (combine(old_exec_lo, src_lo), combine(old_exec_hi, src_hi))
                        } else {
                            (combine(src_lo, old_exec_lo), combine(src_hi, old_exec_hi))
                        };
                        let result_lo = match pass {
                            UnlaunchedPass::Wave32Upper => Some(UnlaunchedBits::Unknown),
                            UnlaunchedPass::PartialActive {
                                lo_unlaunched: false,
                                ..
                            } => Some(UnlaunchedBits::Zero),
                            UnlaunchedPass::PartialActive {
                                lo_unlaunched: true,
                                ..
                            } => result_lo,
                        };
                        let result_hi = if name.ends_with("b32") {
                            old_exec_hi
                        } else {
                            result_hi
                        };
                        let dest: Vec<Value> = inst
                            .writes
                            .iter()
                            .filter(|(reg, _)| *reg != Reg::Scc && !is_exec_reg(*reg))
                            .map(|&(_, val)| val)
                            .collect();
                        match pass {
                            UnlaunchedPass::Wave32Upper => {
                                for (i, &val) in dest.iter().enumerate() {
                                    let next = if i + 1 == dest.len() {
                                        result_hi
                                    } else {
                                        Some(UnlaunchedBits::Unknown)
                                    };
                                    set_state(&mut state, val, next, &mut changed);
                                }
                                for &(reg, val) in &inst.writes {
                                    if is_exec_reg(reg) {
                                        set_state(&mut state, val, result_hi, &mut changed);
                                    }
                                }
                            }
                            UnlaunchedPass::PartialActive { .. } => {
                                for (i, &val) in dest.iter().enumerate() {
                                    let next = if i == 0 { result_lo } else { result_hi };
                                    set_state(&mut state, val, next, &mut changed);
                                }
                                for &(reg, val) in &inst.writes {
                                    match reg {
                                        Reg::S(c) if c == crate::ir::EXEC => {
                                            set_state(&mut state, val, result_lo, &mut changed);
                                        }
                                        Reg::S(c) if c == crate::ir::EXEC + 1 => {
                                            set_state(&mut state, val, result_hi, &mut changed);
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        if track_exec_hi {
                            cur_exec_hi_opt = cur_exec_hi_opt
                                .map(|_| result_hi.unwrap_or(UnlaunchedBits::Unknown));
                        }
                    }
                    name if saveexec_op(name).is_some() => {
                        let (op, is_b32) = saveexec_op(name).expect("checked");
                        let old_exec_lo = inst
                            .read(Reg::S(crate::ir::EXEC))
                            .and_then(|v| state.get(&v).copied());
                        let old_exec_hi = exec_hi_override.or_else(|| {
                            inst.read(Reg::S(crate::ir::EXEC + 1))
                                .or_else(|| inst.read(Reg::S(crate::ir::EXEC)))
                                .and_then(|v| state.get(&v).copied())
                        });
                        let next_exec_lo = match pass {
                            UnlaunchedPass::Wave32Upper => Some(UnlaunchedBits::Unknown),
                            UnlaunchedPass::PartialActive {
                                lo_unlaunched: false,
                                ..
                            } => Some(UnlaunchedBits::Zero),
                            UnlaunchedPass::PartialActive {
                                lo_unlaunched: true,
                                ..
                            } => src
                                .first()
                                .and_then(|s| {
                                    if is_b32 {
                                        read_dword_unlaunched(&state, exec_hi_override, inst, s)
                                    } else {
                                        read_pair_dword(&state, exec_hi_override, inst, s, false)
                                            .flatten()
                                    }
                                })
                                .zip(old_exec_lo)
                                .map(|(s, old)| eval_saveexec_unlaunched(op, s, old)),
                        };
                        let next_exec_hi = if is_b32 {
                            old_exec_hi
                        } else if let Some(s) = src.first() {
                            read_pair_dword(&state, exec_hi_override, inst, s, true)
                                .flatten()
                                .zip(old_exec_hi)
                                .map(|(s, old)| eval_saveexec_unlaunched(op, s, old))
                        } else {
                            Some(UnlaunchedBits::Unknown)
                        };
                        let non_scc_saved: Vec<(Reg, Value)> = inst
                            .writes
                            .iter()
                            .copied()
                            .filter(|(reg, _)| *reg != Reg::Scc && !is_exec_reg(*reg))
                            .collect();
                        match pass {
                            UnlaunchedPass::Wave32Upper => {
                                if !is_b32 && non_scc_saved.len() == 2 {
                                    set_state(
                                        &mut state,
                                        non_scc_saved[0].1,
                                        Some(UnlaunchedBits::Unknown),
                                        &mut changed,
                                    );
                                    set_state(
                                        &mut state,
                                        non_scc_saved[1].1,
                                        old_exec_hi,
                                        &mut changed,
                                    );
                                } else {
                                    for (_, val) in non_scc_saved {
                                        set_state(
                                            &mut state,
                                            val,
                                            Some(UnlaunchedBits::Unknown),
                                            &mut changed,
                                        );
                                    }
                                }
                                for &(reg, val) in &inst.writes {
                                    if is_exec_reg(reg) {
                                        set_state(&mut state, val, next_exec_hi, &mut changed);
                                    }
                                }
                            }
                            UnlaunchedPass::PartialActive { .. } => {
                                if !is_b32 && non_scc_saved.len() == 2 {
                                    set_state(
                                        &mut state,
                                        non_scc_saved[0].1,
                                        old_exec_lo,
                                        &mut changed,
                                    );
                                    set_state(
                                        &mut state,
                                        non_scc_saved[1].1,
                                        old_exec_hi,
                                        &mut changed,
                                    );
                                } else if is_b32 && non_scc_saved.len() == 1 {
                                    set_state(
                                        &mut state,
                                        non_scc_saved[0].1,
                                        old_exec_lo,
                                        &mut changed,
                                    );
                                } else {
                                    for (_, val) in non_scc_saved {
                                        set_state(
                                            &mut state,
                                            val,
                                            Some(UnlaunchedBits::Unknown),
                                            &mut changed,
                                        );
                                    }
                                }
                                for &(reg, val) in &inst.writes {
                                    match reg {
                                        Reg::S(c) if c == crate::ir::EXEC => {
                                            set_state(&mut state, val, next_exec_lo, &mut changed);
                                        }
                                        Reg::S(c) if c == crate::ir::EXEC + 1 => {
                                            set_state(&mut state, val, next_exec_hi, &mut changed);
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        if track_exec_hi {
                            cur_exec_hi_opt = cur_exec_hi_opt
                                .map(|_| next_exec_hi.unwrap_or(UnlaunchedBits::Unknown));
                        }
                    }
                    _ => {
                        if track_exec_hi && writes_exec_hi {
                            cur_exec_hi_opt = cur_exec_hi_opt.map(|_| UnlaunchedBits::Unknown);
                        }
                    }
                }
            }
            if track_exec_hi && exec_hi_out[block_idx] != cur_exec_hi_opt {
                exec_hi_out[block_idx] = cur_exec_hi_opt;
                changed = true;
            }
        }
    }
    (state, exec_hi_at_site)
}

/// Track unlaunched mask bits (`32..64` in wave32, and `t..wave_width` when the
/// workgroup is not a multiple of the wave width or the stage has unknown wave
/// occupancy) across constant moves, mask operations, compares, `saveexec`, and
/// CFG phis.
pub(super) fn unlaunched_mask_state(
    program: &Program,
    const_u32: &HashMap<Value, u32>,
    entry_preheader: bool,
    local_size: Option<[u32; 3]>,
    stage: super::Stage,
) -> UnlaunchedMaskState {
    let mut base =
        unlaunched_mask_state_base(program, const_u32, entry_preheader, local_size, stage);
    base.set_inactive = SetInactiveAnalysis::default();
    base
}

fn unlaunched_mask_state_base(
    program: &Program,
    const_u32: &HashMap<Value, u32>,
    entry_preheader: bool,
    local_size: Option<[u32; 3]>,
    stage: super::Stage,
) -> UnlaunchedMaskState {
    let is_graphics = matches!(stage, super::Stage::Vertex | super::Stage::Fragment);
    let quad_aligned = match (stage, local_size) {
        (super::Stage::Fragment, _) => true,
        (_, Some([x, y, z])) => {
            let threads = u64::from(x) * u64::from(y) * u64::from(z);
            threads != 0 && threads % 4 == 0
        }
        (_, None) => false,
    };
    let mask_high = mask_high_values(program, is_graphics);
    let (wave32_upper, wave32_exec_hi_at) = if program.wave64 {
        (HashMap::new(), HashMap::new())
    } else {
        run_unlaunched_pass(
            program,
            const_u32,
            &mask_high,
            entry_preheader,
            UnlaunchedPass::Wave32Upper,
            is_graphics,
        )
    };
    let wave_width = if program.wave64 { 64 } else { 32 };
    let partial_active = match local_size {
        Some(local_size) => {
            let threads =
                u64::from(local_size[0]) * u64::from(local_size[1]) * u64::from(local_size[2]);
            let rem = threads % wave_width;
            (threads == 0 || rem != 0).then(|| {
                let lo_unlaunched = threads == 0 || rem < 32;
                run_unlaunched_pass(
                    program,
                    const_u32,
                    &mask_high,
                    entry_preheader,
                    UnlaunchedPass::PartialActive {
                        lo_unlaunched,
                        quad_aligned,
                    },
                    is_graphics,
                )
                .0
            })
        }
        None => Some(
            run_unlaunched_pass(
                program,
                const_u32,
                &mask_high,
                entry_preheader,
                UnlaunchedPass::PartialActive {
                    lo_unlaunched: true,
                    quad_aligned,
                },
                is_graphics,
            )
            .0,
        ),
    };
    UnlaunchedMaskState {
        wave32_upper,
        wave32_exec_hi_at,
        partial_active,
        set_inactive: SetInactiveAnalysis::default(),
    }
}

/// Full unlaunched mask + strictly scoped pure `set.inactive` uniform fill
/// analysis for `StageEmit`.
#[allow(clippy::too_many_arguments)]
pub(super) fn unlaunched_mask_state_with_fills(
    program: &Program,
    const_u32: &HashMap<Value, u32>,
    entry_preheader: bool,
    local_size: Option<[u32; 3]>,
    stage: super::Stage,
    fragment_exec_classes: Option<&FragmentExecClasses>,
    lane_varying: &HashSet<Value>,
    defined: &HashSet<Value>,
    types: &HashMap<Value, Ty>,
    mask_high: &HashSet<Value>,
) -> UnlaunchedMaskState {
    let mut state =
        unlaunched_mask_state_base(program, const_u32, entry_preheader, local_size, stage);
    state.set_inactive = analyze_set_inactive(
        program,
        &state,
        const_u32,
        entry_preheader,
        stage,
        fragment_exec_classes,
        lane_varying,
        defined,
        types,
        mask_high,
    );
    state
}

/// Scalar SSA values tainted by `v_readfirstlane_b32` / `v_readlane_b32`,
/// which can depend on helper lanes under WQM when Vulkan excludes helpers.
pub(super) fn readlane_tainted_values(
    program: &Program,
    is_helper_off: impl Fn(Value) -> bool,
) -> HashSet<Value> {
    let empty = HashSet::new();
    readlane_tainted_values_impl(program, is_helper_off, true, &empty)
}

pub(super) fn readlane_tainted_values_excluding(
    program: &Program,
    is_helper_off: impl Fn(Value) -> bool,
    exempt_sites: &HashSet<(usize, usize)>,
) -> HashSet<Value> {
    readlane_tainted_values_impl(program, is_helper_off, true, exempt_sites)
}

/// Scalar SSA values tainted only by `v_readlane_b32` (for coupled
/// `v_readfirstlane_b32` precision inside `helper_lane.rs`).
pub(super) fn readlane_only_tainted_values_excluding(
    program: &Program,
    is_helper_off: impl Fn(Value) -> bool,
    exempt_sites: &HashSet<(usize, usize)>,
) -> HashSet<Value> {
    readlane_tainted_values_impl(program, is_helper_off, false, exempt_sites)
}

fn readlane_tainted_values_impl(
    program: &Program,
    is_helper_off: impl Fn(Value) -> bool,
    include_readfirstlane: bool,
    exempt_sites: &HashSet<(usize, usize)>,
) -> HashSet<Value> {
    let mut tainted: HashSet<Value> = HashSet::new();
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            if exempt_sites.contains(&(bi, ii)) {
                continue;
            }
            if inst.name() == "v_readlane_b32"
                || (include_readfirstlane && inst.name() == "v_readfirstlane_b32")
            {
                for &(_, written) in &inst.writes {
                    tainted.insert(written);
                }
            }
        }
    }
    let exec_lo = Reg::S(crate::ir::EXEC);
    let exec_hi = Reg::S(crate::ir::EXEC + 1);
    let is_exec_reg_read = |r: Reg| r == exec_lo || (program.wave64 && r == exec_hi);
    let has_untainted_helper_off = |inst: &Inst, op: &Operand, tainted: &HashSet<Value>| {
        scalar_operand_value(inst, op).is_some_and(|v| is_helper_off(v) && !tainted.contains(&v))
    };
    let op_is_explicit_exec = |op: &Operand| {
        matches!(*op, Operand::Const(252))
            || matches!(*op, Operand::Scalar { code, .. } if is_exec_reg(Reg::S(code)))
    };
    loop {
        let mut changed = false;
        for block in &program.blocks {
            for phi in &block.phis {
                if !tainted.contains(&phi.value) && phi.args.iter().any(|a| tainted.contains(a)) {
                    tainted.insert(phi.value);
                    changed = true;
                }
            }
            for inst in &block.insts {
                let name = inst.name();
                if matches!(name, "s_and_b32" | "s_and_b64")
                    && let Fields::Sop { src, .. } = &inst.fields
                    && src
                        .iter()
                        .take(2)
                        .any(|op| has_untainted_helper_off(inst, op, &tainted))
                {
                    continue;
                }
                if matches!(name, "s_andn2_b32" | "s_andn2_b64")
                    && let Fields::Sop { src, .. } = &inst.fields
                    && src
                        .first()
                        .is_some_and(|op| has_untainted_helper_off(inst, op, &tainted))
                {
                    continue;
                }
                if let Some((op, _)) = saveexec_op(name)
                    && let Fields::Sop { src, .. } = &inst.fields
                {
                    let old_exec_tainted = inst
                        .reads
                        .iter()
                        .any(|&(r, v)| is_exec_reg_read(r) && tainted.contains(&v));
                    let old_exec_helper_off = inst
                        .read(exec_lo)
                        .is_some_and(|v| is_helper_off(v) && !tainted.contains(&v));
                    let src0_tainted = src
                        .first()
                        .and_then(|op| scalar_operand_value(inst, op))
                        .is_some_and(|v| tainted.contains(&v));
                    let src0_helper_off = src
                        .first()
                        .is_some_and(|op| has_untainted_helper_off(inst, op, &tainted));
                    let new_exec_tainted = match op {
                        SaveExecOp::And => {
                            (old_exec_tainted || src0_tainted)
                                && !(old_exec_helper_off || src0_helper_off)
                        }
                        SaveExecOp::AndN1 => {
                            (old_exec_tainted || src0_tainted) && !old_exec_helper_off
                        }
                        SaveExecOp::AndN2 => (old_exec_tainted || src0_tainted) && !src0_helper_off,
                        _ => old_exec_tainted || src0_tainted,
                    };
                    for &(r, written) in &inst.writes {
                        if is_exec_reg(r) {
                            if new_exec_tainted && !is_helper_off(written) {
                                changed |= tainted.insert(written);
                            }
                        } else if old_exec_tainted && !is_helper_off(written) {
                            changed |= tainted.insert(written);
                        }
                    }
                    continue;
                }
                let has_explicit_exec_op = match &inst.fields {
                    Fields::Sop { src, .. } => src.iter().any(op_is_explicit_exec),
                    Fields::Valu(v) => v.src.iter().any(op_is_explicit_exec),
                    _ => false,
                };
                let non_implicit_tainted = inst.reads.iter().any(|&(r, v)| {
                    tainted.contains(&v) && (!is_exec_reg_read(r) || has_explicit_exec_op)
                });
                let any_tainted =
                    non_implicit_tainted || inst.reads.iter().any(|&(_, v)| tainted.contains(&v));
                if any_tainted {
                    for &(_, written) in &inst.writes {
                        if non_implicit_tainted || !is_helper_off(written) {
                            changed |= tainted.insert(written);
                        }
                    }
                }
            }
        }
        if !changed {
            return tainted;
        }
    }
}

/// Resolve a pure `v_mov_b32 v, K` instruction whose source is a wave-uniform
/// constant or dominating wave-uniform SGPR (never a VGPR or modifier form).
pub(super) fn uniform_mov_k(
    inst: &Inst,
    const_u32: &HashMap<Value, u32>,
    is_uniform_sgpr: &dyn Fn(Value) -> bool,
) -> Option<HelperUniform> {
    if inst.name() != "v_mov_b32" || super::valu_unsupported_modifier(inst) {
        return None;
    }
    let Fields::Valu(v) = &inst.fields else {
        return None;
    };
    if v.sdwa.is_some()
        || v.dpp.is_some()
        || v.abs != 0
        || v.neg != 0
        || v.clamp
        || v.omod != 0
        || (v.opsel & 0xF) != 0
    {
        return None;
    }
    match v.src.first().copied()? {
        Operand::Scalar { code, .. } if code == NULL => Some(HelperUniform::Const(0)),
        Operand::Scalar { code, dwords: 1 } => inst.read(Reg::S(code)).and_then(|sv| {
            if let Some(&bits) = const_u32.get(&sv) {
                Some(HelperUniform::Const(bits))
            } else if is_uniform_sgpr(sv) {
                Some(HelperUniform::Value(sv))
            } else {
                None
            }
        }),
        op => super::inline_bits(&op).map(HelperUniform::Const),
    }
}

pub(super) fn canonical_scalar_map(program: &Program) -> HashMap<Value, Value> {
    let mut canon: HashMap<Value, Value> = HashMap::new();
    for &(_, v) in &program.inputs {
        canon.insert(v, v);
    }
    for block in &program.blocks {
        for phi in &block.phis {
            canon.insert(phi.value, phi.value);
        }
        for inst in &block.insts {
            for &(_, w) in &inst.writes {
                canon.insert(w, w);
            }
        }
    }
    loop {
        let mut changed = false;
        for block in &program.blocks {
            for phi in &block.phis {
                if !phi.args.is_empty() {
                    let first = phi.args[0];
                    let root0 = canon.get(&first).copied().unwrap_or(first);
                    let all_same = phi
                        .args
                        .iter()
                        .all(|&a| a == phi.value || canon.get(&a).copied().unwrap_or(a) == root0);
                    if all_same && canon.get(&phi.value).copied() != Some(root0) {
                        canon.insert(phi.value, root0);
                        changed = true;
                    }
                }
            }
            for inst in &block.insts {
                let name = inst.name();
                let Fields::Sop { src, .. } = &inst.fields else {
                    continue;
                };
                match name {
                    "s_mov_b32" | "s_mov_b64" => {
                        let is_b32 = name == "s_mov_b32";
                        let src_pair = match src.first().copied() {
                            Some(Operand::Scalar { code, dwords }) => {
                                let lo = inst.read(Reg::S(code));
                                let hi = if !is_b32 && dwords == 2 {
                                    code.checked_add(1).and_then(|c| inst.read(Reg::S(c)))
                                } else {
                                    None
                                };
                                (lo, hi)
                            }
                            Some(Operand::Const(251)) => (
                                inst.read(Reg::S(crate::ir::VCC)),
                                (!is_b32)
                                    .then(|| inst.read(Reg::S(crate::ir::VCC + 1)))
                                    .flatten(),
                            ),
                            Some(Operand::Const(252)) => (
                                inst.read(Reg::S(crate::ir::EXEC)),
                                (!is_b32)
                                    .then(|| inst.read(Reg::S(crate::ir::EXEC + 1)))
                                    .flatten(),
                            ),
                            _ => (None, None),
                        };
                        let dst_regs: Vec<(Reg, Value)> = inst
                            .writes
                            .iter()
                            .copied()
                            .filter(|(r, _)| *r != Reg::Scc)
                            .collect();
                        if let (Some(lo), Some(&(_, w_lo))) = (src_pair.0, dst_regs.first()) {
                            let r_lo = canon.get(&lo).copied().unwrap_or(lo);
                            if canon.get(&w_lo).copied() != Some(r_lo) {
                                canon.insert(w_lo, r_lo);
                                changed = true;
                            }
                        }
                        if let (Some(hi), Some(&(_, w_hi))) = (src_pair.1, dst_regs.get(1)) {
                            let r_hi = canon.get(&hi).copied().unwrap_or(hi);
                            if canon.get(&w_hi).copied() != Some(r_hi) {
                                canon.insert(w_hi, r_hi);
                                changed = true;
                            }
                        }
                    }
                    name if saveexec_op(name).is_some() => {
                        let saved: Vec<(Reg, Value)> = inst
                            .writes
                            .iter()
                            .copied()
                            .filter(|(r, _)| *r != Reg::Scc && !is_exec_reg(*r))
                            .collect();
                        if let Some(exec_lo) = inst.read(Reg::S(crate::ir::EXEC))
                            && let Some(&(_, w_lo)) = saved.first()
                        {
                            let r_lo = canon.get(&exec_lo).copied().unwrap_or(exec_lo);
                            if canon.get(&w_lo).copied() != Some(r_lo) {
                                canon.insert(w_lo, r_lo);
                                changed = true;
                            }
                        }
                        if program.wave64
                            && let Some(exec_hi) = inst.read(Reg::S(crate::ir::EXEC + 1))
                            && let Some(&(_, w_hi)) = saved.get(1)
                        {
                            let r_hi = canon.get(&exec_hi).copied().unwrap_or(exec_hi);
                            if canon.get(&w_hi).copied() != Some(r_hi) {
                                canon.insert(w_hi, r_hi);
                                changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            return canon;
        }
    }
}

fn is_exec_operand(op: Option<&Operand>, expected_dwords: u8) -> bool {
    match op {
        Some(Operand::Const(252)) => true,
        Some(Operand::Scalar { code, dwords }) => {
            *code == crate::ir::EXEC && *dwords == expected_dwords
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn analyze_set_inactive(
    program: &Program,
    masks: &UnlaunchedMaskState,
    const_u32: &HashMap<Value, u32>,
    entry_preheader: bool,
    stage: super::Stage,
    fragment_exec_classes: Option<&FragmentExecClasses>,
    lane_varying: &HashSet<Value>,
    defined: &HashSet<Value>,
    types: &HashMap<Value, Ty>,
    mask_high: &HashSet<Value>,
) -> SetInactiveAnalysis {
    let readlane_tainted = readlane_tainted_values(program, |v| {
        fragment_exec_classes.is_some_and(|c| c.is_helper_off(v))
    });
    let is_uniform_sgpr = |v: Value| -> bool {
        defined.contains(&v)
            && !lane_varying.contains(&v)
            && types.get(&v).copied() != Some(Ty::Bool)
            && !mask_high.contains(&v)
            && !readlane_tainted.contains(&v)
    };
    let canon_map = canonical_scalar_map(program);
    let canon = |v: Value| canon_map.get(&v).copied().unwrap_or(v);
    let exec_unlaunched_zero = |lo: Value, hi: Option<Value>| -> bool {
        let Some(partial) = &masks.partial_active else {
            return true;
        };
        partial.get(&lo) == Some(&UnlaunchedBits::Zero)
            && (!program.wave64
                || hi.is_some_and(|h| partial.get(&h) == Some(&UnlaunchedBits::Zero)))
    };

    let mut pure_fill_exec_values: HashSet<Value> = HashSet::new();
    let mut pure_fill_writes: HashMap<Value, (HelperUniform, bool)> = HashMap::new();

    for (bi, block) in program.blocks.iter().enumerate() {
        let mut ii = 0usize;
        while ii < block.insts.len() {
            let entry = &block.insts[ii];
            let entry_name = entry.name();
            enum FillEntry {
                OrSaveExec {
                    is_b32: bool,
                    saved: Vec<Value>,
                },
                NotExec {
                    is_b32: bool,
                    prior_lo: Value,
                    prior_hi: Option<Value>,
                },
            }

            let candidate = match entry_name {
                "s_or_saveexec_b32" | "s_or_saveexec_b64" => {
                    let is_b32 = entry_name == "s_or_saveexec_b32";
                    let valid_width = !is_b32 || !program.wave64;
                    let scc_unused = !entry
                        .writes
                        .iter()
                        .find(|(r, _)| *r == Reg::Scc)
                        .is_some_and(|&(_, scc)| scc_value_is_read(program, scc));
                    let all_ones_src = matches!(
                        &entry.fields,
                        Fields::Sop { src, .. }
                            if if is_b32 {
                                src.first().and_then(super::inline_bits) == Some(u32::MAX)
                            } else {
                                src.first().and_then(super::wide::inline_int64)
                                    == Some((u32::MAX, u32::MAX))
                            }
                    );
                    let saved: Vec<Value> = entry
                        .writes
                        .iter()
                        .filter(|(r, _)| {
                            matches!(r, Reg::S(_)) && !is_exec_reg(*r) && !is_vcc_reg(*r)
                        })
                        .map(|&(_, v)| v)
                        .collect();
                    let prior_ok = entry.read(Reg::S(crate::ir::EXEC)).is_some_and(|lo| {
                        exec_unlaunched_zero(lo, entry.read(Reg::S(crate::ir::EXEC + 1)))
                    }) && (program.wave64
                        || is_b32
                        || masks.wave32_exec_hi_at.get(&(bi, ii)) == Some(&UnlaunchedBits::Zero));
                    (valid_width
                        && scc_unused
                        && all_ones_src
                        && prior_ok
                        && saved.len() == if is_b32 { 1 } else { 2 })
                    .then_some(FillEntry::OrSaveExec { is_b32, saved })
                }
                "s_not_b32" | "s_not_b64" => {
                    let is_b32 = entry_name == "s_not_b32";
                    let expected_dw = if is_b32 { 1 } else { 2 };
                    let valid_width = !is_b32 || !program.wave64;
                    let scc_unused = !entry
                        .writes
                        .iter()
                        .find(|(r, _)| *r == Reg::Scc)
                        .is_some_and(|&(_, scc)| scc_value_is_read(program, scc));
                    let exec_to_exec = matches!(
                        &entry.fields,
                        Fields::Sop {
                            dst: Some(dst_op),
                            src,
                            ..
                        } if is_exec_operand(Some(dst_op), expected_dw)
                            && is_exec_operand(src.first(), expected_dw)
                    );
                    let prior_lo = entry.read(Reg::S(crate::ir::EXEC));
                    let prior_hi = entry.read(Reg::S(crate::ir::EXEC + 1));
                    let prior_unlaunched_ok = prior_lo
                        .is_some_and(|lo| exec_unlaunched_zero(lo, prior_hi))
                        && (program.wave64
                            || is_b32
                            || masks.wave32_exec_hi_at.get(&(bi, ii))
                                == Some(&UnlaunchedBits::Zero));
                    let fragment_helper_off_ok = stage != super::Stage::Fragment
                        || (prior_lo.is_some_and(|lo| {
                            fragment_exec_classes
                                .is_some_and(|c| c.class_of(lo) == ExecClass::HelperOff)
                        }));
                    if valid_width
                        && scc_unused
                        && exec_to_exec
                        && prior_unlaunched_ok
                        && fragment_helper_off_ok
                    {
                        prior_lo.map(|lo| FillEntry::NotExec {
                            is_b32,
                            prior_lo: lo,
                            prior_hi,
                        })
                    } else {
                        None
                    }
                }
                _ => None,
            };

            let Some(fill_entry) = candidate else {
                ii += 1;
                continue;
            };
            let is_b32 = match &fill_entry {
                FillEntry::OrSaveExec { is_b32, .. } | FillEntry::NotExec { is_b32, .. } => *is_b32,
            };
            let is_or_saveexec = matches!(fill_entry, FillEntry::OrSaveExec { .. });
            let expected_dw = if is_b32 { 1 } else { 2 };
            let restore_name = if is_b32 { "s_mov_b32" } else { "s_mov_b64" };

            let mut body_fills: Vec<(Value, HelperUniform)> = Vec::new();
            let mut matched_exit: Option<usize> = None;
            let mut jj = ii + 1;
            while jj < block.insts.len() {
                let cur = &block.insts[jj];
                if cur.name() == restore_name
                    && let Fields::Sop {
                        dst: Some(dst_op),
                        src,
                        ..
                    } = &cur.fields
                    && is_exec_operand(Some(dst_op), expected_dw)
                    && let Some(&Operand::Scalar {
                        code: s_code,
                        dwords,
                    }) = src.first()
                    && dwords == expected_dw
                    && s_code != crate::ir::EXEC
                    && s_code != NULL
                {
                    let restore_ok = match &fill_entry {
                        FillEntry::OrSaveExec { saved, .. } => {
                            cur.read(Reg::S(s_code)) == Some(saved[0])
                                && (is_b32 || cur.read(Reg::S(s_code + 1)) == Some(saved[1]))
                        }
                        FillEntry::NotExec {
                            prior_lo, prior_hi, ..
                        } => {
                            let lo_ok = cur
                                .read(Reg::S(s_code))
                                .is_some_and(|v| canon(v) == canon(*prior_lo));
                            let hi_ok = if is_b32 {
                                true
                            } else if program.wave64 {
                                prior_hi.is_some_and(|ph| {
                                    cur.read(Reg::S(s_code + 1))
                                        .is_some_and(|v| canon(v) == canon(ph))
                                })
                            } else {
                                cur.read(Reg::S(s_code + 1)).is_some_and(|v| {
                                    masks.wave32_upper.get(&v) == Some(&UnlaunchedBits::Zero)
                                })
                            };
                            lo_ok && hi_ok
                        }
                    };
                    if restore_ok {
                        matched_exit = Some(jj);
                    }
                    break;
                }
                if let Some(k) = uniform_mov_k(cur, const_u32, &is_uniform_sgpr)
                    && let Fields::Valu(v) = &cur.fields
                    && let Some(Operand::Vector {
                        reg: dst_reg,
                        dwords: 1,
                    }) = v.dst
                    && cur.writes.len() == 1
                    && let Some(&(Reg::V(r), dst_val)) = cur.writes.first()
                    && r == dst_reg
                {
                    body_fills.push((dst_val, k));
                    jj += 1;
                    continue;
                }
                break;
            }

            if let Some(exit_ii) = matched_exit {
                for &(reg, val) in &entry.writes {
                    if is_exec_reg(reg) {
                        pure_fill_exec_values.insert(val);
                    }
                }
                for (dst_val, k) in body_fills {
                    pure_fill_writes.insert(dst_val, (k, is_or_saveexec));
                }
                ii = exit_ii + 1;
            } else {
                ii += 1;
            }
        }
    }

    let unlaunched_states =
        compute_unlaunched_uniform(program, masks, entry_preheader, &pure_fill_writes);
    let unlaunched_uniform = unlaunched_states
        .iter()
        .filter_map(|(&v, &st)| match st {
            UnlaunchedUniformState::Uniform(k) => Some((v, k)),
            _ => None,
        })
        .collect();

    SetInactiveAnalysis {
        pure_fill_exec_values,
        pure_fill_writes,
        unlaunched_states,
        unlaunched_uniform,
    }
}

fn meet_unlaunched_uniform(
    a: UnlaunchedUniformState,
    b: UnlaunchedUniformState,
) -> UnlaunchedUniformState {
    match (a, b) {
        (UnlaunchedUniformState::Top, x) | (x, UnlaunchedUniformState::Top) => x,
        (UnlaunchedUniformState::Unwritten, UnlaunchedUniformState::Unwritten) => {
            UnlaunchedUniformState::Unwritten
        }
        (UnlaunchedUniformState::Uniform(x), UnlaunchedUniformState::Uniform(y)) if x == y => {
            UnlaunchedUniformState::Uniform(x)
        }
        _ => UnlaunchedUniformState::Conflict,
    }
}

fn compute_unlaunched_uniform(
    program: &Program,
    masks: &UnlaunchedMaskState,
    entry_preheader: bool,
    pure_fill_writes: &HashMap<Value, (HelperUniform, bool)>,
) -> HashMap<Value, UnlaunchedUniformState> {
    let Some(partial) = &masks.partial_active else {
        return HashMap::new();
    };
    let mut states: HashMap<Value, UnlaunchedUniformState> = HashMap::new();
    for &(reg, v) in &program.inputs {
        if matches!(reg, Reg::V(_)) {
            states.insert(v, UnlaunchedUniformState::Unwritten);
        }
    }
    for block in &program.blocks {
        for phi in &block.phis {
            if matches!(phi.reg, Reg::V(_)) {
                states.insert(phi.value, UnlaunchedUniformState::Top);
            }
        }
        for inst in &block.insts {
            for &(reg, v) in &inst.writes {
                if matches!(reg, Reg::V(_)) {
                    states.insert(v, UnlaunchedUniformState::Top);
                }
            }
        }
    }
    let state_of = |states: &HashMap<Value, UnlaunchedUniformState>, v: Value| {
        states
            .get(&v)
            .copied()
            .unwrap_or(UnlaunchedUniformState::Conflict)
    };
    let exec_unlaunched_off = |inst: &Inst| -> bool {
        let lo_ok = inst
            .read(Reg::S(crate::ir::EXEC))
            .is_some_and(|v| partial.get(&v) == Some(&UnlaunchedBits::Zero));
        let hi_ok = !program.wave64
            || inst
                .read(Reg::S(crate::ir::EXEC + 1))
                .is_some_and(|v| partial.get(&v) == Some(&UnlaunchedBits::Zero));
        lo_ok && hi_ok
    };

    loop {
        let mut changed = false;
        for (bi, block) in program.blocks.iter().enumerate() {
            for phi in &block.phis {
                if !matches!(phi.reg, Reg::V(_)) {
                    continue;
                }
                let next = if phi.args.is_empty() {
                    UnlaunchedUniformState::Conflict
                } else {
                    let mut acc = if entry_preheader && bi == 0 {
                        program
                            .inputs
                            .iter()
                            .find(|(r, _)| *r == phi.reg)
                            .map_or(UnlaunchedUniformState::Conflict, |&(_, v)| {
                                state_of(&states, v)
                            })
                    } else {
                        UnlaunchedUniformState::Top
                    };
                    for &arg in &phi.args {
                        if arg != phi.value {
                            acc = meet_unlaunched_uniform(acc, state_of(&states, arg));
                        }
                    }
                    acc
                };
                if next != state_of(&states, phi.value) {
                    states.insert(phi.value, next);
                    changed = true;
                }
            }
            for inst in &block.insts {
                if !inst.writes.iter().any(|(r, _)| matches!(r, Reg::V(_))) {
                    continue;
                }
                let unlaunched_off = inst.name() != "v_writelane_b32" && exec_unlaunched_off(inst);
                for &(reg, written) in &inst.writes {
                    if !matches!(reg, Reg::V(_)) {
                        continue;
                    }
                    let next = if let Some(&(k, _)) = pure_fill_writes.get(&written) {
                        UnlaunchedUniformState::Uniform(k)
                    } else if unlaunched_off {
                        inst.read(reg)
                            .map_or(UnlaunchedUniformState::Conflict, |old| {
                                state_of(&states, old)
                            })
                    } else {
                        UnlaunchedUniformState::Conflict
                    };
                    if next != state_of(&states, written) {
                        states.insert(written, next);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            return states;
        }
    }
}

/// Forward CFG dataflow proving which instruction sites have hardware
/// `EXEC != 0` (`ExecNz::NonZero`), preventing `v_readfirstlane_b32`'s `EXEC == 0`
/// fallback to literal lane 0 on partial Fragment waves.
pub(super) struct ExecKnownNonZero {
    at_inst: Vec<Vec<bool>>,
}

impl ExecKnownNonZero {
    pub(super) fn is_nonzero_at(&self, bi: usize, ii: usize) -> bool {
        self.at_inst
            .get(bi)
            .and_then(|b| b.get(ii))
            .copied()
            .unwrap_or(false)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExecNz {
    Top,
    NonZero,
    MaybeZero,
}

fn meet_exec_nz(a: ExecNz, b: ExecNz) -> ExecNz {
    match (a, b) {
        (ExecNz::Top, x) | (x, ExecNz::Top) => x,
        (ExecNz::NonZero, ExecNz::NonZero) => ExecNz::NonZero,
        _ => ExecNz::MaybeZero,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MaskKey {
    lo: Value,
    hi: Option<Value>,
}

pub(super) fn exec_known_nonzero(
    program: &Program,
    wqm: &WqmState,
    entry_preheader: bool,
    unlaunched_masks: &UnlaunchedMaskState,
) -> ExecKnownNonZero {
    let n = program.blocks.len();
    if n == 0 {
        return ExecKnownNonZero {
            at_inst: Vec::new(),
        };
    }
    let wave64 = program.wave64;
    let exec_lo = Reg::S(crate::ir::EXEC);
    let exec_hi = Reg::S(crate::ir::EXEC + 1);

    let mut reachable = vec![false; n];
    reachable[0] = true;
    let mut stack = vec![0usize];
    while let Some(bi) = stack.pop() {
        for succ in program.blocks[bi].exit.successors() {
            if succ < n && !reachable[succ] {
                reachable[succ] = true;
                stack.push(succ);
            }
        }
    }

    let is_all_ones_op = |op: &Operand| -> bool {
        matches!(*op, Operand::Const(193)) || (!wave64 && matches!(*op, Operand::Literal(u32::MAX)))
    };
    let is_zero_op = |op: &Operand| -> bool {
        matches!(*op, Operand::Const(128) | Operand::Literal(0))
            || matches!(*op, Operand::Scalar { code, .. } if code == NULL)
    };
    let read_pair_key_and_code = |inst: &Inst, op: &Operand| -> Option<(u8, u8, MaskKey)> {
        let (code, dwords) = match *op {
            Operand::Scalar { code, dwords } => (code, dwords),
            Operand::Const(251) => (crate::ir::VCC, 2),
            Operand::Const(252) => (crate::ir::EXEC, 2),
            _ => return None,
        };
        if wave64 && dwords != 2 {
            return None;
        }
        let lo = inst.read(Reg::S(code))?;
        let hi = if wave64 {
            Some(code.checked_add(1).and_then(|c| inst.read(Reg::S(c)))?)
        } else {
            None
        };
        Some((code, dwords, MaskKey { lo, hi }))
    };
    let read_pair_key = |inst: &Inst, op: &Operand| -> Option<MaskKey> {
        read_pair_key_and_code(inst, op).map(|x| x.2)
    };
    let write_pair_key = |inst: &Inst, for_exec: bool| -> Option<MaskKey> {
        if for_exec {
            let lo = inst
                .writes
                .iter()
                .rev()
                .find_map(|&(r, v)| (r == exec_lo).then_some(v))?;
            let hi = if wave64 {
                Some(
                    inst.writes
                        .iter()
                        .rev()
                        .find_map(|&(r, v)| (r == exec_hi).then_some(v))?,
                )
            } else {
                None
            };
            return Some(MaskKey { lo, hi });
        }
        let is_b32 = is_exec_write_b32(inst.name()) || inst.name().ends_with("_b32");
        if wave64 && is_b32 {
            return None;
        }
        let mut scalars: Vec<(u8, Value)> = inst
            .writes
            .iter()
            .filter_map(|&(reg, v)| match reg {
                Reg::S(c) if reg != Reg::Scc && !is_exec_reg(reg) => Some((c, v)),
                _ => None,
            })
            .collect();
        scalars.sort_by_key(|&(c, _)| c);
        let lo = scalars.first()?.1;
        let hi = if wave64 {
            Some(scalars.get(1)?.1)
        } else {
            None
        };
        Some(MaskKey { lo, hi })
    };
    let key_all_active = |k: MaskKey| -> bool {
        wqm.all_active.contains(&k.lo)
            && (!wave64 || k.hi.is_some_and(|h| wqm.pair_hi.get(&k.lo) == Some(&h)))
    };

    let entry_exec_key = program.inputs.iter().find_map(|&(r, lo)| {
        if r != exec_lo {
            return None;
        }
        let hi = if wave64 {
            Some(program.inputs.iter().find(|&&(r2, _)| r2 == exec_hi)?.1)
        } else {
            None
        };
        Some(MaskKey { lo, hi })
    });

    let mut entry_nz = vec![ExecNz::Top; n];
    let mut entry_masks: Vec<Option<HashSet<MaskKey>>> = vec![None; n];
    let mut entry_exec_key_at: Vec<Option<Option<MaskKey>>> = vec![None; n];

    let step_block = |bi: usize,
                      in_nz: ExecNz,
                      in_masks: &HashSet<MaskKey>,
                      in_ek: Option<MaskKey>,
                      mut record: Option<&mut Vec<bool>>|
     -> (ExecNz, HashSet<MaskKey>, Option<MaskKey>) {
        let block = &program.blocks[bi];
        let mut cur_nz = in_nz;
        let mut masks = in_masks.clone();
        let mut cur_ek = in_ek;

        let is_mask_nz = |masks: &HashSet<MaskKey>, k: MaskKey| -> bool {
            key_all_active(k) || masks.contains(&k)
        };

        for phi in &block.phis {
            if phi.reg == exec_lo {
                let hi = if wave64 {
                    block
                        .phis
                        .iter()
                        .find(|p| p.reg == exec_hi)
                        .map(|p| p.value)
                } else {
                    None
                };
                let pk = MaskKey { lo: phi.value, hi };
                cur_ek = Some(pk);
                let ep_ok = !(entry_preheader && bi == 0)
                    || entry_exec_key.is_some_and(|ek| is_mask_nz(&masks, ek));
                let all_args_nz = ep_ok
                    && !phi.args.is_empty()
                    && phi.args.iter().enumerate().any(|(idx, &a)| {
                        let a_hi = if wave64 {
                            block
                                .phis
                                .iter()
                                .find(|p| p.reg == exec_hi)
                                .and_then(|p| p.args.get(idx).copied())
                        } else {
                            None
                        };
                        a != phi.value && is_mask_nz(&masks, MaskKey { lo: a, hi: a_hi })
                    })
                    && phi.args.iter().enumerate().all(|(idx, &a)| {
                        let a_hi = if wave64 {
                            block
                                .phis
                                .iter()
                                .find(|p| p.reg == exec_hi)
                                .and_then(|p| p.args.get(idx).copied())
                        } else {
                            None
                        };
                        a == phi.value || is_mask_nz(&masks, MaskKey { lo: a, hi: a_hi })
                    });
                if cur_nz == ExecNz::NonZero || all_args_nz {
                    cur_nz = ExecNz::NonZero;
                    masks.insert(pk);
                } else {
                    cur_nz = ExecNz::MaybeZero;
                }
            } else if let Reg::S(c) = phi.reg
                && !is_exec_reg(phi.reg)
            {
                let hi = if wave64 {
                    block
                        .phis
                        .iter()
                        .find(|p| p.reg == Reg::S(c + 1))
                        .map(|p| p.value)
                } else {
                    None
                };
                if !wave64 || hi.is_some() {
                    let pk = MaskKey { lo: phi.value, hi };
                    let ep_ok = !(entry_preheader && bi == 0)
                        || program
                            .inputs
                            .iter()
                            .find(|&&(r, _)| r == phi.reg)
                            .is_some_and(|&(_, iv)| {
                                let iv_hi = if wave64 {
                                    program
                                        .inputs
                                        .iter()
                                        .find(|&&(r2, _)| r2 == Reg::S(c + 1))
                                        .map(|&(_, h)| h)
                                } else {
                                    None
                                };
                                is_mask_nz(&masks, MaskKey { lo: iv, hi: iv_hi })
                            });
                    let all_args_nz = ep_ok
                        && !phi.args.is_empty()
                        && phi.args.iter().any(|&a| a != phi.value)
                        && phi.args.iter().enumerate().all(|(idx, &a)| {
                            let a_hi = if wave64 {
                                block
                                    .phis
                                    .iter()
                                    .find(|p| p.reg == Reg::S(c + 1))
                                    .and_then(|p| p.args.get(idx).copied())
                            } else {
                                None
                            };
                            a == phi.value || is_mask_nz(&masks, MaskKey { lo: a, hi: a_hi })
                        });
                    if all_args_nz {
                        masks.insert(pk);
                    }
                }
            }
        }

        for inst in &block.insts {
            if let Some(rec) = record.as_mut() {
                rec.push(cur_nz == ExecNz::NonZero);
            }
            let name = inst.name();
            let writes_exec = inst.writes.iter().any(|&(r, _)| is_exec_reg(r));
            let exec_in_nz = cur_nz == ExecNz::NonZero
                || inst.read(exec_lo).is_some_and(|lo| {
                    let hi = if wave64 { inst.read(exec_hi) } else { None };
                    (!wave64 || hi.is_some()) && is_mask_nz(&masks, MaskKey { lo, hi })
                });

            let op_is_nz = |op: &Operand| -> bool {
                is_all_ones_op(op) || read_pair_key(inst, op).is_some_and(|k| {
                    is_mask_nz(&masks, k)
                        || (matches!(*op, Operand::Const(252)) && exec_in_nz)
                        || (matches!(*op, Operand::Scalar { code, .. } if code == crate::ir::EXEC)
                            && exec_in_nz)
                })
            };

            if let Fields::Sop { src, .. } = &inst.fields {
                if let Some((op, is_b32)) = saveexec_op(name) {
                    let first_op_nz = src.first().is_some_and(&op_is_nz);
                    if exec_in_nz
                        && (!wave64 || !is_b32)
                        && let Some(sk) = write_pair_key(inst, false)
                    {
                        masks.insert(sk);
                    }
                    let new_exec_nz = if wave64 && is_b32 {
                        false
                    } else {
                        match op {
                            SaveExecOp::Or => exec_in_nz || first_op_nz,
                            SaveExecOp::And => {
                                exec_in_nz && src.first().is_some_and(is_all_ones_op)
                            }
                            SaveExecOp::OrN1 => exec_in_nz || src.first().is_some_and(is_zero_op),
                            _ => false,
                        }
                    };
                    cur_ek = write_pair_key(inst, true);
                    if new_exec_nz {
                        cur_nz = ExecNz::NonZero;
                        if let Some(ek) = cur_ek {
                            masks.insert(ek);
                        }
                    } else {
                        cur_nz = ExecNz::MaybeZero;
                    }
                } else {
                    let out_nz = match name {
                        "s_mov_b32" | "s_mov_b64" | "s_wqm_b32" | "s_wqm_b64" => {
                            (!wave64 || !name.ends_with("_b32"))
                                && src.first().is_some_and(&op_is_nz)
                        }
                        "s_not_b32" | "s_not_b64" => {
                            (!wave64 || !name.ends_with("_b32"))
                                && src.first().is_some_and(is_zero_op)
                        }
                        "s_or_b32" | "s_or_b64" => {
                            (!wave64 || !name.ends_with("_b32"))
                                && (src.first().is_some_and(&op_is_nz)
                                    || src.get(1).is_some_and(&op_is_nz))
                        }
                        "s_and_b32" | "s_and_b64" => {
                            (!wave64 || !name.ends_with("_b32"))
                                && ((src.first().is_some_and(&op_is_nz)
                                    && src.get(1).is_some_and(is_all_ones_op))
                                    || (src.get(1).is_some_and(&op_is_nz)
                                        && src.first().is_some_and(is_all_ones_op)))
                        }
                        "s_andn2_b32" | "s_andn2_b64" | "s_xor_b32" | "s_xor_b64" => {
                            (!wave64 || !name.ends_with("_b32"))
                                && ((src.first().is_some_and(&op_is_nz)
                                    && src.get(1).is_some_and(is_zero_op))
                                    || (name.starts_with("s_xor_")
                                        && src.get(1).is_some_and(&op_is_nz)
                                        && src.first().is_some_and(is_zero_op)))
                        }
                        "s_orn2_b32" | "s_orn2_b64" => {
                            (!wave64 || !name.ends_with("_b32"))
                                && (src.first().is_some_and(&op_is_nz)
                                    || src.get(1).is_some_and(is_zero_op))
                        }
                        "s_cselect_b32" | "s_cselect_b64" => {
                            (!wave64 || !name.ends_with("_b32"))
                                && src.first().is_some_and(&op_is_nz)
                                && src.get(1).is_some_and(&op_is_nz)
                        }
                        _ => false,
                    };
                    if writes_exec {
                        cur_ek = write_pair_key(inst, true);
                        if out_nz {
                            cur_nz = ExecNz::NonZero;
                            if let Some(ek) = cur_ek {
                                masks.insert(ek);
                            }
                        } else {
                            cur_nz = ExecNz::MaybeZero;
                        }
                    } else if out_nz && let Some(wk) = write_pair_key(inst, false) {
                        masks.insert(wk);
                    }
                }
            } else if writes_exec {
                cur_ek = write_pair_key(inst, true);
                cur_nz = ExecNz::MaybeZero;
            }
        }
        (cur_nz, masks, cur_ek)
    };

    let merge_into = |succ: usize,
                      edge_nz: ExecNz,
                      edge_masks: &HashSet<MaskKey>,
                      edge_ek: Option<MaskKey>,
                      entry_nz: &mut [ExecNz],
                      entry_masks: &mut [Option<HashSet<MaskKey>>],
                      entry_ek: &mut [Option<Option<MaskKey>>]|
     -> bool {
        let mut ch = false;
        let next_nz = meet_exec_nz(entry_nz[succ], edge_nz);
        if next_nz != entry_nz[succ] {
            entry_nz[succ] = next_nz;
            ch = true;
        }
        match entry_masks[succ].as_mut() {
            None => {
                entry_masks[succ] = Some(edge_masks.clone());
                ch = true;
            }
            Some(existing) => {
                let before = existing.len();
                existing.retain(|k| edge_masks.contains(k));
                if existing.len() != before {
                    ch = true;
                }
            }
        }
        match entry_ek[succ] {
            None => {
                entry_ek[succ] = Some(edge_ek);
                ch = true;
            }
            Some(existing) if existing != edge_ek => {
                if existing.is_some() {
                    entry_ek[succ] = Some(None);
                    ch = true;
                }
            }
            Some(_) => {}
        }
        ch
    };

    let mut init_masks = HashSet::new();
    if let Some(ek) = entry_exec_key {
        init_masks.insert(ek);
    }
    entry_nz[0] = ExecNz::NonZero;
    entry_masks[0] = Some(init_masks);
    entry_ek_init(&mut entry_exec_key_at, entry_exec_key);

    fn entry_ek_init(arr: &mut [Option<Option<MaskKey>>], ek: Option<MaskKey>) {
        if !arr.is_empty() {
            arr[0] = Some(ek);
        }
    }

    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    let mut stack: Vec<(usize, u8)> = vec![(0, 0)];
    visited[0] = true;
    while let Some((bi, next_child)) = stack.last_mut() {
        let b = *bi;
        let succ = match program.blocks[b].exit {
            crate::ir::Exit::Jump(s) if *next_child == 0 => {
                *next_child = 1;
                Some(s)
            }
            crate::ir::Exit::Branch { taken, not_taken } if *next_child < 2 => {
                let s = if *next_child == 0 { taken } else { not_taken };
                *next_child += 1;
                Some(s)
            }
            _ => None,
        };
        if let Some(s) = succ {
            if s < n && !visited[s] {
                visited[s] = true;
                stack.push((s, 0));
            }
        } else {
            postorder.push(b);
            stack.pop();
        }
    }
    let mut rpo_pos = vec![usize::MAX; n];
    for (idx, &bi) in postorder.iter().rev().enumerate() {
        rpo_pos[bi] = idx;
    }

    let mut in_worklist = vec![false; n];
    let mut worklist = std::collections::BinaryHeap::new();
    in_worklist[0] = true;
    worklist.push(std::cmp::Reverse((rpo_pos[0], 0)));

    while let Some(std::cmp::Reverse((_, bi))) = worklist.pop() {
        in_worklist[bi] = false;
        if !reachable[bi] || entry_nz[bi] == ExecNz::Top {
            continue;
        }
        let block = &program.blocks[bi];
        let in_masks = entry_masks[bi].as_ref().expect("set when reachable");
        let in_ek = entry_exec_key_at[bi].unwrap_or(None);
        let (out_nz, out_masks, out_ek) = step_block(bi, entry_nz[bi], in_masks, in_ek, None);

        let mut push_succ =
            |succ: usize, nz: ExecNz, masks: &HashSet<MaskKey>, ek: Option<MaskKey>| {
                if succ < n
                    && merge_into(
                        succ,
                        nz,
                        masks,
                        ek,
                        &mut entry_nz,
                        &mut entry_masks,
                        &mut entry_exec_key_at,
                    )
                    && !in_worklist[succ]
                {
                    in_worklist[succ] = true;
                    worklist.push(std::cmp::Reverse((rpo_pos[succ], succ)));
                }
            };

        match block.exit {
            crate::ir::Exit::Jump(succ) => {
                push_succ(succ, out_nz, &out_masks, out_ek);
            }
            crate::ir::Exit::Branch { taken, not_taken } => {
                let last = block.insts.last();
                let mut taken_nz = out_nz;
                let mut not_taken_nz = out_nz;
                let mut taken_masks = std::borrow::Cow::Borrowed(&out_masks);
                let mut not_taken_masks = std::borrow::Cow::Borrowed(&out_masks);

                if let Some(br) = last {
                    let bname = br.name();
                    if matches!(bname, "s_cbranch_execz" | "s_cbranch_execnz") {
                        let br_ek = br
                            .read(exec_lo)
                            .and_then(|lo| {
                                let hi = if wave64 { br.read(exec_hi) } else { None };
                                if !wave64 || hi.is_some() {
                                    Some(MaskKey { lo, hi })
                                } else {
                                    None
                                }
                            })
                            .or(out_ek);
                        if bname == "s_cbranch_execz" {
                            taken_nz = ExecNz::MaybeZero;
                            not_taken_nz = ExecNz::NonZero;
                            if let Some(ek) = br_ek {
                                taken_masks.to_mut().remove(&ek);
                                not_taken_masks.to_mut().insert(ek);
                            }
                        } else {
                            taken_nz = ExecNz::NonZero;
                            not_taken_nz = ExecNz::MaybeZero;
                            if let Some(ek) = br_ek {
                                taken_masks.to_mut().insert(ek);
                                not_taken_masks.to_mut().remove(&ek);
                            }
                        }
                    } else if matches!(bname, "s_cbranch_scc0" | "s_cbranch_scc1")
                        && let Some(scc_val) = br.read(Reg::Scc)
                        && let Some((def_ii, def)) = block
                            .insts
                            .iter()
                            .enumerate()
                            .rev()
                            .find(|(_, i)| i.write(Reg::Scc) == Some(scc_val))
                    {
                        let dname = def.name();
                        let scc1_is_taken = bname == "s_cbranch_scc1";
                        if matches!(dname, "s_cmp_eq_u64" | "s_cmp_lg_u64")
                            && let Fields::Sop { src, .. } = &def.fields
                            && src.len() >= 2
                        {
                            let cmp_pair = if is_zero_op(&src[1]) {
                                read_pair_key_and_code(def, &src[0])
                            } else if is_zero_op(&src[0]) {
                                read_pair_key_and_code(def, &src[1])
                            } else {
                                None
                            };
                            if let Some((code, dwords, mk)) = cmp_pair
                                && dwords == 2
                                && {
                                    let hi = code.checked_add(1).and_then(|c| def.read(Reg::S(c)));
                                    unlaunched_masks.pair_is_unlaunched_zero(
                                        program,
                                        (bi, def_ii),
                                        code,
                                        mk.lo,
                                        hi,
                                    )
                                }
                            {
                                let nz_on_taken = (dname == "s_cmp_lg_u64") == scc1_is_taken;
                                if nz_on_taken {
                                    taken_masks.to_mut().insert(mk);
                                    if out_ek == Some(mk) {
                                        taken_nz = ExecNz::NonZero;
                                    }
                                } else {
                                    not_taken_masks.to_mut().insert(mk);
                                    if out_ek == Some(mk) {
                                        not_taken_nz = ExecNz::NonZero;
                                    }
                                }
                            }
                        } else if let Fields::Sop { .. } = &def.fields
                            && (saveexec_op(dname).is_some()
                                || matches!(
                                    dname,
                                    "s_and_b32"
                                        | "s_and_b64"
                                        | "s_or_b32"
                                        | "s_or_b64"
                                        | "s_xor_b32"
                                        | "s_xor_b64"
                                        | "s_andn2_b32"
                                        | "s_andn2_b64"
                                        | "s_orn2_b32"
                                        | "s_orn2_b64"
                                        | "s_nand_b32"
                                        | "s_nand_b64"
                                        | "s_nor_b32"
                                        | "s_nor_b64"
                                        | "s_xnor_b32"
                                        | "s_xnor_b64"
                                        | "s_not_b32"
                                        | "s_not_b64"
                                        | "s_wqm_b32"
                                        | "s_wqm_b64"
                                        | "s_andn1_wrexec_b32"
                                        | "s_andn1_wrexec_b64"
                                        | "s_andn2_wrexec_b32"
                                        | "s_andn2_wrexec_b64"
                                ))
                            && unlaunched_masks.mask_write_unlaunched_zero(
                                program,
                                def,
                                (bi, def_ii),
                            )
                        {
                            let def_writes_exec = def.writes.iter().any(|&(r, _)| is_exec_reg(r));
                            if let Some(mk) = write_pair_key(def, def_writes_exec) {
                                if scc1_is_taken {
                                    taken_masks.to_mut().insert(mk);
                                    if out_ek == Some(mk) {
                                        taken_nz = ExecNz::NonZero;
                                    }
                                } else {
                                    not_taken_masks.to_mut().insert(mk);
                                    if out_ek == Some(mk) {
                                        not_taken_nz = ExecNz::NonZero;
                                    }
                                }
                            }
                        }
                    }
                }
                push_succ(taken, taken_nz, taken_masks.as_ref(), out_ek);
                push_succ(not_taken, not_taken_nz, not_taken_masks.as_ref(), out_ek);
            }
            _ => {}
        }
    }

    let mut at_inst = vec![Vec::new(); n];
    for bi in 0..n {
        if !reachable[bi] || entry_nz[bi] == ExecNz::Top {
            at_inst[bi] = vec![false; program.blocks[bi].insts.len()];
            continue;
        }
        let in_masks = entry_masks[bi].as_ref().expect("set when reachable");
        let in_ek = entry_exec_key_at[bi].unwrap_or(None);
        let mut rec = Vec::with_capacity(program.blocks[bi].insts.len());
        step_block(bi, entry_nz[bi], in_masks, in_ek, Some(&mut rec));
        at_inst[bi] = rec;
    }
    ExecKnownNonZero { at_inst }
}
