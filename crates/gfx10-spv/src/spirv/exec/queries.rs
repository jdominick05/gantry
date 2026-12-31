use super::liveness::{is_exec_write_form, mask_high_values};
use super::mask_use::IntegerMaskUse;
use super::memory_helpers::{is_lds, lds_addtid};
use super::unlaunched::UnlaunchedBits;
use super::wqm::{WqmMode, WqmState, wqm_mode};
use super::{is_exec_reg, is_vcc_reg};
use crate::gfx10::{Dpp, Fields, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use crate::spirv::work_count::{self, Work};
use std::collections::{HashMap, HashSet};

/// Whether a wave64 program writes `EXEC_LO` or `EXEC_HI` independently
/// (an instruction writes strictly one of `Reg::S(EXEC)` or `Reg::S(EXEC + 1)`).
pub(in crate::spirv) fn has_split_wave64_exec(program: &Program) -> bool {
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
pub(in crate::spirv) enum SaveExecOp {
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

pub(in crate::spirv) fn saveexec_op(name: &str) -> Option<(SaveExecOp, bool)> {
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
pub(in crate::spirv) fn exec_is_all_active(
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
pub(in crate::spirv) fn program_uses_exec(program: &Program) -> bool {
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
pub(in crate::spirv) fn program_uses_lds(program: &Program) -> bool {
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
pub(in crate::spirv) fn program_uses_barrier(program: &Program) -> bool {
    program
        .blocks
        .iter()
        .flat_map(|block| &block.insts)
        .any(|inst| inst.name() == "s_barrier")
}

/// Whether the program has one of S7b's add-tid forms. Their address uses
/// `SubgroupLocalInvocationId`, so the module requests the exact wave width
/// even though it emits no group operation (RFC 0007 section 5.6).
pub(in crate::spirv) fn program_uses_lds_addtid(program: &Program) -> bool {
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
pub(in crate::spirv) fn program_uses_dpp(program: &Program) -> bool {
    program_uses_dpp_exempt(program, |_, _| false)
}

pub(in crate::spirv) fn program_uses_dpp_exempt(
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
pub(in crate::spirv) fn program_dpp_ballots_exempt(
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
pub(in crate::spirv) fn program_has_fi0_dpp_exempt(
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
pub(in crate::spirv) fn is_quad_local_dpp(dpp: Dpp) -> bool {
    match dpp {
        Dpp::Row { ctrl, .. } => matches!(ctrl, 0x000..=0x0FF | 0x160..=0x163),
        Dpp::Lanes { sel, .. } => (0..8).all(|i| (((sel >> (3 * i)) & 7) >> 2) == (i >> 2)),
    }
}

/// Whether `dpp` is a `fi = 1` quad-local DPP: its source lane is always in
/// the destination lane's own quad.
pub(in crate::spirv) fn is_fi_quad_local_dpp(dpp: Dpp) -> bool {
    matches!(dpp, Dpp::Row { fi: true, .. } | Dpp::Lanes { fi: true, .. }) && is_quad_local_dpp(dpp)
}

/// Whether any DPP instruction reads an inactive source (`fi = 1`). In a whole
/// wave every lane exists and the read is exact; a partial wave has source
/// lanes that do not (RFC 0007 section 6.5). With `quad_exact` (the pixel
/// stage) a quad-local DPP is left out: a quad is whole, and its lanes are read
/// with quad operations, which include the helper lanes of the quad.
pub(in crate::spirv) fn program_dpp_fetches_inactive_exempt(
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
pub(in crate::spirv) fn program_dpp_quad_reads_exempt(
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

/// The value an SOP instruction reads through a scalar operand. A flag
/// (`vccz`, `execz`) holds no register's value, so it answers `None`.
pub(in crate::spirv) fn scalar_operand_value(inst: &Inst, op: &Operand) -> Option<Value> {
    match *op {
        Operand::Scalar { code, .. } => inst.read(Reg::S(code)),
        _ => None,
    }
}

/// The values a scalar operand depends on: its own, and for a flag every dword
/// of the mask it tests. For taint only, never for what the value is.
pub(in crate::spirv) fn scalar_dependency_values(
    inst: &Inst,
    op: &Operand,
) -> impl Iterator<Item = Value> {
    let mask = |lo: u8| [inst.read(Reg::S(lo)), inst.read(Reg::S(lo + 1))];
    match *op {
        Operand::Const(251) => mask(crate::ir::VCC),
        Operand::Const(252) => mask(crate::ir::EXEC),
        _ => [scalar_operand_value(inst, op), None],
    }
    .into_iter()
    .flatten()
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
pub(in crate::spirv) fn pruned_greatest_fixpoint(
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
pub(in crate::spirv) fn exec_may_enable_unlaunched(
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
pub(in crate::spirv) fn dpp_of(inst: &Inst) -> Option<Dpp> {
    match &inst.fields {
        Fields::Valu(value) => value.dpp,
        _ => None,
    }
}

/// Whether any SDWA instruction preserves old destination VGPR bits (`dst_unused == 2`).
pub(in crate::spirv) fn program_uses_sdwa_preserve(program: &Program) -> bool {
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
pub(super) fn writes_mask_pair_result(
    inst: &Inst,
    types: &HashMap<Value, super::alu_spec::Ty>,
) -> bool {
    matches!(
        inst.name(),
        "s_xor_b64"
            | "s_cselect_b64"
            | "s_cmov_b64"
            | "s_wqm_b64"
            | "s_nand_b64"
            | "s_nor_b64"
            | "s_xnor_b64"
    ) && inst
        .writes
        .iter()
        .filter(|(reg, _)| *reg != Reg::Scc)
        .any(|&(_, value)| types.get(&value).copied() == Some(super::alu_spec::Ty::Bool))
}

/// The `s_cselect` an `s_cmov` is: the one whose second value is what the
/// destination held.
pub(super) fn select_name(name: &str) -> &str {
    match name {
        "s_cmov_b32" => "s_cselect_b32",
        "s_cmov_b64" => "s_cselect_b64",
        name => name,
    }
}

/// The source operands of a scalar instruction, with an `s_cmov`'s old
/// destination as the second value of [`select_name`].
pub(super) fn select_sources(inst: &Inst) -> Option<std::borrow::Cow<'_, [Operand]>> {
    let Fields::Sop { dst, src, .. } = &inst.fields else {
        return None;
    };
    Some(match (inst.name(), dst, src.as_slice()) {
        ("s_cmov_b32" | "s_cmov_b64", &Some(old), &[new]) => vec![new, old].into(),
        _ => src.as_slice().into(),
    })
}

/// Whether a `s_cselect_b64` is the mask-pair/inline-0-or--1 form (#379
/// scope addition): its result is a mask boolean (materialised by ballot
/// into an ordinary destination), so the unlaunched analyses model it
/// like the mask-pair form.
pub(super) fn cselect_const_form(
    inst: &Inst,
    types: &HashMap<Value, super::alu_spec::Ty>,
    const_u32: &HashMap<Value, u32>,
) -> bool {
    if select_name(inst.name()) != "s_cselect_b64" {
        return false;
    }
    let Some(sources) = select_sources(inst) else {
        return false;
    };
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
pub(super) fn xor_mixed_form(inst: &Inst, types: &HashMap<Value, super::alu_spec::Ty>) -> bool {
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

pub(in crate::spirv) fn inst_checks_mask_scc(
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
        writes_mask_b64_dst(inst)
            || super::operands(inst)
                .iter()
                .take(2)
                .any(|source| super::bool_pair(inst, source, types))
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

pub(in crate::spirv) fn mask_scc_live_in(
    program: &Program,
    types: &HashMap<Value, super::alu_spec::Ty>,
    mask_high: &HashSet<Value>,
) -> bool {
    let read = ReadValues::new(program);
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
                    .is_some_and(|&(_, scc)| read.contains(scc))
        })
    })
}

pub(in crate::spirv) fn program_has_wave_decision(
    program: &Program,
    mbcnt_is_lane: bool,
    is_graphics: bool,
) -> bool {
    program_has_wave_decision_for_stage(program, mbcnt_is_lane, is_graphics, false)
}

pub(in crate::spirv) fn program_has_wave_decision_for_stage(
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

pub(in crate::spirv) fn program_has_wave_decision_for_stage_exempt(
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

pub(in crate::spirv) fn needs_fragment_helper_invocation(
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
pub(in crate::spirv) fn may_have_demote_at(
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

pub(in crate::spirv) fn scc_value_is_read(program: &Program, scc: Value) -> bool {
    work_count::count(Work::ProgramReadWalks);
    program.blocks.iter().any(|block| {
        block.phis.iter().any(|phi| phi.args.contains(&scc))
            || block
                .insts
                .iter()
                .any(|inst| inst.reads.iter().any(|(_, v)| *v == scc))
    })
}

/// The values that an instruction or a phi reads, for a caller that asks about many of them.
/// The set is collected at the first question and kept: [`scc_value_is_read`] walks the
/// whole program for each one.
pub(in crate::spirv) struct ReadValues<'a> {
    program: &'a Program,
    values: std::cell::OnceCell<HashSet<Value>>,
}

impl<'a> ReadValues<'a> {
    pub(in crate::spirv) fn new(program: &'a Program) -> Self {
        Self {
            program,
            values: std::cell::OnceCell::new(),
        }
    }

    pub(in crate::spirv) fn contains(&self, value: Value) -> bool {
        self.values
            .get_or_init(|| {
                work_count::count(Work::ProgramReadWalks);
                let mut values = HashSet::new();
                for block in &self.program.blocks {
                    values.extend(block.phis.iter().flat_map(|phi| phi.args.iter().copied()));
                    let reads = block.insts.iter().flat_map(|inst| &inst.reads);
                    values.extend(reads.map(|&(_, value)| value));
                }
                values
            })
            .contains(&value)
    }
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
