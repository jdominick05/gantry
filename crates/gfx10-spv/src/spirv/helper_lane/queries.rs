//! Entry points for helper-exact value queries, DPP helper-lane refusal
//! checking, and fragment `v_readfirstlane_b32` mode classification.

use super::exec_classes::{ExecClass, FragmentExecClasses, HelperUniform};
use super::faithful::{HalfFaithful, HelperFaithful};
use super::quad::ds_swizzle_quad_perm;
#[cfg(test)]
use super::super::exec::unlaunched_mask_state;
use super::super::exec::{UnlaunchedMaskState, dpp_of, is_quad_local_dpp};
use super::super::wqm::WqmState;
use super::super::{MimgOp, parse_mimg};
use crate::gfx10::{Dpp, Fields, Operand};
use crate::ir::{Program, Reg, Value};
#[cfg(test)]
use std::collections::BTreeMap;
use std::collections::{HashMap, HashSet};

/// The helper-exact (`HalfFaithful::FULL`) data values for unit tests.
pub(in crate::spirv) fn helper_exact_data_values(
    program: &Program,
    wqm: &WqmState,
    entry_preheader: bool,
    defined: &HashSet<Value>,
) -> HashSet<Value> {
    FragmentExecClasses::new(program, wqm, entry_preheader).helper_exact_data_values(
        program,
        wqm,
        entry_preheader,
        defined,
    )
}

/// The offset of the first pixel-stage DPP (`fi = 1` or `fi = 0`) the
/// helper-lane rule refuses (RFC 0007 section 6.5, #345, #469, #505), given
/// precomputed `classes`, `faithful`, `half_live`, and `wqm`.
pub(in crate::spirv) fn fragment_dpp_helper_refusal_with(
    program: &Program,
    classes: &FragmentExecClasses,
    faithful: &HelperFaithful,
    half_live: &super::super::half_live::HalfLive,
    wqm: &WqmState,
    unlaunched_uniform: Option<&HashMap<Value, HelperUniform>>,
    unlaunched_masks: &UnlaunchedMaskState,
) -> Option<usize> {
    fragment_dpp_helper_refusal_with_exempt(
        program,
        classes,
        faithful,
        half_live,
        wqm,
        unlaunched_uniform,
        unlaunched_masks,
        |_, _| false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn fragment_dpp_helper_refusal_with_exempt(
    program: &Program,
    classes: &FragmentExecClasses,
    faithful: &HelperFaithful,
    half_live: &super::super::half_live::HalfLive,
    wqm: &WqmState,
    unlaunched_uniform: Option<&HashMap<Value, HelperUniform>>,
    unlaunched_masks: &UnlaunchedMaskState,
    exempt: impl Fn(usize, usize) -> bool,
) -> Option<usize> {
    let exec_lo = Reg::S(crate::ir::EXEC);
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            if exempt(bi, ii) {
                continue;
            }
            let Some(dpp) = dpp_of(inst) else {
                continue;
            };
            let offset = inst.machine.offset;
            let fi = matches!(dpp, Dpp::Row { fi: true, .. } | Dpp::Lanes { fi: true, .. });
            let Fields::Valu(valu) = &inst.fields else {
                return Some(offset);
            };
            let need = if super::super::half_live::is_plain_mov_no_mods(inst) {
                let dst_v = inst
                    .writes
                    .iter()
                    .find(|(r, _)| matches!(r, Reg::V(_)))
                    .map(|&(_, w)| w);
                match dst_v.map(|v| half_live.needed(v)) {
                    Some(super::super::half_live::HalfMask::LO) => HalfFaithful::LO,
                    Some(super::super::half_live::HalfMask::HI) => HalfFaithful::HI,
                    _ => HalfFaithful::FULL,
                }
            } else {
                HalfFaithful::from_half_mask(super::super::half_live::valu_src_half_demand(
                    inst,
                    valu,
                    0,
                    super::super::half_live::HalfMask::FULL,
                    &HashMap::new(),
                    false,
                ))
            };
            let exec_m = faithful.exec_scope_at(program, wqm, bi, ii);
            if fi {
                let Some(Operand::Vector { reg, .. }) = valu.src.first() else {
                    return Some(offset);
                };
                let Some(src0_ir) = inst.read(Reg::V(*reg)) else {
                    return Some(offset);
                };
                if !is_quad_local_dpp(dpp) {
                    let allowed = classes.helper_uniform(src0_ir).is_some_and(|k| {
                        unlaunched_uniform.is_some_and(|uu| uu.get(&src0_ir) == Some(&k))
                    });
                    if !allowed {
                        return Some(offset);
                    }
                } else {
                    let ok = faithful.has_at(src0_ir, need, bi)
                        || exec_m.is_some_and(|em| {
                            faithful.enclosing_quad_uniform_on_at(src0_ir, need, em, wqm, bi)
                        });
                    if !ok {
                        return Some(offset);
                    }
                }
            } else {
                let ec = classes.exec_class_at(program, (bi, ii));
                if !is_quad_local_dpp(dpp) {
                    // Cross-quad `fi = 0` DPP is sound ONLY under `ExecClass::HelperOff`
                    // (EFEM keeps helper `EXEC` bits clear). Under `WqmWide` or
                    // `Unsafe`, `Ballot(EXEC)` may exclude never-covered helper lanes (#345).
                    if ec != ExecClass::HelperOff {
                        return Some(offset);
                    }
                } else if ec != ExecClass::HelperOff {
                    let exec_faithful =
                        inst.read(exec_lo).is_some_and(|v_lo| {
                            faithful.is_mask(v_lo)
                                && (!program.wave64
                                    || inst
                                        .read(Reg::S(crate::ir::EXEC + 1))
                                        .is_some_and(|v_hi| faithful.is_mask(v_hi)))
                        }) && unlaunched_masks.read_exec_unlaunched_zero(program, inst, (bi, ii));
                    let src0_ok = match valu.src.first() {
                        Some(Operand::Vector { reg, .. }) => {
                            inst.read(Reg::V(*reg)).is_some_and(|v| {
                                faithful.has_at(v, need, bi)
                                    || exec_m.is_some_and(|em| {
                                        faithful.is_faithful_on_at(v, need, em, wqm, bi)
                                    })
                            })
                        }
                        _ => false,
                    };
                    if !(exec_faithful && src0_ok) {
                        return Some(offset);
                    }
                }
            }
        }
    }
    None
}

/// Lowering mode for `v_readfirstlane_b32`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::spirv) enum ReadfirstlaneMode {
    /// Non-fragment stages: standard subgroup ballot / lane 0 broadcast.
    Standard,
    /// Fragment `HelperOff` without WQM/DPP/quad/sample consumers: emits zero
    /// `GroupNonUniformQuad` ops (ballot `!HelperInvocation` if `!uses_exec`)
    /// and stays untrusted in `helper_lane`.
    HelperOffNoQuad,
    /// Fragment `HelperOff` in a shader with WQM/DPP/quad/sample consumers:
    /// ballots covered lanes and propagates the covered result across each
    /// quad via `OpGroupNonUniformQuadBroadcast`.
    HelperOffQuad,
    /// Fragment `WqmWide` or non-`HelperOff` sites: helper-only active quads are
    /// supported via `OpGroupNonUniformQuadBroadcast` in both gather and propagation.
    QuadSafeWqm,
}

/// Whether a fragment program has WQM, quad/DPP/permlane, or image-sampling
/// consumers that require covered-to-helper quad propagation on `v_readfirstlane_b32`.
pub(in crate::spirv) fn fragment_needs_quad_rf_prop(program: &Program, wqm: &WqmState) -> bool {
    wqm.uses_quad_wqm
        || program.blocks.iter().any(|b| {
            b.insts.iter().any(|inst| {
                dpp_of(inst).is_some()
                    || super::super::emit_stage::is_permlane(inst.name())
                    || ds_swizzle_quad_perm(inst).is_some()
                    || matches!(
                        parse_mimg(inst.name()),
                        Some(MimgOp::Sample(_) | MimgOp::GetLod | MimgOp::Gather4(_))
                    )
            })
        })
}

/// Classifies the `v_readfirstlane_b32` lowering mode for `stage` at `site`.
pub(in crate::spirv) fn fragment_readfirstlane_mode(
    stage: super::super::Stage,
    program: &Program,
    wqm: &WqmState,
    classes: Option<&FragmentExecClasses>,
    site: (usize, usize),
) -> ReadfirstlaneMode {
    if stage != super::super::Stage::Fragment {
        return ReadfirstlaneMode::Standard;
    }
    match classes {
        Some(cls) if cls.exec_class_at(program, site) == ExecClass::HelperOff => {
            if fragment_needs_quad_rf_prop(program, wqm) {
                ReadfirstlaneMode::HelperOffQuad
            } else {
                ReadfirstlaneMode::HelperOffNoQuad
            }
        }
        _ => ReadfirstlaneMode::QuadSafeWqm,
    }
}

/// Whether the program has any `v_readfirstlane_b32` instruction.
pub(in crate::spirv) fn program_has_fragment_readfirstlane(program: &Program) -> bool {
    program
        .blocks
        .iter()
        .any(|b| b.insts.iter().any(|i| i.name() == "v_readfirstlane_b32"))
}

/// Whether any `v_readfirstlane_b32` in the fragment program emits quad propagation.
pub(in crate::spirv) fn program_has_fragment_readfirstlane_quad(
    program: &Program,
    wqm: &WqmState,
    classes: Option<&FragmentExecClasses>,
) -> bool {
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            if inst.name() == "v_readfirstlane_b32"
                && matches!(
                    fragment_readfirstlane_mode(
                        super::super::Stage::Fragment,
                        program,
                        wqm,
                        classes,
                        (bi, ii)
                    ),
                    ReadfirstlaneMode::HelperOffQuad | ReadfirstlaneMode::QuadSafeWqm
                )
            {
                return true;
            }
        }
    }
    false
}

/// The offset of the first pixel-stage DPP (`fi = 1` or `fi = 0`) the
/// helper-lane rule refuses (RFC 0007 section 6.5, #345, #469, #505), if any.
#[cfg(test)]
pub(in crate::spirv) fn fragment_dpp_helper_refusal(
    program: &Program,
    wqm: &WqmState,
    entry_preheader: bool,
    defined: &HashSet<Value>,
) -> Option<usize> {
    let classes = FragmentExecClasses::new(program, wqm, entry_preheader);
    let empty_u32 = HashMap::new();
    let empty_samplers = BTreeMap::new();
    let empty_static_sites = BTreeMap::new();
    let empty_sites = HashSet::new();
    let empty_vals = HashSet::new();
    let uses_exec = super::super::exec::program_uses_exec(program);
    let empty_fills = HashMap::new();
    let empty_pc_rel = super::super::pc_rel::PcRelPlan::default();
    let unlaunched_masks = unlaunched_mask_state(
        program,
        &empty_u32,
        entry_preheader,
        None,
        super::super::Stage::Fragment,
    );
    let faithful = classes.helper_faithful_with(
        program,
        wqm,
        entry_preheader,
        uses_exec,
        defined,
        &empty_u32,
        &empty_samplers,
        &empty_static_sites,
        &empty_sites,
        &empty_vals,
        &empty_fills,
        &empty_pc_rel,
        &[],
        &[],
        &unlaunched_masks,
    );
    let half_live = super::super::half_live::HalfLive::build(program, uses_exec, defined, &HashSet::new());
    fragment_dpp_helper_refusal_with(
        program,
        &classes,
        &faithful,
        &half_live,
        wqm,
        None,
        &unlaunched_masks,
    )
}
