//! Single-block whole-wave reduction region matcher.

use super::super::exec::{UnlaunchedMaskState, may_have_demote_at, scc_value_is_read};
use super::super::half_live::static_const_u32;
use super::super::helper_lane::FragmentExecClasses;
use super::super::wqm::WqmState;
use super::super::{inline_bits, is_exec_reg, is_vcc_reg};
use super::analysis::{
    canonical, for_each_inst_read, full_wave_mask, is_exec_mov, last_exec_writes,
    match_or_saveexec_all_ones, pair_canon_eq, scalar_pair_reads, wave_width,
};
use super::lane::{
    LaneSym, LaneVec, ScalarSym, apply_dpp_read, combine_lane_sym, dpp16_src_lane, dpp16_supported,
    is_nop_or_waitcnt, lane_to_scalar, match_prefill_before, scalar_to_lane, static_permlane_sel,
    valu_has_no_mods,
};
use super::types::{ReduceInput, ReduceOp, ReductionCase, WaveReductionRegion};
use crate::gfx10::{Dpp, Fields, NULL, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use std::collections::{HashMap, HashSet};

#[allow(clippy::too_many_arguments)]
pub(super) fn try_match_region(
    program: &Program,
    uses_exec: bool,
    wqm: &WqmState,
    unlaunched_masks: &UnlaunchedMaskState,
    exec_classes: &FragmentExecClasses,
    const_u32: &HashMap<Value, u32>,
    canon: &HashMap<Value, Value>,
    live: &HashSet<Value>,
    read_counts: &HashMap<Value, usize>,
    def_sites: &HashMap<Value, (usize, usize)>,
    bi: usize,
    save_ii: usize,
) -> Option<WaveReductionRegion> {
    let block = &program.blocks[bi];
    let save_inst = &block.insts[save_ii];
    let (saved_lo, saved_hi, save_old_lo, save_old_hi) =
        match_or_saveexec_all_ones(program, save_inst, const_u32)?;
    let prefill = match_prefill_before(program, block, save_ii, const_u32, canon);

    // Search forward in the same block for the matching EXEC restore.
    let mut exit_ii = None;
    for ii in (save_ii + 1)..block.insts.len() {
        let inst = &block.insts[ii];
        if let Some(src_pair) = is_exec_mov(program, inst) {
            let saved_is_active = prefill.as_ref().is_none_or(|p| p.exec_restored);
            let matches_saved =
                saved_is_active && pair_canon_eq(canon, src_pair, (saved_lo, saved_hi));
            let matches_prefill_active = prefill.as_ref().is_some_and(|p| {
                !p.exec_restored
                    && pair_canon_eq(canon, src_pair, (p.active_exec_lo, p.active_exec_hi))
            });
            if matches_saved || matches_prefill_active {
                exit_ii = Some(ii);
                break;
            }
            return None;
        }
        if inst.writes.iter().any(|&(r, _)| is_exec_reg(r)) {
            return None;
        }
    }
    let exit_ii = exit_ii?;

    // Neither Case A1 nor Case A2 can emit when a prior `exp ... done` demote
    // could have cleared active bits in Vulkan while `s_active` still holds 1.
    if may_have_demote_at(program, uses_exec, wqm, (bi, save_ii)) {
        return None;
    }

    // Determine active_exec (defined before prefill_start_ii), prefill_start_ii,
    // and check SCC liveness across all absorbed instructions.
    let prefill_start_ii = prefill.as_ref().map_or(save_ii, |p| p.prefill_start_ii);
    let (active_exec_lo, active_exec_hi) =
        prefill.as_ref().map_or((save_old_lo, save_old_hi), |p| {
            (p.active_exec_lo, p.active_exec_hi)
        });
    let unlaunched_check = prefill.as_ref().map_or_else(
        || unlaunched_masks.read_exec_unlaunched_zero(program, save_inst, (bi, save_ii)),
        |p| {
            unlaunched_masks.read_exec_unlaunched_zero(
                program,
                &block.insts[p.not_ii],
                (bi, p.not_ii),
            )
        },
    );
    if !unlaunched_check {
        return None;
    }

    for ii in prefill_start_ii..=exit_ii {
        if let Some(scc) = block.insts[ii].write(Reg::Scc)
            && scc_value_is_read(program, scc)
        {
            return None;
        }
    }

    // If `prefill` had no restore before `save_ii`, `saved` holds `!s_active`
    // and must NOT be live outside the region.
    let saved_is_inverted = prefill.as_ref().is_some_and(|p| !p.exec_restored);
    if saved_is_inverted
        && (live.contains(&saved_lo) || saved_hi.is_some_and(|h| live.contains(&h)))
    {
        return None;
    }

    let width = wave_width(program);
    let full = full_wave_mask(program);

    let mut vgpr_syms: HashMap<Value, LaneVec> = HashMap::new();
    let mut scalar_syms: HashMap<Value, ScalarSym> = HashMap::new();
    let mut vgpr_aliases: HashMap<Value, Value> = HashMap::new();
    let mut readlane_sites: Vec<(usize, usize)> = Vec::new();

    let mut chosen_mask: Option<(Value, Option<Value>)> = prefill
        .as_ref()
        .map(|p| (p.active_exec_lo, p.active_exec_hi));
    let mut chosen_input: Option<ReduceInput> = prefill.as_ref().map(|p| ReduceInput::Vgpr(p.v_x));
    let mut seed_identity: Option<u32> = prefill.as_ref().map(|p| p.id);
    if let Some(p) = &prefill {
        let mut vec = LaneVec::poison();
        for l in 0..width {
            vec.0[l] = LaneSym::Bits {
                op: None,
                input: ReduceInput::Vgpr(p.v_x),
                bits: 1u64 << l,
            };
        }
        vgpr_syms.insert(p.v_acc_seed, vec);
    }

    // Record `s_not_b{32,64}` in this block up to `exit_ii` so
    // `v_cndmask_b32 v_acc, v_x, ID, s_not_active` resolves cleanly, and
    // track `s_and_b{32,64}` exact-mask intersections inside the region.
    let mut not_source_of: HashMap<(Value, Option<Value>), (Value, Option<Value>)> = HashMap::new();
    let mut and_source_of: HashMap<
        (Value, Option<Value>),
        ((Value, Option<Value>), (Value, Option<Value>)),
    > = HashMap::new();
    let expected_snot = if program.wave64 {
        "s_not_b64"
    } else {
        "s_not_b32"
    };
    let expected_sand = if program.wave64 {
        "s_and_b64"
    } else {
        "s_and_b32"
    };
    let expected_dwords = if program.wave64 { 2 } else { 1 };
    for inst in &block.insts[..exit_ii] {
        if inst.name() == expected_snot
            && let Fields::Sop { dst, src, .. } = &inst.fields
            && let (
                Some(Operand::Scalar {
                    code: dc,
                    dwords: dd,
                }),
                Some(src_op),
            ) = (*dst, src.first().copied())
            && dd == expected_dwords
            && !is_exec_reg(Reg::S(dc))
            && dc != crate::ir::VCC + 1
            && let Some(src_pair) = scalar_pair_reads(program, inst, src_op)
            && let Some(dlo) = inst.write(Reg::S(dc))
        {
            let dhi = if program.wave64 {
                inst.write(Reg::S(dc + 1))
            } else {
                None
            };
            not_source_of.insert(
                (canonical(canon, dlo), dhi.map(|h| canonical(canon, h))),
                src_pair,
            );
        }
    }

    let lookup_scalar_sym =
        |inst: &Inst, op: Operand, scalar_syms: &HashMap<Value, ScalarSym>| -> Option<ScalarSym> {
            if let Some(c) = static_const_u32(inst, &op, const_u32, false) {
                return Some(ScalarSym::Const(c));
            }
            if let Operand::Scalar { code, dwords: 1 } = op {
                return inst
                    .read(Reg::S(code))
                    .and_then(|v| scalar_syms.get(&v).copied());
            }
            None
        };

    let lookup_vgpr_lanes = |inst: &Inst,
                             op: Operand,
                             vgpr_syms: &HashMap<Value, LaneVec>,
                             scalar_syms: &HashMap<Value, ScalarSym>|
     -> Option<LaneVec> {
        match op {
            Operand::Vector { reg, dwords: 1 } => {
                let v = inst.read(Reg::V(reg))?;
                vgpr_syms.get(&v).copied()
            }
            Operand::Scalar { .. } => {
                lookup_scalar_sym(inst, op, scalar_syms).map(|s| LaneVec::splat(scalar_to_lane(s)))
            }
            _ => inline_bits(&op).map(|c| LaneVec::splat(LaneSym::Const(c))),
        }
    };

    let resolve_input = |inst: &Inst,
                         op: Operand,
                         const_u32: &HashMap<Value, u32>,
                         scalar_syms: &HashMap<Value, ScalarSym>,
                         vgpr_aliases: &HashMap<Value, Value>|
     -> Option<ReduceInput> {
        if let Some(c) = static_const_u32(inst, &op, const_u32, false) {
            return Some(ReduceInput::Const(c));
        }
        match op {
            Operand::Vector { reg, dwords: 1 } => {
                let v = inst.read(Reg::V(reg))?;
                let root = vgpr_aliases.get(&v).copied().unwrap_or(v);
                if let Some(&(db, di)) = def_sites.get(&root)
                    && db == bi
                    && di >= prefill_start_ii
                    && di <= exit_ii
                {
                    return None;
                }
                Some(ReduceInput::Vgpr(root))
            }
            Operand::Scalar { code, dwords: 1 } if code != NULL && !is_exec_reg(Reg::S(code)) => {
                let s = inst.read(Reg::S(code))?;
                if let Some(&ScalarSym::Const(c)) = scalar_syms.get(&s) {
                    return Some(ReduceInput::Const(c));
                }
                if let Some(&(db, di)) = def_sites.get(&s)
                    && db == bi
                    && di >= prefill_start_ii
                    && di <= exit_ii
                {
                    return None;
                }
                Some(ReduceInput::Sgpr(s))
            }
            _ => None,
        }
    };

    let mut matched_op: Option<ReduceOp> = None;

    for ii in (save_ii + 1)..exit_ii {
        let inst = &block.insts[ii];
        let name = inst.name();
        if is_nop_or_waitcnt(name) {
            continue;
        }

        if let Fields::Sop { dst, src, .. } = &inst.fields {
            if name == expected_sand
                && let Some(Operand::Scalar { code, dwords }) = *dst
                && dwords == expected_dwords
                && !is_exec_reg(Reg::S(code))
                && code != crate::ir::VCC + 1
                && src.len() >= 2
                && !(ReduceOp::from_salu(name).is_some()
                    && lookup_scalar_sym(inst, src[0], &scalar_syms).is_some()
                    && lookup_scalar_sym(inst, src[1], &scalar_syms).is_some())
                && let (Some(pair_a), Some(pair_b)) = (
                    scalar_pair_reads(program, inst, src[0]),
                    scalar_pair_reads(program, inst, src[1]),
                )
            {
                let resolve_mask_pair =
                    |pair: (Value, Option<Value>)| -> Option<(Value, Option<Value>)> {
                        let resolved = if !saved_is_inverted
                            && pair_canon_eq(canon, pair, (saved_lo, saved_hi))
                        {
                            (active_exec_lo, active_exec_hi)
                        } else {
                            pair
                        };
                        let defined_inside = [Some(resolved.0), resolved.1]
                            .into_iter()
                            .flatten()
                            .any(|v| {
                                def_sites.get(&v).is_some_and(|&(db, di)| {
                                    db == bi && di >= prefill_start_ii && di <= exit_ii
                                })
                            });
                        (!defined_inside).then_some(resolved)
                    };
                if let (Some(res_a), Some(res_b)) =
                    (resolve_mask_pair(pair_a), resolve_mask_pair(pair_b))
                    && let Some(dlo) = inst.write(Reg::S(code))
                {
                    let dhi = if program.wave64 {
                        Some(inst.write(Reg::S(code + 1))?)
                    } else {
                        None
                    };
                    and_source_of.insert(
                        (canonical(canon, dlo), dhi.map(|h| canonical(canon, h))),
                        (res_a, res_b),
                    );
                    continue;
                }
            }
            if let Some(op) = ReduceOp::from_salu(name) {
                if let Some(prev) = matched_op
                    && prev != op
                {
                    return None;
                }
                if let Some(id) = seed_identity
                    && id != op.identity()
                {
                    return None;
                }
                matched_op = Some(op);
                let Some(Operand::Scalar { code, dwords: 1 }) = *dst else {
                    return None;
                };
                if is_exec_reg(Reg::S(code)) {
                    return None;
                }
                let s0 = lookup_scalar_sym(inst, *src.first()?, &scalar_syms)?;
                let s1 = lookup_scalar_sym(inst, *src.get(1)?, &scalar_syms)?;
                let res = combine_lane_sym(scalar_to_lane(s0), scalar_to_lane(s1), op)
                    .and_then(lane_to_scalar)?;
                let dval = inst.write(Reg::S(code))?;
                scalar_syms.insert(dval, res);
                continue;
            }
            if name == "s_mov_b32"
                && let Some(Operand::Scalar { code, dwords: 1 }) = *dst
                && !is_exec_reg(Reg::S(code))
                && let Some(sym) = lookup_scalar_sym(inst, *src.first()?, &scalar_syms)
            {
                let dval = inst.write(Reg::S(code))?;
                scalar_syms.insert(dval, sym);
                continue;
            }
            if (name == "s_mov_b64" || name == expected_snot || name == "s_mov_b32")
                && let Some(Operand::Scalar { code, .. }) = *dst
                && !is_exec_reg(Reg::S(code))
            {
                continue;
            }
            return None;
        }

        if name == "v_readlane_b32" {
            let Fields::Valu(v) = &inst.fields else {
                return None;
            };
            if !valu_has_no_mods(v) || v.dpp.is_some() || v.src.len() != 2 {
                return None;
            }
            let Some(Operand::Scalar {
                code: dc,
                dwords: 1,
            }) = v.dst
            else {
                return None;
            };
            if is_exec_reg(Reg::S(dc)) || is_vcc_reg(Reg::S(dc)) {
                return None;
            }
            let k = static_const_u32(inst, &v.src[1], const_u32, false)?;
            let k = usize::try_from(k).ok()?;
            if k >= width {
                return None;
            }
            let lanes = lookup_vgpr_lanes(inst, v.src[0], &vgpr_syms, &scalar_syms)?;
            let ssym = lane_to_scalar(lanes.0[k])?;
            let dval = inst.write(Reg::S(dc))?;
            scalar_syms.insert(dval, ssym);
            readlane_sites.push((bi, ii));
            continue;
        }

        let Fields::Valu(v) = &inst.fields else {
            return None;
        };

        if name == "v_cndmask_b32" {
            if !valu_has_no_mods(v) || v.dpp.is_some() || !(v.src.len() == 2 || v.src.len() == 3) {
                return None;
            }
            let Some(Operand::Vector {
                reg: dst_reg,
                dwords: 1,
            }) = v.dst
            else {
                return None;
            };
            let mask_op = if v.src.len() == 3 {
                v.src[2]
            } else {
                Operand::Scalar {
                    code: crate::ir::VCC,
                    dwords: expected_dwords,
                }
            };
            let mask_pair = scalar_pair_reads(program, inst, mask_op)?;
            let canon_mask = (
                canonical(canon, mask_pair.0),
                mask_pair.1.map(|h| canonical(canon, h)),
            );

            let uniform_const_vgpr = |lanes: &LaneVec| -> Option<u32> {
                match lanes.0[0] {
                    LaneSym::Const(c) if (1..width).all(|i| lanes.0[i] == LaneSym::Const(c)) => {
                        Some(c)
                    }
                    _ => None,
                }
            };
            let const0 = static_const_u32(inst, &v.src[0], const_u32, false).or_else(|| {
                lookup_vgpr_lanes(inst, v.src[0], &vgpr_syms, &scalar_syms)
                    .and_then(|l| uniform_const_vgpr(&l))
            });
            let const1 = static_const_u32(inst, &v.src[1], const_u32, false).or_else(|| {
                lookup_vgpr_lanes(inst, v.src[1], &vgpr_syms, &scalar_syms)
                    .and_then(|l| uniform_const_vgpr(&l))
            });

            let (id, x_op, active_pair) = if let Some(id) = const0 {
                (id, v.src[1], mask_pair)
            } else if let Some(id) = const1
                && let Some(&orig) = not_source_of.get(&canon_mask)
            {
                (id, v.src[0], orig)
            } else {
                return None;
            };

            if let Some(op) = matched_op
                && id != op.identity()
            {
                return None;
            }
            if let Some(prev_id) = seed_identity
                && prev_id != id
            {
                return None;
            }
            let input = resolve_input(inst, x_op, const_u32, &scalar_syms, &vgpr_aliases)?;
            if let Some(prev_input) = chosen_input
                && prev_input != input
            {
                return None;
            }
            if let Some(prev_mask) = chosen_mask
                && !pair_canon_eq(canon, prev_mask, active_pair)
            {
                return None;
            }
            seed_identity = Some(id);
            chosen_input = Some(input);
            chosen_mask = Some(active_pair);

            let dval = inst.write(Reg::V(dst_reg))?;
            let mut vec = LaneVec::poison();
            for l in 0..width {
                vec.0[l] = LaneSym::Bits {
                    op: None,
                    input,
                    bits: 1u64 << l,
                };
            }
            vgpr_syms.insert(dval, vec);
            continue;
        }

        if name == "v_mov_b32" {
            if !valu_has_no_mods(v) || v.src.len() != 1 {
                return None;
            }
            let Some(Operand::Vector {
                reg: dst_reg,
                dwords: 1,
            }) = v.dst
            else {
                return None;
            };
            let dval = inst.write(Reg::V(dst_reg))?;
            if let Some(dpp) = v.dpp {
                let src_lanes = lookup_vgpr_lanes(inst, v.src[0], &vgpr_syms, &scalar_syms)?;
                let old_dst = inst
                    .read(Reg::V(dst_reg))
                    .and_then(|ov| vgpr_syms.get(&ov).copied())
                    .unwrap_or_else(LaneVec::poison);
                let out = apply_dpp_read(&src_lanes, &old_dst, dpp, width)?;
                vgpr_syms.insert(dval, out);
                continue;
            }
            if let Some(lanes) = lookup_vgpr_lanes(inst, v.src[0], &vgpr_syms, &scalar_syms) {
                vgpr_syms.insert(dval, lanes);
                continue;
            }
            if let Operand::Vector {
                reg: sreg,
                dwords: 1,
            } = v.src[0]
                && let Some(sv) = inst.read(Reg::V(sreg))
            {
                let root = vgpr_aliases.get(&sv).copied().unwrap_or(sv);
                vgpr_aliases.insert(dval, root);
                continue;
            }
            return None;
        }

        if name == "v_permlane16_b32" || name == "v_permlanex16_b32" {
            if v.dpp.is_some()
                || v.sdwa.is_some()
                || v.abs != 0
                || v.neg != 0
                || v.neg_hi != 0
                || v.opsel_hi != 0
                || v.clamp
                || v.omod != 0
                || v.src.len() != 3
            {
                return None;
            }
            let Some(Operand::Vector {
                reg: dst_reg,
                dwords: 1,
            }) = v.dst
            else {
                return None;
            };
            let is_x16 = name == "v_permlanex16_b32";
            let s1 = static_permlane_sel(inst, v.src[1], const_u32, &scalar_syms)?;
            let s2 = static_permlane_sel(inst, v.src[2], const_u32, &scalar_syms)?;
            let src_lanes = lookup_vgpr_lanes(inst, v.src[0], &vgpr_syms, &scalar_syms)?;
            let mut out = LaneVec::poison();
            for l in 0..width {
                let place = l & 15;
                let word = if place < 8 { s1 } else { s2 };
                let nib = ((word >> (4 * (place & 7))) & 0xF) as usize;
                let row_base = if is_x16 { (l & !15) ^ 16 } else { l & !15 };
                let k = row_base | nib;
                out.0[l] = src_lanes.0[k];
            }
            let dval = inst.write(Reg::V(dst_reg))?;
            vgpr_syms.insert(dval, out);
            continue;
        }

        if let Some(op) = ReduceOp::from_valu(name) {
            if !valu_has_no_mods(v) || v.src.len() != 2 {
                return None;
            }
            if let Some(prev) = matched_op
                && prev != op
            {
                return None;
            }
            if let Some(id) = seed_identity
                && id != op.identity()
            {
                return None;
            }
            matched_op = Some(op);
            let Some(Operand::Vector {
                reg: dst_reg,
                dwords: 1,
            }) = v.dst
            else {
                return None;
            };
            let dval = inst.write(Reg::V(dst_reg))?;

            let s0_raw = lookup_vgpr_lanes(inst, v.src[0], &vgpr_syms, &scalar_syms)?;
            let old_dst = inst
                .read(Reg::V(dst_reg))
                .and_then(|ov| vgpr_syms.get(&ov).copied())
                .unwrap_or_else(LaneVec::poison);
            let s1 = lookup_vgpr_lanes(inst, v.src[1], &vgpr_syms, &scalar_syms)?;

            let mut out = LaneVec::poison();
            match v.dpp {
                None => {
                    for l in 0..width {
                        out.0[l] = combine_lane_sym(s0_raw.0[l], s1.0[l], op)?;
                    }
                }
                Some(Dpp::Lanes { sel, .. }) => {
                    for l in 0..width {
                        let sub = ((sel >> (3 * (l & 7))) & 7) as usize;
                        let k = (l & !7) | sub;
                        out.0[l] = combine_lane_sym(s0_raw.0[k], s1.0[l], op)?;
                    }
                }
                Some(Dpp::Row {
                    ctrl,
                    row_mask,
                    bank_mask,
                    bound_ctrl,
                    ..
                }) => {
                    if !dpp16_supported(ctrl) {
                        return None;
                    }
                    for l in 0..width {
                        let row = l >> 4;
                        let bank = (l >> 2) & 3;
                        let en = ((row_mask >> row) & 1 != 0) && ((bank_mask >> bank) & 1 != 0);
                        if !en {
                            out.0[l] = old_dst.0[l];
                        } else if let Some(k) = dpp16_src_lane(ctrl, l) {
                            out.0[l] = combine_lane_sym(s0_raw.0[k], s1.0[l], op)?;
                        } else if bound_ctrl {
                            out.0[l] = combine_lane_sym(LaneSym::Const(0), s1.0[l], op)?;
                        } else {
                            out.0[l] = old_dst.0[l];
                        }
                    }
                }
            }
            vgpr_syms.insert(dval, out);
            continue;
        }

        return None;
    }

    let op = matched_op?;
    let input = chosen_input?;
    let (mut proof_mask_lo, mut proof_mask_hi) = chosen_mask?;
    let canon_chosen = (
        canonical(canon, proof_mask_lo),
        proof_mask_hi.map(|h| canonical(canon, h)),
    );
    let (mut active_mask_lo, mut active_mask_hi, active_mask_and) =
        if let Some(&(pair_a, pair_b)) = and_source_of.get(&canon_chosen) {
            (pair_a.0, pair_a.1, Some(pair_b))
        } else {
            (proof_mask_lo, proof_mask_hi, None)
        };
    if !saved_is_inverted
        && pair_canon_eq(canon, (proof_mask_lo, proof_mask_hi), (saved_lo, saved_hi))
    {
        proof_mask_lo = active_exec_lo;
        proof_mask_hi = active_exec_hi;
        active_mask_lo = active_exec_lo;
        active_mask_hi = active_exec_hi;
    } else if active_mask_and.is_none()
        && [Some(active_mask_lo), active_mask_hi]
            .into_iter()
            .flatten()
            .any(|v| {
                def_sites
                    .get(&v)
                    .is_some_and(|&(db, di)| db == bi && di >= prefill_start_ii && di <= exit_ii)
            })
    {
        return None;
    }
    if let Some(id) = seed_identity
        && id != op.identity()
    {
        return None;
    }

    if program.wave64
        && (!proof_mask_hi.is_some_and(|hi| wqm.pair_hi.get(&proof_mask_lo) == Some(&hi))
            || !active_mask_hi.is_some_and(|hi| wqm.pair_hi.get(&active_mask_lo) == Some(&hi))
            || !active_mask_and
                .is_none_or(|(alo, ahi)| ahi.is_some_and(|h| wqm.pair_hi.get(&alo) == Some(&h)))
            || !active_exec_hi.is_some_and(|hi| wqm.pair_hi.get(&active_exec_lo) == Some(&hi)))
    {
        return None;
    }

    let mask_unlaunched_ok =
        unlaunched_masks.pair_values_unlaunched_zero(program, proof_mask_lo, proof_mask_hi)
            || unlaunched_masks.pair_values_unlaunched_zero(
                program,
                active_mask_lo,
                active_mask_hi,
            )
            || active_mask_and.is_some_and(|(alo, ahi)| {
                unlaunched_masks.pair_values_unlaunched_zero(program, alo, ahi)
            });
    if !pair_canon_eq(
        canon,
        (proof_mask_lo, proof_mask_hi),
        (active_exec_lo, active_exec_hi),
    ) && !mask_unlaunched_ok
    {
        return None;
    }

    // Absorb consecutive trailing `v_readlane_b32 s_out, v_acc, K` immediately after `exit_ii`.
    let mut absorbed_trailing = Vec::new();
    let mut scan_ii = exit_ii + 1;
    while scan_ii < block.insts.len() {
        let inst = &block.insts[scan_ii];
        if inst.name() != "v_readlane_b32" {
            break;
        }
        let Fields::Valu(v) = &inst.fields else {
            break;
        };
        if !valu_has_no_mods(v) || v.dpp.is_some() || v.src.len() != 2 {
            break;
        }
        let Some(Operand::Scalar {
            code: dc,
            dwords: 1,
        }) = v.dst
        else {
            break;
        };
        if is_exec_reg(Reg::S(dc)) || is_vcc_reg(Reg::S(dc)) {
            break;
        }
        let Some(k) = static_const_u32(inst, &v.src[1], const_u32, false)
            .and_then(|c| usize::try_from(c).ok())
            .filter(|&k| k < width)
        else {
            break;
        };
        let Operand::Vector {
            reg: sreg,
            dwords: 1,
        } = v.src[0]
        else {
            break;
        };
        let Some(v_src) = inst.read(Reg::V(sreg)) else {
            break;
        };
        let Some(lanes) = vgpr_syms.get(&v_src) else {
            break;
        };
        if let Some(ssym) = lane_to_scalar(lanes.0[k])
            && let Some(dval) = inst.write(Reg::S(dc))
        {
            scalar_syms.insert(dval, ssym);
            readlane_sites.push((bi, scan_ii));
            absorbed_trailing.push((bi, scan_ii));
            scan_ii += 1;
        } else {
            break;
        }
    }

    let mut internal_reads: HashMap<Value, usize> = HashMap::new();
    for ii in prefill_start_ii..=exit_ii {
        for_each_inst_read(&block.insts[ii], |rv| {
            *internal_reads.entry(rv).or_insert(0) += 1;
        });
    }
    for &(_, ti) in &absorbed_trailing {
        for_each_inst_read(&block.insts[ti], |rv| {
            *internal_reads.entry(rv).or_insert(0) += 1;
        });
    }

    let is_live_outside = |v: Value| -> bool {
        let total = read_counts.get(&v).copied().unwrap_or(0);
        let inside = internal_reads.get(&v).copied().unwrap_or(0);
        total > inside
    };

    let mut exempt_exec = prefill.map_or_else(Vec::new, |p| p.exempt_exec);
    let (save_elo, save_ehi) = last_exec_writes(save_inst);
    if let Some(v) = save_elo {
        exempt_exec.push(v);
    }
    if let Some(v) = save_ehi {
        exempt_exec.push(v);
    }
    let exit_inst = &block.insts[exit_ii];
    let mut exit_exec_writes = Vec::new();
    let (exit_elo, exit_ehi) = last_exec_writes(exit_inst);
    if let Some(v) = exit_elo {
        exit_exec_writes.push((false, v));
        exempt_exec.push(v);
    }
    if let Some(v) = exit_ehi {
        exit_exec_writes.push((true, v));
        exempt_exec.push(v);
    }

    let mut saved_live_out_writes = Vec::new();
    if is_live_outside(saved_lo) {
        saved_live_out_writes.push((false, saved_lo));
    }
    if let Some(sh) = saved_hi
        && is_live_outside(sh)
    {
        saved_live_out_writes.push((true, sh));
    }

    let is_full_lane = |sym: LaneSym| -> bool {
        matches!(
            sym,
            LaneSym::Bits { op: o, input: i, bits }
                if (o.is_none() || o == Some(op)) && i == input && bits == full
        )
    };
    let is_full_scalar = |sym: ScalarSym| -> bool {
        matches!(
            sym,
            ScalarSym::Bits { op: o, input: i, bits }
                if (o.is_none() || o == Some(op)) && i == input && bits == full
        )
    };

    let mut live_out_vgprs = Vec::new();
    let mut live_out_sgprs = Vec::new();
    let mut dead_temp_vgprs = Vec::new();
    let exempt_exec_set: HashSet<Value> = exempt_exec.iter().copied().collect();
    let mut saved_set = HashSet::new();
    saved_set.insert(saved_lo);
    if let Some(h) = saved_hi {
        saved_set.insert(h);
    }

    let all_region_sites =
        (prefill_start_ii..=exit_ii).chain(absorbed_trailing.iter().map(|&(_, ti)| ti));
    for site_ii in all_region_sites {
        for &(reg, v) in &block.insts[site_ii].writes {
            if reg == Reg::Scc || exempt_exec_set.contains(&v) || saved_set.contains(&v) {
                continue;
            }
            if !is_live_outside(v) {
                continue;
            }
            match reg {
                Reg::V(_) => {
                    if let Some(lanes) = vgpr_syms.get(&v)
                        && (0..width).all(|l| is_full_lane(lanes.0[l]))
                    {
                        live_out_vgprs.push(v);
                    } else {
                        dead_temp_vgprs.push(v);
                    }
                }
                Reg::S(_) => {
                    let sym = scalar_syms.get(&v)?;
                    if !is_full_scalar(*sym) {
                        return None;
                    }
                    live_out_sgprs.push(v);
                }
                _ => return None,
            }
        }
    }

    if live_out_vgprs.is_empty() && live_out_sgprs.is_empty() {
        return None;
    }

    for &(_, ti) in &absorbed_trailing {
        if let Some(dval) = block.insts[ti]
            .writes
            .iter()
            .find_map(|&(r, v)| matches!(r, Reg::S(_)).then_some(v))
        {
            let sym = scalar_syms.get(&dval)?;
            if !is_full_scalar(*sym) {
                return None;
            }
        }
    }

    let mask_is_helper_off = exec_classes.is_helper_off(proof_mask_lo)
        && proof_mask_hi.is_none_or(|h| exec_classes.is_helper_off(h));
    let case = if mask_is_helper_off {
        ReductionCase::CoveredOnlyA1
    } else {
        ReductionCase::QuadPreReduceA2
    };

    Some(WaveReductionRegion {
        bi,
        prefill_start_ii,
        save_ii,
        exit_ii,
        op,
        input,
        active_exec_lo,
        active_exec_hi,
        active_mask_lo,
        active_mask_hi,
        active_mask_and,
        proof_mask_lo,
        proof_mask_hi,
        exit_exec_writes,
        saved_live_out_writes,
        live_out_vgprs,
        live_out_sgprs,
        dead_temp_vgprs,
        absorbed_trailing_readlanes: absorbed_trailing,
        exempt_exec_values: exempt_exec,
        exempt_readlane_sites: readlane_sites,
        case,
    })
}
