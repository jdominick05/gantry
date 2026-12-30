use super::half::HalfOp;
use super::queries::{
    exec_is_all_active, program_uses_dpp, program_uses_exec, program_uses_sdwa_preserve,
    saveexec_op, writes_mask_pair_result,
};
use super::{is_exec_reg, is_vcc_reg};
use crate::gfx10::{Dpp, Fields, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use std::collections::{HashMap, HashSet};

/// Values the emitter actually reads. The IR records an implicit EXEC read on
/// every vector instruction, and the old value of every written VGPR (lanes
/// outside EXEC keep it, and a DPP destination masked off or not fetched keeps
/// it); when EXEC is not modelled (`uses_exec` false) a value read only that
/// way must not keep a phi alive, and the same holds for `keeps_old` false. A
/// phi is live when a real read or another live phi names it.
pub(in crate::spirv) fn live_values(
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

pub(in crate::spirv) fn live_values_with_dead_old_dst(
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
pub(in crate::spirv) fn mask_high_values(program: &Program, is_graphics: bool) -> HashSet<Value> {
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
                        | "s_cmov_b64"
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
                    | "s_cmov_b64"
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
pub(in crate::spirv) fn memory_guard_needed(program: &Program, inst: &Inst) -> bool {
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

/// The scalar mask forms that write EXEC and an SGPR destination in one
/// instruction: `s_*_saveexec_*` and `s_andn{1,2}_wrexec_*`.
pub(in crate::spirv) fn is_exec_write_form(name: &str) -> bool {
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
pub(in crate::spirv) fn is_exec_write_b32(name: &str) -> bool {
    is_exec_write_form(name) && name.ends_with("b32")
}

/// Whether this is a compare into VCC or an SGPR pair (not `v_cmpx`), whose
/// result is written under EXEC: inactive lanes are zeroed.
pub(in crate::spirv) fn is_vcc_compare(inst: &Inst) -> bool {
    let name = inst.name();
    name.starts_with("v_cmp") && !name.starts_with("v_cmpx")
}

/// Whether `inst` reads the old value of VGPR `reg` as an operand, not only
/// as the value EXEC-masked lanes keep when it is written. That covers every
/// register operand the IR records (VALU sources, a FLAT address or store
/// data, ...): `global_load_dword v1, v1, ...` reads v1 as its address.
/// `v_fmac` and `v_mac` also accumulate into their destination.
pub(in crate::spirv) fn uses_destination(program: &Program, inst: &Inst, reg: u8) -> bool {
    reads_old_destination_reg(inst, reg)
        || crate::ir::operand_reads(program, inst).contains(&Reg::V(reg))
}

/// Whether `inst`'s lowering reads the old value of VGPR `reg` as the
/// destination's previous contents: identical to [`reads_old_destination`],
/// except multi-dword `d16` buffer loads (`buffer_load_format_d16_xyz`) only
/// preserve [`super::typed_buffer::buffer_d16_kept_reg`].
pub(in crate::spirv) fn reads_old_destination_reg(inst: &Inst, reg: u8) -> bool {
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
                    | HalfOp::FmaLit
                    | HalfOp::Ldexp
                    | HalfOp::FrexpMant
                    | HalfOp::FrexpExp
                    | HalfOp::CvtNorm { .. }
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
pub(in crate::spirv) fn program_keeps_old(program: &Program) -> bool {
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

/// Whether `name` adds to its destination: the old value is an operand of the arithmetic.
pub(in crate::spirv) fn is_accumulator(name: &str) -> bool {
    matches!(
        name,
        "v_fmac_f32"
            | "v_fmac_legacy_f32"
            | "v_mac_f32"
            | "v_fmac_f16"
            | "v_pk_fmac_f16"
            | "v_dot2c_f32_f16"
            | "v_dot4c_i32_i8"
    )
}

pub(in crate::spirv) fn reads_old_destination(inst: &Inst) -> bool {
    if is_accumulator(inst.name())
        || matches!(inst.name(), "v_interp_p2_f16" | "v_writelane_b32")
        || super::memory_helpers::lds_d16_read(inst.name())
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
            | HalfOp::FmaLit
            | HalfOp::Ldexp
            | HalfOp::FrexpMant
            | HalfOp::FrexpExp
            | HalfOp::CvtNorm { .. }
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
pub(in crate::spirv) fn old_value_flows(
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
pub(in crate::spirv) fn defined_values(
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
